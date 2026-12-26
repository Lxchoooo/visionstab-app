package com.visionstab.app;

import android.content.Context;
import android.graphics.SurfaceTexture;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.net.Uri;
import android.opengl.EGL14;
import android.opengl.EGLExt;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.ParcelFileDescriptor;
import android.util.Log;
import android.view.Surface;

import java.nio.ByteBuffer;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;

/**
 * No-root offline stabilization, modeled on ffmpeg vidstab's two passes:
 *
 *   Pass 1 (detect):  decode the video, render each frame to a small
 *                     256x144 FBO, read it back and estimate the dominant
 *                     inter-frame motion (translation + rotation) with
 *                     the same block matcher as the live tracker. The
 *                     cumulative trajectory is integrated over the whole
 *                     clip.
 *   Smooth:           the trajectory is low-passed with a non-causal
 *                     Gaussian kernel (this is what causal realtime
 *                     stabilization cannot do). Per-frame compensation
 *                     is smooth - original, plus a per-frame zoom that
 *                     guarantees crop margin for the required shift.
 *   Pass 2 (render):  decode again, render each frame through the same
 *                     OES shader used live (now with per-frame
 *                     shift/rotation/zoom) into a MediaCodec encoder
 *                     surface, and mux H.264 with the original AAC track
 *                     copied sample-by-sample from a second extractor.
 *
 * Frames are processed in coded orientation (e.g. 1920x1080 landscape
 * with a 90 degree display rotation); the rotation hint is preserved
 * on the output file.
 */
public class OfflineStabilizer {

    private static final String TAG = "VisionStabApp";
    private static final int TW = 320;
    private static final int TH = 180;
    private static final float MAX_SHIFT = 0.06f;
    private static final float MAX_ROT = 0.06f;
    private static final float[] IDENTITY_MATRIX = {
            1f, 0f, 0f, 0f,
            0f, 1f, 0f, 0f,
            0f, 0f, 1f, 0f,
            0f, 0f, 0f, 1f
    };

    public interface Progress {
        void onProgress(String stage, int percent);
    }

    private interface FrameSink {
        void onFrame(long ptsUs, float[] texMatrix);
    }

    // ------------------------------------------------------------------
    // Entry point
    // ------------------------------------------------------------------

    public static void stabilize(Context ctx, Uri inputUri, Uri outputUri, Progress progress)
            throws Exception {
        HandlerThread cbThread = new HandlerThread("VisionStabCb");
        cbThread.start();
        Handler cbHandler = new Handler(cbThread.getLooper());

        OfflineGl gl = null;
        MediaCodec decoder1 = null;
        MediaCodec decoder2 = null;
        MediaCodec encoder = null;
        MediaExtractor extractor1 = null;
        MediaExtractor extractor2 = null;
        MediaExtractor audioExtractor = null;
        SurfaceTexture st1 = null;
        SurfaceTexture st2 = null;
        Surface surface1 = null;
        Surface surface2 = null;
        Surface encoderSurface = null;
        MediaMuxer muxer = null;
        ParcelFileDescriptor outFd = null;
        boolean muxerStarted = false;
        int tex1 = 0;
        int tex2 = 0;

        try {
            // ---- probe input ----
            extractor1 = new MediaExtractor();
            extractor1.setDataSource(ctx, inputUri, null);
            int videoTrack = findTrack(extractor1, true);
            if (videoTrack < 0) throw new IllegalStateException("no video track");
            MediaFormat videoFormat = extractor1.getTrackFormat(videoTrack);
            String mime = videoFormat.getString(MediaFormat.KEY_MIME);
            int codedW = videoFormat.getInteger(MediaFormat.KEY_WIDTH);
            int codedH = videoFormat.getInteger(MediaFormat.KEY_HEIGHT);
            int fps = videoFormat.containsKey(MediaFormat.KEY_FRAME_RATE)
                    ? videoFormat.getInteger(MediaFormat.KEY_FRAME_RATE) : 30;
            if (fps <= 0) fps = 30;
            long durationUs = videoFormat.containsKey(MediaFormat.KEY_DURATION)
                    ? videoFormat.getLong(MediaFormat.KEY_DURATION) : 0L;
            int rotation = readRotation(ctx, inputUri);
            Log.i(TAG, "input mime=" + mime + " " + codedW + "x" + codedH
                    + " fps=" + fps + " rotation=" + rotation);

            gl = new OfflineGl();
            gl.init();

            // ================= Pass 1: motion detection =================
            report(progress, "Analizando movimiento (pasada 1/2)", 0);
            OfflineEstimator estimator = new OfflineEstimator();
            extractor1.selectTrack(videoTrack);
            tex1 = gl.createOesTexture();
            st1 = new SurfaceTexture(tex1);
            surface1 = new Surface(st1);
            decoder1 = MediaCodec.createDecoderByType(mime);
            decoder1.configure(videoFormat, surface1, null, 0);
            decoder1.start();

            final OfflineGl glPass1 = gl;
            final OfflineEstimator est = estimator;
            final int fTex1 = tex1;
            final int[] pass1Frames = {0};
            final float[] probeMatrix = new float[16];
            final float[] flipMatrix = new float[16];
            final boolean[] probeSet = {false};
            runDecoder(decoder1, extractor1, st1, cbHandler, (ptsUs, m) -> {
                if (!probeSet[0]) {
                    System.arraycopy(m, 0, probeMatrix, 0, 16);
                    float[] fm = flipOnlyMatrix(probeMatrix);
                    System.arraycopy(fm, 0, flipMatrix, 0, 16);
                    probeSet[0] = true;
                }
                glPass1.bindFramebuffer(TW, TH);
                // Track in coded space via the flip-only matrix: no
                // rotation/squeeze, and the mirror flip is undone.
                glPass1.draw(fTex1, flipMatrix, 1.0f, 0f, 0f, 0f);
                byte[] gray = glPass1.readGray();
                est.accept(gray);
                pass1Frames[0]++;
                if ((pass1Frames[0] % 15) == 0 && durationUs > 0) {
                    int pct = (int) Math.min(45, 45L * ptsUs / durationUs);
                    report(progress, "Analizando movimiento (pasada 1/2)", pct);
                }
            });
            releaseQuietly(decoder1);
            decoder1 = null;
            releaseQuietly(surface1);
            surface1 = null;
            st1.release();
            st1 = null;

            int frameCount = est.size();
            if (frameCount < 2) throw new IllegalStateException("too few frames: " + frameCount);
            Log.i(TAG, "pass1 frames=" + frameCount);
            // If the SurfaceTexture matrix rotates (portrait video in a
            // landscape coded buffer), render the output in display
            // orientation; otherwise keep coded size + container hint.
            boolean matrixRotated = Math.abs(probeMatrix[4]) > Math.abs(probeMatrix[0])
                    || Math.abs(probeMatrix[1]) > Math.abs(probeMatrix[5]);
            // NOTE: portrait (1080x1920) HW encoding overloads this SoC
            // while the decoder instance is alive (vidc H/W limit), so
            // we always encode in coded orientation and carry the
            // display rotation in the container hint instead. The hint
            // is derived from the SurfaceTexture matrix rotation:
            // camera portrait files use hint 90 for a -90 matrix angle.
            int outW = codedW;
            int outH = codedH;
            int hintDeg = 0;
            if (matrixRotated) {
                double ang = Math.toDegrees(Math.atan2(probeMatrix[1], probeMatrix[0]));
                hintDeg = (int) Math.round((-ang) % 360.0);
                if (hintDeg < 0) hintDeg += 360;
                hintDeg = ((hintDeg + 45) / 90 * 90) % 360;
            } else if (rotation != 0) {
                hintDeg = rotation;
            }
            Log.i(TAG, "matrixRotated=" + matrixRotated + " out=" + outW + "x" + outH
                    + " hintDeg=" + hintDeg
                    + " m0=" + probeMatrix[0] + " m1=" + probeMatrix[1]
                    + " m4=" + probeMatrix[4] + " m5=" + probeMatrix[5]
                    + " t=" + probeMatrix[12] + "," + probeMatrix[13]);
            Log.i(TAG, "flipMatrix=" + flipMatrix[0] + "," + flipMatrix[1] + ","
                    + flipMatrix[4] + "," + flipMatrix[5]);

            // ---- trajectory smoothing (non-causal, vidstab-like) ----
            report(progress, "Suavizando trayectoria", 47);
            float[] posX = est.toArray(OfflineEstimator.X);
            float[] posY = est.toArray(OfflineEstimator.Y);
            float[] posA = est.toArray(OfflineEstimator.A);
            double sigma = Math.max(2.0, fps * 0.45);
            float[] smX = gaussianSmooth(posX, sigma);
            float[] smY = gaussianSmooth(posY, sigma);
            float[] smA = gaussianSmooth(posA, sigma);
            final float[] compX = new float[frameCount];
            final float[] compY = new float[frameCount];
            final float[] compR = new float[frameCount];
            float[] zoomRaw = new float[frameCount];
            float[] marginNeed = new float[frameCount];
            for (int i = 0; i < frameCount; i++) {
                compX[i] = clamp(smX[i] - posX[i], MAX_SHIFT);
                compY[i] = clamp(smY[i] - posY[i], MAX_SHIFT);
                compR[i] = clamp(smA[i] - posA[i], MAX_ROT);
                // vidstab-style optzoom margin: rotation displaces the
                // corners by up to |rot| * 0.71 (half-diagonal), and it
                // adds to the translation instead of taking the max.
                marginNeed[i] = Math.max(Math.abs(compX[i]), Math.abs(compY[i]))
                        + 0.71f * Math.abs(compR[i]) + 0.012f;
            }
            int zoomWindow = Math.max(1, fps / 2);
            for (int i = 0; i < frameCount; i++) {
                float need = 0f;
                for (int k = Math.max(0, i - zoomWindow);
                        k <= Math.min(frameCount - 1, i + zoomWindow); k++) {
                    if (marginNeed[k] > need) need = marginNeed[k];
                }
                zoomRaw[i] = clampRange(1f - 2f * need * 1.15f, 0.78f, 0.97f);
            }
            float[] zoomSm = gaussianSmooth(zoomRaw, Math.max(2.0, fps * 0.4));
            final float[] zoomInv = new float[frameCount];
            for (int i = 0; i < frameCount; i++) {
                zoomInv[i] = clampRange(zoomSm[i], 0.78f, 0.98f);
            }

            // ================= Pass 2: render + encode =================
            report(progress, "Renderizando video estabilizado (pasada 2/2)", 50);
            extractor2 = new MediaExtractor();
            extractor2.setDataSource(ctx, inputUri, null);
            int videoTrack2 = findTrack(extractor2, true);
            extractor2.selectTrack(videoTrack2);
            MediaFormat videoFormat2 = extractor2.getTrackFormat(videoTrack2);

            outFd = ctx.getContentResolver().openFileDescriptor(outputUri, "wt");
            if (outFd == null) throw new IllegalStateException("cannot open output");
            muxer = new MediaMuxer(outFd.getFileDescriptor(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            if (hintDeg != 0) {
                muxer.setOrientationHint(hintDeg);
            }

            audioExtractor = new MediaExtractor();
            audioExtractor.setDataSource(ctx, inputUri, null);
            int audioTrackSrc = findTrack(audioExtractor, false);
            int muxAudioTrack = -1;
            if (audioTrackSrc >= 0) {
                audioExtractor.selectTrack(audioTrackSrc);
                muxAudioTrack = muxer.addTrack(audioExtractor.getTrackFormat(audioTrackSrc));
            }

            int bitrate = videoFormat2.containsKey(MediaFormat.KEY_BIT_RATE)
                    ? videoFormat2.getInteger(MediaFormat.KEY_BIT_RATE) : 10_000_000;
            if (bitrate <= 0) bitrate = 10_000_000;
            MediaFormat encFormat = MediaFormat.createVideoFormat("video/avc", outW, outH);
            encFormat.setInteger(MediaFormat.KEY_BIT_RATE, bitrate);
            encFormat.setInteger(MediaFormat.KEY_FRAME_RATE, fps);
            encFormat.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
            encFormat.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
            encoder = MediaCodec.createEncoderByType("video/avc");
            encoder.configure(encFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            encoderSurface = encoder.createInputSurface();
            encoder.start();

            tex2 = gl.createOesTexture();
            st2 = new SurfaceTexture(tex2);
            surface2 = new Surface(st2);
            decoder2 = MediaCodec.createDecoderByType(mime);
            decoder2.configure(videoFormat2, surface2, null, 0);
            decoder2.start();

            gl.makeCurrentForWindow(encoderSurface);
            EncoderPump pump = new EncoderPump(encoder, muxer, audioExtractor, muxAudioTrack);
            final int[] pass2Frames = {0};
            final OfflineGl glPass2 = gl;
            final int fTex2 = tex2;
            runDecoder(decoder2, extractor2, st2, cbHandler, (ptsUs, m) -> {
                int idx = Math.min(pass2Frames[0], frameCount - 1);
                // Coded space, same as tracking: flip-only matrix keeps
                // aspect/axes consistent; rotation goes to the hint.
                // Compensation is applied pre-matrix in the shader.
                glPass2.draw(fTex2, flipMatrix, zoomInv[idx], compX[idx], compY[idx], compR[idx]);
                EGLExt.eglPresentationTimeANDROID(glPass2.display, glPass2.windowSurface, ptsUs * 1000L);
                if (!EGL14.eglSwapBuffers(glPass2.display, glPass2.windowSurface)) {
                    throw new IllegalStateException("eglSwapBuffers failed");
                }
                pass2Frames[0]++;
                pump.pump(false);
                if ((pass2Frames[0] % 15) == 0) {
                    int pct = 50 + (int) (48L * pass2Frames[0] / Math.max(1, frameCount));
                    report(progress, "Renderizando video estabilizado (pasada 2/2)", Math.min(98, pct));
                }
            });

            gl.makeCurrentDummy();
            releaseQuietly(decoder2);
            decoder2 = null;
            releaseQuietly(surface2);
            surface2 = null;
            st2.release();
            st2 = null;

            boolean eosSignaled = false;
            try {
                int eosIdx = encoder.dequeueInputBuffer(10000);
                if (eosIdx >= 0) {
                    encoder.queueInputBuffer(eosIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                    eosSignaled = true;
                }
            } catch (Throwable t) {
                Log.w(TAG, "encoder EOS signal failed: " + t);
            }
            pump.pumpUntilEos(eosSignaled ? 15000 : 3000);
            muxerStarted = pump.started;
            pump.drainAudio(Long.MAX_VALUE);
            report(progress, "Guardando archivo", 99);

            releaseQuietly(encoder);
            encoder = null;
            releaseQuietly(encoderSurface);
            encoderSurface = null;
            if (muxer != null && muxerStarted) {
                muxer.stop();
            }
            report(progress, "Listo", 100);
        } finally {
            releaseQuietly(decoder1);
            releaseQuietly(decoder2);
            releaseQuietly(encoder);
            releaseQuietly(surface1);
            releaseQuietly(surface2);
            releaseQuietly(encoderSurface);
            if (st1 != null) st1.release();
            if (st2 != null) st2.release();
            if (extractor1 != null) extractor1.release();
            if (extractor2 != null) extractor2.release();
            if (audioExtractor != null) audioExtractor.release();
            if (muxer != null) {
                try { muxer.release(); } catch (Throwable ignored) {}
            }
            if (outFd != null) {
                try { outFd.close(); } catch (Throwable ignored) {}
            }
            if (gl != null) gl.destroy();
            cbThread.quitSafely();
        }
    }

    private static void report(Progress p, String stage, int percent) {
        if (p != null) p.onProgress(stage, percent);
    }

    private static int findTrack(MediaExtractor extractor, boolean video) {
        int count = extractor.getTrackCount();
        for (int i = 0; i < count; i++) {
            MediaFormat f = extractor.getTrackFormat(i);
            String mime = f.getString(MediaFormat.KEY_MIME);
            if (mime == null) continue;
            if (video && mime.startsWith("video/")) return i;
            if (!video && mime.startsWith("audio/")) return i;
        }
        return -1;
    }

    private static int readRotation(Context ctx, Uri uri) {
        // MediaMetadataRetriever has no rotation key; ExifInterface
        // reads ORIENTATION from mp4 files.
        try {
            java.io.InputStream in = ctx.getContentResolver().openInputStream(uri);
            if (in == null) return 0;
            android.media.ExifInterface exif = new android.media.ExifInterface(in);
            int orientation = exif.getAttributeInt(android.media.ExifInterface.TAG_ORIENTATION,
                    android.media.ExifInterface.ORIENTATION_NORMAL);
            in.close();
            switch (orientation) {
                case android.media.ExifInterface.ORIENTATION_ROTATE_90: return 90;
                case android.media.ExifInterface.ORIENTATION_ROTATE_180: return 180;
                case android.media.ExifInterface.ORIENTATION_ROTATE_270: return 270;
                default: return 0;
            }
        } catch (Throwable t) {
            return 0;
        }
    }

    private static float clamp(float v, float max) {
        if (v > max) return max;
        if (v < -max) return -max;
        return v;
    }

    private static float clampRange(float v, float min, float max) {
        if (v < min) return min;
        if (v > max) return max;
        return v;
    }

    private static float[] flipOnlyMatrix(float[] m) {
        // Remove the rotation component of the SurfaceTexture matrix,
        // keeping flip + crop scale: A' = A * R(theta)^T where theta is
        // the angle of A's first column. Translation is preserved.
        double a00 = m[0], a10 = m[1], a01 = m[4], a11 = m[5];
        double theta = Math.atan2(a10, a00);
        double c = Math.cos(theta), s = Math.sin(theta);
        double b00 = a00 * c + a01 * (-s);
        double b01 = a00 * s + a01 * c;
        double b10 = a10 * c + a11 * (-s);
        double b11 = a10 * s + a11 * c;
        float[] out = {
                1f, 0f, 0f, 0f,
                0f, 1f, 0f, 0f,
                0f, 0f, 1f, 0f,
                0f, 0f, 0f, 1f
        };
        out[0] = (float) b00;
        out[1] = (float) b10;
        out[4] = (float) b01;
        out[5] = (float) b11;
        // Keep the center mapping (rotation-about-center semantics):
        // t' = t + (A - A') * c, preserving only the crop offset that
        // was already in t. Preserving t verbatim shifts sampling by
        // up to half the texture, into the padding region.
        double cx = 0.5, cy = 0.5;
        out[12] = (float) (m[12] + (a00 - b00) * cx + (a01 - b01) * cy);
        out[13] = (float) (m[13] + (a10 - b10) * cx + (a11 - b11) * cy);
        return out;
    }

    private static float[] gaussianSmooth(float[] in, double sigma) {
        int n = in.length;
        int radius = Math.max(1, (int) Math.ceil(sigma * 2.5));
        double[] kernel = new double[radius * 2 + 1];
        double sum = 0;
        for (int i = -radius; i <= radius; i++) {
            double w = Math.exp(-0.5 * (i / sigma) * (i / sigma));
            kernel[i + radius] = w;
            sum += w;
        }
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            double acc = 0;
            double wsum = 0;
            for (int k = -radius; k <= radius; k++) {
                int j = i + k;
                if (j < 0) j = 0;
                if (j >= n) j = n - 1;
                double w = kernel[k + radius];
                acc += w * in[j];
                wsum += w;
            }
            out[i] = (float) (acc / wsum);
        }
        return out;
    }

    private static void releaseQuietly(MediaCodec codec) {
        if (codec != null) {
            try { codec.stop(); } catch (Throwable ignored) {}
            try { codec.release(); } catch (Throwable ignored) {}
        }
    }

    private static void releaseQuietly(Surface surface) {
        if (surface != null) {
            try { surface.release(); } catch (Throwable ignored) {}
        }
    }

    // ------------------------------------------------------------------
    // Synchronous decode loop into a SurfaceTexture
    // ------------------------------------------------------------------

    private static void runDecoder(MediaCodec decoder, MediaExtractor extractor,
                                   SurfaceTexture surfaceTexture, Handler handler,
                                   FrameSink sink) throws Exception {
        final Semaphore frameSemaphore = new Semaphore(0);
        surfaceTexture.setOnFrameAvailableListener(st -> frameSemaphore.release(), handler);
        ByteBuffer[] inputBuffers = decoder.getInputBuffers();
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        boolean inputDone = false;
        while (true) {
            if (!inputDone) {
                int inIdx = decoder.dequeueInputBuffer(10000);
                if (inIdx >= 0) {
                    ByteBuffer inBuf = inputBuffers[inIdx];
                    int size = extractor.readSampleData(inBuf, 0);
                    if (size < 0) {
                        decoder.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                        inputDone = true;
                    } else {
                        decoder.queueInputBuffer(inIdx, 0, size, extractor.getSampleTime(), 0);
                        extractor.advance();
                    }
                }
            }
            int outIdx = decoder.dequeueOutputBuffer(info, 10000);
            if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                continue;
            }
            if (outIdx >= 0) {
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                    decoder.releaseOutputBuffer(outIdx, false);
                    break;
                }
                // For SurfaceTexture output the frame is only queued to
                // the SurfaceTexture when the buffer is released with
                // render=true, and onFrameAvailable fires after that.
                // So release first, then wait for the callback.
                long ptsUs = info.presentationTimeUs;
                decoder.releaseOutputBuffer(outIdx, true);
                if (!frameSemaphore.tryAcquire(10, TimeUnit.SECONDS)) {
                    throw new IllegalStateException("timed out waiting for decoded frame");
                }
                surfaceTexture.updateTexImage();
                float[] matrix = new float[16];
                surfaceTexture.getTransformMatrix(matrix);
                sink.onFrame(ptsUs, matrix);
            }
        }
    }

    // ------------------------------------------------------------------
    // Encoder -> muxer pump, with interleaved copied audio samples
    // ------------------------------------------------------------------

    private static class EncoderPump {
        private final MediaCodec encoder;
        private final MediaMuxer muxer;
        private final MediaExtractor audioExtractor;
        private final int audioTrack;
        private final ByteBuffer audioBuffer = ByteBuffer.allocate(512 * 1024);
        private int videoTrack = -1;
        private boolean started;
        private boolean eos;

        EncoderPump(MediaCodec encoder, MediaMuxer muxer, MediaExtractor audioExtractor, int audioTrack) {
            this.encoder = encoder;
            this.muxer = muxer;
            this.audioExtractor = audioExtractor;
            this.audioTrack = audioTrack;
        }

        void pump(boolean blocking) {
            if (eos) return;
            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            while (true) {
                int idx = encoder.dequeueOutputBuffer(info, blocking ? 10000 : 0);
                if (idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    MediaFormat format = encoder.getOutputFormat();
                    videoTrack = muxer.addTrack(format);
                    muxer.start();
                    started = true;
                    continue;
                }
                if (idx < 0) {
                    return;
                }
                boolean isEos = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                if (info.size > 0 && (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 && started) {
                    drainAudio(info.presentationTimeUs);
                    ByteBuffer outBuf = encoder.getOutputBuffers()[idx];
                    outBuf.position(info.offset);
                    outBuf.limit(info.offset + info.size);
                    muxer.writeSampleData(videoTrack, outBuf, info);
                }
                encoder.releaseOutputBuffer(idx, false);
                if (isEos) {
                    eos = true;
                    return;
                }
            }
        }

        void pumpUntilEos(long timeoutMs) {
            long deadline = System.currentTimeMillis() + timeoutMs;
            while (!eos && System.currentTimeMillis() < deadline) {
                pump(true);
            }
            if (!eos) {
                Log.w(TAG, "encoder EOS timeout, flushing what we have");
            }
        }

        void drainAudio(long upToUs) {
            if (audioExtractor == null || audioTrack < 0 || !started) return;
            while (true) {
                long sampleTime = audioExtractor.getSampleTime();
                if (sampleTime < 0 || sampleTime > upToUs) return;
                audioBuffer.clear();
                int size = audioExtractor.readSampleData(audioBuffer, 0);
                if (size < 0) return;
                int flags = (audioExtractor.getSampleFlags() & MediaExtractor.SAMPLE_FLAG_SYNC) != 0
                        ? MediaCodec.BUFFER_FLAG_KEY_FRAME : 0;
                MediaCodec.BufferInfo audioInfo = new MediaCodec.BufferInfo();
                audioInfo.offset = 0;
                audioInfo.size = size;
                audioInfo.presentationTimeUs = sampleTime;
                audioInfo.flags = flags;
                try {
                    muxer.writeSampleData(audioTrack, audioBuffer, audioInfo);
                } catch (Throwable t) {
                    Log.w(TAG, "audio write failed at " + sampleTime + ": " + t);
                    return;
                }
                audioExtractor.advance();
            }
        }
    }
}
