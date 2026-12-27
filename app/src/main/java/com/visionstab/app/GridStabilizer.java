package com.visionstab.app;

import android.content.Context;
import android.graphics.SurfaceTexture;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMetadataRetriever;
import android.media.MediaMuxer;
import android.net.Uri;
import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLExt;
import android.opengl.EGLSurface;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.ParcelFileDescriptor;
import android.util.Log;
import android.view.Surface;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;

/**
 * Experimental in-app stabilization engine (clean-room design
 * following the public algorithm descriptions of feature/grid
 * tracking + similarity fit + smoothed camera path with one static
 * zoom, as used by modern editors):
 *
 *   Pass 1 (track): decode at coded size, render each frame to a
 *     480x270 tracking FBO (flip-only texture matrix, so the
 *     measurement space is the unmirrored coded frame), estimate
 *     per-block motions coarse-to-fine (2x box-downsampled 240x135
 *     coarse SAD search, +-4 px fine SAD around twice the coarse
 *     match, subpixel refinement), and fit one similarity
 *     (shift+turn+zoom) per frame pair robustly (median prefilter +
 *     inlier least squares with one trim/refit round), in
 *     height-normalised units.
 *   Path: cumulative poses are smoothed by PathSmoother (Gaussian
 *     in seconds with adaptive width, reflected end padding, one
 *     static zoom, eased correction only when even the minimum width
 *     exceeds the zoom cap).
 *   Pass 2 (render): decode again, warp each frame by its map in
 *     the shader (pre-flipOnly-matrix, coded space), stream raw
 *     bottom-up RGBA to FFmpeg (vflip + rotate + libx264, original
 *     audio copied).
 *
 * Shares the user's settings statics with FfmpegStabilizer
 * (maxHeight / fpsCap / stabLevel). fpsCap is currently ignored
 * by this engine (all source frames are processed); maxHeight
 * scales the output size.
 */
public class GridStabilizer {

    private static final String TAG = "VisionStabApp";
    private static final int TW = 480;
    private static final int TH = 270;

    public interface Progress {
        void onProgress(String stage, int percent);
    }

    private interface FrameSink {
        void onFrame(long ptsUs, float[] texMatrix);
    }

    public static void stabilize(Context ctx, Uri inputUri, Uri outputUri, Progress progress)
            throws Exception {
        HandlerThread cbThread = new HandlerThread("VisionStabCb");
        cbThread.start();
        Handler cbHandler = new Handler(cbThread.getLooper());

        GlWarp gl = null;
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
        java.lang.Process ffmpegProc = null;
        java.io.File gridTmpIn = null;
        java.io.File gridTmpOut = null;
        ParcelFileDescriptor outFd = null;
        boolean muxerStarted = false;
        int tex1 = 0;
        int tex2 = 0;

        try {
            extractor1 = new MediaExtractor();
            extractor1.setDataSource(ctx, inputUri, null);
            int videoTrack = findTrack(extractor1, true);
            if (videoTrack < 0) throw new IllegalStateException("no video track");
            MediaFormat videoFormat = extractor1.getTrackFormat(videoTrack);
            String mime = videoFormat.getString(MediaFormat.KEY_MIME);
            int codedW = videoFormat.getInteger(MediaFormat.KEY_WIDTH);
            int codedH = videoFormat.getInteger(MediaFormat.KEY_HEIGHT);
            long durationUs = queryDurationUs(ctx, inputUri);
            double srcFps = queryFps(ctx, inputUri);
            double effFps = srcFps > 0 ? srcFps : 30.0;
            double intervalSec = 1.0 / effFps;
            int rotation = readRotation(ctx, inputUri);

            int level = FfmpegStabilizer.stabLevel;
            double sigmaSec = level == 2 ? 1.5 : (level == 0 ? 0.3 : 0.8);
            double maxZoom = level == 2 ? 1.25 : (level == 0 ? 1.08 : 1.15);
            Log.i(TAG, "grid input " + codedW + "x" + codedH + " fps=" + srcFps
                    + " level=" + level + " sigmaSec=" + sigmaSec + " maxZoom=" + maxZoom);

            gl = new GlWarp();
            gl.init();

            // ================= Pass 1: track =================
            report(progress, "Analizando movimiento (experimental)", 0);
            extractor1.selectTrack(videoTrack);
            tex1 = gl.createOesTexture();
            st1 = new SurfaceTexture(tex1);
            surface1 = new Surface(st1);
            decoder1 = MediaCodec.createDecoderByType(mime);
            decoder1.configure(videoFormat, surface1, null, 0);
            decoder1.start();

            final GlWarp glPass1 = gl;
            final float aspectF0 = (float) codedW / (float) codedH;
            final int fTex1 = tex1;
            final float[] probeMatrix = new float[16];
            final float[] flipMatrix = new float[16];
            final boolean[] probeSet = {false};
            final Estimator est = new Estimator();
            final int[] pass1Frames = {0};
            final long[] pass1Pts = {0, 0};
            final int[] pass1Count = {0};
            runDecoder(decoder1, extractor1, st1, cbHandler, (ptsUs, m) -> {
                if (pass1Count[0] == 0) pass1Pts[0] = ptsUs;
                pass1Pts[1] = ptsUs;
                pass1Count[0]++;
                if (!probeSet[0]) {
                    System.arraycopy(m, 0, probeMatrix, 0, 16);
                    float[] fm = flipOnlyMatrix(probeMatrix);
                    System.arraycopy(fm, 0, flipMatrix, 0, 16);
                    probeSet[0] = true;
                }
                glPass1.bindFramebuffer();
                glPass1.draw(fTex1, flipMatrix, 1.0, 0.0, 0.0, 0.0, aspectF0);
                est.accept(glPass1.readGray());
                pass1Frames[0]++;
                if ((pass1Frames[0] % 15) == 0 && durationUs > 0) {
                    int pct = (int) Math.min(43, 2 + 41L * ptsUs / durationUs);
                    report(progress, "Analizando movimiento (experimental)", pct);
                }
            });
            releaseQuietly(decoder1);
            decoder1 = null;
            releaseQuietly(surface1);
            surface1 = null;
            st1.release();
            st1 = null;

            if (pass1Count[0] > 1 && pass1Pts[1] > pass1Pts[0]) {
                intervalSec = ((pass1Pts[1] - pass1Pts[0]) / 1e6) / (pass1Count[0] - 1);
            }
            List<double[]> stepList = est.steps;
            int frameCount = stepList.size();
            if (frameCount < 2) throw new IllegalStateException("too few frames: " + frameCount);
            double[][] steps = stepList.toArray(new double[0][]);
            // Median-of-3 + clamp: single-frame estimator spikes
            // poison the cumulative path (the walking clip needed
            // zoom 4.39, which made the easing strangle the
            // correction almost everywhere).
            {
                // Fill dropout frames (estimator null -> zero step) by
                // interpolating between the surrounding valid steps, so
                // the cumulative path keeps its speed through a lost
                // frame instead of freezing for it. A leading run ramps
                // up from the conventional zero at frame 0; a trailing
                // run holds the last measured step.
                int zeroFilled = 0;
                int n = steps.length;
                int zi = 0;
                while (zi < n) {
                    double[] s = steps[zi];
                    if (s[0] != 0 || s[1] != 0 || s[2] != 0 || s[3] != 0) {
                        zi++;
                        continue;
                    }
                    int j = zi;
                    while (j < n) {
                        double[] t = steps[j];
                        if (t[0] != 0 || t[1] != 0 || t[2] != 0 || t[3] != 0) break;
                        j++;
                    }
                    double[] prev = zi > 0 ? steps[zi - 1] : new double[4];
                    double[] next = j < n ? steps[j] : null;
                    if (next != null) {
                        int base = zi == 0 ? 0 : zi - 1;
                        for (int k = (zi == 0 ? 1 : zi); k < j; k++) {
                            double f = (double) (k - base) / (double) (j - base);
                            double[] fill = new double[4];
                            for (int c = 0; c < 4; c++) {
                                fill[c] = prev[c] + (next[c] - prev[c]) * f;
                            }
                            steps[k] = fill;
                            zeroFilled++;
                        }
                    } else if (zi > 0) {
                        for (int k = zi; k < j; k++) {
                            steps[k] = prev.clone();
                            zeroFilled++;
                        }
                    }
                    zi = j;
                }
                Log.i(TAG, "grid zeroStepsFilled=" + zeroFilled + "/" + steps.length);
                double[][] clean = new double[steps.length][];
                for (int i = 0; i < steps.length; i++) clean[i] = steps[i].clone();
                for (int i = 1; i + 1 < steps.length; i++) {
                    for (int k = 0; k < 4; k++) {
                        double a = steps[i - 1][k], b = steps[i][k], c = steps[i + 1][k];
                        clean[i][k] = a < b ? (b < c ? b : Math.max(a, c))
                                : (a < c ? a : Math.max(b, c));
                    }
                }
                int clamped = 0;
                double mTx = 0, mTy = 0, mAng = 0, mLs = 0;
                // Wide enough to pass the real motion of fast pans /
                // whip turns (the coarse-to-fine estimator measures up
                // to 0.086 tx / 0.098 ty frame-heights per frame on the
                // walking clip; the old 0.04 clamp cut 189 step
                // components there), still far above single-frame
                // spikes (32 px @270, 3.4 deg, 3 % scale per frame).
                double[] lim = {0.12, 0.12, 0.06, 0.03};
                for (int i = 0; i < clean.length; i++) {
                    double[] s = clean[i];
                    mTx = Math.max(mTx, Math.abs(s[0]));
                    mTy = Math.max(mTy, Math.abs(s[1]));
                    mAng = Math.max(mAng, Math.abs(s[2]));
                    mLs = Math.max(mLs, Math.abs(s[3]));
                    for (int k = 0; k < 4; k++) {
                        if (s[k] > lim[k]) { s[k] = lim[k]; clamped++; }
                        else if (s[k] < -lim[k]) { s[k] = -lim[k]; clamped++; }
                    }
                }
                Log.i(TAG, "grid steps sanitized max|tx|=" + mTx + " max|ty|=" + mTy
                        + " max|ang|=" + mAng + " max|logScale|=" + mLs
                        + " clamped=" + clamped);
                steps = clean;
                for (int i = 0; i < steps.length; i += 50) {
                    double[] s = steps[i];
                    Log.i(TAG, "grid step[" + i + "] tx=" + s[0] + " ty=" + s[1]
                            + " ang=" + s[2] + " ls=" + s[3]);
                }
            }
            double aspect = (double) codedW / (double) codedH;
            boolean matrixRotated = Math.abs(probeMatrix[4]) > Math.abs(probeMatrix[0])
                    || Math.abs(probeMatrix[1]) > Math.abs(probeMatrix[5]);
            int hintDeg = 0;
            if (matrixRotated) {
                double ang = Math.toDegrees(Math.atan2(probeMatrix[1], probeMatrix[0]));
                hintDeg = (int) Math.round((-ang) % 360.0);
                if (hintDeg < 0) hintDeg += 360;
                hintDeg = ((hintDeg + 45) / 90 * 90) % 360;
            } else if (rotation != 0) {
                hintDeg = rotation;
            }
            Log.i(TAG, "grid pass1 frames=" + frameCount + " matrixRotated=" + matrixRotated
                    + " hintDeg=" + hintDeg);

            // ================= Path smoothing =================
            report(progress, "Suavizando trayectoria", 45);
            PathSmoother.Correction correction = PathSmoother.correct(
                    steps, intervalSec, aspect, sigmaSec, maxZoom, false, false);
            final double[][] maps = correction.maps;
            Log.i(TAG, "grid path zoom=" + correction.zoom + " needed=" + correction.needed
                    + " shake=" + correction.shake);
            if (maps.length != frameCount) {
                throw new IllegalStateException("path maps length mismatch");
            }

            // ================= Pass 2: render + encode =================
            report(progress, "Renderizando (experimental)", 47);
            extractor2 = new MediaExtractor();
            extractor2.setDataSource(ctx, inputUri, null);
            int videoTrack2 = findTrack(extractor2, true);
            extractor2.selectTrack(videoTrack2);
            MediaFormat videoFormat2 = extractor2.getTrackFormat(videoTrack2);

            int outW = codedW;
            int outH = codedH;
            if (FfmpegStabilizer.maxHeight > 0 && codedH > FfmpegStabilizer.maxHeight) {
                double scale = (double) FfmpegStabilizer.maxHeight / (double) codedH;
                outW = Math.max(2, (int) Math.round(codedW * scale / 2.0) * 2);
                outH = Math.max(2, (int) Math.round(codedH * scale / 2.0) * 2);
            }

            audioExtractor = new MediaExtractor();
            audioExtractor.setDataSource(ctx, inputUri, null);
            int audioTrackSrc = findTrack(audioExtractor, false);
            boolean hasAudio = audioTrackSrc >= 0;

            // Encode via the bundled FFmpeg (libx264) fed with raw
            // NV12 frames on stdin. The MediaCodec HW encoder path
            // (both surface and byte input) dies at streamon on
            // this HAL; the FFmpeg binary is proven in-app.
            gridTmpIn = new java.io.File(ctx.getCacheDir(),
                    "grid_in_" + System.currentTimeMillis() + ".mp4");
            gridTmpOut = new java.io.File(ctx.getCacheDir(),
                    "grid_out_" + System.currentTimeMillis() + ".mp4");
            copyUriToFile(ctx, inputUri, gridTmpIn);
            String fpsStr = String.format(java.util.Locale.US, "%.3f", 1.0 / intervalSec);
            int crf = level == 2 ? 17 : (level == 0 ? 23 : 20);
            java.io.File ffmpegBin = new java.io.File(
                    ctx.getApplicationInfo().nativeLibraryDir, "libffmegexec.so");
            List<String> ffArgs = new ArrayList<>();
            ffArgs.add(ffmpegBin.getAbsolutePath());
            ffArgs.add("-y");
            ffArgs.add("-f"); ffArgs.add("rawvideo");
            // Raw RGBA straight from the warp FBO: swscale converts and
            // vflips (glReadPixels rows are bottom-up) inside FFmpeg's
            // SIMD path instead of a per-pixel Java loop.
            ffArgs.add("-pixel_format"); ffArgs.add("rgba");
            ffArgs.add("-video_size"); ffArgs.add(outW + "x" + outH);
            ffArgs.add("-framerate"); ffArgs.add(fpsStr);
            ffArgs.add("-i"); ffArgs.add("pipe:0");
            ffArgs.add("-i"); ffArgs.add(gridTmpIn.getAbsolutePath());
            ffArgs.add("-map"); ffArgs.add("0:v:0");
            if (hasAudio) {
                ffArgs.add("-map"); ffArgs.add("1:a:0");
                ffArgs.add("-c:a"); ffArgs.add("copy");
            }
            ffArgs.add("-c:v"); ffArgs.add("libx264");
            ffArgs.add("-preset"); ffArgs.add("ultrafast");
            ffArgs.add("-crf"); ffArgs.add(String.valueOf(crf));
            ffArgs.add("-pix_fmt"); ffArgs.add("yuv420p");
            // Physical rotation instead of container metadata:
            // movenc in FFmpeg 6.1 ignores the rotate metadata.
            // vflip turns the bottom-up glReadPixels rows upright.
            String vf = "vflip";
            if (hintDeg == 90) {
                vf += ",transpose=1";
            } else if (hintDeg == 270) {
                vf += ",transpose=2";
            } else if (hintDeg == 180) {
                vf += ",transpose=2,transpose=2";
            }
            ffArgs.add("-vf"); ffArgs.add(vf);
            ffArgs.add(gridTmpOut.getAbsolutePath());
            Log.i(TAG, "grid ffmpeg " + ffArgs);
            ffmpegProc = new ProcessBuilder(ffArgs)
                    .redirectOutput(new java.io.File("/dev/null"))
                    .start();
            final StringBuilder ffmpegLog = new StringBuilder();
            final java.lang.Process fProc = ffmpegProc;
            Thread drain = new Thread(() -> {
                try (java.io.InputStream err = fProc.getErrorStream()) {
                    byte[] buf = new byte[8192];
                    int n;
                    while ((n = err.read(buf)) >= 0) {
                        synchronized (ffmpegLog) {
                            ffmpegLog.append(new String(buf, 0, n,
                                    java.nio.charset.StandardCharsets.UTF_8));
                            if (ffmpegLog.length() > 32768) {
                                ffmpegLog.delete(0, ffmpegLog.length() - 32768);
                            }
                        }
                    }
                } catch (Throwable ignored) {}
            }, "VisionStabFfmpegLog");
            drain.setDaemon(true);
            drain.start();
            final java.io.OutputStream fFfmpegOut = ffmpegProc.getOutputStream();

            tex2 = gl.createOesTexture();
            st2 = new SurfaceTexture(tex2);
            surface2 = new Surface(st2);
            decoder2 = MediaCodec.createDecoderByType(mime);
            decoder2.configure(videoFormat2, surface2, null, 0);
            decoder2.start();

            gl.createOutputTarget(outW, outH);
            final int[] pass2Frames = {0};
            final GlWarp glPass2 = gl;
            final int fTex2 = tex2;
            final float aspectF = (float) aspect;
            final byte[] rgbaBuf = new byte[outW * outH * 4];
            runDecoder(decoder2, extractor2, st2, cbHandler, (ptsUs, m) -> {
                int idx = Math.min(pass2Frames[0], maps.length - 1);
                double[] mp = maps[idx];
                glPass2.bindOutputFramebuffer();
                glPass2.draw(fTex2, flipMatrix, mp[0], mp[1], mp[2], mp[3], aspectF);
                glPass2.readFrameRGBA(rgbaBuf);
                try {
                    fFfmpegOut.write(rgbaBuf);
                    fFfmpegOut.flush();
                } catch (java.io.IOException e) {
                    throw new IllegalStateException("ffmpeg stdin write failed: "
                            + e.getMessage(), e);
                }
                pass2Frames[0]++;
                if ((pass2Frames[0] % 15) == 0) {
                    int pct = 47 + (int) (51L * pass2Frames[0] / Math.max(1, frameCount));
                    report(progress, "Renderizando (experimental)", Math.min(98, pct));
                }
            });

            releaseQuietly(decoder2);
            decoder2 = null;
            releaseQuietly(surface2);
            surface2 = null;
            st2.release();
            st2 = null;

            report(progress, "Guardando archivo", 99);
            try { ffmpegProc.getOutputStream().close(); } catch (Throwable ignored) {}
            boolean finished = ffmpegProc.waitFor(180, TimeUnit.SECONDS);
            if (!finished) {
                ffmpegProc.destroyForcibly();
                throw new IllegalStateException("ffmpeg timed out");
            }
            int exitCode = ffmpegProc.exitValue();
            if (exitCode != 0) {
                String tail;
                synchronized (ffmpegLog) {
                    tail = ffmpegLog.length() > 4000
                            ? ffmpegLog.substring(ffmpegLog.length() - 4000)
                            : ffmpegLog.toString();
                }
                throw new IllegalStateException("ffmpeg exit=" + exitCode + " tail: " + tail);
            }
            copyFileToUri(gridTmpOut, ctx, outputUri);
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
            if (ffmpegProc != null) {
                try { ffmpegProc.destroyForcibly(); } catch (Throwable ignored) {}
            }
            if (gridTmpIn != null) {
                try { gridTmpIn.delete(); } catch (Throwable ignored) {}
            }
            if (gridTmpOut != null) {
                try { gridTmpOut.delete(); } catch (Throwable ignored) {}
            }
            if (gl != null) gl.destroy();
            cbThread.quitSafely();
        }
    }

    /**
     * Converts bottom-up RGBA8888 to a YUV420 frame honouring the
     * encoder's negotiated layout (BT601 limited range, chroma
     * from the top-left pixel of each 2x2 block). Width and height
     * must be even; stride/sliceHeight come from the encoder input
     * format (tight when they match w/h).
     */
    private static byte[] rgbaToYuv420(byte[] rgba, int w, int h,
                                       int stride, int sliceH, boolean planar) {
        int lumaSize = stride * sliceH;
        byte[] frame = new byte[planar ? lumaSize + stride * sliceH / 2
                : lumaSize * 3 / 2];
        for (int row = 0; row < h; row++) {
            int srcBase = (h - 1 - row) * w * 4;
            int dstBase = row * stride;
            for (int x = 0; x < w; x++) {
                int si = srcBase + x * 4;
                int r = rgba[si] & 0xff;
                int g = rgba[si + 1] & 0xff;
                int b = rgba[si + 2] & 0xff;
                int y = 16 + ((66 * r + 129 * g + 25 * b + 128) >> 8);
                frame[dstBase + x] = (byte) (y < 16 ? 16 : (y > 235 ? 235 : y));
            }
        }
        int chromaW = w / 2;
        int chromaRows = h / 2;
        int uPlane = lumaSize;
        int vPlane = planar ? lumaSize + stride * sliceH / 4 : 0;
        for (int row = 0; row < chromaRows; row++) {
            int srcBase = (h - 1 - row * 2) * w * 4;
            for (int x = 0; x < chromaW; x++) {
                int si = srcBase + x * 8;
                int r = rgba[si] & 0xff;
                int g = rgba[si + 1] & 0xff;
                int b = rgba[si + 2] & 0xff;
                int u = 128 + ((-38 * r - 74 * g + 112 * b + 128) >> 8);
                int v = 128 + ((112 * r - 94 * g - 18 * b + 128) >> 8);
                byte ub = (byte) (u < 16 ? 16 : (u > 240 ? 240 : u));
                byte vb = (byte) (v < 16 ? 16 : (v > 240 ? 240 : v));
                if (planar) {
                    int planeStride = stride / 2;
                    frame[uPlane + row * planeStride + x] = ub;
                    frame[vPlane + row * planeStride + x] = vb;
                } else {
                    int di = uPlane + row * stride + x * 2;
                    frame[di] = ub;
                    frame[di + 1] = vb;
                }
            }
        }
        return frame;
    }

    private static void queueEncoderFrame(MediaCodec encoder, byte[] nv12,
                                          long ptsUs, EncoderPump pump) {
        for (int attempt = 0; attempt < 20; attempt++) {
            int inIdx = encoder.dequeueInputBuffer(10000);
            if (inIdx < 0) {
                pump.pump(false);
                continue;
            }
            ByteBuffer inBuf = encoder.getInputBuffers()[inIdx];
            if (nv12.length > inBuf.capacity()) {
                throw new IllegalStateException("encoder input buffer too small: frameBytes="
                        + nv12.length + " capacity=" + inBuf.capacity());
            }
            inBuf.clear();
            inBuf.put(nv12);
            encoder.queueInputBuffer(inIdx, 0, nv12.length, ptsUs, 0);
            return;
        }
        throw new IllegalStateException("encoder input queue stuck (no input buffer)");
    }

    private static void copyUriToFile(Context ctx, Uri uri, java.io.File dest) throws Exception {
        java.io.InputStream in = ctx.getContentResolver().openInputStream(uri);
        if (in == null) throw new IllegalStateException("cannot open input for copy");
        java.io.OutputStream out = new java.io.FileOutputStream(dest);
        try {
            byte[] buf = new byte[1 << 16];
            int n;
            while ((n = in.read(buf)) >= 0) out.write(buf, 0, n);
            out.flush();
        } finally {
            try { in.close(); } catch (Throwable ignored) {}
            try { out.close(); } catch (Throwable ignored) {}
        }
    }

    private static void copyFileToUri(java.io.File src, Context ctx, Uri uri) throws Exception {
        java.io.InputStream in = new java.io.FileInputStream(src);
        java.io.OutputStream out = ctx.getContentResolver().openOutputStream(uri, "wt");
        if (out == null) throw new IllegalStateException("cannot open output for copy");
        try {
            byte[] buf = new byte[1 << 16];
            int n;
            while ((n = in.read(buf)) >= 0) out.write(buf, 0, n);
            out.flush();
        } finally {
            try { in.close(); } catch (Throwable ignored) {}
            try { out.close(); } catch (Throwable ignored) {}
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

    private static double queryFps(Context ctx, Uri uri) {
        MediaMetadataRetriever retriever = new MediaMetadataRetriever();
        try {
            retriever.setDataSource(ctx, uri);
            String v = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE);
            return v != null ? Double.parseDouble(v) : 0.0;
        } catch (Throwable t) {
            return 0.0;
        } finally {
            try { retriever.release(); } catch (Throwable ignored) {}
        }
    }

    private static long queryDurationUs(Context ctx, Uri uri) {
        MediaMetadataRetriever retriever = new MediaMetadataRetriever();
        try {
            retriever.setDataSource(ctx, uri);
            String d = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
            return d != null ? Long.parseLong(d) * 1000L : 0L;
        } catch (Throwable t) {
            return 0L;
        } finally {
            try { retriever.release(); } catch (Throwable ignored) {}
        }
    }

    private static int readRotation(Context ctx, Uri uri) {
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

    private static float[] flipOnlyMatrix(float[] m) {
        double a00 = m[0], a10 = m[1], a01 = m[4], a11 = m[5];
        double theta = Math.atan2(a10, a00);
        double c = Math.cos(theta), s = Math.sin(theta);
        double b00 = c * a00 + s * a10;
        double b01 = c * a01 + s * a11;
        double b10 = -s * a00 + c * a10;
        double b11 = -s * a01 + c * a11;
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
        double cx = 0.5, cy = 0.5;
        out[12] = (float) (m[12] + (a00 - b00) * cx + (a01 - b01) * cy);
        out[13] = (float) (m[13] + (a10 - b10) * cx + (a11 - b11) * cy);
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
    // Encoder -> muxer pump with copied audio (same pattern as the
    // proven OfflineStabilizer pump).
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
                int idx;
                try {
                    idx = encoder.dequeueOutputBuffer(info, blocking ? 10000 : 0);
                } catch (IllegalStateException e) {
                    eos = true;
                    throw new IllegalStateException("encoder died during pump: "
                            + e.getMessage(), e);
                }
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

    // ------------------------------------------------------------------
    // Block-matching estimator producing per-frame similarity steps
    // in height-normalised units (same SAD + subpixel core as the
    // standalone estimator, extended with a similarity LS fit).
    // ------------------------------------------------------------------

    private static class Estimator {
        // Coarse-to-fine tracking. The fine pass runs on the 480x270
        // tracking frame, the coarse pass on its 2x box-downsampled
        // 240x135 copy (8x8 coarse blocks, 16 px grid, +-14 coarse px
        // = +-28 tracking px), then a fine 16x16 match +-4 px around
        // twice the coarse result plus one subpixel refinement on the
        // fine SAD. Scaled 2x from the validated 240x135 replica.
        // 78 blocks x (29x29 coarse SAD on 8x8 + 9x9 fine SAD on
        // 16x16) ~= 5.8M pixel ops/frame vs ~15.7M for the old 98
        // blocks x 25x25 on 16x16, while covering +-32 px pans vs
        // +-12 px (2.7x wider; the old search returned all-zero steps
        // on 100 of 372 frames of the walking clip, this one on 3).
        private static final int BLOCK = 16;
        private static final int FINE_SEARCH = 4;
        private static final int CSTEP = 16;
        private static final int CBLOCK = 8;
        private static final int CSEARCH = 14;
        private static final int CW = TW / 2;
        private static final int CH = TH / 2;
        private static final int MAX_BLOCKS = 128;
        private static final float MAX_SAD_PER_PIXEL = 22f;

        private byte[] prev;
        private byte[] prevCoarse;
        final List<double[]> steps = new ArrayList<>();

        void accept(byte[] gray) {
            if (prev == null || gray.length != TW * TH) {
                prev = gray;
                prevCoarse = new byte[CW * CH];
                downsample(gray, prevCoarse);
                steps.add(new double[]{0, 0, 0, 0});
                return;
            }
            byte[] curCoarse = new byte[CW * CH];
            downsample(gray, curCoarse);
            double[] step = estimate(prev, prevCoarse, gray, curCoarse);
            prev = gray;
            prevCoarse = curCoarse;
            steps.add(step != null ? step : new double[]{0, 0, 0, 0});
        }

        private static void downsample(byte[] gray, byte[] out) {
            for (int y = 0; y < CH; y++) {
                int r0 = (2 * y) * TW;
                int r1 = r0 + TW;
                int o = y * CW;
                for (int x = 0; x < CW; x++) {
                    int s = (gray[r0 + 2 * x] & 0xff) + (gray[r0 + 2 * x + 1] & 0xff)
                            + (gray[r1 + 2 * x] & 0xff) + (gray[r1 + 2 * x + 1] & 0xff);
                    out[o + x] = (byte) (s >> 2);
                }
            }
        }

        private double[] estimate(byte[] prevImg, byte[] prevC,
                                  byte[] currImg, byte[] currC) {
            float[] dxs = new float[MAX_BLOCKS];
            float[] dys = new float[MAX_BLOCKS];
            float[] sads = new float[MAX_BLOCKS];
            int[] cxs = new int[MAX_BLOCKS];
            int[] cys = new int[MAX_BLOCKS];
            int count = 0;
            for (int cy = 20; cy + CBLOCK / 2 + CSEARCH <= CH - 4 && count < MAX_BLOCKS; cy += CSTEP) {
                for (int cx = 20; cx + CBLOCK / 2 + CSEARCH <= CW - 4 && count < MAX_BLOCKS; cx += CSTEP) {
                    int cox = cx - CBLOCK / 2;
                    int coy = cy - CBLOCK / 2;
                    int[] cm = coarseMatch(prevC, currC, cox, coy);
                    int ox = 2 * cox;
                    int oy = 2 * coy;
                    int[] fm = fineMatch(prevImg, currImg, ox, oy, 2 * cm[0], 2 * cm[1]);
                    if (fm[2] == Integer.MAX_VALUE) continue;
                    int bdx = fm[0], bdy = fm[1], best = fm[2];
                    float fx = subpixel(prevImg, currImg, ox, oy, bdx, bdy, best, true);
                    float fy = subpixel(prevImg, currImg, ox, oy, bdx, bdy, best, false);
                    dxs[count] = bdx + fx;
                    dys[count] = bdy + fy;
                    sads[count] = best / (float) (BLOCK * BLOCK);
                    cxs[count] = ox;
                    cys[count] = oy;
                    count++;
                }
            }
            if (count < 10) return null;
            float medX = median(dxs, count);
            float medY = median(dys, count);
            double[] fit = fitSimilarity(dxs, dys, sads, cxs, cys, count, medX, medY, 2.5f);
            if (fit == null) return null;
            // Trim and refit once against the similarity residuals
            // (first-pass inliers only, like the reference prototype).
            double maxResid = fitResiduals(dxs, dys, cxs, cys, count, fit, medX, medY, 2.5f);
            if (maxResid > 2.0) {
                double[] fit2 = fitSimilarity(dxs, dys, sads, cxs, cys, count, medX, medY, 2.5f, fit);
                if (fit2 != null) fit = fit2;
            }
            double a = fit[0], b = fit[1];
            double scale = Math.hypot(a, b);
            if (!(scale > 0.5 && scale < 2.0)) return null;
            return new double[]{fit[2], fit[3], Math.atan2(b, a), Math.log(scale)};
        }

        /** LS similarity {a,b,tx,ty} in normalised units over inliers near the median. */
        private double[] fitSimilarity(float[] dxs, float[] dys, float[] sads,
                                       int[] cxs, int[] cys, int count,
                                       float medX, float medY, float inlierPx) {
            return fitSimilarity(dxs, dys, sads, cxs, cys, count, medX, medY, inlierPx, null);
        }

        private double[] fitSimilarity(float[] dxs, float[] dys, float[] sads,
                                       int[] cxs, int[] cys, int count,
                                       float medX, float medY, float inlierPx,
                                       double[] prior) {
            double[][] ata = new double[4][4];
            double[] atb = new double[4];
            int inliers = 0;
            double sadSum = 0;
            for (int i = 0; i < count; i++) {
                if (prior == null) {
                    if (Math.abs(dxs[i] - medX) > inlierPx || Math.abs(dys[i] - medY) > inlierPx) {
                        continue;
                    }
                } else {
                    double xn = (cxs[i] - TW / 2.0) / TH;
                    double yn = (cys[i] - TH / 2.0) / TH;
                    double px = prior[0] * xn - prior[1] * yn + prior[2] - dxs[i] / (double) TH;
                    double py = prior[1] * xn + prior[0] * yn + prior[3] - dys[i] / (double) TH;
                    if (Math.hypot(px, py) * TH > 2.0) continue;
                }
                sadSum += sads[i];
                inliers++;
            }
            if (inliers < 10) return null;
            if (sadSum / inliers > MAX_SAD_PER_PIXEL) return null;
            // First pass only counted inliers/SAD for the gates above;
            // accumulate the normal equations in a fresh pass (same
            // inlier selection, so the counts still match).
            for (int i = 0; i < count; i++) {
                if (prior == null) {
                    if (Math.abs(dxs[i] - medX) > inlierPx || Math.abs(dys[i] - medY) > inlierPx) {
                        continue;
                    }
                } else {
                    double xn = (cxs[i] - TW / 2.0) / TH;
                    double yn = (cys[i] - TH / 2.0) / TH;
                    double px = prior[0] * xn - prior[1] * yn + prior[2] - dxs[i] / (double) TH;
                    double py = prior[1] * xn + prior[0] * yn + prior[3] - dys[i] / (double) TH;
                    if (Math.hypot(px, py) * TH > 2.0) continue;
                }
                double wgt = 1.0 / (1.0 + sads[i] * 0.12);
                double xn = (cxs[i] - TW / 2.0) / TH;
                double yn = (cys[i] - TH / 2.0) / TH;
                double[][] rows = {{xn, -yn, 1, 0}, {yn, xn, 0, 1}};
                double[] rhs = {dxs[i] / (double) TH, dys[i] / (double) TH};
                for (int e = 0; e < 2; e++) {
                    for (int r = 0; r < 4; r++) {
                        atb[r] += wgt * rows[e][r] * rhs[e];
                        for (int cc = 0; cc < 4; cc++) {
                            ata[r][cc] += wgt * rows[e][r] * rows[e][cc];
                        }
                    }
                }
            }
            if (inliers < 10) return null;
            double[] u = solve4(ata, atb);
            if (u == null) return null;
            return new double[]{1.0 + u[0], u[1], u[2], u[3]};
        }

        private double fitResiduals(float[] dxs, float[] dys, int[] cxs, int[] cys,
                                    int count, double[] fit, float medX, float medY,
                                    float inlierPx) {
            double max = 0;
            for (int i = 0; i < count; i++) {
                // Only the blocks that entered the first fit: a single
                // stray match must not force a refit on its own.
                if (Math.abs(dxs[i] - medX) > inlierPx || Math.abs(dys[i] - medY) > inlierPx) {
                    continue;
                }
                double xn = (cxs[i] - TW / 2.0) / TH;
                double yn = (cys[i] - TH / 2.0) / TH;
                double px = fit[0] * xn - fit[1] * yn + fit[2] - dxs[i] / (double) TH;
                double py = fit[1] * xn + fit[0] * yn + fit[3] - dys[i] / (double) TH;
                max = Math.max(max, Math.hypot(px, py) * TH);
            }
            return max;
        }

        private static double[] solve4(double[][] aIn, double[] bIn) {
            int n = 4;
            double[][] a = new double[n][n + 1];
            for (int i = 0; i < n; i++) {
                System.arraycopy(aIn[i], 0, a[i], 0, n);
                a[i][n] = bIn[i];
            }
            for (int col = 0; col < n; col++) {
                int piv = col;
                for (int r = col + 1; r < n; r++) {
                    if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
                }
                if (Math.abs(a[piv][col]) < 1e-12) return null;
                double[] tmp = a[col];
                a[col] = a[piv];
                a[piv] = tmp;
                double div = a[col][col];
                for (int r = 0; r < n; r++) {
                    if (r == col) continue;
                    double f = a[r][col] / div;
                    if (f == 0.0) continue;
                    for (int cc = col; cc <= n; cc++) {
                        a[r][cc] -= f * a[col][cc];
                    }
                }
            }
            double[] x = new double[n];
            for (int i = 0; i < n; i++) x[i] = a[i][n] / a[i][i];
            return x;
        }

        private static float median(float[] values, int count) {
            float[] copy = new float[count];
            System.arraycopy(values, 0, copy, 0, count);
            java.util.Arrays.sort(copy);
            return copy[count / 2];
        }

        private int[] coarseMatch(byte[] prevC, byte[] currC, int ox, int oy) {
            int xlo = Math.max(-CSEARCH, -ox);
            int xhi = Math.min(CSEARCH, CW - CBLOCK - ox);
            int ylo = Math.max(-CSEARCH, -oy);
            int yhi = Math.min(CSEARCH, CH - CBLOCK - oy);
            int best = Integer.MAX_VALUE;
            int bdx = 0, bdy = 0;
            for (int dy = ylo; dy <= yhi; dy++) {
                for (int dx = xlo; dx <= xhi; dx++) {
                    int s = sad(prevC, currC, CW, CBLOCK, ox, oy, ox + dx, oy + dy, best);
                    if (s < best) {
                        best = s;
                        bdx = dx;
                        bdy = dy;
                    }
                }
            }
            return new int[]{bdx, bdy};
        }

        private int[] fineMatch(byte[] prevImg, byte[] currImg,
                                int ox, int oy, int gdx, int gdy) {
            int xlo = Math.max(gdx - FINE_SEARCH, -ox);
            int xhi = Math.min(gdx + FINE_SEARCH, TW - BLOCK - ox);
            int ylo = Math.max(gdy - FINE_SEARCH, -oy);
            int yhi = Math.min(gdy + FINE_SEARCH, TH - BLOCK - oy);
            int best = Integer.MAX_VALUE;
            int bdx = gdx, bdy = gdy;
            for (int dy = ylo; dy <= yhi; dy++) {
                for (int dx = xlo; dx <= xhi; dx++) {
                    int s = sad(prevImg, currImg, TW, BLOCK, ox, oy, ox + dx, oy + dy, best);
                    if (s < best) {
                        best = s;
                        bdx = dx;
                        bdy = dy;
                    }
                }
            }
            return new int[]{bdx, bdy, best};
        }

        private float subpixel(byte[] prevImg, byte[] currImg, int ox, int oy,
                               int dx, int dy, int bestSad, boolean xAxis) {
            int mdx = ox + dx + (xAxis ? -1 : 0);
            int mdy = oy + dy + (xAxis ? 0 : -1);
            int pdx = ox + dx + (xAxis ? 1 : 0);
            int pdy = oy + dy + (xAxis ? 0 : 1);
            // The search clamps the integer match to the frame; one
            // neighbour further can fall off it. No parabola there.
            if (mdx < 0 || mdy < 0 || mdx > TW - BLOCK || mdy > TH - BLOCK
                    || pdx < 0 || pdy < 0 || pdx > TW - BLOCK || pdy > TH - BLOCK) {
                return 0f;
            }
            int sadMinus = sad(prevImg, currImg, TW, BLOCK, ox, oy, mdx, mdy,
                    Integer.MAX_VALUE);
            int sadPlus = sad(prevImg, currImg, TW, BLOCK, ox, oy, pdx, pdy,
                    Integer.MAX_VALUE);
            int denom = sadMinus - 2 * bestSad + sadPlus;
            if (denom <= 0) return 0f;
            float offset = 0.5f * (sadMinus - sadPlus) / denom;
            if (offset > 0.5f) return 0.5f;
            if (offset < -0.5f) return -0.5f;
            return offset;
        }

        private int sad(byte[] prevImg, byte[] currImg, int width, int block,
                        int prevX, int prevY, int currX, int currY, int limit) {
            int sum = 0;
            for (int y = 0; y < block; y++) {
                int prevRow = (prevY + y) * width + prevX;
                int currRow = (currY + y) * width + currX;
                for (int x = 0; x < block; x++) {
                    int d = (prevImg[prevRow + x] & 0xff) - (currImg[currRow + x] & 0xff);
                    sum += d < 0 ? -d : d;
                    if (sum >= limit) return sum;
                }
            }
            return sum;
        }
    }

    // ------------------------------------------------------------------
    // Minimal EGL/GLES2 helper with a similarity-warp shader.
    // ------------------------------------------------------------------

    private static class GlWarp {
        EGLDisplay display;
        private EGLContext context;
        private EGLConfig config;
        private EGLSurface dummySurface;
        EGLSurface windowSurface;
        private int program;
        private int attribPos;
        private int uniformSampler;
        private int uniformTexMatrix;
        private int uniformSim;
        private int uniformAspect;
        private FloatBuffer quadBuffer;
        private int trackFbo;
        private int trackTex;
        private ByteBuffer readBuffer;
        private int outFbo;
        private int outTex;
        private int outW;
        private int outH;
        private ByteBuffer frameBuffer;

        void init() {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
            if (display == EGL14.EGL_NO_DISPLAY) throw new IllegalStateException("no EGL display");
            int[] version = new int[2];
            if (!EGL14.eglInitialize(display, version, 0, version, 1)) {
                throw new IllegalStateException("eglInitialize failed");
            }
            int[] configAttribs = {
                    EGL14.EGL_RED_SIZE, 8,
                    EGL14.EGL_GREEN_SIZE, 8,
                    EGL14.EGL_BLUE_SIZE, 8,
                    EGL14.EGL_ALPHA_SIZE, 8,
                    EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                    0x3142, 1,
                    EGL14.EGL_NONE
            };
            EGLConfig[] configs = new EGLConfig[1];
            int[] numConfigs = new int[1];
            if (!EGL14.eglChooseConfig(display, configAttribs, 0, configs, 0, 1, numConfigs, 0)
                    || numConfigs[0] < 1) {
                throw new IllegalStateException("no EGL config");
            }
            config = configs[0];
            int[] contextAttribs = {EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE};
            context = EGL14.eglCreateContext(display, config, EGL14.EGL_NO_CONTEXT, contextAttribs, 0);
            if (context == null || context == EGL14.EGL_NO_CONTEXT) {
                throw new IllegalStateException("no EGL context");
            }
            int[] pbufferAttribs = {EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE};
            dummySurface = EGL14.eglCreatePbufferSurface(display, config, pbufferAttribs, 0);
            if (dummySurface == null || dummySurface == EGL14.EGL_NO_SURFACE) {
                throw new IllegalStateException("no dummy surface");
            }
            if (!EGL14.eglMakeCurrent(display, dummySurface, dummySurface, context)) {
                throw new IllegalStateException("cannot make context current");
            }
            float[] quad = {-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f};
            quadBuffer = ByteBuffer.allocateDirect(quad.length * 4)
                    .order(java.nio.ByteOrder.nativeOrder()).asFloatBuffer();
            quadBuffer.put(quad).position(0);
            compileProgram();
            createRenderTarget();
            readBuffer = ByteBuffer.allocateDirect(TW * TH * 4);
        }

        private void createRenderTarget() {
            int[] tex = new int[1];
            GLES20.glGenTextures(1, tex, 0);
            trackTex = tex[0];
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, trackTex);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, TW, TH,
                    0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);
            int[] fb = new int[1];
            GLES20.glGenFramebuffers(1, fb, 0);
            trackFbo = fb[0];
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, trackFbo);
            GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
                    GLES20.GL_TEXTURE_2D, trackTex, 0);
            int status = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER);
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            if (status != GLES20.GL_FRAMEBUFFER_COMPLETE) {
                throw new IllegalStateException("tracking FBO incomplete: "
                        + Integer.toHexString(status));
            }
        }

        int createOesTexture() {
            int[] tex = new int[1];
            GLES20.glGenTextures(1, tex, 0);
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, tex[0]);
            GLES20.glTexParameterf(GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
                    GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameterf(GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
                    GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameterf(GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
                    GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameterf(GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
                    GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            return tex[0];
        }

        void bindFramebuffer() {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, trackFbo);
            GLES20.glViewport(0, 0, TW, TH);
            GLES20.glClearColor(0f, 0f, 0f, 1f);
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
        }

        void draw(int texId, float[] texMatrix, double a, double b, double tx, double ty, float aspect) {
            GLES20.glUseProgram(program);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texId);
            GLES20.glUniform1i(uniformSampler, 0);
            GLES20.glUniformMatrix4fv(uniformTexMatrix, 1, false, texMatrix, 0);
            GLES20.glUniform4f(uniformSim, (float) a, (float) b, (float) tx, (float) ty);
            GLES20.glUniform1f(uniformAspect, aspect);
            GLES20.glEnableVertexAttribArray(attribPos);
            GLES20.glVertexAttribPointer(attribPos, 2, GLES20.GL_FLOAT, false, 0, quadBuffer);
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
            GLES20.glDisableVertexAttribArray(attribPos);
        }

        byte[] readGray() {
            readBuffer.position(0);
            GLES20.glReadPixels(0, 0, TW, TH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, readBuffer);
            byte[] gray = new byte[TW * TH];
            for (int y = 0; y < TH; y++) {
                int srcRow = TH - 1 - y;
                int srcBase = srcRow * TW * 4;
                int dstBase = y * TW;
                for (int x = 0; x < TW; x++) {
                    gray[dstBase + x] = readBuffer.get(srcBase + x * 4 + 1);
                }
            }
            return gray;
        }

        void createOutputTarget(int w, int h) {
            outW = w;
            outH = h;
            int[] tex = new int[1];
            GLES20.glGenTextures(1, tex, 0);
            outTex = tex[0];
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, outTex);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h,
                    0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);
            int[] fb = new int[1];
            GLES20.glGenFramebuffers(1, fb, 0);
            outFbo = fb[0];
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, outFbo);
            GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
                    GLES20.GL_TEXTURE_2D, outTex, 0);
            int status = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER);
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            if (status != GLES20.GL_FRAMEBUFFER_COMPLETE) {
                throw new IllegalStateException("output FBO incomplete: "
                        + Integer.toHexString(status));
            }
            frameBuffer = ByteBuffer.allocateDirect(w * h * 4);
        }

        void bindOutputFramebuffer() {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, outFbo);
            GLES20.glViewport(0, 0, outW, outH);
            GLES20.glClearColor(0f, 0f, 0f, 1f);
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
        }

        /** Raw RGBA readback into a caller buffer, bottom-up rows. */
        void readFrameRGBA(byte[] rgba) {
            int len = outW * outH * 4;
            if (rgba.length != len) {
                throw new IllegalArgumentException("readback buffer " + rgba.length + " != " + len);
            }
            frameBuffer.position(0);
            GLES20.glReadPixels(0, 0, outW, outH, GLES20.GL_RGBA,
                    GLES20.GL_UNSIGNED_BYTE, frameBuffer);
            frameBuffer.position(0);
            frameBuffer.get(rgba, 0, len);
        }

        void makeCurrentForWindow(Surface surface) {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            windowSurface = EGL14.eglCreateWindowSurface(display, config, surface,
                    new int[]{EGL14.EGL_NONE}, 0);
            if (windowSurface == null || windowSurface == EGL14.EGL_NO_SURFACE) {
                throw new IllegalStateException("eglCreateWindowSurface failed err=0x"
                        + Integer.toHexString(EGL14.eglGetError()));
            }
            if (!EGL14.eglMakeCurrent(display, windowSurface, windowSurface, context)) {
                throw new IllegalStateException("eglMakeCurrent(window) failed");
            }
            int[] value = new int[2];
            EGL14.eglQuerySurface(display, windowSurface, EGL14.EGL_WIDTH, value, 0);
            EGL14.eglQuerySurface(display, windowSurface, EGL14.EGL_HEIGHT, value, 1);
            GLES20.glViewport(0, 0, value[0], value[1]);
            GLES20.glClearColor(0f, 0f, 0f, 1f);
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
        }

        void makeCurrentDummy() {
            if (windowSurface != null && windowSurface != EGL14.EGL_NO_SURFACE) {
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE,
                        EGL14.EGL_NO_CONTEXT);
                EGL14.eglDestroySurface(display, windowSurface);
                windowSurface = null;
            }
            EGL14.eglMakeCurrent(display, dummySurface, dummySurface, context);
        }

        void destroy() {
            try {
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE,
                        EGL14.EGL_NO_CONTEXT);
                if (windowSurface != null && windowSurface != EGL14.EGL_NO_SURFACE) {
                    EGL14.eglDestroySurface(display, windowSurface);
                }
                if (dummySurface != null && dummySurface != EGL14.EGL_NO_SURFACE) {
                    EGL14.eglDestroySurface(display, dummySurface);
                }
                if (context != null && context != EGL14.EGL_NO_CONTEXT) {
                    EGL14.eglDestroyContext(display, context);
                }
                if (display != null && display != EGL14.EGL_NO_DISPLAY) {
                    EGL14.eglTerminate(display);
                }
            } catch (Throwable ignored) {
            }
        }

        private void compileProgram() {
            String vertexShader =
                    "attribute vec2 aPos;\n" +
                    "varying vec2 vUv;\n" +
                    "void main() {\n" +
                    "  vUv = aPos * 0.5 + 0.5;\n" +
                    "  gl_Position = vec4(aPos, 0.0, 1.0);\n" +
                    "}\n";
            String fragmentShader =
                    "#extension GL_OES_EGL_image_external : require\n" +
                    "precision mediump float;\n" +
                    "varying vec2 vUv;\n" +
                    "uniform samplerExternalOES uSampler;\n" +
                    "uniform mat4 uTexMatrix;\n" +
                    "uniform vec4 uSim;\n" +
                    "uniform float uAspect;\n" +
                    "void main() {\n" +
                    "  vec2 p = vec2((vUv.x - 0.5) * uAspect, 0.5 - vUv.y);\n" +
                    "  vec2 s = vec2(uSim.x * p.x - uSim.y * p.y + uSim.z,\n" +
                    "                uSim.y * p.x + uSim.x * p.y + uSim.w);\n" +
                    "  vec2 suv = vec2(s.x / uAspect + 0.5, 0.5 - s.y);\n" +
                    "  suv = clamp(suv, 0.001, 0.999);\n" +
                    "  vec4 tc = uTexMatrix * vec4(suv, 0.0, 1.0);\n" +
                    "  gl_FragColor = texture2D(uSampler, tc.xy);\n" +
                    "}\n";
            int vs = compileShader(GLES20.GL_VERTEX_SHADER, vertexShader);
            int fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fragmentShader);
            program = GLES20.glCreateProgram();
            GLES20.glAttachShader(program, vs);
            GLES20.glAttachShader(program, fs);
            GLES20.glBindAttribLocation(program, 0, "aPos");
            GLES20.glLinkProgram(program);
            int[] linkStatus = new int[1];
            GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, linkStatus, 0);
            if (linkStatus[0] == 0) {
                throw new IllegalStateException("program link failed: "
                        + GLES20.glGetProgramInfoLog(program));
            }
            attribPos = GLES20.glGetAttribLocation(program, "aPos");
            uniformSampler = GLES20.glGetUniformLocation(program, "uSampler");
            uniformTexMatrix = GLES20.glGetUniformLocation(program, "uTexMatrix");
            uniformSim = GLES20.glGetUniformLocation(program, "uSim");
            uniformAspect = GLES20.glGetUniformLocation(program, "uAspect");
        }

        private static int compileShader(int type, String source) {
            int shader = GLES20.glCreateShader(type);
            GLES20.glShaderSource(shader, source);
            GLES20.glCompileShader(shader);
            int[] status = new int[1];
            GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0);
            if (status[0] == 0) {
                throw new IllegalStateException("shader compile failed: "
                        + GLES20.glGetShaderInfoLog(shader));
            }
            return shader;
        }
    }
}
