package com.visionstab.app;

import android.content.Context;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.util.Log;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * Literal FFmpeg + libvidstab two-pass stabilization (the same engine
 * and passes used offline from Termux):
 *
 *   1. vidstabdetect: motion estimation to a transforms file
 *      (translation + rotation, subpixel). When the processed frame
 *      is at least 480 px on its short side it measures a 2x
 *      downsampled copy and the trf is rescaled x2 before pass 2.
 *   2. vidstabtransform: non-causal trajectory smoothing
 *      (smoothing=30) + optzoom crop, re-encode with libx264 and the
 *      original audio copied (stream copy).
 *
 * FFmpeg + libvidstab are cross-compiled in CI against Bionic (the
 * Android libc) with the NDK and ship as a jniLibs native binary
 * (libffmegexec.so, extractNativeLibs=true), executed directly from
 * nativeLibraryDir. The glibc BtbN build used in Termux dies at
 * startup under the Android app seccomp filter (SIGSYS), so the
 * pipeline is the same but linked for Android.
 */
public class FfmpegStabilizer {

    private static final String TAG = "VisionStabApp";

    /** Tail of the last ffmpeg process output, for error reporting. */
    public static volatile String lastTail = "";

    // User settings, set from the UI before calling stabilize().
    // maxHeight: 0 = original height, else cap output height (px).
    // fpsCap: 0 = original fps, else convert to this frame rate.
    // stabLevel: 0 = suave, 1 = equilibrada, 2 = fuerte.
    public static volatile int maxHeight = 0;
    public static volatile double fpsCap = 0;
    public static volatile int stabLevel = 1;
    private static final String FFMPEG_BIN = "libffmegexec.so";


    public interface Progress {
        void onProgress(String stage, int percent);
    }

    public static void stabilize(Context ctx, Uri inputUri, Uri outputUri, Progress progress)
            throws Exception {
        File cache = ctx.getCacheDir();
        File workDir = new File(cache, "stabwork_" + System.currentTimeMillis()
                + "_" + (int) (Math.random() * 100000));
        workDir.mkdirs();
        File inputFile = new File(workDir, "input.mp4");
        File transformsFile = new File(workDir, "transforms.trf");
        File outputFile = new File(workDir, "output.mp4");
        try {
            report(progress, "Preparando FFmpeg (la primera vez tarda)", 1);
            File nativeDir = new File(ctx.getApplicationInfo().nativeLibraryDir);
            resolveFfmpeg(ctx, cache);
            File ffmpeg = new File(nativeDir, FFMPEG_BIN);
            if (!ffmpeg.canExecute()) {
                Log.w(TAG, "ffmpeg canExecute=false");
            }

            report(progress, "Copiando video", 2);
            copyUriToFile(ctx, inputUri, inputFile);
            long durationUs = queryDurationUs(ctx, inputUri);
            Log.i(TAG, "ffmpeg input bytes=" + inputFile.length() + " durationUs=" + durationUs);

            // --- user settings -> filter params ---
            int level = stabLevel;
            double srcFps = 0;
            try { srcFps = queryFps(ctx, inputUri); } catch (Throwable ignored) {}
            double effFps = fpsCap > 0 ? fpsCap : srcFps;
            int smoothing;
            String zoomOpt;
            String presetName;
            String crfValue;
            String detectSuffix;
            if (level == 2) {
                smoothing = effFps > 0 ? (int) Math.round(effFps * 3.6) : 60;
                if (smoothing < 30) smoothing = 30;
                if (smoothing > 120) smoothing = 120;
                zoomOpt = ":optzoom=1:zoom=1.15:optalgo=opt";
                presetName = "veryfast";
                crfValue = "17";
                detectSuffix = ":mincontrast=0.15:shakiness=10";
            } else if (level == 0) {
                smoothing = effFps > 0 ? (int) Math.round(effFps * 0.6) : 12;
                if (smoothing < 12) smoothing = 12;
                if (smoothing > 30) smoothing = 30;
                zoomOpt = ":optzoom=1:zoom=1.05:optalgo=opt:maxangle=0.05";
                presetName = "ultrafast";
                crfValue = "18";
                detectSuffix = ":mincontrast=0.15:accuracy=10";
            } else {
                // Reference replica, gentled (user verdict: the exact
                // Termux replica at smoothing=30 stabilized well but
                // jellied a bit on pans; smoothing=20 + maxangle cap
                // measured the same motion reduction with less warp).
                smoothing = effFps > 0 ? (int) Math.round(effFps * 0.8) : 20;
                if (smoothing < 12) smoothing = 12;
                if (smoothing > 45) smoothing = 45;
                zoomOpt = ":optzoom=1:optalgo=opt:maxangle=0.035";
                presetName = "ultrafast";
                crfValue = "20";
                detectSuffix = "";
            }
            String prefix = "";
            if (fpsCap > 0) {
                prefix += "fps=" + (fpsCap == Math.round(fpsCap)
                        ? String.valueOf((int) Math.round(fpsCap)) : String.valueOf(fpsCap)) + ",";
            }
            if (maxHeight > 0) {
                prefix += "scale=-2:'floor(min(ih," + maxHeight + ")/2)*2',";
            }
            // Detection at half resolution: vidstabdetect cost scales
            // with the number of searched shifts and pixels per field,
            // so measuring on a 2x downsampled copy cuts pass 1
            // from ~87 s to ~20 s on a 12 s 1080p clip (measured) with
            // comparable residual motion (tracked residual ~9.7/7.4 px
            // vs ~7.9/8.3 px x/y RMS @1080p, tests/out_track_A.log
            // and out_track_B.log). The trf stores motions in detection
            // pixels, so it is rescaled x2 before vidstabtransform
            // runs on the full-resolution pass-2 frames.
            boolean halfDetect = false;
            int[] srcSize = querySize(ctx, inputUri);
            if (srcSize != null) {
                int dw = srcSize[0], dh = srcSize[1];
                if (maxHeight > 0 && dh > maxHeight) {
                    double s = (double) maxHeight / dh;
                    dw = (int) Math.round(dw * s);
                    dh = maxHeight;
                }
                halfDetect = Math.min(dw, dh) >= 480;
            }
            Log.i(TAG, "settings level=" + level + " maxHeight=" + maxHeight
                    + " fpsCap=" + fpsCap + " smoothing=" + smoothing + " preset=" + presetName
                    + " halfDetect=" + halfDetect);

            List<String> pass1 = new ArrayList<>();
            pass1.add("-y");
            pass1.add("-i");
            pass1.add(inputFile.getAbsolutePath());
            pass1.add("-vf");
            pass1.add(prefix + (halfDetect ? "scale=iw/2:ih/2," : "")
                    + "vidstabdetect=result=" + transformsFile.getAbsolutePath() + detectSuffix);
            pass1.add("-f");
            pass1.add("null");
            pass1.add("-");
            runFfmpeg(ffmpeg, pass1,
                    "Detectando movimiento (pasada 1/2)", 2, 43, durationUs, progress);
            if (halfDetect) {
                scaleTrf(transformsFile, 2.0);
            }

            List<String> pass2 = new ArrayList<>();
            pass2.add("-y");
            pass2.add("-i");
            pass2.add(inputFile.getAbsolutePath());
            pass2.add("-vf");
            pass2.add(prefix + "vidstabtransform=input=" + transformsFile.getAbsolutePath()
                    + ":smoothing=" + smoothing + zoomOpt);
            pass2.add("-c:v");
            pass2.add("libx264");
            pass2.add("-preset");
            pass2.add(presetName);
            pass2.add("-crf");
            pass2.add(crfValue);
            pass2.add("-c:a");
            pass2.add("copy");
            if (effFps > 0) {
                // Constant-rate output at the effective fps: without
                // this, VFR sources keep their timestamp grid and the
                // encoder duplicates frames unevenly (judder/jelly).
                pass2.add("-r");
                pass2.add(String.valueOf(Math.max(1, (int) Math.round(effFps))));
            }
            pass2.add(outputFile.getAbsolutePath());
            try {
                runFfmpeg(ffmpeg, pass2,
                        "Estabilizando (pasada 2/2)", 45, 54, durationUs, progress);
            } catch (Throwable firstFailure) {
                // Audio stream-copy fails when the source audio codec
                // cannot live in an MP4 container (e.g. Opus in WebM).
                // Retry once re-encoding audio to AAC.
                Log.w(TAG, "pass2 with audio copy failed, retrying with AAC: " + firstFailure);
                List<String> pass2b = new ArrayList<>(pass2);
                int copyIdx = pass2b.indexOf("copy");
                pass2b.set(copyIdx, "aac");
                pass2b.add(pass2b.size() - 1, "-b:a");
                pass2b.add(pass2b.size() - 1, "160k");
                runFfmpeg(ffmpeg, pass2b,
                        "Estabilizando (audio AAC)", 45, 54, durationUs, progress);
            }

            report(progress, "Guardando en la galeria", 99);
            if (!outputFile.exists() || outputFile.length() == 0) {
                throw new IllegalStateException("ffmpeg output missing or empty");
            }
            OutputStream out = ctx.getContentResolver().openOutputStream(outputUri, "wt");
            if (out == null) throw new IllegalStateException("cannot open output uri");
            try (InputStream in = new FileInputStream(outputFile)) {
                copyStream(in, out);
            } finally {
                out.close();
            }
            Log.i(TAG, "ffmpeg output bytes=" + outputFile.length());
            report(progress, "Listo", 100);
        } finally {
            deleteQuietly(inputFile);
            deleteQuietly(transformsFile);
            deleteQuietly(outputFile);
            try { workDir.delete(); } catch (Throwable ignored) {}
        }
    }

    private static File resolveFfmpeg(Context ctx, File cache) throws IOException {
        // The ffmpeg binary ships as a jniLibs native library and is
        // extracted by the system to nativeLibraryDir, from where it
        // can be executed directly (exec from the cache dir is denied
        // on Android 14; glibc builds also die under app seccomp).
        File nativeDir = new File(ctx.getApplicationInfo().nativeLibraryDir);
        File ffmpeg = new File(nativeDir, FFMPEG_BIN);
        if (!ffmpeg.exists()) {
            throw new IllegalStateException("native ffmpeg binary missing in "
                    + nativeDir.getAbsolutePath());
        }
        return nativeDir;
    }

    private static void runFfmpeg(File ffmpeg, List<String> args,
                                  String stage, int basePercent, int spanPercent,
                                  long durationUs, Progress progress) throws Exception {
        List<String> command = new ArrayList<>();
        // Bionic-linked ffmpeg PIE: defined by the system linker
        // directly, no glibc ld.so in between (app seccomp kills
        // glibc binaries at startup with SIGSYS).
        command.add(ffmpeg.getAbsolutePath());
        command.add("-hide_banner");
        command.addAll(args);
        Log.i(TAG, "run: " + joinArgs(command));
        ProcessBuilder pb = new ProcessBuilder(command);
        pb.redirectErrorStream(true);
        // glibc registers rseq during early init; Android app seccomp
        // can kill the process (SIGSYS, exit 128+31) on that syscall
        // before ffmpeg prints anything. Disable rseq registration.
        pb.environment().put("GLIBC_TUNABLES", "glibc.pthread.rseq=0");
        Process proc = pb.start();
        StringBuilder tail = new StringBuilder();
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (tail.length() > 30000) tail.delete(0, 15000);
                tail.append(line).append('\n');
                if (durationUs > 0 && line.contains("time=")) {
                    long tUs = parseTimeUs(line);
                    if (tUs >= 0) {
                        int pct = basePercent + (int) (spanPercent * tUs / durationUs);
                        if (pct > basePercent + spanPercent) pct = basePercent + spanPercent;
                        report(progress, stage, pct);
                    }
                }
            }
        }
        int exit = proc.waitFor();
        lastTail = tail.toString();
        if (exit != 0) {
            String signal = exit > 128 ? " (signal " + (exit - 128) + ")" : "";
            throw new IllegalStateException("ffmpeg failed exit=" + exit + signal + " tail: " + tail);
        }
    }

    private static long parseTimeUs(String line) {
        int idx = line.indexOf("time=");
        if (idx < 0) return -1;
        String rest = line.substring(idx + 5).trim();
        int end = rest.indexOf(' ');
        if (end >= 0) rest = rest.substring(0, end);
        try {
            String[] parts = rest.split(":");
            if (parts.length != 3) return -1;
            long h = Long.parseLong(parts[0]);
            long m = Long.parseLong(parts[1]);
            double s = Double.parseDouble(parts[2]);
            return (long) (((h * 3600) + (m * 60) + s) * 1_000_000.0);
        } catch (Throwable t) {
            return -1;
        }
    }

    /** Stored video frame size, or null when the retriever cannot tell. */
    private static int[] querySize(Context ctx, Uri uri) {
        MediaMetadataRetriever retriever = new MediaMetadataRetriever();
        try {
            retriever.setDataSource(ctx, uri);
            String w = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH);
            String h = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT);
            String rot = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION);
            if (w != null && h != null) {
                int iw = Integer.parseInt(w);
                int ih = Integer.parseInt(h);
                int r = 0;
                try { if (rot != null) r = ((Integer.parseInt(rot) % 360) + 360) % 360; }
                catch (Throwable ignored) {}
                if (r == 90 || r == 270) {
                    int tmp = iw;
                    iw = ih;
                    ih = tmp;
                }
                if (iw > 0 && ih > 0) return new int[]{iw, ih};
            }
        } catch (Throwable t) {
            // Unknown size: detect at full resolution.
        } finally {
            try { retriever.release(); } catch (Throwable ignored) {}
        }
        return null;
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

    /**
     * Rescales a binary vid.stab transform file (TRF1) in place:
     * local-motion and field coordinates are int16 pixel values in
     * the detection frame; when detection ran on half-size frames
     * multiplying v.x, v.y, f.x, f.y and f.size by 2 makes them
     * match the full-resolution pass-2 frame. Layout after "TRF" +
     * version char: accuracy/shakiness/stepsize int32, contrast
     * double (24-byte header), then per frame int32 frameNum, int32
     * count, count records of (5 int16 + contrast double + match
     * double = 26 bytes). Layout mirrors tests/trf_parse.py and the
     * rescale tests/trf_scale.py; the scaled file was fed to
     * vidstabtransform on a real 1080p clip and tracked jitter stayed
     * near the full-detection result (x 9.7 / y 7.4 px vs x 7.9 /
     * y 8.3 px RMS @1080p; tests/out_track_B.log and out_track_A.log).
     */
    private static void scaleTrf(File file, double factor) throws IOException {
        long len = file.length();
        if (len < 24 || len > 64L * 1024 * 1024) {
            throw new IOException("trf unexpected size " + len);
        }
        byte[] data = new byte[(int) len];
        try (InputStream in = new FileInputStream(file)) {
            int off = 0;
            while (off < data.length) {
                int n = in.read(data, off, data.length - off);
                if (n < 0) throw new IOException("trf short read at " + off);
                off += n;
            }
        }
        if (data[0] != 'T' || data[1] != 'R' || data[2] != 'F' || (data[3] & 0xff) != '1') {
            throw new IOException("trf unsupported header");
        }
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.wrap(data)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        int pos = 24;
        long frames = 0;
        long lms = 0;
        while (pos < data.length) {
            if (pos + 8 > data.length) {
                throw new IOException("trf truncated frame header at " + pos);
            }
            int frameNum = buf.getInt(pos);
            int count = buf.getInt(pos + 4);
            pos += 8;
            if (count < 0 || count > (1 << 20) || pos + (long) count * 26L > data.length) {
                throw new IOException("trf bad motion count " + count + " at " + (pos - 4));
            }
            for (int k = 0; k < count; k++) {
                for (int c = 0; c < 5; c++) {
                    short v = buf.getShort(pos + c * 2);
                    int scaled = (int) Math.round(v * factor);
                    if (scaled > Short.MAX_VALUE) scaled = Short.MAX_VALUE;
                    if (scaled < Short.MIN_VALUE) scaled = Short.MIN_VALUE;
                    buf.putShort(pos + c * 2, (short) scaled);
                }
                pos += 26;
            }
            if (frameNum < 0 || frameNum > (1 << 22)) {
                throw new IOException("trf bad frame number " + frameNum);
            }
            frames++;
            lms += count;
        }
        try (OutputStream out = new FileOutputStream(file)) {
            out.write(data);
        }
        Log.i(TAG, "trf scaled x" + factor + " frames=" + frames + " lms=" + lms);
    }

    private static void copyUriToFile(Context ctx, Uri uri, File dest) throws IOException {
        InputStream in = ctx.getContentResolver().openInputStream(uri);
        if (in == null) throw new IOException("cannot open input uri");
        try (OutputStream out = new FileOutputStream(dest)) {
            copyStream(in, out);
        } finally {
            in.close();
        }
    }

    private static void copyStream(InputStream in, OutputStream out) throws IOException {
        byte[] buffer = new byte[256 * 1024];
        int n;
        while ((n = in.read(buffer)) >= 0) {
            if (n > 0) out.write(buffer, 0, n);
        }
        out.flush();
    }

    private static String joinArgs(List<String> args) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < args.size(); i++) {
            if (i > 0) sb.append(' ');
            sb.append(args.get(i));
        }
        return sb.toString();
    }

    private static void report(Progress p, String stage, int percent) {
        if (p != null) p.onProgress(stage, percent);
    }

    private static void deleteQuietly(File f) {
        if (f != null && f.exists()) {
            try { f.delete(); } catch (Throwable ignored) {}
        }
    }
}
