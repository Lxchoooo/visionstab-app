package com.visionstab.app;

import android.content.Context;
import android.content.res.AssetManager;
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
 *   1. vidstabdetect: full-resolution motion estimation to a
 *      transforms file (translation + rotation, subpixel).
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
    private static final String FFMPEG_BIN = "libffmegexec.so";
    private static final String LD_LINUX = "libldlinux.so";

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
            File ffDir = resolveFfmpeg(ctx, cache);
            File ffmpeg = new File(nativeDir, FFMPEG_BIN);
            File ld = new File(nativeDir, LD_LINUX);
            if (!ffmpeg.canExecute() || !ld.canExecute()) {
                Log.w(TAG, "ffmpeg canExecute=" + ffmpeg.canExecute()
                        + " ld canExecute=" + ld.canExecute());
            }

            report(progress, "Copiando video", 2);
            copyUriToFile(ctx, inputUri, inputFile);
            long durationUs = queryDurationUs(ctx, inputUri);
            Log.i(TAG, "ffmpeg input bytes=" + inputFile.length() + " durationUs=" + durationUs);

            List<String> pass1 = new ArrayList<>();
            pass1.add("-y");
            pass1.add("-i");
            pass1.add(inputFile.getAbsolutePath());
            pass1.add("-vf");
            pass1.add("vidstabdetect=result=" + transformsFile.getAbsolutePath() + ":mincontrast=0.15:shakiness=8");
            pass1.add("-f");
            pass1.add("null");
            pass1.add("-");
            runFfmpeg(ffDir, ffmpeg, ld, pass1,
                    "Detectando movimiento (pasada 1/2)", 2, 43, durationUs, progress);

            List<String> pass2 = new ArrayList<>();
            pass2.add("-y");
            pass2.add("-i");
            pass2.add(inputFile.getAbsolutePath());
            pass2.add("-vf");
            int smoothing = 30;
            try {
                double fpsValue = queryFps(ctx, inputUri);
                if (fpsValue > 0) {
                    smoothing = (int) Math.round(fpsValue * 3.6);
                    if (smoothing < 30) smoothing = 30;
                    if (smoothing > 120) smoothing = 120;
                }
            } catch (Throwable ignored) {}
            pass2.add("vidstabtransform=input=" + transformsFile.getAbsolutePath()
                    + ":smoothing=" + smoothing + ":optzoom=1:zoom=1.15");
            pass2.add("-c:v");
            pass2.add("libx264");
            pass2.add("-preset");
            pass2.add("ultrafast");
            pass2.add("-crf");
            pass2.add("18");
            pass2.add("-c:a");
            pass2.add("copy");
            pass2.add(outputFile.getAbsolutePath());
            try {
                runFfmpeg(ffDir, ffmpeg, ld, pass2,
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
                runFfmpeg(ffDir, ffmpeg, ld, pass2b,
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
        // The ffmpeg binary and ld-linux ship as native libraries
        // (jniLibs, extractNativeLibs=true): Android refuses execve
        // from the cache dir (error=13), but nativeLibraryDir is the
        // sanctioned location for executable code. The runtime libs
        // keep lib*.so jniLibs names; here we expose them under their
        // DT_NEEDED names via symlinks so ld-linux finds them.
        File nativeDir = new File(ctx.getApplicationInfo().nativeLibraryDir);
        File ffmpeg = new File(nativeDir, FFMPEG_BIN);
        File ld = new File(nativeDir, LD_LINUX);
        if (!ffmpeg.exists()) {
            throw new IllegalStateException("native ffmpeg libs missing in "
                    + nativeDir.getAbsolutePath()
                    + " (build without CI fetch step?)");
        }
        File linkDir = new File(cache, "glibclinks");
        if (!linkDir.exists()) linkDir.mkdirs();
        String[][] links = {
                {"libc.so.6", "libglibc.so"},
                {"libm.so.6", "libglibm.so"},
                {"libdl.so.2", "libglibdl.so"},
                {"libpthread.so.0", "libglibpthread.so"},
                {"librt.so.1", "libglibrt.so"},
                {"libresolv.so.2", "libglibresolv.so"},
                {"libgcc_s.so.1", "libglibgccs.so"},
        };
        for (String[] pair : links) {
            File link = new File(linkDir, pair[0]);
            File target = new File(nativeDir, pair[1]);
            if (!target.exists()) continue;
            try {
                if (link.exists() || java.nio.file.Files.isSymbolicLink(link.toPath())) {
                    link.delete();
                }
                android.system.Os.symlink(target.getAbsolutePath(), link.getAbsolutePath());
            } catch (Throwable t) {
                Log.w(TAG, "symlink " + pair[0] + " failed, copying: " + t);
                try (InputStream in = new FileInputStream(target);
                     OutputStream out = new FileOutputStream(link)) {
                    copyStream(in, out);
                }
            }
        }
        return nativeDir;
    }

    private static void runFfmpeg(File glibcDir, File ffmpeg, File ld, List<String> args,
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