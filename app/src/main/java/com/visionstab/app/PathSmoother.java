package com.visionstab.app;

import android.util.Log;

/**
 * Camera-path correction math for the experimental stabilization
 * engine, implemented from the algorithm description (cumulative
 * similarity path, Gaussian smoothing in seconds with reflected
 * end-line padding, one static zoom for the whole clip, and
 * per-frame easing when the zoom cap cannot hide the edges).
 * Validated against a Python prototype with synthetic cases:
 * alternating shake is held still, a steady pan is untouched,
 * zoom-needed matches analytic values, and capped easing keeps
 * every frame inside the allowed zoom.
 *
 * All quantities are in normalised picture units: origin at the
 * frame centre, y down, frame height = 1. A similarity is stored
 * as {a, b, tx, ty} with matrix [[a,-b,tx],[b,a,ty]].
 */
public final class PathSmoother {

    private PathSmoother() {
    }

    public static final class Correction {
        /** Per-frame picture->source maps {a,b,tx,ty}, zoom folded in. */
        public final double[][] maps;
        /** Static zoom applied over the whole clip (>= 1). */
        public final double zoom;
        /** Zoom the full correction would need to hide every edge. */
        public final double needed;
        /** RMS of centre displacement from the smooth path (normalised). */
        public final double shake;

        Correction(double[][] maps, double zoom, double needed, double shake) {
            this.maps = maps;
            this.zoom = zoom;
            this.needed = needed;
            this.shake = shake;
        }
    }

    /**
     * @param steps per-frame similarity steps {tx, ty, angle, logScale}
     *              mapping scene points from the previous frame to this
     *              one (element 0 is ignored, conventionally zeros)
     * @param intervalSec usual time between frames (seconds)
     * @param aspect frame width / height of the processed picture
     * @param sigmaSec Gaussian smoothing width in seconds
     * @param maxZoom hard cap for the static zoom (>= 1)
     */
    public static Correction correct(double[][] steps, double intervalSec,
                                     double aspect, double sigmaSec, double maxZoom,
                                     boolean tripod, boolean keepRotation) {
        int n = steps.length;
        if (n == 0) {
            return new Correction(new double[0][], 1.0, 1.0, 0.0);
        }
        if (!(intervalSec > 0)) intervalSec = 1.0 / 30.0;
        if (!(aspect > 0)) aspect = 16.0 / 9.0;
        double sigmaFrames = sigmaSec / intervalSec;
        if (!(maxZoom >= 1.0)) maxZoom = Double.POSITIVE_INFINITY;

        // Cumulative path of similarities.
        double[][] path = new double[n][];
        double[] cam = {1.0, 0.0, 0.0, 0.0};
        for (int i = 0; i < n; i++) {
            if (i > 0) {
                double[] st = steps[i];
                double sc = Math.exp(st[3]);
                double[] step = {
                        sc * Math.cos(st[2]), sc * Math.sin(st[2]), st[0], st[1]};
                cam = compose(step, cam);
            }
            path[i] = cam;
        }

        // Poses with unwrapped angle.
        double[][] poses = new double[n][4];
        for (int i = 0; i < n; i++) {
            double[] s = path[i];
            double ang = Math.atan2(s[1], s[0]);
            if (i > 0) {
                double tau = 2.0 * Math.PI;
                ang += Math.round((poses[i - 1][2] - ang) / tau) * tau;
            }
            double scale = Math.max(Math.hypot(s[0], s[1]), 1e-9);
            poses[i][0] = s[2];
            poses[i][1] = s[3];
            poses[i][2] = ang;
            poses[i][3] = Math.log(scale);
        }

        // Smoothed poses. Gaussian width is chosen adaptively: the
        // largest sigma in [MIN_ADAPTIVE_SIGMA_SEC, base] whose full
        // correction needs no more than maxZoom (sigmaNeeded grows
        // with sigma). The old fixed-sigma path overshot maxZoom on
        // walking clips and the per-frame easing below strangled the
        // correction; easing stays only as the fallback for when even
        // the minimum sigma overshoots.
        double[][] smooth;
        double[][] maps;
        double needed;
        if (tripod) {
            smooth = new double[n][4];
            double[] mean = new double[4];
            for (double[] p : poses) {
                for (int k = 0; k < 4; k++) mean[k] += p[k] / n;
            }
            for (int i = 0; i < n; i++) {
                smooth[i][0] = mean[0];
                smooth[i][1] = mean[1];
                smooth[i][2] = keepRotation ? poses[i][2] : mean[2];
                smooth[i][3] = mean[3];
            }
            maps = new double[n][];
            needed = 1.0;
            for (int i = 0; i < n; i++) {
                maps[i] = mapAt(path, poses, smooth, i, 1.0);
                needed = Math.max(needed, zoomNeeded(maps[i], aspect));
            }
        } else {
            double baseFrames = sigmaFrames;
            double minFrames = Math.min(baseFrames,
                    MIN_ADAPTIVE_SIGMA_SEC / intervalSec);
            SigmaEval base = evaluateSigma(path, poses, aspect, baseFrames, keepRotation);
            SigmaEval chosen = base;
            if (base.needed > maxZoom + 1e-9 && minFrames < baseFrames) {
                SigmaEval loEv = evaluateSigma(path, poses, aspect, minFrames, keepRotation);
                if (loEv.needed > maxZoom + 1e-9) {
                    chosen = loEv;
                } else {
                    double lo = minFrames, hi = baseFrames;
                    chosen = loEv;
                    for (int it = 0; it < 10; it++) {
                        double mid = 0.5 * (lo + hi);
                        SigmaEval e = evaluateSigma(path, poses, aspect, mid, keepRotation);
                        if (e.needed <= maxZoom + 1e-9) {
                            lo = mid;
                            chosen = e;
                        } else {
                            hi = mid;
                        }
                    }
                }
            }
            smooth = chosen.smooth;
            maps = chosen.maps;
            needed = chosen.needed;
            Log.i("VisionStabApp", "path sigma baseSec=" + sigmaSec + " chosenSec="
                    + (chosen.sigmaFrames * intervalSec) + " maxZoom=" + maxZoom
                    + " needed=" + needed + " smoothing=" + chosen.sigmaFrames);
        }
        if (Double.isInfinite(needed)) needed = maxZoom;
        double zoom = Math.min(needed, maxZoom);

        if (needed > zoom + 1e-9) {
            // Ease each frame's correction just far enough to fit the
            // zoom, then smooth the easing without exceeding any
            // frame's own allowance.
            double[] eased = new double[n];
            for (int i = 0; i < n; i++) {
                if (zoomNeeded(maps[i], aspect) <= zoom) {
                    eased[i] = 1.0;
                    continue;
                }
                double lo = 0.0, hi = 1.0;
                for (int it = 0; it < 14; it++) {
                    double mid = 0.5 * (lo + hi);
                    if (zoomNeeded(mapAt(path, poses, smooth, i, mid), aspect) <= zoom) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                eased[i] = lo;
            }
            int radius = Math.max(1, (int) Math.round(sigmaFrames));
            double[] smoothedEased = boxMean(boxMin(eased, radius), radius);
            {
                double mn = 1.0, sum = 0.0;
                int low = 0;
                for (double v : eased) {
                    mn = Math.min(mn, v);
                    sum += v;
                    if (v < 0.99) low++;
                }
                Log.i("VisionStabApp", "path easing min=" + mn
                        + " mean=" + (sum / Math.max(1, eased.length))
                        + " frames<0.99=" + low + "/" + eased.length);
            }
            for (int i = 0; i < n; i++) {
                double[] cand = mapAt(path, poses, smooth, i, smoothedEased[i]);
                if (zoomNeeded(cand, aspect) <= zoom + 1e-9) {
                    maps[i] = cand;
                }
            }
        }

        {
            double mnTx = Double.POSITIVE_INFINITY, mxTx = Double.NEGATIVE_INFINITY;
            double mnTy = Double.POSITIVE_INFINITY, mxTy = Double.NEGATIVE_INFINITY;
            double mnAng = Double.POSITIVE_INFINITY, mxAng = Double.NEGATIVE_INFINITY;
            double mnLs = Double.POSITIVE_INFINITY, mxLs = Double.NEGATIVE_INFINITY;
            double wTx = 0, wTy = 0, wAng = 0, wLs = 0;
            int wTxI = -1, wTyI = -1, wAngI = -1, wLsI = -1;
            for (int i = 0; i < n; i++) {
                mnTx = Math.min(mnTx, poses[i][0]); mxTx = Math.max(mxTx, poses[i][0]);
                mnTy = Math.min(mnTy, poses[i][1]); mxTy = Math.max(mxTy, poses[i][1]);
                mnAng = Math.min(mnAng, poses[i][2]); mxAng = Math.max(mxAng, poses[i][2]);
                mnLs = Math.min(mnLs, poses[i][3]); mxLs = Math.max(mxLs, poses[i][3]);
                double dTx = Math.abs(poses[i][0] - smooth[i][0]);
                if (dTx > wTx) { wTx = dTx; wTxI = i; }
                double dTy = Math.abs(poses[i][1] - smooth[i][1]);
                if (dTy > wTy) { wTy = dTy; wTyI = i; }
                double dAng = Math.abs(poses[i][2] - smooth[i][2]);
                if (dAng > wAng) { wAng = dAng; wAngI = i; }
                double dLs = Math.abs(poses[i][3] - smooth[i][3]);
                if (dLs > wLs) { wLs = dLs; wLsI = i; }
            }
            Log.i("VisionStabApp", "path pose tx[" + mnTx + "," + mxTx + "] ty[" + mnTy
                    + "," + mxTy + "] ang[" + mnAng + "," + mxAng + "] ls["
                    + mnLs + "," + mxLs + "]");
            Log.i("VisionStabApp", "path worst resid tx=" + wTx + "@" + wTxI
                    + " ty=" + wTy + "@" + wTyI + " ang=" + wAng + "@" + wAngI
                    + " ls=" + wLs + "@" + wLsI);
        }

        // Shake metric before folding the zoom in.
        double squares = 0.0;
        for (double[] m : maps) {
            squares += m[2] * m[2] + m[3] * m[3];
        }
        double shake = Math.sqrt(squares / Math.max(1, n));

        // Fold the static zoom into every map: final = unzoom after map.
        double[] unzoom = {1.0 / zoom, 0.0, 0.0, 0.0};
        for (int i = 0; i < n; i++) {
            maps[i] = compose(unzoom, maps[i]);
        }
        return new Correction(maps, zoom, needed, shake);
    }

    /** Minimum Gaussian width the adaptive search may settle on (seconds). */
    private static final double MIN_ADAPTIVE_SIGMA_SEC = 0.08;

    /** Smoothed poses, full-correction maps and their zoom need for one sigma. */
    private static final class SigmaEval {
        final double[][] smooth;
        final double[][] maps;
        final double needed;
        final double sigmaFrames;

        SigmaEval(double[][] smooth, double[][] maps, double needed, double sigmaFrames) {
            this.smooth = smooth;
            this.maps = maps;
            this.needed = needed;
            this.sigmaFrames = sigmaFrames;
        }
    }

    private static SigmaEval evaluateSigma(double[][] path, double[][] poses, double aspect,
                                           double sigmaFrames, boolean keepRotation) {
        int n = poses.length;
        double[][] curves = new double[4][];
        for (int k = 0; k < 4; k++) {
            double[] col = new double[n];
            for (int i = 0; i < n; i++) col[i] = poses[i][k];
            curves[k] = gaussian(col, sigmaFrames);
        }
        double[][] smooth = new double[n][4];
        for (int i = 0; i < n; i++) {
            smooth[i][0] = curves[0][i];
            smooth[i][1] = curves[1][i];
            smooth[i][2] = keepRotation ? poses[i][2] : curves[2][i];
            smooth[i][3] = curves[3][i];
        }
        double[][] maps = new double[n][];
        double needed = 1.0;
        for (int i = 0; i < n; i++) {
            maps[i] = mapAt(path, poses, smooth, i, 1.0);
            needed = Math.max(needed, zoomNeeded(maps[i], aspect));
        }
        return new SigmaEval(smooth, maps, needed, sigmaFrames);
    }

    private static double[] mapAt(double[][] path, double[][] poses,
                                  double[][] smooth, int i, double t) {
        double[] target = toSimilarity(lerpPose(poses[i], smooth[i], t));
        return compose(path[i], inverse(target));
    }

    private static double[] lerpPose(double[] p, double[] q, double t) {
        return new double[]{
                p[0] + (q[0] - p[0]) * t,
                p[1] + (q[1] - p[1]) * t,
                p[2] + (q[2] - p[2]) * t,
                p[3] + (q[3] - p[3]) * t};
    }

    private static double[] toSimilarity(double[] pose) {
        double sc = Math.exp(pose[3]);
        return new double[]{sc * Math.cos(pose[2]), sc * Math.sin(pose[2]), pose[0], pose[1]};
    }

    /** Applies s1 first, then s2. Similarity as {a,b,tx,ty}. */
    private static double[] compose(double[] s2, double[] s1) {
        return new double[]{
                s2[0] * s1[0] - s2[1] * s1[1],
                s2[0] * s1[1] + s2[1] * s1[0],
                s2[0] * s1[2] - s2[1] * s1[3] + s2[2],
                s2[1] * s1[2] + s2[0] * s1[3] + s2[3]};
    }

    private static double[] inverse(double[] s) {
        double d = s[0] * s[0] + s[1] * s[1];
        return new double[]{
                s[0] / d, -s[1] / d,
                -(s[0] * s[2] + s[1] * s[3]) / d,
                (s[1] * s[2] - s[0] * s[3]) / d};
    }

    /**
     * Least zoom at which map keeps the whole picture inside the
     * frame, for our folding (final map = map / zoom): every
     * corner must satisfy |reach + shift| <= half * zoom. (The
     * previous room-based formula came from an input-side zoom
     * convention; with output-side folding it grossly overestimated
     * the needed zoom — e.g. 4.33 instead of 1.77 on the walking
     * clip, which made the easing strangle the correction — and
     * could also underestimate, letting samples fall outside the
     * texture as stretched edge streaks.)
     */
    public static double zoomNeeded(double[] map, double aspect) {
        double a = map[0], b = map[1], tx = map[2], ty = map[3];
        double hw = aspect / 2.0, hh = 0.5;
        double zoom = 1.0;
        double[][] corners = {{-hw, -hh}, {hw, -hh}, {-hw, hh}, {hw, hh}};
        for (double[] c : corners) {
            double x = a * c[0] - b * c[1] + tx;
            double y = b * c[0] + a * c[1] + ty;
            zoom = Math.max(zoom, Math.abs(x) / hw);
            zoom = Math.max(zoom, Math.abs(y) / hh);
        }
        return zoom;
    }

    /**
     * Gaussian smoothing via three box passes (same variance relation:
     * 3*(w^2-1)/12 = sigma^2), ends padded by reflecting through
     * least-squares lines fitted to each end.
     */
    public static double[] gaussian(double[] values, double sigma) {
        int n = values.length;
        if (n < 2 || Double.isNaN(sigma) || sigma < 0.5) {
            return values.clone();
        }
        double width = Math.sqrt(4.0 * sigma * sigma + 1.0);
        int radius = Math.max(1, (int) Math.round((width - 1.0) / 2.0));
        int pad = 3 * radius + 1;
        int reach = Math.min(2 * radius + 1, n);
        double startLine = lineAt(values, 0, reach, 0.0);
        double endLine = lineAt(values, n - reach, reach, reach - 1.0);
        int len = n + 2 * pad;
        double[] padded = new double[len];
        for (int i = 0; i < len; i++) {
            padded[i] = reflected(values, startLine, endLine, i - pad);
        }
        for (int pass = 0; pass < 3; pass++) {
            padded = boxMean(padded, radius);
        }
        double[] out = new double[n];
        System.arraycopy(padded, pad, out, 0, n);
        return out;
    }

    private static double reflected(double[] v, double start, double end, int idx) {
        int last = v.length - 1;
        if (last <= 0) return v[0];
        double sign = 1.0;
        double offset = 0.0;
        int i = idx;
        while (true) {
            if (i < 0) {
                offset += sign * 2.0 * start;
                sign = -sign;
                i = -i;
            } else if (i > last) {
                offset += sign * 2.0 * end;
                sign = -sign;
                i = 2 * last - i;
            } else {
                return offset + sign * v[i];
            }
        }
    }

    /** Least-squares line through values[from..from+count), evaluated at x. */
    private static double lineAt(double[] values, int from, int count, double x) {
        if (count < 2) return values[from];
        double meanX = (count - 1) / 2.0;
        double meanY = 0.0;
        for (int i = 0; i < count; i++) meanY += values[from + i] / count;
        double sxy = 0.0, sxx = 0.0;
        for (int i = 0; i < count; i++) {
            double dx = i - meanX;
            sxy += dx * (values[from + i] - meanY);
            sxx += dx * dx;
        }
        if (sxx == 0.0) return meanY;
        return meanY + (sxy / sxx) * (x - meanX);
    }

    private static double[] boxMean(double[] values, int radius) {
        int n = values.length;
        double[] prefix = new double[n + 1];
        for (int i = 0; i < n; i++) prefix[i + 1] = prefix[i] + values[i];
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            int from = Math.max(0, i - radius);
            int to = Math.min(n, i + radius + 1);
            out[i] = (prefix[to] - prefix[from]) / (to - from);
        }
        return out;
    }

    private static double[] boxMin(double[] values, int radius) {
        int n = values.length;
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            double m = Double.POSITIVE_INFINITY;
            int from = Math.max(0, i - radius);
            int to = Math.min(n, i + radius + 1);
            for (int k = from; k < to; k++) m = Math.min(m, values[k]);
            out[i] = m;
        }
        return out;
    }
}
