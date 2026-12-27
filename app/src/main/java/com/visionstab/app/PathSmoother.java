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

        // Preferred path: constrained path optimization (IRLS L1, vid.stab
        // style).  Fits every frame inside the zoom cap by construction, so
        // the Gaussian's wobble trade-off (short sigma for the zoom cap) goes
        // away.  Falls back to the Gaussian path below for tripod/keepRotation,
        // short clips or non-finite caps.
        if (!tripod && !keepRotation && n >= QP_MIN_FRAMES && Double.isFinite(maxZoom)) {
            Correction qp = optimizePath(steps, aspect, sigmaFrames, maxZoom);
            if (qp != null) {
                Log.i("VisionStabApp", "path QP frames=" + sigmaFrames + " maxZoom=" + maxZoom
                        + " zoom=" + qp.zoom + " needed=" + qp.needed);
                return qp;
            }
            Log.w("VisionStabApp", "path QP unavailable, falling back to Gaussian");
        }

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

    // ------------------------------------------------------------------
    // Constrained path optimizer (IRLS -> L1, interior point).
    //
    // Let F_t be the relative transform of the recorded camera (LS form:
    // x, y, scale a, sine b with matrix [[a,b],[-b,a]] in units where the
    // frame height is 1).  The corrected camera path is C_t * B_t with
    // C_t = C_{t-1} * F_t, and the residual is the 1st/2nd/3rd discrete
    // difference of C_t * B_t, weighted so all three orders count equally
    // at the requested smoothing time.  B_t is constrained so that the
    // crop rectangle (frame shrunk by 1/maxZoom) always maps inside the
    // source frame, while B_t stays a mild zoom-in (a in [1, 1.1],
    // |b| <= 0.1).  Solved with a log-barrier Newton method and a banded
    // Cholesky (bandwidth 13, the widest row is an order-3 difference).
    // One IRLS pass (weights 1/sqrt(r^2 + eps^2)) turns the L2 fit into
    // the L1 path objective of Grundmann et al. (vidstab), implemented
    // here from scratch.  Measured on the 373-frame test clip at the
    // 1.15 zoom cap: wobble x 153.5 y 10.8 rot 6.3 (L1) vs 154.6 13.3
    // 7.1 (L2) vs 153.6 29.1 6.7 (previous Gaussian path, same cap).
    // ------------------------------------------------------------------

    private static final int QP_BW = 13;
    private static final int QP_MIN_FRAMES = 8;
    /**
     * Rotation/scale residual weight relative to translation (per 1080 px).
     * A rotation is a displacement growing with the lever arm from the
     * centre; 500 px is about the distance from the centre to the short
     * edge at 1080p (540 px), so a turn and the border shift it causes
     * cost the same.  The plain Grundmann value (100/1080) lets rotation
     * wobble (measured rot 7.1 -> 6.3 at 500 on the test clip).
     */
    private static final double QP_WAFF = 500.0 / 1080.0;
    /** IRLS passes after the initial L2 solve (0 = plain L2). */
    private static final int QP_IRLS = 1;
    /** Huber-like IRLS softening constant (normalised translation units). */
    private static final double QP_IRLS_EPS = 2e-4;
    private static final double QP_A_MIN = 1.0;
    private static final double QP_A_MAX = 1.1;
    private static final double QP_B_MAX = 0.1;
    private static final double QP_MU0 = 0.05;
    private static final double QP_MU_DEC = 0.2;
    private static final double QP_MU_MIN = 1e-8;
    private static final int QP_MAX_NEWTON = 30;

    private static final class QpRows {
        int m;
        final int[] off;
        final int[] cols;
        final double[] vals;
        final double[] cst;
        final double[] baseW;
        int ep;

        QpRows(int maxRows, int maxEntries) {
            off = new int[maxRows + 1];
            cols = new int[maxEntries];
            vals = new double[maxEntries];
            cst = new double[maxRows];
            baseW = new double[maxRows];
        }

        void add(int[] tc, double[] tv, int cnt, double c, double w) {
            for (int i = 0; i < cnt; i++) {
                cols[ep] = tc[i];
                vals[ep] = tv[i];
                ep++;
            }
            cst[m] = c;
            baseW[m] = w;
            m++;
            off[m] = ep;
        }
    }

    private static Correction optimizePath(double[][] steps, double aspect, double frames,
                                           double maxZoom) {
        int N = steps.length;
        if (N < QP_MIN_FRAMES || Double.isNaN(maxZoom) || Double.isInfinite(maxZoom)) return null;
        if (!(maxZoom >= 1.001) || !(frames > 0.0) || Double.isInfinite(frames)) return null;
        if (Double.isNaN(frames) || !(aspect > 0.0)) return null;
        double crop = 1.0 / maxZoom;
        double HX = aspect / 2.0;
        double HY = 0.5;
        double s = frames / 15.0;
        double[] wk = {10.0 / s, 1.0, 100.0 * s};

        // F[t] = inverse of the t-th camera step, in LS coordinates
        // {tx, ty, a, b} (matrix [[a, b], [-b, a]]).
        double[][] F = new double[N][4];
        F[0][2] = 1.0;
        for (int i = 1; i < N; i++) {
            double[] st = steps[i];
            double sc = Math.exp(st[3]);
            double a = sc * Math.cos(st[2]);
            double b = sc * Math.sin(st[2]);
            double tx = st[0];
            double ty = st[1];
            double d = a * a + b * b;
            if (!(d > 1e-12)) d = 1e-12;
            F[i][0] = -(a * tx + b * ty) / d;
            F[i][1] = (b * tx - a * ty) / d;
            F[i][2] = a / d;
            F[i][3] = b / d;
        }

        int maxRows = 4 * (3 * N - 6);
        QpRows rows = new QpRows(maxRows, maxRows * 9);
        int[] tc = new int[12];
        double[] tv = new double[12];
        for (int order = 1; order <= 3; order++) {
            double wkOrd = wk[order - 1];
            for (int t = 0; t < N - order; t++) {
                for (int comp = 0; comp < 4; comp++) {
                    int cnt = 0;
                    double cst = 0.0;
                    if (order == 1) {
                        double[] f = F[t + 1];
                        cst += fbConst(f, comp);
                        cnt = fbCols(f, comp, t + 1, 1.0, tc, tv, cnt);
                        cnt = addCol(tc, tv, cnt, 4 * t + comp, -1.0);
                    } else if (order == 2) {
                        double[] f = F[t + 2];
                        cst += fbConst(f, comp);
                        cnt = fbCols(f, comp, t + 2, 1.0, tc, tv, cnt);
                        cnt = addCol(tc, tv, cnt, 4 * (t + 1) + comp, -1.0);
                        f = F[t + 1];
                        cst -= fbConst(f, comp);
                        cnt = fbCols(f, comp, t + 1, -1.0, tc, tv, cnt);
                        cnt = addCol(tc, tv, cnt, 4 * t + comp, 1.0);
                    } else {
                        double[] f = F[t + 3];
                        cst += fbConst(f, comp);
                        cnt = fbCols(f, comp, t + 3, 1.0, tc, tv, cnt);
                        cnt = addCol(tc, tv, cnt, 4 * (t + 2) + comp, -1.0);
                        f = F[t + 2];
                        cst -= 2.0 * fbConst(f, comp);
                        cnt = fbCols(f, comp, t + 2, -2.0, tc, tv, cnt);
                        cnt = addCol(tc, tv, cnt, 4 * (t + 1) + comp, 2.0);
                        f = F[t + 1];
                        cst += fbConst(f, comp);
                        cnt = fbCols(f, comp, t + 1, 1.0, tc, tv, cnt);
                        cnt = addCol(tc, tv, cnt, 4 * t + comp, -1.0);
                    }
                    int keep = 0;
                    for (int i = 0; i < cnt; i++) {
                        if (Math.abs(tv[i]) > 1e-14) {
                            tc[keep] = tc[i];
                            tv[keep] = tv[i];
                            keep++;
                        }
                    }
                    double wt = wkOrd * (comp >= 2 ? QP_WAFF : 1.0);
                    rows.add(tc, tv, keep, cst, wt);
                }
            }
        }

        int n = 4 * N;
        double[] z = new double[n];
        double a0 = Math.min(1.05, 0.999 * maxZoom);
        if (a0 > QP_A_MAX) a0 = QP_A_MAX;
        if (a0 <= QP_A_MIN) return null;
        for (int t = 0; t < N; t++) z[4 * t + 2] = a0;

        double[] uw = new double[rows.m];
        double[] grad = new double[n];
        double[] hess = new double[n * (QP_BW + 1)];
        double[] chol = new double[n * (QP_BW + 1)];
        double[] dz = new double[n];
        double[] zn = new double[n];
        double[] yv = new double[n];
        int bw1 = QP_BW + 1;

        for (int outer = 0; outer <= QP_IRLS; outer++) {
            if (outer == 0) {
                System.arraycopy(rows.baseW, 0, uw, 0, rows.m);
            } else {
                // Reweight each residual by baseW / sqrt(r^2 + eps^2).
                for (int k = 0; k < rows.m; k++) {
                    double r = rows.cst[k];
                    int o = rows.off[k];
                    int e = rows.off[k + 1];
                    for (int q = o; q < e; q++) r += rows.vals[q] * z[rows.cols[q]];
                    uw[k] = rows.baseW[k] / Math.sqrt(r * r + QP_IRLS_EPS * QP_IRLS_EPS);
                }
            }
            for (double mu = QP_MU0; mu >= QP_MU_MIN; mu *= QP_MU_DEC) {
                for (int it = 0; it < QP_MAX_NEWTON; it++) {
                java.util.Arrays.fill(grad, 0.0);
                double f = 0.0;
                for (int k = 0; k < rows.m; k++) {
                    double r = rows.cst[k];
                    int o = rows.off[k];
                    int e = rows.off[k + 1];
                    for (int q = o; q < e; q++) r += rows.vals[q] * z[rows.cols[q]];
                    double ur = uw[k] * r;
                    f += 0.5 * ur * ur;
                    double g = uw[k] * ur;
                    for (int q = o; q < e; q++) grad[rows.cols[q]] += g * rows.vals[q];
                }

                java.util.Arrays.fill(hess, 0.0);
                for (int k = 0; k < rows.m; k++) {
                    double u2 = uw[k] * uw[k];
                    int o = rows.off[k];
                    int e = rows.off[k + 1];
                    for (int q1 = o; q1 < e; q1++) {
                        int c1 = rows.cols[q1];
                        double v1 = rows.vals[q1];
                        for (int q2 = o; q2 < e; q2++) {
                            int c2 = rows.cols[q2];
                            if (c1 < c2) continue;
                            hess[c1 * bw1 + (c1 - c2)] += u2 * v1 * rows.vals[q2];
                        }
                    }
                }

                double fbar = addBarrier(z, mu, hess, grad, N, crop, HX, HY, bw1);
                if (Double.isNaN(fbar) || Double.isInfinite(fbar)) break;
                if (!cholSolve(hess, chol, grad, dz, yv, n, bw1)) break;
                double dec = 0.0;
                for (int i = 0; i < n; i++) dec -= grad[i] * dz[i];
                if (dec <= 1e-11 * (1.0 + Math.abs(f))) break;

                double phi0 = f + fbar;
                double step = 1.0;
                boolean ok = false;
                for (int ls = 0; ls < 35; ls++) {
                    for (int i = 0; i < n; i++) zn[i] = z[i] + step * dz[i];
                    double fb2 = barrierValue(zn, mu, N, crop, HX, HY);
                    if (!Double.isNaN(fb2)) {
                        double fn = objectiveValue(rows, uw, zn);
                        if (fn + fb2 <= phi0 - 1e-4 * step * dec) {
                            ok = true;
                            break;
                        }
                    }
                    step *= 0.5;
                }
                if (!ok) break;
                double[] sw = z;
                z = zn;
                zn = sw;
                }
            }
        }

        double[][] maps = new double[N][];
        double sumA = 0.0;
        double minA = Double.POSITIVE_INFINITY;
        double squares = 0.0;
        for (int t = 0; t < N; t++) {
            double x = z[4 * t];
            double y = z[4 * t + 1];
            double a = z[4 * t + 2];
            double b = z[4 * t + 3];
            if (Double.isNaN(x) || Double.isNaN(y) || Double.isNaN(a) || Double.isNaN(b)) {
                return null;
            }
            if (!(a > 0.5 && a < 1.5) || Math.abs(b) > 0.2) return null;
            maps[t] = new double[]{crop * a, -crop * b, x, y};
            sumA += a;
            minA = Math.min(minA, a);
            squares += x * x + y * y;
        }
        double meanA = sumA / N;
        if (!(minA > 0.0) || !(meanA > 0.0)) return null;
        double zoom = maxZoom / meanA;
        double needed = maxZoom / minA;
        double shake = Math.sqrt(squares / N);
        return new Correction(maps, zoom, needed, shake);
    }

    private static double fbConst(double[] f, int comp) {
        if (comp == 0) return f[0];
        if (comp == 1) return f[1];
        return 0.0;
    }

    /** Adds s * (F * B) component comp for frame tt into the sparse scratch row. */
    private static int fbCols(double[] f, int comp, int tt, double s,
                              int[] tc, double[] tv, int cnt) {
        double fa = f[2];
        double fb = f[3];
        int base = 4 * tt;
        if (comp == 0) {
            cnt = addCol(tc, tv, cnt, base, s * fa);
            cnt = addCol(tc, tv, cnt, base + 1, s * fb);
        } else if (comp == 1) {
            cnt = addCol(tc, tv, cnt, base, -s * fb);
            cnt = addCol(tc, tv, cnt, base + 1, s * fa);
        } else if (comp == 2) {
            cnt = addCol(tc, tv, cnt, base + 2, s * fa);
            cnt = addCol(tc, tv, cnt, base + 3, -s * fb);
        } else {
            cnt = addCol(tc, tv, cnt, base + 2, s * fb);
            cnt = addCol(tc, tv, cnt, base + 3, s * fa);
        }
        return cnt;
    }

    private static int addCol(int[] tc, double[] tv, int cnt, int col, double v) {
        for (int i = 0; i < cnt; i++) {
            if (tc[i] == col) {
                tv[i] += v;
                return cnt;
            }
        }
        tc[cnt] = col;
        tv[cnt] = v;
        return cnt + 1;
    }

    private static double objectiveValue(QpRows rows, double[] uw, double[] z) {
        double f = 0.0;
        for (int k = 0; k < rows.m; k++) {
            double r = rows.cst[k];
            int o = rows.off[k];
            int e = rows.off[k + 1];
            for (int q = o; q < e; q++) r += rows.vals[q] * z[rows.cols[q]];
            double ur = uw[k] * r;
            f += 0.5 * ur * ur;
        }
        return f;
    }

    private static double barrierValue(double[] z, double mu, int N, double crop,
                                       double HX, double HY) {
        double cw = HX * crop;
        double ch = HY * crop;
        double fb = 0.0;
        for (int t = 0; t < N; t++) {
            int base = 4 * t;
            double x = z[base];
            double y = z[base + 1];
            double a = z[base + 2];
            double b = z[base + 3];
            for (int c = 0; c < 4; c++) {
                double cx = (c & 1) == 0 ? -cw : cw;
                double cy = (c & 2) == 0 ? -ch : ch;
                double sx = x + a * cx + b * cy;
                double sy = y - b * cx + a * cy;
                double s0 = HX - sx;
                double s1 = HX + sx;
                double s2 = HY - sy;
                double s3 = HY + sy;
                if (s0 <= 0.0 || s1 <= 0.0 || s2 <= 0.0 || s3 <= 0.0) return Double.NaN;
                fb -= mu * (Math.log(s0) + Math.log(s1) + Math.log(s2) + Math.log(s3));
            }
            double b0 = a - QP_A_MIN;
            double b1 = QP_A_MAX - a;
            double b2 = QP_B_MAX - b;
            double b3 = QP_B_MAX + b;
            if (b0 <= 0.0 || b1 <= 0.0 || b2 <= 0.0 || b3 <= 0.0) return Double.NaN;
            fb -= mu * (Math.log(b0) + Math.log(b1) + Math.log(b2) + Math.log(b3));
        }
        return fb;
    }

    private static double addBarrier(double[] z, double mu, double[] hess, double[] grad,
                                     int N, double crop, double HX, double HY, int bw1) {
        double cw = HX * crop;
        double ch = HY * crop;
        double fbar = 0.0;
        for (int t = 0; t < N; t++) {
            int base = 4 * t;
            double x = z[base];
            double y = z[base + 1];
            double a = z[base + 2];
            double b = z[base + 3];
            for (int c = 0; c < 4; c++) {
                double cx = (c & 1) == 0 ? -cw : cw;
                double cy = (c & 2) == 0 ? -ch : ch;
                double sx = x + a * cx + b * cy;
                double sy = y - b * cx + a * cy;
                fbar = bt(hess, grad, base, HX - sx, mu, bw1,
                        0, 1.0, 2, cx, 3, cy, 3, fbar);
                fbar = bt(hess, grad, base, HX + sx, mu, bw1,
                        0, -1.0, 2, -cx, 3, -cy, 3, fbar);
                fbar = bt(hess, grad, base, HY - sy, mu, bw1,
                        1, 1.0, 3, -cx, 2, cy, 3, fbar);
                fbar = bt(hess, grad, base, HY + sy, mu, bw1,
                        1, -1.0, 3, cx, 2, -cy, 3, fbar);
            }
            fbar = bt(hess, grad, base, a - QP_A_MIN, mu, bw1, 2, -1.0, 0, 0.0, 0, 0.0, 1, fbar);
            fbar = bt(hess, grad, base, QP_A_MAX - a, mu, bw1, 2, 1.0, 0, 0.0, 0, 0.0, 1, fbar);
            fbar = bt(hess, grad, base, QP_B_MAX - b, mu, bw1, 3, 1.0, 0, 0.0, 0, 0.0, 1, fbar);
            fbar = bt(hess, grad, base, QP_B_MAX + b, mu, bw1, 3, -1.0, 0, 0.0, 0, 0.0, 1, fbar);
        }
        return fbar;
    }

    private static double bt(double[] hess, double[] grad, int base, double slack, double mu,
                             int bw1, int i0, double v0, int i1, double v1, int i2, double v2,
                             int count, double fbar) {
        if (!(slack > 0.0)) return Double.NaN;
        double c2 = mu / slack;
        double c1 = c2 / slack;
        // v = -d(slack)/dz, so d(-mu*log slack)/dz = +mu/slack * v.
        grad[base + i0] += c2 * v0;
        if (count > 1) grad[base + i1] += c2 * v1;
        if (count > 2) grad[base + i2] += c2 * v2;
        for (int u = 0; u < count; u++) {
            int iu = u == 0 ? i0 : (u == 1 ? i1 : i2);
            double vu = u == 0 ? v0 : (u == 1 ? v1 : v2);
            for (int w = 0; w < count; w++) {
                int iw = w == 0 ? i0 : (w == 1 ? i1 : i2);
                if (iu < iw) continue;
                double vw = w == 0 ? v0 : (w == 1 ? v1 : v2);
                hess[(base + iu) * bw1 + (iu - iw)] += c1 * vu * vw;
            }
        }
        return fbar - mu * Math.log(slack);
    }

    /** Solves H * x = -grad for SPD banded H (upper band). Returns false if singular. */
    private static boolean cholSolve(double[] hess, double[] chol, double[] grad,
                                     double[] dz, double[] yv, int n, int bw1) {
        java.util.Arrays.fill(chol, 0.0);
        for (int i = 0; i < n; i++) {
            int j0 = i - QP_BW;
            if (j0 < 0) j0 = 0;
            int li = i * bw1;
            int hi = i * bw1;
            for (int j = j0; j <= i; j++) {
                double sum = hess[hi + (i - j)];
                int lj = j * bw1;
                for (int k = j0; k < j; k++) {
                    sum -= chol[li + (i - k)] * chol[lj + (j - k)];
                }
                if (j == i) {
                    if (!(sum > 0.0)) return false;
                    chol[li] = Math.sqrt(sum);
                } else {
                    chol[li + (i - j)] = sum / chol[lj];
                }
            }
        }
        for (int i = 0; i < n; i++) {
            double sum = -grad[i];
            int li = i * bw1;
            int km = Math.min(i, QP_BW);
            for (int k = 1; k <= km; k++) sum -= chol[li + k] * yv[i - k];
            yv[i] = sum / chol[li];
        }
        for (int i = n - 1; i >= 0; i--) {
            double sum = yv[i];
            int li = i * bw1;
            int km = Math.min(QP_BW, n - 1 - i);
            for (int k = 1; k <= km; k++) sum -= chol[(i + k) * bw1 + k] * dz[i + k];
            dz[i] = sum / chol[li];
        }
        return true;
    }
}
