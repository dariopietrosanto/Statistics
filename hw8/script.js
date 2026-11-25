/**
 * Homework 8: Modes of Convergence, Conditional Probability & Bayesian Inference
 * Author: Dario Pietrosanto (Matricola: 2055042)
 * Master's Degree Course in Applied Statistics & Cybersecurity
 *
 * Modules:
 *  1. Numerical core: xoshiro128** PRNG, Box-Muller Normal sampler, Lanczos log-Gamma,
 *     regularized incomplete gamma (series + Lentz continued fraction), Normal CDF via
 *     erf(x) = P(1/2, x^2), Acklam inverse Normal CDF with Halley refinement.
 *  2. HiDPI canvas plotting library (linear / logarithmic axes, bands, legends).
 *  3. Counterexample laboratory (moving spike, typewriter, Borel-Cantelli, sign flip).
 *  4. LLN laboratory (in-probability, finite-horizon almost-sure and mean-square criteria).
 *  5. CLT laboratory (exact Berry-Esseen distances, Z_n vs Z_2n coupling).
 *  6. Dependence laboratory (variance inflation, effective sample size, CI coverage).
 *  7. Sample-size planner (square-root law).
 *  8. Bayesian laboratories: diagnostic base rates, Beta-Binomial grid posterior with
 *     sensitivity analysis, Normal-Normal shrinkage, Jeffreys-Lindley paradox.
 */

(function () {
    'use strict';

    // =========================================================================
    // 1. NUMERICAL CORE
    // =========================================================================

    function makeRng(seed) {
        let state = (seed >>> 0) || 0x12345678;
        function splitmix() {
            state = (state + 0x9E3779B9) | 0;
            let z = state;
            z = Math.imul(z ^ (z >>> 16), 0x85EBCA6B);
            z = Math.imul(z ^ (z >>> 13), 0xC2B2AE35);
            return (z ^ (z >>> 16)) >>> 0;
        }
        let s0 = splitmix(), s1 = splitmix(), s2 = splitmix(), s3 = splitmix();
        if ((s0 | s1 | s2 | s3) === 0) s0 = 1;
        const rotl = (x, k) => (x << k) | (x >>> (32 - k));
        return function () {
            const result = Math.imul(rotl(Math.imul(s1, 5), 7), 9) >>> 0;
            const t = s1 << 9;
            s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3;
            s2 ^= t; s3 = rotl(s3, 11);
            return result / 4294967296;
        };
    }

    function freshSeed() {
        return ((Math.random() * 4294967296) >>> 0) ^ (Date.now() & 0x7fffffff);
    }

    function makeNormal(rng) {
        let spare = null;
        return function () {
            if (spare !== null) { const v = spare; spare = null; return v; }
            let u = 0;
            while (u === 0) u = rng();
            const v = rng();
            const r = Math.sqrt(-2.0 * Math.log(u));
            spare = r * Math.sin(2.0 * Math.PI * v);
            return r * Math.cos(2.0 * Math.PI * v);
        };
    }

    const LANCZOS = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7
    ];

    function logGamma(z) {
        if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1.0 - z);
        z -= 1.0;
        let x = LANCZOS[0];
        for (let i = 1; i < 9; i++) x += LANCZOS[i] / (z + i);
        const t = z + 7.5;
        return 0.5 * Math.log(2.0 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
    }

    function logBeta(a, b) { return logGamma(a) + logGamma(b) - logGamma(a + b); }

    function gammaSeries(s, x) {
        let term = 1.0 / s, sum = term;
        for (let k = 1; k < 100000; k++) {
            term *= x / (s + k);
            sum += term;
            if (Math.abs(term) < Math.abs(sum) * 1e-16) break;
        }
        return Math.exp(-x + s * Math.log(x) - logGamma(s)) * sum;
    }

    function gammaContFrac(s, x) {
        const FPMIN = 1e-300;
        let b = x + 1.0 - s, c = 1.0 / FPMIN, d = 1.0 / b, h = d;
        for (let i = 1; i < 100000; i++) {
            const an = -i * (i - s);
            b += 2.0;
            d = an * d + b; if (Math.abs(d) < FPMIN) d = FPMIN;
            c = b + an / c; if (Math.abs(c) < FPMIN) c = FPMIN;
            d = 1.0 / d;
            const del = d * c;
            h *= del;
            if (Math.abs(del - 1.0) < 1e-16) break;
        }
        return Math.exp(-x + s * Math.log(x) - logGamma(s)) * h;
    }

    /** Regularized lower incomplete gamma P(s, x) */
    function gammaP(s, x) {
        if (x <= 0) return 0.0;
        return x < s + 1.0 ? gammaSeries(s, x) : 1.0 - gammaContFrac(s, x);
    }

    /** Regularized upper incomplete gamma Q(s, x) */
    function gammaQ(s, x) {
        if (x <= 0) return 1.0;
        return x < s + 1.0 ? 1.0 - gammaSeries(s, x) : gammaContFrac(s, x);
    }

    const SQRT2PI = Math.sqrt(2.0 * Math.PI);
    function normPdf(x) { return Math.exp(-0.5 * x * x) / SQRT2PI; }

    /** Standard Normal CDF via erf(x) = P(1/2, x^2) (full double precision) */
    function normCdf(x) {
        if (x === 0) return 0.5;
        const q = 0.5 * gammaQ(0.5, 0.5 * x * x);
        return x < 0 ? q : 1.0 - q;
    }

    /** Upper tail 1 - Phi(x), accurate far in the tail */
    function normSf(x) { return normCdf(-x); }

    /** Inverse standard Normal CDF: Acklam's rational approximation + one Halley step */
    function normInv(p) {
        if (p <= 0) return -Infinity;
        if (p >= 1) return Infinity;
        const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
        const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
        const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
        const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
        const pl = 0.02425, ph = 1 - pl;
        let x, q, r;
        if (p < pl) {
            q = Math.sqrt(-2 * Math.log(p));
            x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        } else if (p <= ph) {
            q = p - 0.5; r = q * q;
            x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
        } else {
            q = Math.sqrt(-2 * Math.log(1 - p));
            x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        }
        const e = normCdf(x) - p;
        const u = e * SQRT2PI * Math.exp(0.5 * x * x);
        return x - u / (1 + 0.5 * x * u);
    }

    /** Continued fraction for the incomplete beta function (modified Lentz) */
    function betaContFrac(a, b, x) {
        const FPMIN = 1e-300, EPS = 1e-15;
        const qab = a + b, qap = a + 1, qam = a - 1;
        let c = 1, d = 1 - qab * x / qap;
        if (Math.abs(d) < FPMIN) d = FPMIN;
        d = 1 / d;
        let h = d;
        for (let m = 1; m <= 20000; m++) {
            const m2 = 2 * m;
            let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
            c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
            d = 1 / d; h *= d * c;
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
            c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
            d = 1 / d;
            const del = d * c;
            h *= del;
            if (Math.abs(del - 1) < EPS) break;
        }
        return h;
    }

    /** Regularized incomplete beta function I_x(a, b), i.e. the Beta(a, b) CDF */
    function betaInc(x, a, b) {
        if (x <= 0) return 0;
        if (x >= 1) return 1;
        const bt = Math.exp(a * Math.log(x) + b * Math.log(1 - x) - logBeta(a, b));
        if (x < (a + 1) / (a + b + 2)) return bt * betaContFrac(a, b, x) / a;
        return 1 - bt * betaContFrac(b, a, 1 - x) / b;
    }

    function betaQuantile(q, a, b) {
        let lo = 0, hi = 1;
        for (let i = 0; i < 64; i++) {
            const mid = 0.5 * (lo + hi);
            if (betaInc(mid, a, b) < q) lo = mid; else hi = mid;
        }
        return 0.5 * (lo + hi);
    }

    /** Exact summaries of a Beta(A, B) law (mean, sd, mode, quantiles, CDF) */
    function betaExact(A, B) {
        const mean = A / (A + B);
        const sd = Math.sqrt(A * B / ((A + B) * (A + B) * (A + B + 1)));
        let map;
        if (A > 1 && B > 1) map = (A - 1) / (A + B - 2);
        else if (A <= 1 && B > 1) map = 0;
        else if (B <= 1 && A > 1) map = 1;
        else map = A < B ? 0 : 1;
        return {
            mean, sd, map,
            median: betaQuantile(0.5, A, B), lo: betaQuantile(0.025, A, B), hi: betaQuantile(0.975, A, B),
            cdfAt: (x) => betaInc(x, A, B)
        };
    }

    function logBinomPmf(k, n, p) {
        return logGamma(n + 1) - logGamma(k + 1) - logGamma(n - k + 1) + k * Math.log(p) + (n - k) * Math.log(1 - p);
    }

    function cauchyCdf(x) { return 0.5 + Math.atan(x) / Math.PI; }
    function cauchyPdf(x) { return 1.0 / (Math.PI * (1 + x * x)); }

    // =========================================================================
    // 2. FORMATTING & DOM HELPERS
    // =========================================================================

    const $ = (id) => document.getElementById(id);

    function fx(v, d) {
        if (d === undefined) d = 4;
        if (v === Infinity) return '∞';
        if (v === -Infinity) return '−∞';
        if (!Number.isFinite(v)) return 'n/a';
        return v.toFixed(d);
    }

    function fp(v) {
        if (!Number.isFinite(v)) return 'n/a';
        if (v === 0) return '0';
        if (Math.abs(v) < 1e-4) return v.toExponential(2);
        return v.toFixed(4);
    }

    function fsmart(v) {
        if (!Number.isFinite(v)) return v > 0 ? '∞' : 'n/a';
        const a = Math.abs(v);
        if (a === 0) return '0';
        if (a >= 1e5 || a < 1e-3) return v.toExponential(2);
        if (a >= 100) return v.toFixed(1);
        if (a >= 1) return v.toFixed(3);
        return v.toFixed(4);
    }

    function fint(v) { return Math.round(v).toLocaleString('en-US'); }

    function fnum(v) { return String(+v.toFixed(3)); }

    function fcount(v) {
        if (v >= 100 || Math.abs(v - Math.round(v)) < 1e-9) return fint(v);
        return v.toFixed(1);
    }

    function pct(v, d) { return (100 * v).toFixed(d === undefined ? 2 : d) + '%'; }

    function logSpacedInts(lo, hi, count) {
        if (hi <= lo) return [lo];
        count = Math.max(2, count);
        const out = [];
        const a = Math.log(lo), b = Math.log(hi);
        let last = -1;
        for (let i = 0; i < count; i++) {
            const v = Math.round(Math.exp(a + (b - a) * i / (count - 1)));
            if (v !== last && v >= lo && v <= hi) { out.push(v); last = v; }
        }
        if (out[out.length - 1] !== hi) out.push(hi);
        return out;
    }

    function linreg(xs, ys) {
        const n = xs.length;
        let sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (let i = 0; i < n; i++) { sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i]; }
        const slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        return { slope, intercept: (sy - slope * sx) / n };
    }

    // =========================================================================
    // 3. CANVAS PLOTTING LIBRARY
    // =========================================================================

    const COLORS = {
        ink: '#2c3e50', grid: '#edf1f4', axis: '#95a5a6', label: '#566573',
        blue: '#2980b9', purple: '#8e44ad', red: '#c0392b', orange: '#e67e22',
        green: '#27ae60', teal: '#16a085', grey: '#7f8c8d', light: '#bdc3c7'
    };
    const PATH_COLORS = ['#2980b9', '#c0392b', '#27ae60', '#8e44ad', '#e67e22', '#16a085', '#d35400', '#2c3e50', '#7d3c98', '#1abc9c', '#f39c12', '#34495e'];

    function setupCanvas(canvas) {
        const ratio = parseFloat(canvas.dataset.ratio) || 0.62;
        const cssW = Math.max(260, Math.floor(canvas.clientWidth || (canvas.parentElement && canvas.parentElement.clientWidth) || 520));
        const cssH = Math.max(230, Math.round(cssW * ratio));
        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);
        canvas.style.height = cssH + 'px';
        const ctx = canvas.getContext('2d');
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        return { ctx, w: cssW, h: cssH };
    }

    function niceStep(range, target) {
        const raw = range / target;
        const mag = Math.pow(10, Math.floor(Math.log10(raw)));
        const r = raw / mag;
        const s = r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10;
        return s * mag;
    }

    function linTicks(min, max, target) {
        const step = niceStep(max - min, target);
        const ticks = [];
        const start = Math.ceil(min / step - 1e-9) * step;
        for (let v = start; v <= max + step * 1e-9; v += step) ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
        return { ticks, step };
    }

    function logTicks(min, max) {
        const lo = Math.floor(Math.log10(min) + 1e-9), hi = Math.ceil(Math.log10(max) - 1e-9);
        let ticks = [];
        for (let e = lo; e <= hi; e++) {
            const v = Math.pow(10, e);
            if (v >= min * (1 - 1e-9) && v <= max * (1 + 1e-9)) ticks.push(v);
        }
        if (hi - lo <= 2) {
            for (let e = lo - 1; e <= hi; e++) {
                for (const mlt of [2, 5]) {
                    const v = mlt * Math.pow(10, e);
                    if (v >= min * (1 - 1e-9) && v <= max * (1 + 1e-9)) ticks.push(v);
                }
            }
            ticks.sort((a, b) => a - b);
        }
        if (hi - lo > 8) ticks = ticks.filter((v, i) => i % 2 === 0);
        return ticks;
    }

    function fmtSI(v) {
        const trim = (x) => String(+x.toPrecision(3));
        if (v >= 1e6) return trim(v / 1e6) + 'M';
        if (v >= 1e3) return trim(v / 1e3) + 'k';
        if (v >= 0.01) return trim(v);
        return v.toExponential(0).replace('e-', 'e−');
    }

    function createChart(canvas, opt) {
        const { ctx, w, h } = setupCanvas(canvas);
        const m = Object.assign({ l: w < 420 ? 50 : 60, r: 14, t: 12, b: 44 }, opt.margin || {});
        const L = m.l, R = w - m.r, T = m.t, B = h - m.b;
        const xa = opt.x, ya = opt.y;
        const lx0 = xa.log ? Math.log10(xa.min) : 0, lx1 = xa.log ? Math.log10(xa.max) : 0;
        const ly0 = ya.log ? Math.log10(ya.min) : 0, ly1 = ya.log ? Math.log10(ya.max) : 0;
        const tx = xa.log ? (v) => (Math.log10(v) - lx0) / (lx1 - lx0) : (v) => (v - xa.min) / (xa.max - xa.min);
        const ty = ya.log ? (v) => (Math.log10(v) - ly0) / (ly1 - ly0) : (v) => (v - ya.min) / (ya.max - ya.min);
        const clampPx = (p) => Math.max(-1e5, Math.min(1e5, p));
        const X = (v) => clampPx(L + tx(v) * (R - L));
        const Y = (v) => clampPx(B - ty(v) * (B - T));
        const okX = (v) => Number.isFinite(v) && (!xa.log || v > 0);
        const okY = (v) => Number.isFinite(v) && (!ya.log || v > 0);
        const fontSize = w < 420 ? 10 : 11;

        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, w, h);
        ctx.font = fontSize + 'px "Segoe UI", Tahoma, sans-serif';
        ctx.lineJoin = 'round';

        // Grid & tick labels
        const xt = xa.ticks ? { ticks: xa.ticks } : (xa.log ? { ticks: logTicks(xa.min, xa.max) } : linTicks(xa.min, xa.max, w < 420 ? 4 : 6));
        const yt = ya.tickLabels ? null : (ya.log ? { ticks: logTicks(ya.min, ya.max) } : linTicks(ya.min, ya.max, 5));
        ctx.strokeStyle = COLORS.grid; ctx.lineWidth = 1;
        ctx.fillStyle = COLORS.label;
        ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        for (const v of xt.ticks) {
            const px = X(v);
            if (px < L - 0.5 || px > R + 0.5) continue;
            ctx.beginPath(); ctx.moveTo(px, T); ctx.lineTo(px, B); ctx.stroke();
            const lab = xa.fmt ? xa.fmt(v) : (xa.log ? fmtSI(v) : fmtLin(v, xt.step));
            ctx.fillText(lab, px, B + 5);
        }
        ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
        if (ya.tickLabels) {
            for (const tl of ya.tickLabels) ctx.fillText(tl.label, L - 5, Y(tl.v));
        } else {
            for (const v of yt.ticks) {
                const py = Y(v);
                if (py < T - 0.5 || py > B + 0.5) continue;
                ctx.beginPath(); ctx.moveTo(L, py); ctx.lineTo(R, py); ctx.stroke();
                const lab = ya.fmt ? ya.fmt(v) : (ya.log ? fmtSI(v) : fmtLin(v, yt.step));
                ctx.fillText(lab, L - 5, py);
            }
        }
        ctx.strokeStyle = COLORS.axis; ctx.lineWidth = 1;
        ctx.strokeRect(L + 0.5, T + 0.5, R - L - 1, B - T - 1);

        ctx.fillStyle = COLORS.ink;
        ctx.font = 'bold ' + fontSize + 'px "Segoe UI", Tahoma, sans-serif';
        if (xa.label) { ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText(xa.label, (L + R) / 2, h - 4); }
        if (ya.label) {
            ctx.save(); ctx.translate(12, (T + B) / 2); ctx.rotate(-Math.PI / 2);
            ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(ya.label, 0, 0); ctx.restore();
        }
        ctx.font = fontSize + 'px "Segoe UI", Tahoma, sans-serif';

        function withClip(fn) {
            ctx.save();
            ctx.beginPath(); ctx.rect(L, T, R - L, B - T); ctx.clip();
            fn();
            ctx.restore();
        }
        function applyStroke(st) {
            ctx.strokeStyle = st.color || COLORS.ink;
            ctx.lineWidth = st.width || 1.6;
            ctx.globalAlpha = st.alpha === undefined ? 1 : st.alpha;
            ctx.setLineDash(st.dash || []);
        }

        const api = {
            ctx, w, h, L, R, T, B, X, Y,
            line(xs, ys, st) {
                st = st || {};
                withClip(() => {
                    applyStroke(st);
                    ctx.beginPath();
                    let pen = false;
                    for (let i = 0; i < xs.length; i++) {
                        const xv = xs[i], yv = ys[i];
                        if (!okX(xv) || !okY(yv)) { pen = false; continue; }
                        if (!pen) { ctx.moveTo(X(xv), Y(yv)); pen = true; } else ctx.lineTo(X(xv), Y(yv));
                    }
                    ctx.stroke();
                });
            },
            step(xs, ys, st) {
                st = st || {};
                withClip(() => {
                    applyStroke(st);
                    ctx.beginPath();
                    for (let i = 0; i < xs.length; i++) {
                        const px = X(xs[i]), py = Y(ys[i]);
                        if (i === 0) ctx.moveTo(px, py);
                        else { ctx.lineTo(px, Y(ys[i - 1])); ctx.lineTo(px, py); }
                    }
                    ctx.stroke();
                });
            },
            points(xs, ys, st) {
                st = st || {};
                const r = st.r || 2.5;
                withClip(() => {
                    ctx.fillStyle = st.color || COLORS.ink;
                    ctx.globalAlpha = st.alpha === undefined ? 1 : st.alpha;
                    for (let i = 0; i < xs.length; i++) {
                        if (!okX(xs[i]) || !okY(ys[i])) continue;
                        ctx.beginPath(); ctx.arc(X(xs[i]), Y(ys[i]), r, 0, 2 * Math.PI); ctx.fill();
                    }
                });
            },
            band(xs, lo, hi, st) {
                st = st || {};
                withClip(() => {
                    ctx.fillStyle = st.color || COLORS.blue;
                    ctx.globalAlpha = st.alpha === undefined ? 0.18 : st.alpha;
                    ctx.beginPath();
                    let started = false;
                    for (let i = 0; i < xs.length; i++) {
                        if (!okX(xs[i]) || !okY(hi[i])) continue;
                        if (!started) { ctx.moveTo(X(xs[i]), Y(hi[i])); started = true; } else ctx.lineTo(X(xs[i]), Y(hi[i]));
                    }
                    for (let i = xs.length - 1; i >= 0; i--) {
                        if (!okX(xs[i]) || !okY(lo[i])) continue;
                        ctx.lineTo(X(xs[i]), Y(lo[i]));
                    }
                    ctx.closePath(); ctx.fill();
                });
            },
            rect(x0, x1, y0, y1, st) {
                st = st || {};
                withClip(() => {
                    ctx.globalAlpha = st.alpha === undefined ? 1 : st.alpha;
                    ctx.fillStyle = st.color || COLORS.blue;
                    const px0 = X(x0), px1 = X(x1), py0 = Y(y0), py1 = Y(y1);
                    ctx.fillRect(Math.min(px0, px1), Math.min(py0, py1), Math.abs(px1 - px0), Math.abs(py1 - py0));
                    if (st.stroke) {
                        ctx.globalAlpha = 1; ctx.strokeStyle = st.stroke; ctx.lineWidth = 0.6;
                        ctx.strokeRect(Math.min(px0, px1), Math.min(py0, py1), Math.abs(px1 - px0), Math.abs(py1 - py0));
                    }
                });
            },
            vline(xv, st) {
                st = st || {};
                if (!okX(xv)) return;
                withClip(() => { applyStroke(st); ctx.beginPath(); ctx.moveTo(X(xv), T); ctx.lineTo(X(xv), B); ctx.stroke(); });
            },
            hline(yv, st) {
                st = st || {};
                if (!okY(yv)) return;
                withClip(() => { applyStroke(st); ctx.beginPath(); ctx.moveTo(L, Y(yv)); ctx.lineTo(R, Y(yv)); ctx.stroke(); });
            },
            segment(x0, y0, x1, y1, st) {
                st = st || {};
                withClip(() => { applyStroke(st); ctx.beginPath(); ctx.moveTo(X(x0), Y(y0)); ctx.lineTo(X(x1), Y(y1)); ctx.stroke(); });
            },
            note(text, st) {
                st = st || {};
                ctx.save();
                ctx.fillStyle = st.color || COLORS.grey;
                ctx.font = (st.bold ? 'bold ' : '') + fontSize + 'px "Segoe UI", Tahoma, sans-serif';
                ctx.textAlign = st.align || 'left'; ctx.textBaseline = 'top';
                const nx = st.x !== undefined ? st.x : L + 8, ny = st.y !== undefined ? st.y : T + 6;
                const tw = ctx.measureText(text).width;
                const bx = ctx.textAlign === 'right' ? nx - tw : (ctx.textAlign === 'center' ? nx - tw / 2 : nx);
                ctx.globalAlpha = 0.85; ctx.fillStyle = '#ffffff';
                ctx.fillRect(bx - 3, ny - 2, tw + 6, fontSize + 5);
                ctx.globalAlpha = 1; ctx.fillStyle = st.color || COLORS.grey;
                ctx.fillText(text, nx, ny);
                ctx.restore();
            },
            legend(items, pos) {
                pos = pos || 'tr';
                ctx.save();
                ctx.font = fontSize + 'px "Segoe UI", Tahoma, sans-serif';
                const lh = fontSize + 5, sw = 18;
                let maxW = 0;
                for (const it of items) maxW = Math.max(maxW, ctx.measureText(it.label).width);
                const bw = maxW + sw + 16, bh = items.length * lh + 8;
                let bx = pos.indexOf('r') >= 0 ? R - bw - 6 : L + 6;
                let by = pos.indexOf('t') >= 0 ? T + 6 : B - bh - 6;
                ctx.globalAlpha = 0.9; ctx.fillStyle = '#ffffff';
                ctx.fillRect(bx, by, bw, bh);
                ctx.globalAlpha = 1; ctx.strokeStyle = '#d5dbdb'; ctx.lineWidth = 1;
                ctx.strokeRect(bx + 0.5, by + 0.5, bw, bh);
                items.forEach((it, i) => {
                    const yy = by + 4 + i * lh + lh / 2;
                    if (it.kind === 'box') {
                        ctx.globalAlpha = it.alpha || 0.5; ctx.fillStyle = it.color;
                        ctx.fillRect(bx + 6, yy - 5, sw, 10); ctx.globalAlpha = 1;
                    } else if (it.kind === 'dot') {
                        ctx.fillStyle = it.color; ctx.beginPath(); ctx.arc(bx + 6 + sw / 2, yy, 3, 0, 2 * Math.PI); ctx.fill();
                    } else {
                        ctx.strokeStyle = it.color; ctx.lineWidth = it.width || 2; ctx.setLineDash(it.dash || []);
                        ctx.beginPath(); ctx.moveTo(bx + 6, yy); ctx.lineTo(bx + 6 + sw, yy); ctx.stroke(); ctx.setLineDash([]);
                    }
                    ctx.fillStyle = COLORS.ink; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
                    ctx.fillText(it.label, bx + sw + 11, yy);
                });
                ctx.restore();
            }
        };
        return api;
    }

    function fmtLin(v, step) {
        const dec = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
        return v.toFixed(dec);
    }

    // =========================================================================
    // 4. DISTRIBUTION REGISTRY
    // =========================================================================

    const BERN_P = 0.3;
    const EXP_RHO = 2 + 2 * (6 / Math.E - 2); // E|X-1|^3 for Exp(1) = 2 + 2(6/e - 2) = 12/e - 2
    const DISTS = {
        bern: {
            name: 'Bernoulli(0.3)', center: BERN_P, mean: BERN_P, variance: BERN_P * (1 - BERN_P),
            rho: BERN_P * (1 - BERN_P) * ((1 - BERN_P) * (1 - BERN_P) + BERN_P * BERN_P),
            skew: (1 - 2 * BERN_P) / Math.sqrt(BERN_P * (1 - BERN_P)),
            lattice: true, exact: 'binom', p: BERN_P, epsDefault: 0.02,
            sample: (r) => (r() < BERN_P ? 1 : 0)
        },
        unif: {
            name: 'Uniform(0, 1)', center: 0.5, mean: 0.5, variance: 1 / 12, rho: 1 / 32, skew: 0,
            epsDefault: 0.01, sample: (r) => r()
        },
        exp: {
            name: 'Exponential(1)', center: 1, mean: 1, variance: 1, rho: EXP_RHO, skew: 2,
            exact: 'gamma', epsDefault: 0.04, sample: (r) => -Math.log(1 - r())
        },
        rad: {
            name: 'Rademacher (±1)', center: 0, mean: 0, variance: 1, rho: 1, skew: 0,
            lattice: true, exact: 'binom', p: 0.5, epsDefault: 0.04,
            sample: (r) => (r() < 0.5 ? -1 : 1)
        },
        pareto15: {
            name: 'Pareto(α = 1.5)', center: 3, mean: 3, variance: Infinity, rho: Infinity, skew: NaN,
            epsDefault: 0.3, sample: (r) => Math.pow(1 - r(), -1 / 1.5)
        },
        pareto25: {
            name: 'Pareto(α = 2.5)', center: 5 / 3, mean: 5 / 3, variance: 2.5 / (1.5 * 1.5 * 0.5), rho: Infinity, skew: NaN,
            epsDefault: 0.1, sample: (r) => Math.pow(1 - r(), -1 / 2.5)
        },
        cauchy: {
            name: 'Cauchy(0, 1)', center: 0, mean: NaN, variance: Infinity, rho: Infinity, skew: NaN,
            epsDefault: 0.3, sample: (r) => Math.tan(Math.PI * (r() - 0.5))
        }
    };
    const BE_CONST = 0.4748;

    // =========================================================================
    // 5. COUNTEREXAMPLE LABORATORY
    // =========================================================================

    const CX_ROWS = 12;
    const CX_NMAX = 1024;
    const cx = { omegas: [], uniforms: [], normals: [] };

    function cxResample() {
        const rng = makeRng(freshSeed());
        const nrm = makeNormal(rng);
        cx.omegas = []; cx.uniforms = []; cx.normals = [];
        for (let r = 0; r < CX_ROWS; r++) {
            cx.omegas.push(rng());
            const u = new Float64Array(CX_NMAX + 1);
            for (let i = 1; i <= CX_NMAX; i++) u[i] = rng();
            cx.uniforms.push(u);
            cx.normals.push(nrm());
        }
        cx.spikeU = cx.omegas.slice();
        cx.omegas.sort((a, b) => a - b);
    }

    function cxConfig() {
        const kind = $('cx-select').value;
        const grp = $('cx-param-group');
        const slider = $('cx-param');
        if (kind === 'spike') {
            grp.style.display = '';
            $('cx-param-label').textContent = 'Spike exponent β';
            if (slider.dataset.kind !== 'spike') { slider.min = 0; slider.max = 1.5; slider.step = 0.05; slider.value = 1; }
        } else if (kind === 'bernoulli') {
            grp.style.display = '';
            $('cx-param-label').textContent = 'Decay exponent γ';
            if (slider.dataset.kind !== 'bernoulli') { slider.min = 0.2; slider.max = 2; slider.step = 0.05; slider.value = 1; }
        } else {
            grp.style.display = 'none';
        }
        slider.dataset.kind = kind;
        $('cx-param-val').textContent = (+slider.value).toFixed(2);
    }

    function cxUpdate() {
        const kind = $('cx-select').value;
        const par = +$('cx-param').value;
        const eps = +$('cx-eps').value;
        const N = +$('cx-N').value;
        $('cx-eps-val').textContent = eps.toFixed(2);
        $('cx-param-val').textContent = par.toFixed(2);

        const ns = [];
        for (let n = 1; n <= N; n++) ns.push(n);
        let pP = [], pAS = [], mse = [], l1 = [], verdict, desc, explain, marks = [], rowLabels = [];

        if (kind === 'spike') {
            const beta = par;
            for (const n of ns) {
                pP.push(Math.pow(n, beta) > eps ? 1 / n : 0);
                pAS.push(1 / n);
                mse.push(Math.pow(n, 2 * beta - 1));
                l1.push(Math.pow(n, beta - 1));
            }
            // log-uniform outcomes on (1/N, 1] so that late spikes are visible within the horizon
            const spikeOmegas = cx.spikeU.map((u, i) => Math.pow(N, -((i + u) / CX_ROWS)));
            spikeOmegas.forEach((w) => {
                const row = [];
                for (let n = 1; n <= N; n++) if (w < 1 / n && Math.pow(n, beta) > eps) row.push(n);
                marks.push(row); rowLabels.push('ω=' + fsmart(w));
            });
            verdict = { as: true, p: true, l1: beta < 1, l2: beta < 0.5, d: true };
            desc = '<strong>Moving spike.</strong> Ω = [0, 1] with Lebesgue measure, X<sub>n</sub>(ω) = n<sup>β</sup> · 1{0 &lt; ω &lt; 1/n}, limit X = 0. ' +
                'The spike sits on a shrinking set of probability 1/n but its height n<sup>β</sup> grows. Outcomes ω in the raster are drawn log-uniformly so that late spikes are visible.';
            const l1txt = beta < 1 ? 'E|X<sub>n</sub>| = n<sup>' + (beta - 1).toFixed(2) + '</sup> → 0' : 'E|X<sub>n</sub>| = n<sup>' + (beta - 1).toFixed(2) + '</sup> does not vanish';
            const l2txt = beta < 0.5 ? 'E[X<sub>n</sub><sup>2</sup>] = n<sup>' + (2 * beta - 1).toFixed(2) + '</sup> → 0' : 'E[X<sub>n</sub><sup>2</sup>] = n<sup>' + (2 * beta - 1).toFixed(2) + '</sup> does not vanish';
            explain = '<p>For every fixed ω &gt; 0, X<sub>n</sub>(ω) = 0 as soon as n &gt; 1/ω: each raster row has finitely many marks, so <strong>X<sub>n</sub> → 0 almost surely</strong>, and hence in probability, with P(|X<sub>n</sub>| &gt; ε) = P(sup<sub>k≥n</sub>|X<sub>k</sub>| &gt; ε) = 1/n. ' +
                'The moments are E|X<sub>n</sub>|<sup>r</sup> = n<sup>rβ − 1</sup>. With β = ' + beta.toFixed(2) + ': ' + l1txt + ' and ' + l2txt + '.</p>' +
                (beta >= 0.5 ? '<p><strong>Conclusion:</strong> almost sure convergence does not imply ' + (beta >= 1 ? 'L¹ or ' : '') + 'mean-square convergence. The mass 1/n carried at height n<sup>β</sup> escapes to infinity: the family is not uniformly integrable, which is exactly the hypothesis of the Vitali converse that fails here.' +
                    (beta >= 0.5 && beta < 1 ? ' Since 1/2 ≤ β &lt; 1 gives L¹ but not L² convergence, this case also shows that L¹ ⇏ L².' : '') + '</p>'
                    : '<p><strong>Conclusion:</strong> for β &lt; 1/2 the spike is too low to matter and every mode of convergence holds. Move β above 1/2 (then above 1) to break mean-square (then L¹) convergence while almost sure convergence persists.</p>');
        } else if (kind === 'typewriter') {
            for (const n of ns) {
                const k = Math.floor(Math.log2(n));
                pP.push(Math.pow(2, -k)); pAS.push(1); mse.push(Math.pow(2, -k)); l1.push(Math.pow(2, -k));
            }
            cx.omegas.forEach((w) => {
                const row = [];
                for (let n = 1; n <= N; n++) {
                    const k = Math.floor(Math.log2(n)), j = n - Math.pow(2, k), len = Math.pow(2, -k);
                    if (w >= j * len && w < (j + 1) * len) row.push(n);
                }
                marks.push(row); rowLabels.push('ω=' + w.toFixed(3));
            });
            verdict = { as: false, p: true, l1: true, l2: true, d: true };
            desc = '<strong>Typewriter sequence.</strong> Write n = 2<sup>k</sup> + j with 0 ≤ j &lt; 2<sup>k</sup> and let X<sub>n</sub> = 1 on [j/2<sup>k</sup>, (j+1)/2<sup>k</sup>), 0 elsewhere; limit X = 0. ' +
                'In block k an indicator of width 2<sup>−k</sup> sweeps once across [0, 1], like the carriage of a typewriter.';
            explain = '<p>The support has length 2<sup>−k</sup> → 0, so P(|X<sub>n</sub>| &gt; ε) = E|X<sub>n</sub>|<sup>r</sup> = 2<sup>−⌊log₂ n⌋</sup> → 0: <strong>convergence in probability and in every L<sup>r</sup></strong>. ' +
                'But each block covers [0, 1] exactly once, so every ω is hit once per block: X<sub>n</sub>(ω) = 1 infinitely often and = 0 infinitely often. The sequence converges for <strong>no ω at all</strong>, and P(sup<sub>k≥n</sub>|X<sub>k</sub>| &gt; ε) = 1 for every n (blue line stuck at 1). Each raster row shows one mark per block, forever.</p>' +
                '<p><strong>Conclusion:</strong> mean-square convergence (and convergence in probability) does not imply almost sure convergence. Along the subsequence n = 2<sup>k</sup>, X<sub>2<sup>k</sup></sub> = 1 on [0, 2<sup>−k</sup>) does converge to 0 for every ω &gt; 0: this is Riesz\'s subsequence theorem in action.</p>';
        } else if (kind === 'bernoulli') {
            const g = par;
            // suffix sums of log(1 - k^-g) up to KMAX, with integral tail correction
            const KMAX = 200000;
            const suffix = new Float64Array(N + 2);
            let tail = g > 1 ? -Math.pow(KMAX + 0.5, 1 - g) / (g - 1) : -Infinity;
            let acc = tail;
            for (let k = KMAX; k >= 1; k--) {
                const pk = Math.pow(k, -g);
                acc += pk >= 1 ? -Infinity : Math.log1p(-pk);
                if (k <= N) suffix[k] = acc;
            }
            for (const n of ns) {
                const pn = Math.min(1, Math.pow(n, -g));
                pP.push(pn); mse.push(pn); l1.push(pn);
                pAS.push(g > 1 ? 1 - Math.exp(suffix[n]) : 1);
            }
            cx.uniforms.forEach((u) => {
                const row = [];
                for (let n = 1; n <= N; n++) if (u[n] < Math.pow(n, -g)) row.push(n);
                marks.push(row); rowLabels.push('path ' + (marks.length));
            });
            verdict = { as: g > 1, p: true, l1: true, l2: true, d: true };
            desc = '<strong>Independent rare events.</strong> X<sub>1</sub>, X<sub>2</sub>, … independent with P(X<sub>n</sub> = 1) = n<sup>−γ</sup> = 1 − P(X<sub>n</sub> = 0); limit X = 0. ' +
                'The paths for different γ are coupled through the same uniforms, so lowering γ only adds marks.';
            explain = '<p>P(|X<sub>n</sub>| &gt; ε) = E[X<sub>n</sub><sup>2</sup>] = n<sup>−γ</sup> → 0 for every γ &gt; 0: <strong>convergence in probability and in mean square</strong>. ' +
                'Almost sure convergence is decided by the <strong>Borel–Cantelli lemmas</strong>, because X<sub>n</sub> → 0 a.s. exactly when only finitely many events {X<sub>n</sub> = 1} occur. With γ = ' + g.toFixed(2) + ', the series Σ n<sup>−γ</sup> ' +
                (g > 1 ? '<strong>converges</strong>, so by the first lemma only finitely many X<sub>n</sub> equal 1, almost surely: <strong>X<sub>n</sub> → 0 a.s.</strong> The criterion P(sup<sub>k≥n</sub> X<sub>k</sub> = 1) = 1 − ∏<sub>k≥n</sub>(1 − k<sup>−γ</sup>) tends to 0.</p>'
                    : '<strong>diverges</strong> and the events are independent, so by the second lemma X<sub>n</sub> = 1 infinitely often with probability one: <strong>no almost sure convergence</strong>, although the ones become ever rarer (≈ ' + (g === 1 ? 'ln n' : 'n<sup>' + (1 - g).toFixed(2) + '</sup>') + ' of them up to time n).</p>') +
                '<p><strong>Conclusion:</strong> the boundary γ = 1 separates the two behaviours although P(X<sub>n</sub> ≠ 0) → 0 in both regimes. Convergence in probability says nothing about how fast; almost sure convergence needs the deviation probabilities to be summable (or, without independence, a maximal inequality).</p>';
        } else {
            const pOdd = 2 * normSf(eps / 2);
            const nsOdd = ns.filter((n) => n % 2 === 1);
            pP = nsOdd.map(() => pOdd); pAS = nsOdd.map(() => pOdd); mse = nsOdd.map(() => 4); l1 = nsOdd.map(() => 4 / SQRT2PI); // E|2X| = 2 sqrt(2/pi)
            cx.normals.forEach((x) => {
                const row = [];
                if (2 * Math.abs(x) > eps) for (let n = 1; n <= N; n += 2) row.push(n);
                marks.push(row); rowLabels.push('X=' + x.toFixed(2));
            });
            verdict = { as: false, p: false, l1: false, l2: false, d: true };
            desc = '<strong>Sign flip.</strong> X ~ N(0, 1) and X<sub>n</sub> = (−1)<sup>n</sup> X. Because the standard Normal law is symmetric, every X<sub>n</sub> has exactly the same N(0, 1) distribution as X.';
            explain = '<p>Since F<sub>n</sub> = F for every n, <strong>X<sub>n</sub> → X in distribution</strong> trivially. But for odd n, |X<sub>n</sub> − X| = 2|X|, hence ' +
                'P(|X<sub>n</sub> − X| &gt; ε) = P(|X| &gt; ε/2) = 2(1 − Φ(ε/2)) = ' + pOdd.toFixed(4) + ' for all odd n, and E[(X<sub>n</sub> − X)<sup>2</sup>] = 4E[X<sup>2</sup>] = 4. ' +
                'There is no convergence in probability, hence none in L<sup>r</sup> and none almost surely (the plots show the odd-n subsequence; for even n the distance is 0).</p>' +
                '<p><strong>Conclusion:</strong> convergence in distribution only concerns the marginal laws and is blind to the values that X<sub>n</sub> and X take on the same outcome ω. It implies convergence in probability only when the limit is a constant.</p>';
        }

        $('cx-desc').innerHTML = desc;
        $('cx-explain').innerHTML = explain;
        const modes = [['Almost surely', verdict.as], ['In probability', verdict.p], ['In L¹ (mean)', verdict.l1], ['In L² (mean square)', verdict.l2], ['In distribution', verdict.d]];
        $('cx-verdicts').innerHTML = modes.map(([m, ok]) =>
            '<div class="verdict ' + (ok ? 'yes' : 'no') + '"><span class="v-mode">' + m + '</span>' + (ok ? 'converges' : 'does not converge') + '</div>').join('');

        cx.last = { kind, N, ns, pP, pAS, mse, l1, marks, rowLabels };
        cxDraw();
    }

    function cxDraw() {
        const s = cx.last;
        if (!s) return;
        // Raster
        const ch = createChart($('cx-paths'), {
            x: { min: 0.8, max: s.N * 1.1, log: true, label: 'n (log scale)', ticks: logTicks(1, s.N) },
            y: { min: 0.5, max: CX_ROWS + 0.5, tickLabels: s.rowLabels.map((lab, i) => ({ v: i + 1, label: lab })) },
            margin: { l: 72 }
        });
        const rowH = (ch.B - ch.T) / CX_ROWS * 0.62;
        ch.ctx.save();
        ch.ctx.beginPath(); ch.ctx.rect(ch.L, ch.T, ch.R - ch.L, ch.B - ch.T); ch.ctx.clip();
        s.marks.forEach((row, i) => {
            const y = ch.Y(i + 1);
            ch.ctx.strokeStyle = '#eef1f3'; ch.ctx.lineWidth = 1;
            ch.ctx.beginPath(); ch.ctx.moveTo(ch.L, y); ch.ctx.lineTo(ch.R, y); ch.ctx.stroke();
            ch.ctx.fillStyle = PATH_COLORS[i % PATH_COLORS.length];
            for (const n of row) ch.ctx.fillRect(ch.X(n) - 0.8, y - rowH / 2, 1.6, rowH);
        });
        ch.ctx.restore();
        ch.note('Mark at n ⇔ |Xₙ(ω) − X(ω)| > ε', { x: ch.R - 6, y: ch.B - 18, align: 'right' });

        // Criteria
        const xs = s.kind === 'signflip' ? s.ns.filter((n) => n % 2 === 1) : s.ns;
        let ymax = 1, ymin = 1;
        for (const arr of [s.mse, s.l1, s.pP, s.pAS]) for (const v of arr) if (Number.isFinite(v) && v > 0) { ymax = Math.max(ymax, v); ymin = Math.min(ymin, v); }
        ymax = Math.pow(10, Math.ceil(Math.log10(ymax * 1.5)));
        ymin = Math.max(1e-8, Math.pow(10, Math.floor(Math.log10(ymin))));
        const c2 = createChart($('cx-criteria'), {
            x: { min: 1, max: s.N, log: true, label: 'n (log scale)' },
            y: { min: ymin, max: ymax, log: true, label: 'criterion value (log scale)' }
        });
        const isPts = s.kind === 'signflip';
        const draw = (ys, st) => { if (isPts) c2.points(xs, ys, { color: st.color, r: 1.6 }); c2.line(xs, ys, st); };
        draw(s.mse, { color: COLORS.red, width: 2.2 });
        draw(s.l1, { color: COLORS.green, width: 1.8, dash: [6, 4] });
        draw(s.pAS, { color: COLORS.blue, width: 2.4 });
        draw(s.pP, { color: COLORS.purple, width: 2, dash: [2, 3] });
        c2.legend([
            { label: 'P(|Xₙ − X| > ε)  [prob.]', color: COLORS.purple, dash: [2, 3] },
            { label: 'P(sup k≥n |Xₖ − X| > ε)  [a.s.]', color: COLORS.blue },
            { label: 'E|Xₙ − X|  [L¹]', color: COLORS.green, dash: [6, 4] },
            { label: 'E(Xₙ − X)²  [L²]', color: COLORS.red }
        ], 'bl');
    }

    // =========================================================================
    // 6. LLN LABORATORY
    // =========================================================================

    const lln = {};

    function llnRun() {
        const key = $('lln-dist').value, d = DISTS[key];
        const N = +$('lln-n').value, m = +$('lln-m').value, eps = +$('lln-eps').value;
        const btn = $('lln-run');
        btn.disabled = true; $('lln-status').textContent = 'Simulating ' + fint(N * m) + ' draws…';
        setTimeout(() => {
            const t0 = performance.now();
            const rng = makeRng(freshSeed());
            const c = d.center;
            const exceed = new Float64Array(N + 1), sq = new Float64Array(N + 1), lastHist = new Float64Array(N + 1);
            const P = Math.min(40, m);
            const idx = logSpacedInts(1, N, 500);
            const paths = [];
            for (let r = 0; r < m; r++) {
                let s = 0, last = 0;
                const store = r < P ? new Float64Array(idx.length) : null;
                let j = 0;
                for (let i = 1; i <= N; i++) {
                    s += d.sample(rng);
                    const dev = s / i - c;
                    if (dev > eps || dev < -eps) { exceed[i]++; last = i; }
                    sq[i] += dev * dev;
                    if (store && idx[j] === i) { store[j] = s / i; j++; }
                }
                lastHist[last]++;
                if (store) paths.push(store);
            }
            const q = new Float64Array(N + 1);
            let acc = 0;
            for (let i = N; i >= 1; i--) { acc += lastHist[i]; q[i] = acc / m; }
            Object.assign(lln, { key, d, N, m, eps, exceed, sq, q, paths, idx });
            llnDraw();
            llnReport();
            btn.disabled = false;
            $('lln-status').textContent = 'Done in ' + Math.round(performance.now() - t0) + ' ms (' + fint(N * m) + ' draws).';
        }, 30);
    }

    function llnReport() {
        const { d, N, m, eps, exceed, sq, q, key } = lln;
        const pN = exceed[N] / m, qHalf = q[Math.floor(N / 2)];
        const mseN = sq[N] / m;
        const cheb = Number.isFinite(d.variance) ? Math.min(1, d.variance / (N * eps * eps)) : NaN;
        const lx = [], ly = [];
        for (const n of logSpacedInts(Math.max(2, Math.floor(N / 10)), N, 40)) { lx.push(Math.log(n)); ly.push(Math.log(sq[n] / m)); }
        const slope = linreg(lx, ly).slope;
        $('lln-mu').textContent = key === 'cauchy' ? 'none' : fsmart(d.mean);
        $('lln-sigma').textContent = key === 'cauchy' ? 'centre of symmetry 0, σ² = ∞' : 'σ² = ' + fsmart(d.variance);
        $('lln-pn').textContent = fp(pN);
        $('lln-qn').textContent = fp(qHalf);
        $('lln-cheb').textContent = Number.isFinite(cheb) ? fp(cheb) : 'n/a (σ² = ∞)';
        $('lln-nmse').textContent = fsmart(N * mseN);
        $('lln-slope').textContent = fx(slope, 3);

        let html;
        if (key === 'cauchy') {
            html = '<h4 style="color:#922b21;">The LLN fails for the Cauchy law</h4><p>At n = ' + fint(N) + ', still ' + pct(pN, 1) + ' of the streams lie outside the band 0 ± ' + eps +
                ', essentially the same fraction as for a single observation (P(|X₁| &gt; ε) = ' + pct(1 - 2 * Math.atan(eps) / Math.PI, 1) + '): X̄ₙ has exactly the Cauchy(0, 1) law for every n. ' +
                'The running means keep jumping whenever a single huge observation arrives. The mean-square error is not even defined (E[X²] = ∞): its Monte Carlo estimate (n·MSE = ' + fsmart(N * mseN) + ') is driven by a handful of enormous observations and changes wildly from run to run. No mode of convergence holds.</p>';
        } else if (key === 'pareto15') {
            html = '<h4 style="color:#a04000;">Finite mean, infinite variance</h4><p>The strong LLN applies (E|X| = 3 &lt; ∞), but the L² theory does not: σ² = ∞, so Chebyshev\'s bound is unavailable and the MSE does not follow σ²/n (fitted slope ' + fx(slope, 2) +
                ' instead of −1, and n·MSE = ' + fsmart(N * mseN) + ' keeps growing with the largest observations). At n = ' + fint(N) + ', ' + pct(pN, 1) + ' of streams are still outside μ ± ' + eps +
                '. Convergence holds almost surely, but at the slower rate n<sup>1/α − 1</sup> = n<sup>−1/3</sup> instead of n<sup>−1/2</sup>, with occasional large jumps visible in the trajectories.</p>';
        } else {
            html = '<h4 style="color:#1e8449;">All three modes are verified</h4><p><strong>In probability:</strong> at n = ' + fint(N) + ', only ' + pct(pN, 2) + ' of the ' + fint(m) + ' streams deviate from μ by more than ε = ' + eps +
                ' (Chebyshev guarantees at most ' + pct(cheb, 2) + '; the bound is valid but conservative, since the CLT predicts ≈ ' + pct(2 * normSf(eps * Math.sqrt(N / d.variance)), 2) + ').</p>' +
                '<p><strong>Almost surely:</strong> ' + pct(qHalf, 2) + ' of the streams leave the band at least once between n = ' + fint(Math.floor(N / 2)) + ' and n = ' + fint(N) +
                '. This criterion is always larger than the pointwise one (it controls the whole tail of each trajectory), but it also tends to 0, as the strong LLN requires. Increase n<sub>max</sub> to see q<sub>n</sub> collapse.</p>' +
                '<p><strong>Mean square:</strong> n·MSE = ' + fsmart(N * mseN) + ' versus σ² = ' + fsmart(d.variance) + ', and the log–log slope ' + fx(slope, 3) + ' matches the theoretical −1: MSE = σ²/n exactly, so the root-mean-square error is σ/√n.</p>';
        }
        $('lln-interpret').innerHTML = html;
    }

    function llnDraw() {
        if (!lln.d) return;
        const { d, N, m, eps, exceed, sq, q, paths, idx, key } = lln;
        const c = d.center;
        // paths: robust y-range
        const devs = [];
        for (const p of paths) for (let j = 0; j < idx.length; j++) if (idx[j] >= 5) devs.push(Math.abs(p[j] - c));
        devs.sort((a, b) => a - b);
        const q98 = devs.length ? devs[Math.floor(devs.length * 0.98)] : 1;
        let R = Math.min(Math.max(q98 * 1.1, 3 * eps), 40 * eps);
        if (key === 'bern') R = Math.max(R, 0.3);
        const ch = createChart($('lln-paths'), {
            x: { min: 1, max: N, log: true, label: 'n (log scale)' },
            y: { min: c - R, max: c + R, label: 'running mean X̄ₙ' }
        });
        ch.band([1, N], [c - eps, c - eps], [c + eps, c + eps], { color: COLORS.green, alpha: 0.15 });
        paths.forEach((p, i) => ch.line(idx, p, { color: PATH_COLORS[i % PATH_COLORS.length], width: 1, alpha: 0.75 }));
        ch.hline(c, { color: COLORS.ink, width: 1.5, dash: [5, 4] });
        ch.note(key === 'cauchy' ? 'centre 0, band ±ε' : 'μ = ' + fsmart(c) + ', band μ ± ε', { color: COLORS.ink });

        // probabilities
        const ns = [], pn = [], qn = [], cb = [];
        for (let n = 1; n <= N; n++) {
            ns.push(n); pn.push(exceed[n] / m); qn.push(q[n]);
            cb.push(Number.isFinite(d.variance) ? Math.min(1, d.variance / (n * eps * eps)) : NaN);
        }
        const c2 = createChart($('lln-prob'), {
            x: { min: 1, max: N, log: true, label: 'n (log scale)' },
            y: { min: 0, max: 1.02, label: 'probability' }
        });
        c2.line(ns, cb, { color: COLORS.orange, width: 2, dash: [6, 4] });
        c2.line(ns, qn, { color: COLORS.blue, width: 2.2 });
        c2.line(ns, pn, { color: COLORS.purple, width: 2 });
        c2.legend([
            { label: 'pₙ = P(|X̄ₙ − μ| > ε)', color: COLORS.purple },
            { label: 'qₙ = P(sup n≤k≤nmax |X̄ₖ − μ| > ε)', color: COLORS.blue },
            { label: 'Chebyshev σ²/(nε²)', color: COLORS.orange, dash: [6, 4] }
        ], 'bl');

        // MSE log-log
        const xs = logSpacedInts(1, N, 300);
        const mse = xs.map((n) => sq[n] / m);
        const th = xs.map((n) => Number.isFinite(d.variance) ? d.variance / n : NaN);
        let lo = Infinity, hi = 0;
        for (const v of mse.concat(th)) if (Number.isFinite(v) && v > 0) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
        const c3 = createChart($('lln-mse'), {
            x: { min: 1, max: N, log: true, label: 'n (log scale)' },
            y: { min: Math.pow(10, Math.floor(Math.log10(lo))), max: Math.pow(10, Math.ceil(Math.log10(hi * 1.01))), log: true, label: 'mean squared error' }
        });
        c3.line(xs, th, { color: COLORS.orange, width: 2.2, dash: [6, 4] });
        c3.line(xs, mse, { color: COLORS.teal, width: 2.2 });
        c3.legend([
            { label: 'simulated MSEₙ = mean of (X̄ₙ − μ)²', color: COLORS.teal },
            { label: 'theory σ²/n', color: COLORS.orange, dash: [6, 4] }
        ], 'bl');
    }

    // =========================================================================
    // 7. CLT LABORATORY
    // =========================================================================

    const clt = { rateCache: {} };

    function binomialExact(n, p) {
        const sd = Math.sqrt(n * p * (1 - p)), mu = n * p;
        let cdf = 0, D = 0, zAt = 0;
        const zs = [], cdfs = [], pmfs = [];
        for (let k = 0; k <= n; k++) {
            const z = (k - mu) / sd, Phi = normCdf(z);
            if (Math.abs(cdf - Phi) > D) { D = Math.abs(cdf - Phi); zAt = z; }
            const pk = Math.exp(logBinomPmf(k, n, p));
            cdf += pk;
            if (Math.abs(cdf - Phi) > D) { D = Math.abs(cdf - Phi); zAt = z; }
            zs.push(z); cdfs.push(Math.min(1, cdf)); pmfs.push(pk);
        }
        return { D, zAt, zs, cdfs, pmfs, spacing: 1 / sd };
    }

    function gammaExact(n) {
        const sn = Math.sqrt(n);
        const zmin = Math.max(-sn, -6), zmax = 7, dz = 0.004;
        let D = 0, zAt = 0;
        const zs = [], Fs = [];
        for (let z = zmin; z <= zmax + 1e-12; z += dz) {
            const F = gammaP(n, n + z * sn);
            const diff = Math.abs(F - normCdf(z));
            if (diff > D) { D = diff; zAt = z; }
            zs.push(z); Fs.push(F);
        }
        // below the support F = 0, |0 - Phi(z)| is maximal at the boundary z = -sqrt(n)
        const edge = normCdf(-sn);
        if (edge > D) { D = edge; zAt = -sn; }
        return { D, zAt, zs, Fs };
    }

    function gammaDensityZ(n, z) {
        const x = n + z * Math.sqrt(n);
        if (x <= 0) return 0;
        return Math.sqrt(n) * Math.exp((n - 1) * Math.log(x) - x - logGamma(n));
    }

    function simulateStat(d, key, n, m, rng, with2n) {
        const Zn = new Float64Array(m), Z2 = with2n ? new Float64Array(m) : null;
        const sd = Math.sqrt(d.variance);
        for (let r = 0; r < m; r++) {
            let s = 0;
            for (let i = 0; i < n; i++) s += d.sample(rng);
            Zn[r] = key === 'cauchy' ? s / n : (s - n * d.mean) / (sd * Math.sqrt(n));
            if (with2n) {
                let s2 = s;
                for (let i = 0; i < n; i++) s2 += d.sample(rng);
                Z2[r] = key === 'cauchy' ? s2 / (2 * n) : (s2 - 2 * n * d.mean) / (sd * Math.sqrt(2 * n));
            }
        }
        return { Zn, Z2 };
    }

    function ksFromSorted(sorted, cdf) {
        const m = sorted.length;
        let D = 0, zAt = 0;
        for (let i = 0; i < m; i++) {
            const F = cdf(sorted[i]);
            const d1 = (i + 1) / m - F, d2 = F - i / m;
            if (d1 > D) { D = d1; zAt = sorted[i]; }
            if (d2 > D) { D = d2; zAt = sorted[i]; }
        }
        return { D, zAt };
    }

    function exactDistance(d, n) {
        if (d.exact === 'binom') return binomialExact(n, d.p).D;
        if (d.exact === 'gamma') return gammaExact(n).D;
        return NaN;
    }

    function cltRun() {
        const key = $('clt-dist').value, d = DISTS[key];
        const n = +$('clt-n').value, m = +$('clt-m').value;
        const btn = $('clt-run');
        btn.disabled = true; $('clt-status').textContent = 'Simulating…';
        setTimeout(() => {
            const t0 = performance.now();
            const rng = makeRng(freshSeed());
            const { Zn, Z2 } = simulateStat(d, key, n, m, rng, true);
            const sorted = Float64Array.from(Zn).sort();
            let exact = null;
            if (d.exact === 'binom') exact = binomialExact(n, d.p);
            else if (d.exact === 'gamma') exact = gammaExact(n);
            const mc = ksFromSorted(sorted, normCdf);
            const mcCauchy = key === 'cauchy' ? ksFromSorted(sorted, cauchyCdf) : null;

            // moments
            let s1 = 0, s2 = 0, s3 = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, sd2 = 0, sdd = 0;
            for (let r = 0; r < m; r++) { s1 += Zn[r]; }
            const mean = s1 / m;
            for (let r = 0; r < m; r++) {
                const c = Zn[r] - mean; s2 += c * c; s3 += c * c * c;
                sx += Zn[r]; sy += Z2[r]; sxx += Zn[r] * Zn[r]; syy += Z2[r] * Z2[r]; sxy += Zn[r] * Z2[r];
                const df = Z2[r] - Zn[r]; sd2 += df; sdd += df * df;
            }
            const skew = (s3 / m) / Math.pow(s2 / m, 1.5);
            const cov = sxy / m - (sx / m) * (sy / m);
            const corr = cov / Math.sqrt((sxx / m - (sx / m) ** 2) * (syy / m - (sy / m) ** 2));
            const varDiff = sdd / m - (sd2 / m) ** 2;

            // rate curve (cached per distribution and replication count)
            const cacheKey = key + '|' + m;
            if (!clt.rateCache[cacheKey]) {
                const nsRate = [1, 2, 3, 5, 8, 13, 20, 32, 50, 80, 128, 200, 320, 400];
                const Ds = [];
                const mRate = Math.min(m, 10000);
                for (const nn of nsRate) {
                    if (d.exact) Ds.push(exactDistance(d, nn));
                    else {
                        const sim = simulateStat(d, key, nn, mRate, rng, false);
                        const srt = sim.Zn.sort();
                        Ds.push(ksFromSorted(srt, normCdf).D);
                    }
                }
                clt.rateCache[cacheKey] = { ns: nsRate, Ds, mRate, exact: !!d.exact };
            }

            Object.assign(clt, { key, d, n, m, Zn, Z2, sorted, exact, mc, mcCauchy, skew, corr, varDiff });
            cltReport();
            cltDraw();
            btn.disabled = false;
            $('clt-status').textContent = 'Done in ' + Math.round(performance.now() - t0) + ' ms.';
        }, 30);
    }

    function cltBound(d, n) {
        if (!Number.isFinite(d.rho) || !Number.isFinite(d.variance)) return NaN;
        return Math.min(1, BE_CONST * d.rho / (Math.pow(d.variance, 1.5) * Math.sqrt(n)));
    }

    function cltReport() {
        const { key, d, n, m, exact, mc, mcCauchy, skew, corr, varDiff } = clt;
        const D = exact ? exact.D : mc.D;
        const be = cltBound(d, n);
        const noise = 0.8687 / Math.sqrt(m);
        $('clt-ks').textContent = fx(D, 4);
        $('clt-ks-type').textContent = exact ? 'exact sup |Fₙ − Φ|' : (key === 'cauchy' ? 'Monte Carlo, X̄ₙ vs Φ' : 'Monte Carlo sup |F̂ₙ − Φ|');
        $('clt-be').textContent = Number.isFinite(be) ? fx(be, 4) : 'n/a (ρ = ∞)';
        $('clt-noise').textContent = fx(noise, 4);
        $('clt-corr').textContent = key === 'cauchy' ? 'n/a (σ = ∞)' : fx(corr, 4);
        $('clt-vardiff').textContent = key === 'cauchy' ? 'n/a (σ = ∞)' : fx(varDiff, 4);
        $('clt-skew').textContent = key === 'cauchy' ? 'n/a' : fx(skew, 3);
        $('clt-skew-th').textContent = Number.isFinite(d.skew) ? 'theory: γ₁/√n = ' + fx(d.skew / Math.sqrt(n), 3) : 'theory: undefined (E|X|³ = ∞)';

        let html;
        if (key === 'cauchy') {
            html = '<h4 style="color:#922b21;">No CLT without finite variance</h4><p>For the Cauchy law the √n scaling is wrong: the correct normalization is n (stable index α = 1), and X̄ₙ = Sₙ/n has exactly the Cauchy(0, 1) law for every n. ' +
                'Its distance from Φ stays at ' + fx(mc.D, 4) + ' however large n is, while its distance from the Cauchy CDF is ' + fx(mcCauchy.D, 4) + ', i.e. pure Monte Carlo noise (≈ ' + fx(noise, 4) + '). ' +
                'Sums of heavy-tailed variables converge to α-stable laws (generalized CLT), not to the Normal law.</p>';
        } else {
            const ratio = Number.isFinite(be) ? D / be : NaN;
            html = '<h4 style="color:#1e8449;">Convergence in distribution at rate 1/√n</h4><p>With n = ' + n + ', the ' + (exact ? 'exact' : 'Monte Carlo') + ' Kolmogorov distance between the law of Zₙ and N(0, 1) is ' + fx(D, 4) +
                (Number.isFinite(be) ? ', well within the Berry–Esseen bound ' + fx(be, 4) + ' (ratio ' + fx(ratio, 2) + '). ' : '. The Berry–Esseen bound is not available because E|X − μ|³ = ∞; the CLT still holds (σ² &lt; ∞) but convergence is slower. ') +
                (d.lattice ? 'For a lattice law the CDF of Zₙ has jumps of size O(1/√n), so Dₙ cannot be smaller than about half the largest jump: lattice distributions attain the 1/√n rate exactly. ' : '') +
                (Number.isFinite(d.skew) && d.skew !== 0 ? 'The skewness of Zₙ (' + fx(skew, 3) + ', theory ' + fx(d.skew / Math.sqrt(n), 3) + ') decays like 1/√n: this is the leading Edgeworth error term. ' : '') +
                (!exact ? 'Note that a Monte Carlo distance cannot fall below the noise level ≈ ' + fx(0.8687 / Math.sqrt(m), 4) + '. ' : '') + '</p>' +
                '<p><strong>No convergence in probability:</strong> on the same data streams, Corr(Zₙ, Z₂ₙ) = ' + fx(corr, 4) + ' ≈ 1/√2 and Var(Z₂ₙ − Zₙ) = ' + fx(varDiff, 4) + ' ≈ 2 − √2, for every n. ' +
                'The difference does not shrink, so Zₙ is not a Cauchy sequence in probability and cannot converge in probability to any random variable.</p>';
        }
        $('clt-interpret').innerHTML = html;
    }

    function cltDraw() {
        if (!clt.d) return;
        const { key, d, n, m, Zn, Z2, sorted, exact, mc } = clt;
        const isC = key === 'cauchy';
        const lim = isC ? 6 : 4.5;

        // Histogram
        let ymax = 0.5;
        const bins = 60, bw = (2 * lim) / bins;
        const counts = new Float64Array(bins);
        for (let r = 0; r < m; r++) {
            const b = Math.floor((Zn[r] + lim) / bw);
            if (b >= 0 && b < bins) counts[b]++;
        }
        let barData = [];
        if (d.lattice) {
            const ex = exact;
            for (let k = 0; k < ex.zs.length; k++) {
                const hgt = ex.pmfs[k] / ex.spacing;
                if (ex.zs[k] > -lim && ex.zs[k] < lim) { barData.push([ex.zs[k] - ex.spacing / 2, ex.zs[k] + ex.spacing / 2, hgt]); ymax = Math.max(ymax, hgt); }
            }
        } else {
            for (let b = 0; b < bins; b++) {
                const hgt = counts[b] / (m * bw);
                barData.push([-lim + b * bw, -lim + (b + 1) * bw, hgt]);
                ymax = Math.max(ymax, hgt);
            }
        }
        const narrow = ($('clt-hist').clientWidth || 520) < 480;
        ymax = Math.min(ymax * (narrow ? 1.55 : 1.1), 3);
        const ch = createChart($('clt-hist'), {
            x: { min: -lim, max: lim, label: isC ? 'X̄ₙ' : 'Zₙ = √n (X̄ₙ − μ) / σ' },
            y: { min: 0, max: ymax, label: 'density' }
        });
        for (const [a, b, hgt] of barData) ch.rect(a, b, 0, hgt, { color: '#a9cce3', alpha: 0.85, stroke: '#5499c7' });
        const gx = [], gy = [], gc = [], ge = [];
        for (let x = -lim; x <= lim + 1e-9; x += 0.02) {
            gx.push(x); gy.push(normPdf(x)); gc.push(cauchyPdf(x));
            if (d.exact === 'gamma') ge.push(gammaDensityZ(n, x));
        }
        ch.line(gx, gy, { color: COLORS.ink, width: 2.2 });
        const leg = [{ label: d.lattice ? 'exact law of Zₙ (pmf / spacing)' : 'simulated density', color: '#a9cce3', kind: 'box', alpha: 0.9 }, { label: 'N(0, 1) density φ', color: COLORS.ink }];
        if (isC) { ch.line(gx, gc, { color: COLORS.red, width: 2, dash: [6, 4] }); leg.push({ label: 'Cauchy(0, 1) density', color: COLORS.red, dash: [6, 4] }); }
        if (d.exact === 'gamma') { ch.line(gx, ge, { color: COLORS.purple, width: 2 }); leg.push({ label: 'exact density (Gamma law)', color: COLORS.purple }); }
        ch.legend(leg, 'tr');
        ch.note('n = ' + n + ', m = ' + fint(m), { color: COLORS.ink });

        // CDF comparison
        const c2 = createChart($('clt-ecdf'), {
            x: { min: -lim, max: lim, label: isC ? 'x' : 'z' },
            y: { min: 0, max: 1, label: 'cumulative probability' }
        });
        const fx_ = [], fy_ = [];
        for (let x = -lim; x <= lim + 1e-9; x += 0.02) { fx_.push(x); fy_.push(normCdf(x)); }
        let zAt;
        if (exact && d.lattice) {
            const xs = [-lim], ys = [0];
            for (let k = 0; k < exact.zs.length; k++) { xs.push(exact.zs[k]); ys.push(exact.cdfs[k]); }
            xs.push(lim); ys.push(1);
            c2.step(xs, ys, { color: COLORS.purple, width: 2 });
            zAt = exact.zAt;
        } else if (exact) {
            c2.line(exact.zs, exact.Fs, { color: COLORS.purple, width: 2.2 });
            zAt = exact.zAt;
        } else {
            const step = Math.max(1, Math.floor(m / 3000));
            const xs = [-lim], ys = [0];
            for (let i = 0; i < m; i += step) { xs.push(sorted[i]); ys.push((i + 1) / m); }
            xs.push(lim); ys.push(1);
            c2.step(xs, ys, { color: COLORS.purple, width: 1.8 });
            zAt = mc.zAt;
        }
        c2.line(fx_, fy_, { color: COLORS.ink, width: 1.8, dash: [5, 3] });
        // mark the maximal deviation
        let Fat;
        if (exact && d.lattice) {
            let kk = 0; while (kk < exact.zs.length - 1 && exact.zs[kk] < zAt - 1e-12) kk++;
            const left = kk > 0 ? exact.cdfs[kk - 1] : 0, right = exact.cdfs[kk];
            const P = normCdf(zAt);
            Fat = Math.abs(left - P) > Math.abs(right - P) ? left : right;
        } else if (exact) {
            Fat = zAt <= -Math.sqrt(n) + 1e-12 ? 0 : gammaP(n, n + zAt * Math.sqrt(n));
        } else {
            let lo = 0, hi = m - 1;
            while (lo < hi) { const mid = (lo + hi) >> 1; if (sorted[mid] < zAt) lo = mid + 1; else hi = mid; }
            const P = normCdf(zAt);
            const a = lo / m, b = (lo + 1) / m;
            Fat = Math.abs(a - P) > Math.abs(b - P) ? a : b;
        }
        c2.segment(zAt, Fat, zAt, normCdf(zAt), { color: COLORS.red, width: 3 });
        c2.legend([
            { label: exact ? 'exact CDF of Zₙ' : 'empirical CDF', color: COLORS.purple },
            { label: 'Φ (standard Normal)', color: COLORS.ink, dash: [5, 3] },
            { label: 'Dₙ = ' + fx(exact ? exact.D : mc.D, 4), color: COLORS.red, width: 3 }
        ], 'tl');

        // Rate plot
        const rc = clt.rateCache[key + '|' + m];
        const nsFine = [], beFine = [], noise = [];
        for (let x = 1; x <= 400; x *= 1.05) { nsFine.push(x); beFine.push(cltBound(d, x)); noise.push(0.8687 / Math.sqrt(rc.mRate)); }
        let ymin = 1e-3, ymaxR = 1;
        for (const v of rc.Ds) if (v > 0) ymin = Math.min(ymin, v);
        const c3 = createChart($('clt-rate'), {
            x: { min: 1, max: 400, log: true, label: 'n (log scale)' },
            y: { min: Math.pow(10, Math.floor(Math.log10(ymin * 0.8)) - (rc.exact ? 0 : 1)), max: ymaxR, log: true, label: 'sup |Fₙ − Φ| (log scale)' }
        });
        if (!rc.exact) c3.line(nsFine, noise, { color: COLORS.light, width: 2 });
        c3.line(nsFine, beFine, { color: COLORS.orange, width: 2, dash: [6, 4] });
        c3.line(rc.ns, rc.Ds, { color: COLORS.purple, width: 2 });
        c3.points(rc.ns, rc.Ds, { color: COLORS.purple, r: 3 });
        const cur = exact ? exact.D : mc.D;
        c3.points([n], [cur], { color: COLORS.red, r: 5 });
        const leg3 = [{ label: (rc.exact ? 'exact Dₙ' : 'Monte Carlo Dₙ (m = ' + fint(rc.mRate) + ')'), color: COLORS.purple }, { label: 'current n', color: COLORS.red, kind: 'dot' }];
        if (Number.isFinite(cltBound(d, 1))) leg3.push({ label: 'Berry–Esseen bound', color: COLORS.orange, dash: [6, 4] });
        if (!rc.exact) leg3.push({ label: 'MC noise floor 0.87/√m', color: COLORS.light });
        c3.legend(leg3, 'bl');

        // Scatter
        const c4 = createChart($('clt-scatter'), {
            x: { min: -lim, max: lim, label: isC ? 'X̄ₙ' : 'Zₙ' },
            y: { min: -lim, max: lim, label: isC ? 'X̄₂ₙ' : 'Z₂ₙ' }
        });
        const k = Math.min(m, 2500), sx = [], sy = [];
        for (let i = 0; i < k; i++) { sx.push(Zn[i]); sy.push(Z2[i]); }
        c4.points(sx, sy, { color: COLORS.blue, r: 1.6, alpha: 0.35 });
        c4.segment(-lim, -lim, lim, lim, { color: COLORS.grey, width: 1.5, dash: [4, 4] });
        if (!isC) c4.segment(-lim, -lim / Math.SQRT2, lim, lim / Math.SQRT2, { color: COLORS.red, width: 2 });
        c4.legend(isC ? [{ label: 'diagonal', color: COLORS.grey, dash: [4, 4] }] : [
            { label: 'diagonal Z₂ₙ = Zₙ', color: COLORS.grey, dash: [4, 4] },
            { label: 'E[Z₂ₙ | Zₙ] = Zₙ/√2', color: COLORS.red }
        ], 'tl');
    }

    // =========================================================================
    // 8. DEPENDENCE LABORATORY
    // =========================================================================

    const dep = {};

    function depVarS(model, par, n) {
        if (model === 'iid') return n;
        if (model === 'ar1') {
            const f = par;
            if (Math.abs(f) < 1e-12) return n;
            return n * (1 + f) / (1 - f) - 2 * f * (1 - Math.pow(f, n)) / ((1 - f) * (1 - f));
        }
        return n + n * (n - 1) * par;
    }

    function depConfig() {
        const model = $('dep-model').value;
        const s = $('dep-param');
        if (model === 'iid') $('dep-param-group').style.display = 'none';
        else {
            $('dep-param-group').style.display = '';
            if (model === 'ar1' && s.dataset.kind !== 'ar1') { s.min = -0.9; s.max = 0.95; s.step = 0.05; s.value = 0.6; }
            if (model === 'equi' && s.dataset.kind !== 'equi') { s.min = 0; s.max = 0.5; s.step = 0.01; s.value = 0.05; }
            $('dep-param-label').textContent = model === 'ar1' ? 'Autocorrelation φ' : 'Common correlation ρ';
        }
        s.dataset.kind = model;
        $('dep-param-val').textContent = (+s.value).toFixed(2);
    }

    function depRun() {
        const model = $('dep-model').value, par = model === 'iid' ? 0 : +$('dep-param').value;
        const N = +$('dep-n').value, m = +$('dep-m').value;
        const btn = $('dep-run');
        btn.disabled = true; $('dep-status').textContent = 'Simulating…';
        setTimeout(() => {
            const t0 = performance.now();
            const rng = makeRng(freshSeed()), nrm = makeNormal(rng);
            const cps = logSpacedInts(1, N, 45);
            const sumS = new Float64Array(cps.length), sumS2 = new Float64Array(cps.length), cover = new Float64Array(cps.length);
            const inno = Math.sqrt(1 - par * par), sr = Math.sqrt(Math.max(par, 0)), s1r = Math.sqrt(1 - Math.max(par, 0));
            for (let r = 0; r < m; r++) {
                let s = 0, prev = 0, j = 0;
                const W = model === 'equi' ? nrm() : 0;
                for (let i = 1; i <= N; i++) {
                    let x;
                    if (model === 'ar1') x = i === 1 ? nrm() : par * prev + inno * nrm();
                    else if (model === 'equi') x = sr * W + s1r * nrm();
                    else x = nrm();
                    prev = x; s += x;
                    if (cps[j] === i) {
                        sumS[j] += s; sumS2[j] += s * s;
                        if (Math.abs(s / i) <= 1.96 / Math.sqrt(i)) cover[j]++;
                        j++;
                    }
                }
            }
            const sdEmp = [], covEmp = [], sdTh = [], covTh = [];
            for (let j = 0; j < cps.length; j++) {
                const mean = sumS[j] / m;
                sdEmp.push(Math.sqrt(Math.max(sumS2[j] / m - mean * mean, 1e-12)));
                covEmp.push(cover[j] / m);
                const v = depVarS(model, par, cps[j]);
                sdTh.push(Math.sqrt(v));
                covTh.push(2 * normCdf(1.96 / Math.sqrt(v / cps[j])) - 1);
            }
            Object.assign(dep, { model, par, N, m, cps, sdEmp, covEmp, sdTh, covTh });
            depReport(); depDraw();
            btn.disabled = false;
            $('dep-status').textContent = 'Done in ' + Math.round(performance.now() - t0) + ' ms.';
        }, 30);
    }

    function depReport() {
        const { model, par, N, cps, sdEmp, covEmp, covTh } = dep;
        const last = cps.length - 1;
        const vifEmp = sdEmp[last] * sdEmp[last] / N, vifTh = depVarS(model, par, N) / N;
        const lx = [], ly = [];
        for (let j = 0; j < cps.length; j++) if (cps[j] >= N / 20) { lx.push(Math.log(cps[j])); ly.push(Math.log(sdEmp[j])); }
        const slope = linreg(lx, ly).slope;
        $('dep-vif').textContent = fx(vifEmp, 3);
        $('dep-vif-th').textContent = 'theory: ' + fx(vifTh, 3) + (model === 'ar1' ? ' (limit (1+φ)/(1−φ) = ' + fx((1 + par) / (1 - par), 3) + ')' : '');
        $('dep-neff').textContent = fint(N / vifTh);
        $('dep-slope').textContent = fx(slope, 3);
        $('dep-cov').textContent = pct(covEmp[last], 1);
        $('dep-cov-th').textContent = 'theory: ' + pct(covTh[last], 1);
        let html;
        if (model === 'iid') {
            html = '<h4 style="color:#1e8449;">Independence: the √n law holds exactly</h4><p>Var(Sₙ) = n, the fitted slope ' + fx(slope, 3) + ' ≈ 0.5 and the naive interval covers the true mean ' + pct(covEmp[last], 1) + ' of the time, as designed. All the covariance terms in Var(ΣXᵢ) vanish.</p>';
        } else if (model === 'ar1') {
            const lr = (1 + par) / (1 - par);
            html = '<h4 style="color:' + (par > 0 ? '#a04000' : '#1e8449') + ';">Weak dependence: √n survives, σ² does not</h4><p>With φ = ' + par.toFixed(2) + ' the covariance terms add up to a finite long-run variance σ²<sub>LR</sub> = (1+φ)/(1−φ) = ' + fx(lr, 3) +
                '. The slope of log sd(Sₙ) is still ' + fx(slope, 3) + ' ≈ 0.5 (the CLT holds with σ<sub>LR</sub> in place of σ), but the level is shifted: ' + fint(N) + ' correlated observations carry the information of only ≈ ' + fint(N / vifTh) + ' independent ones. ' +
                (par > 0 ? 'The naive interval, which ignores the correlation, covers the true mean only ' + pct(covEmp[last], 1) + ' of the time instead of 95%: confidence is overstated.' : 'Negative correlation makes errors cancel faster than under independence, so the naive interval is conservative (coverage ' + pct(covEmp[last], 1) + ').') + '</p>';
        } else {
            html = '<h4 style="color:#922b21;">Strong dependence: the √n law and the LLN both fail</h4><p>With a common shock of correlation ρ = ' + par.toFixed(2) + ', Var(Sₙ) = n + n(n − 1)ρ grows like ρn², so sd(Sₙ) eventually grows like n (fitted slope ' + fx(slope, 3) + ' and increasing with n). ' +
                'Var(X̄ₙ) → ρ = ' + par.toFixed(2) + ' does not vanish: averaging cannot remove a shock shared by all observations. The naive 95% interval covers the true mean only ' + pct(covEmp[last], 1) + ' of the time at n = ' + fint(N) + ', and this coverage tends to 0 as n grows. ' +
                'This is the situation of clustered data, a shared environment, or a systematic measurement error.</p>';
        }
        $('dep-interpret').innerHTML = html;
    }

    function depDraw() {
        if (!dep.cps) return;
        const { N, cps, sdEmp, covEmp, sdTh, covTh } = dep;
        const fine = logSpacedInts(1, N, 200);
        const thFine = fine.map((n) => Math.sqrt(depVarS(dep.model, dep.par, n)));
        const ref = fine.map((n) => Math.sqrt(n));
        const lin = fine.map((n) => n);
        let lo = Infinity, hi = 0;
        for (const v of sdEmp.concat(thFine, ref)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
        const ch = createChart($('dep-sd'), {
            x: { min: 1, max: N, log: true, label: 'n (log scale)' },
            y: { min: Math.pow(10, Math.floor(Math.log10(lo * 0.8))), max: Math.pow(10, Math.ceil(Math.log10(hi * 1.2))), log: true, label: 'sd(Sₙ) (log scale)' }
        });
        ch.line(fine, lin, { color: '#d5d8dc', width: 1.5 });
        ch.line(fine, ref, { color: COLORS.grey, width: 1.5, dash: [6, 4] });
        ch.line(fine, thFine, { color: COLORS.purple, width: 2.2 });
        ch.points(cps, sdEmp, { color: COLORS.red, r: 2.6 });
        ch.legend([
            { label: 'simulated sd(Sₙ)', color: COLORS.red, kind: 'dot' },
            { label: 'exact theory', color: COLORS.purple },
            { label: '√n (independent)', color: COLORS.grey, dash: [6, 4] },
            { label: 'n (no averaging)', color: '#d5d8dc' }
        ], 'tl');

        const covFine = fine.map((n) => 2 * normCdf(1.96 / Math.sqrt(depVarS(dep.model, dep.par, n) / n)) - 1);
        const c2 = createChart($('dep-cov-plot'), {
            x: { min: 1, max: N, log: true, label: 'n (log scale)' },
            y: { min: 0, max: 1, label: 'coverage probability' }
        });
        c2.hline(0.95, { color: COLORS.green, width: 2, dash: [6, 4] });
        c2.line(fine, covFine, { color: COLORS.purple, width: 2.2 });
        c2.points(cps, covEmp, { color: COLORS.red, r: 2.6 });
        c2.legend([
            { label: 'nominal 95%', color: COLORS.green, dash: [6, 4] },
            { label: 'theory 2Φ(1.96/√VIFₙ) − 1', color: COLORS.purple },
            { label: 'simulated coverage', color: COLORS.red, kind: 'dot' }
        ], 'bl');
        void sdTh; void covTh;
    }

    // =========================================================================
    // 9. SAMPLE-SIZE PLANNER
    // =========================================================================

    function ssUpdate() {
        const sigma = parseFloat($('ss-sigma').value), E = parseFloat($('ss-margin').value), conf = parseFloat($('ss-conf').value);
        if (!(sigma > 0) || !(E > 0)) { $('ss-table').innerHTML = '<p class="muted">Enter positive values for σ and E.</p>'; return; }
        const z = normInv(1 - (1 - conf) / 2);
        const rows = [[2, 'E × 2'], [1, 'E (target)'], [0.5, 'E / 2'], [0.25, 'E / 4'], [0.1, 'E / 10']];
        let html = '<table class="data-table" style="min-width:420px;"><thead><tr><th>Margin of error</th><th>Required n</th><th>Theoretical factor</th></tr></thead><tbody>';
        for (const [f, lab] of rows) {
            const nn = Math.ceil(Math.pow(z * sigma / (E * f), 2));
            html += '<tr' + (f === 1 ? ' class="highlight"' : '') + '><td>' + lab + ' = ' + fsmart(E * f) + '</td><td class="num">' + fint(nn) + '</td><td class="num">× ' + fsmart(1 / (f * f)) + '</td></tr>';
        }
        html += '</tbody></table><p class="muted" style="font-size:0.83rem;">z<sub>1−α/2</sub> = ' + z.toFixed(4) + ' (inverse Normal CDF). n = ⌈(zσ/E)²⌉: dividing the margin by c multiplies n by c² (up to rounding to the next integer).</p>';
        $('ss-table').innerHTML = html;
    }

    // =========================================================================
    // 10. LAB A: DIAGNOSTIC BASE RATES
    // =========================================================================

    const DX_PRESETS = {
        ids: { prev: 0.001, se: 0.99, sp: 0.99, seq: '+ +' },
        screen: { prev: 0.01, se: 0.90, sp: 0.91, seq: '+ +' },
        sandbox: { prev: 0.30, se: 0.95, sp: 0.97, seq: '+' },
        phish: { prev: 0.02, se: 0.97, sp: 0.995, seq: '+ −' }
    };
    const dx = {};

    function dxApplyPreset() {
        const p = DX_PRESETS[$('dx-preset').value];
        if (!p) return;
        $('dx-prev').value = Math.log10(p.prev);
        $('dx-sens').value = p.se;
        $('dx-spec').value = p.sp;
        $('dx-seq').value = p.seq;
    }

    function parseSeq(str) {
        const out = [];
        for (const ch of str) {
            if (ch === '+' || ch === 'p' || ch === 'P') out.push(1);
            else if (ch === '-' || ch === '−' || ch === '–' || ch === 'n' || ch === 'N') out.push(0);
            if (out.length >= 30) break;
        }
        return out;
    }

    function dxUpdate() {
        const prev = Math.pow(10, +$('dx-prev').value);
        const se = +$('dx-sens').value, sp = +$('dx-spec').value;
        $('dx-prev-val').textContent = prev < 0.01 ? prev.toFixed(4) : prev.toFixed(3);
        $('dx-sens-val').textContent = se.toFixed(3);
        $('dx-spec-val').textContent = sp.toFixed(4);
        const ppv = se * prev / (se * prev + (1 - sp) * (1 - prev));
        const npv = sp * (1 - prev) / (sp * (1 - prev) + (1 - se) * prev);
        const lrp = se / (1 - sp), lrn = (1 - se) / sp;
        const N = 100000;
        const D = N * prev, ND = N - D, TP = se * D, FN = D - TP, FP = (1 - sp) * ND, TN = ND - FP;
        const seq = parseSeq($('dx-seq').value);
        let odds = prev / (1 - prev);
        const rows = [];
        seq.forEach((s, i) => {
            const pri = odds / (1 + odds);
            const lr = s ? lrp : lrn;
            const lo0 = Math.log10(odds);
            odds *= lr;
            rows.push({ i: i + 1, s, lr, pri, lo0, llr: Math.log10(lr), lo1: Math.log10(odds), post: odds / (1 + odds) });
        });
        const postSeq = odds / (1 + odds);
        Object.assign(dx, { prev, se, sp, ppv, npv, lrp, lrn, D, ND, TP, FN, FP, TN, seq, postSeq });

        $('dx-ppv').textContent = pct(ppv, 2);
        $('dx-npv').textContent = pct(npv, 3);
        $('dx-lr').textContent = fsmart(lrp) + ' / ' + fsmart(lrn);
        $('dx-fa').textContent = fsmart(FP / TP);
        $('dx-seqpost').textContent = seq.length ? pct(postSeq, 2) : '-';
        $('dx-seqdesc').textContent = seq.length ? 'after ' + seq.length + ' test(s): ' + seq.map((s) => (s ? '+' : '−')).join(' ') : 'enter a sequence';

        let html = '<table class="data-table"><thead><tr><th>Step</th><th>Result</th><th>Prior P(D)</th><th>log₁₀ prior odds</th><th>+ log₁₀ LR</th><th>= log₁₀ posterior odds</th><th>Posterior P(D)</th></tr></thead><tbody>';
        if (!rows.length) html += '<tr><td colspan="7">No test results entered.</td></tr>';
        for (const r of rows) {
            html += '<tr><td>' + r.i + '</td><td>' + (r.s ? '+ (LR+ = ' + fsmart(r.lr) + ')' : '− (LR− = ' + fsmart(r.lr) + ')') + '</td><td class="num">' + fp(r.pri) + '</td><td class="num">' + fx(r.lo0, 3) +
                '</td><td class="num">' + (r.llr >= 0 ? '+' : '') + fx(r.llr, 3) + '</td><td class="num">' + fx(r.lo1, 3) + '</td><td class="num"><strong>' + fp(r.post) + '</strong></td></tr>';
        }
        html += '</tbody></table>';
        $('dx-seq-table').innerHTML = html;

        const priorOdds = prev / (1 - prev);
        const need = Math.ceil((Math.log(19) - Math.log(priorOdds)) / Math.log(lrp));
        $('dx-interpret').innerHTML = '<h4 style="color:#1e8449;">Reading the result</h4><p>Out of 100,000 cases, ' + fcount(D) + ' have the condition and ' + fcount(ND) + ' do not. The detector flags ' + fcount(TP) + ' true positives but also ' + fcount(FP) +
            ' false positives, so among the ' + fcount(TP + FP) + ' alarms only ' + pct(ppv, 2) + ' are real (' + fsmart(FP / TP) + ' false alarms per true one). ' +
            (ppv < 0.5 ? 'Although the test is accurate in the likelihood sense (Se = ' + se + ', Sp = ' + sp + '), the posterior is dominated by the <strong>low prior</strong>: false positives from the huge negative population outnumber true positives from the tiny positive one. This is the base-rate fallacy that makes intrusion detection hard (Axelsson, 2000). ' :
                'Here the prior is high enough for a positive result to make the condition more likely than not. ') +
            '</p><p>In odds form the evidence is separated from the prior: a positive result multiplies the odds by LR+ = ' + fsmart(lrp) + ' regardless of the population, i.e. adds ' + fx(Math.log10(lrp), 2) + ' to the log₁₀-odds. ' +
            (Number.isFinite(need) && need > 0 ? 'Starting from this prior, ' + need + ' independent positive result(s) are needed to push P(D | data) above 95%. ' : '') +
            'Repeating a test only helps if the errors are conditionally independent given the true state; a second test sharing the same blind spot adds far less evidence than the formula suggests.</p>';
        dxDraw();
    }

    function dxDraw() {
        if (dx.prev === undefined) return;
        // Natural frequency tree
        const canvas = $('dx-tree');
        const { ctx, w, h } = setupCanvas(canvas);
        ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, w, h);
        const narrow = w < 460;
        const fs = narrow ? 10 : 12;
        const bw1 = Math.min(w * 0.36, 170), bw2 = Math.min(w * 0.235, 140), bh = 40;
        const nodes = {
            root: { x: w / 2, y: 28, t1: 'All cases', t2: '100,000', c: '#2c3e50', bw: bw1 },
            d: { x: w * 0.27, y: h * 0.38, t1: narrow ? 'D present' : 'Condition present', t2: fcount(dx.D), c: '#8e44ad', bw: bw1 },
            nd: { x: w * 0.73, y: h * 0.38, t1: narrow ? 'D absent' : 'Condition absent', t2: fcount(dx.ND), c: '#2980b9', bw: bw1 },
            tp: { x: w * 0.125, y: h * 0.72, t1: narrow ? 'True +' : 'True positive', t2: fcount(dx.TP), c: '#c0392b', bw: bw2 },
            fn: { x: w * 0.375, y: h * 0.72, t1: narrow ? 'False −' : 'False negative', t2: fcount(dx.FN), c: '#7f8c8d', bw: bw2 },
            fp: { x: w * 0.625, y: h * 0.72, t1: narrow ? 'False +' : 'False positive', t2: fcount(dx.FP), c: '#e67e22', bw: bw2 },
            tn: { x: w * 0.875, y: h * 0.72, t1: narrow ? 'True −' : 'True negative', t2: fcount(dx.TN), c: '#27ae60', bw: bw2 }
        };
        const edges = [
            ['root', 'd', 'π = ' + fsmart(dx.prev)], ['root', 'nd', '1 − π'],
            ['d', 'tp', 'Se'], ['d', 'fn', '1 − Se'], ['nd', 'fp', '1 − Sp'], ['nd', 'tn', 'Sp']
        ];
        ctx.lineWidth = 1.5; ctx.strokeStyle = '#95a5a6';
        ctx.font = fs + 'px "Segoe UI", Tahoma, sans-serif';
        for (const [a, b, lab] of edges) {
            const A = nodes[a], Bn = nodes[b];
            ctx.beginPath(); ctx.moveTo(A.x, A.y + bh / 2); ctx.lineTo(Bn.x, Bn.y - bh / 2); ctx.stroke();
            const mx = (A.x + Bn.x) / 2, my = (A.y + bh / 2 + Bn.y - bh / 2) / 2;
            ctx.fillStyle = '#ffffff';
            const tw = ctx.measureText(lab).width;
            ctx.fillRect(mx - tw / 2 - 3, my - fs / 2 - 2, tw + 6, fs + 4);
            ctx.fillStyle = '#566573'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
            ctx.fillText(lab, mx, my);
        }
        for (const k in nodes) {
            const nd = nodes[k];
            ctx.fillStyle = nd.c; ctx.globalAlpha = 0.12;
            ctx.fillStyle = '#ffffff'; ctx.globalAlpha = 1;
            ctx.fillRect(nd.x - nd.bw / 2, nd.y - bh / 2, nd.bw, bh);
            ctx.fillStyle = nd.c; ctx.globalAlpha = 0.12;
            ctx.fillRect(nd.x - nd.bw / 2, nd.y - bh / 2, nd.bw, bh);
            ctx.globalAlpha = 1; ctx.strokeStyle = nd.c; ctx.lineWidth = 1.6;
            ctx.strokeRect(nd.x - nd.bw / 2, nd.y - bh / 2, nd.bw, bh);
            ctx.fillStyle = nd.c; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
            ctx.font = fs + 'px "Segoe UI", Tahoma, sans-serif';
            ctx.fillText(nd.t1, nd.x, nd.y - 8);
            ctx.font = 'bold ' + (fs + 1) + 'px "Segoe UI", Tahoma, sans-serif';
            ctx.fillText(nd.t2, nd.x, nd.y + 9);
        }
        ctx.font = 'bold ' + fs + 'px "Segoe UI", Tahoma, sans-serif';
        ctx.fillStyle = '#2c3e50'; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
        if (narrow) {
            ctx.fillText('Alarms: ' + fcount(dx.TP) + ' true + ' + fcount(dx.FP) + ' false', w / 2, h - 24);
            ctx.fillText('P(D | +) = ' + fcount(dx.TP) + ' / ' + fcount(dx.TP + dx.FP) + ' = ' + pct(dx.ppv, 2), w / 2, h - 8);
        } else {
            ctx.fillText('Alarms: ' + fcount(dx.TP) + ' true + ' + fcount(dx.FP) + ' false  ⇒  P(D | +) = ' + fcount(dx.TP) + ' / ' + fcount(dx.TP + dx.FP) + ' = ' + pct(dx.ppv, 2), w / 2, h - 8);
        }

        // PPV / NPV vs prior
        const xs = [], ppv = [], npv = [], post = [];
        for (let e = -4; e <= Math.log10(0.5) + 1e-9; e += 0.02) {
            const p = Math.pow(10, e);
            xs.push(p);
            ppv.push(dx.se * p / (dx.se * p + (1 - dx.sp) * (1 - p)));
            npv.push(dx.sp * (1 - p) / (dx.sp * (1 - p) + (1 - dx.se) * p));
            let o = p / (1 - p);
            for (const s of dx.seq) o *= s ? dx.lrp : dx.lrn;
            post.push(o / (1 + o));
        }
        const ch = createChart($('dx-ppv-plot'), {
            x: { min: 1e-4, max: 0.5, log: true, label: 'prior / base rate π (log scale)' },
            y: { min: 0, max: 1, label: 'posterior probability' }
        });
        ch.line(xs, npv, { color: COLORS.green, width: 2.2 });
        ch.line(xs, ppv, { color: COLORS.red, width: 2.4 });
        if (dx.seq.length) ch.line(xs, post, { color: COLORS.purple, width: 2, dash: [6, 4] });
        ch.vline(dx.prev, { color: COLORS.grey, width: 1, dash: [3, 3] });
        ch.points([dx.prev], [dx.ppv], { color: COLORS.red, r: 5 });
        if (dx.seq.length) ch.points([dx.prev], [dx.postSeq], { color: COLORS.purple, r: 4 });
        const leg = [{ label: 'PPV = P(D | +)', color: COLORS.red }, { label: 'NPV = P(not D | −)', color: COLORS.green }];
        if (dx.seq.length) leg.push({ label: 'P(D | full sequence)', color: COLORS.purple, dash: [6, 4] });
        ch.legend(leg, 'br');
    }

    // =========================================================================
    // 11. LAB B: BETA-BINOMIAL GRID POSTERIOR
    // =========================================================================

    const G = 4001, GF = 801;
    const makeGrid = (n) => { const g = new Float64Array(n); for (let i = 0; i < n; i++) g[i] = (i + 0.5) / n; return g; };
    const THETA = makeGrid(G), THETA_F = makeGrid(GF);
    const LOG_T = THETA.map(Math.log), LOG_1T = THETA.map((t) => Math.log(1 - t));
    const LOG_T_F = THETA_F.map(Math.log), LOG_1T_F = THETA_F.map((t) => Math.log(1 - t));

    const BB_PRIORS = {
        unif: { label: 'Uniform Beta(1, 1)', type: 'beta', a: 1, b: 1 },
        jeff: { label: 'Jeffreys Beta(0.5, 0.5)', type: 'beta', a: 0.5, b: 0.5 },
        weak: { label: 'Weakly informative Beta(2, 2)', type: 'beta', a: 2, b: 2 },
        hist: { label: 'Informative Beta(6, 24)', type: 'beta', a: 6, b: 24 },
        skept: { label: 'Strong Beta(50, 50)', type: 'beta', a: 50, b: 50 },
        mix: { label: 'Mixture ½B(2,18) + ½B(18,2)', type: 'mix' },
        trunc: { label: 'Truncated uniform [0.4, 1]', type: 'trunc' }
    };

    function priorSpec(key) {
        if (key === 'custom') {
            const a = Math.max(0.05, parseFloat($('bb-a').value) || 1), b = Math.max(0.05, parseFloat($('bb-b').value) || 1);
            return { label: 'Custom Beta(' + a + ', ' + b + ')', type: 'beta', a, b };
        }
        return BB_PRIORS[key];
    }

    const LB_2_18 = logBeta(2, 18);

    function logPriorAt(spec, lt, l1t, t) {
        if (spec.type === 'beta') {
            if (spec.lb === undefined || spec.lbKey !== spec.a + '|' + spec.b) { spec.lb = logBeta(spec.a, spec.b); spec.lbKey = spec.a + '|' + spec.b; }
            return (spec.a - 1) * lt + (spec.b - 1) * l1t - spec.lb;
        }
        if (spec.type === 'mix') {
            const c1 = Math.log(0.5) + lt + 17 * l1t - LB_2_18;
            const c2 = Math.log(0.5) + 17 * lt + l1t - LB_2_18;
            const mx = Math.max(c1, c2);
            return mx + Math.log(Math.exp(c1 - mx) + Math.exp(c2 - mx));
        }
        return t >= 0.4 ? -Math.log(0.6) : -Infinity;
    }

    function gridPosterior(spec, n, k, fine) {
        const T = fine ? THETA_F : THETA, LT = fine ? LOG_T_F : LOG_T, L1 = fine ? LOG_1T_F : LOG_1T;
        const M = T.length, dT = 1 / M;
        const lp = new Float64Array(M), prior = new Float64Array(M), post = new Float64Array(M), lik = new Float64Array(M);
        let mx = -Infinity, mxl = -Infinity;
        for (let i = 0; i < M; i++) {
            const pr = logPriorAt(spec, LT[i], L1[i], T[i]);
            const ll = k * LT[i] + (n - k) * L1[i];
            prior[i] = Math.exp(pr);
            lik[i] = ll;
            lp[i] = pr + ll;
            if (lp[i] > mx) mx = lp[i];
            if (ll > mxl) mxl = ll;
        }
        let Z = 0, Zl = 0, Zp = 0;
        for (let i = 0; i < M; i++) {
            post[i] = Number.isFinite(lp[i]) ? Math.exp(lp[i] - mx) : 0; Z += post[i];
            lik[i] = Math.exp(lik[i] - mxl); Zl += lik[i];
            Zp += prior[i];
        }
        for (let i = 0; i < M; i++) { post[i] /= Z * dT; lik[i] /= Zl * dT; prior[i] /= Zp * dT; }
        return { T, dT, prior, post, lik };
    }

    function summarize(T, dens, dT) {
        const M = T.length;
        const cdf = new Float64Array(M);
        let acc = 0, mean = 0, m2 = 0, mapI = 0;
        for (let i = 0; i < M; i++) {
            acc += dens[i] * dT; cdf[i] = acc;
            mean += T[i] * dens[i] * dT; m2 += T[i] * T[i] * dens[i] * dT;
            if (dens[i] > dens[mapI]) mapI = i;
        }
        const quant = (q) => {
            let i = 0;
            while (i < M - 1 && cdf[i] < q) i++;
            const prev = i > 0 ? cdf[i - 1] : 0, cur = cdf[i];
            const frac = cur > prev ? (q - prev) / (cur - prev) : 0.5;
            return (i + Math.min(1, Math.max(0, frac))) * dT;
        };
        const cdfAt = (x) => {
            if (x <= 0) return 0;
            if (x >= 1) return 1;
            const pos = x / dT, i = Math.floor(pos);
            const prev = i > 0 ? cdf[i - 1] : 0;
            return i >= M ? 1 : prev + (cdf[i] - prev) * (pos - i);
        };
        // HPD set
        const order = Array.from({ length: M }, (_, i) => i).sort((a, b) => dens[b] - dens[a]);
        let mass = 0, thr = 0;
        for (const i of order) { mass += dens[i] * dT; thr = dens[i]; if (mass >= 0.95) break; }
        const segs = [];
        let start = -1;
        for (let i = 0; i < M; i++) {
            const inSet = dens[i] >= thr && dens[i] > 0;
            if (inSet && start < 0) start = i;
            if ((!inSet || i === M - 1) && start >= 0) { segs.push([start * dT, (inSet ? i + 1 : i) * dT]); start = -1; }
        }
        return { mean, sd: Math.sqrt(Math.max(0, m2 - mean * mean)), map: T[mapI], median: quant(0.5), lo: quant(0.025), hi: quant(0.975), hpd: segs, cdfAt };
    }

    /** Grid summary (HPD from the grid) with exact Beta overrides for conjugate priors */
    function fullSummary(spec, g, n, k, isPrior) {
        const base = summarize(g.T, isPrior ? g.prior : g.post, g.dT);
        if (spec.type !== 'beta') return base;
        return Object.assign(base, betaExact(spec.a + k, spec.b + n - k));
    }

    const bb = { n: 20, k: 6, seq: null, fromSim: false, streaming: null };

    function evenSequence(n, k) {
        const s = new Uint8Array(n);
        for (let i = 0; i < n; i++) s[i] = Math.floor((i + 1) * k / n) - Math.floor(i * k / n);
        return s;
    }

    function bbFromInputs() {
        let n = Math.max(0, Math.min(100000, Math.floor(parseFloat($('bb-n').value) || 0)));
        let k = Math.max(0, Math.floor(parseFloat($('bb-k').value) || 0));
        if (k > n) k = n;
        $('bb-n').value = n; $('bb-k').value = k;
        bb.n = n; bb.k = k; bb.seq = evenSequence(n, k); bb.fromSim = false;
        $('bb-data-note').textContent = 'Data entered as a summary (n, k). Because (n, k) is sufficient, the posterior does not depend on the order of the observations; the learning curve uses a sequence with the k successes spread evenly.';
    }

    function bbAppend(count, rng) {
        const theta = +$('bb-true').value;
        const old = bb.seq || new Uint8Array(0);
        const s = new Uint8Array(old.length + count);
        s.set(old);
        for (let i = old.length; i < s.length; i++) { s[i] = rng() < theta ? 1 : 0; bb.k += s[i]; }
        bb.seq = s; bb.n = s.length;
        $('bb-n').value = bb.n; $('bb-k').value = bb.k;
        $('bb-data-note').textContent = bb.fromSim ? 'Data simulated from θ = ' + theta.toFixed(2) + ': ' + bb.n + ' observations, ' + bb.k + ' successes.' : 'Summary data extended with ' + count + ' simulated observation(s).';
    }

    function bbReset() {
        bbStop();
        bb.n = 0; bb.k = 0; bb.seq = new Uint8Array(0); bb.fromSim = true;
        $('bb-n').value = 0; $('bb-k').value = 0;
        $('bb-data-note').textContent = 'No data yet: the posterior equals the prior. Use the buttons to add simulated observations.';
        bbUpdate();
    }

    function bbStop() {
        if (bb.streaming) { clearTimeout(bb.streaming); bb.streaming = null; }
        $('bb-stream').textContent = 'Stream observations';
    }

    function bbStream() {
        if (bb.streaming) { bbStop(); return; }
        const target = +$('bb-target').value;
        if (!bb.fromSim || bb.n >= target) { bb.n = 0; bb.k = 0; bb.seq = new Uint8Array(0); bb.fromSim = true; }
        const rng = makeRng(freshSeed());
        const batch = Math.max(1, Math.ceil(target / 100));
        $('bb-stream').textContent = 'Stop streaming';
        const tick = () => {
            const add = Math.min(batch, target - bb.n);
            if (add > 0) bbAppend(add, rng);
            bbUpdate();
            if (bb.n < target) bb.streaming = setTimeout(tick, 20);
            else bbStop();
        };
        bb.streaming = setTimeout(tick, 0);
    }

    function bbStep() {
        bbStop();
        if (!bb.seq) bb.seq = new Uint8Array(0);
        bbAppend(1, makeRng(freshSeed()));
        bbUpdate();
    }

    function wilson(n, k, z) {
        const p = k / n, z2 = z * z;
        const c = (p + z2 / (2 * n)) / (1 + z2 / n);
        const hw = z / (1 + z2 / n) * Math.sqrt(p * (1 - p) / n + z2 / (4 * n * n));
        return [Math.max(0, c - hw), Math.min(1, c + hw)];
    }

    function bbUpdate() {
        const key = $('bb-prior').value;
        $('bb-ab-group').style.display = key === 'custom' ? '' : 'none';
        const spec = priorSpec(key);
        const { n, k } = bb;
        const thr = Math.min(1, Math.max(0, parseFloat($('bb-thr').value) || 0));
        $('bb-true-val').textContent = (+$('bb-true').value).toFixed(2);
        $('bb-target-val').textContent = $('bb-target').value;

        const g = gridPosterior(spec, n, k, false);
        const S = fullSummary(spec, g, n, k, false);
        const SP = fullSummary(spec, g, 0, 0, true);
        bb.cur = { spec, g, S, SP, thr };

        $('bb-mean').textContent = fx(S.mean, 4);
        if (spec.type === 'beta') {
            const w = (spec.a + spec.b) / (spec.a + spec.b + n);
            $('bb-weight').textContent = 'prior weight w = ' + fx(w, 3) + ' (exact Beta(' + fnum(spec.a + k) + ', ' + fnum(spec.b + n - k) + '))';
        } else {
            $('bb-weight').textContent = 'non-conjugate prior: numerical posterior';
        }
        $('bb-map').textContent = fx(S.map, 3) + ' / ' + fx(S.median, 3);
        $('bb-cri').textContent = '[' + fx(S.lo, 3) + ', ' + fx(S.hi, 3) + ']';
        $('bb-hpd').textContent = 'HPD: ' + S.hpd.map((s) => '[' + fx(s[0], 3) + ', ' + fx(s[1], 3) + ']').join(' ∪ ');
        const pPost = 1 - S.cdfAt(thr), pPrior = 1 - SP.cdfAt(thr);
        $('bb-ptheta').textContent = fp(pPost);
        $('bb-ptheta-prior').textContent = 'prior: ' + fp(pPrior) + ' (θ₀ = ' + thr + ')';
        if (n > 0) {
            const mle = k / n, wi = wilson(n, k, 1.959964);
            $('bb-mle').textContent = fx(mle, 4);
            $('bb-wilson').textContent = 'Wilson: [' + fx(wi[0], 3) + ', ' + fx(wi[1], 3) + ']';
            $('bb-bvm').textContent = fx(Math.sqrt(n) * S.sd, 4);
            $('bb-bvm-th').textContent = 'BvM: √(θ̂(1 − θ̂)) = ' + fx(Math.sqrt(mle * (1 - mle)), 4);
        } else {
            $('bb-mle').textContent = 'n/a'; $('bb-wilson').textContent = 'no data'; $('bb-bvm').textContent = 'n/a'; $('bb-bvm-th').textContent = 'BvM: requires n > 0';
        }

        // Sensitivity table
        const keys = ['unif', 'jeff', 'weak', 'hist', 'skept', 'mix', 'trunc'];
        if (key === 'custom') keys.push('custom');
        let html = '<table class="data-table" style="min-width:720px;"><thead><tr><th>Prior</th><th>Prior mean</th><th>Prior P(θ &gt; θ₀)</th><th>Posterior mean</th><th>95% CrI</th><th>P(θ &gt; θ₀ | data)</th><th>Prior worth (pseudo-obs.)</th></tr></thead><tbody>';
        const means = [];
        for (const kk of keys) {
            const sp = priorSpec(kk);
            const gg = gridPosterior(sp, n, k, false);
            const ss = fullSummary(sp, gg, n, k, false), spp = fullSummary(sp, gg, 0, 0, true);
            means.push(ss.mean);
            html += '<tr' + (kk === key ? ' class="highlight"' : '') + '><td style="text-align:left;">' + sp.label + '</td><td class="num">' + fx(spp.mean, 3) + '</td><td class="num">' + fp(1 - spp.cdfAt(thr)) +
                '</td><td class="num">' + fx(ss.mean, 4) + '</td><td class="num">[' + fx(ss.lo, 3) + ', ' + fx(ss.hi, 3) + ']</td><td class="num">' + fp(1 - ss.cdfAt(thr)) + '</td><td class="num">' + (sp.type === 'beta' ? fnum(sp.a + sp.b) : '–') + '</td></tr>';
        }
        html += '</tbody></table>';
        $('bb-sens').innerHTML = html;
        const spread = Math.max.apply(null, means) - Math.min.apply(null, means);

        let interp = '<h4 style="color:#1e8449;">How the three components combine</h4><p>';
        if (n === 0) {
            interp += 'With no data the likelihood is flat and the posterior coincides with the prior. Every inference at this point is pure prior opinion.';
        } else {
            interp += 'Likelihood: ' + k + ' successes in ' + n + ' trials, maximized at θ̂ = ' + fx(k / n, 3) + '. ';
            if (spec.type === 'beta') {
                const w = (spec.a + spec.b) / (spec.a + spec.b + n);
                interp += 'The ' + spec.label + ' prior is worth ' + fnum(spec.a + spec.b) + ' pseudo-observations, so the posterior mean ' + fx(S.mean, 4) + ' = ' + fx(w, 3) + ' × ' + fx(spec.a / (spec.a + spec.b), 3) + ' (prior mean) + ' + fx(1 - w, 3) + ' × ' + fx(k / n, 3) + ' (MLE). ';
            } else if (spec.type === 'mix') {
                interp += 'The bimodal prior represents two conflicting expert opinions (θ near 0.1 or near 0.9). The data reweight the two components, and the posterior can remain bimodal when n is small, in which case the HPD region is disconnected. ';
            } else {
                interp += 'The truncated prior gives zero probability to θ &lt; 0.4. ' + (k / n < 0.4 ? '<strong>The data point to θ̂ = ' + fx(k / n, 3) + ' &lt; 0.4, yet the posterior is forced to pile up at the boundary 0.4 and can never move below it, however many observations arrive (Cromwell\'s rule).</strong> ' : '') ;
            }
            interp += 'Across the ' + keys.length + ' priors in the table the posterior means differ by ' + fx(spread, 4) + (spread < 0.02 ? ': the conclusion is robust to the choice of prior.' : ': the prior still matters at this sample size, so it must be justified or more data collected.');
            if (n >= 30) interp += ' The product √n · sd = ' + fx(Math.sqrt(n) * S.sd, 4) + ' is close to √(θ̂(1 − θ̂)) = ' + fx(Math.sqrt((k / n) * (1 - k / n)), 4) + ', as predicted by the Bernstein–von Mises theorem: the posterior width shrinks like 1/√n.';
        }
        interp += '</p>';
        $('bb-interpret').innerHTML = interp;
        bbDraw();
    }

    function bbDraw() {
        if (!bb.cur) return;
        const { g, S, spec } = bb.cur;
        const { n, k } = bb;
        // y-range: ignore integrable singularities at the boundaries (e.g. Jeffreys prior)
        let ymax = 0, pmax = 0;
        for (let i = 0; i < g.T.length; i++) {
            if (g.T[i] < 0.01 || g.T[i] > 0.99) continue;
            ymax = Math.max(ymax, g.post[i], n > 0 ? g.lik[i] : 0);
            pmax = Math.max(pmax, g.prior[i]);
        }
        ymax = Math.max(ymax, Math.min(pmax, Math.max(ymax, 3)));
        ymax *= 1.12;
        const ch = createChart($('bb-plot'), { x: { min: 0, max: 1, label: 'θ' }, y: { min: 0, max: ymax, label: 'density' } });
        const step = 4;
        const xs = [], pr = [], po = [], li = [], zero = [], bx = [], bhi = [], blo = [];
        for (let i = 0; i < g.T.length; i += step) {
            xs.push(g.T[i]); pr.push(g.prior[i]); po.push(g.post[i]); li.push(g.lik[i]); zero.push(0);
            if (g.T[i] >= S.lo && g.T[i] <= S.hi) { bx.push(g.T[i]); bhi.push(g.post[i]); blo.push(0); }
        }
        if (bx.length > 1) ch.band(bx, blo, bhi, { color: COLORS.blue, alpha: 0.22 });
        ch.line(xs, pr, { color: COLORS.grey, width: 2, dash: [6, 4] });
        if (n > 0) ch.line(xs, li, { color: COLORS.orange, width: 2 });
        ch.line(xs, po, { color: COLORS.blue, width: 2.6 });
        if (bb.fromSim && n > 0) ch.vline(+$('bb-true').value, { color: COLORS.green, width: 2 });
        if (spec.type === 'trunc') ch.vline(0.4, { color: COLORS.red, width: 1, dash: [3, 3] });
        const leg = [{ label: 'prior', color: COLORS.grey, dash: [6, 4] }];
        if (n > 0) leg.push({ label: 'likelihood (normalized)', color: COLORS.orange });
        leg.push({ label: 'posterior', color: COLORS.blue }, { label: '95% credible interval', color: COLORS.blue, kind: 'box', alpha: 0.3 });
        if (bb.fromSim && n > 0) leg.push({ label: 'true θ', color: COLORS.green });
        const side = S.mean > 0.55 ? 'tl' : 'tr';
        ch.legend(leg, side);
        if (side === 'tl') ch.note('n = ' + n + ', k = ' + k, { color: COLORS.ink, x: ch.R - 8, align: 'right' });
        else ch.note('n = ' + n + ', k = ' + k, { color: COLORS.ink });

        // Learning curve
        const c2canvas = $('bb-funnel');
        if (n < 1 || !bb.seq || bb.seq.length !== n) {
            const c2 = createChart(c2canvas, { x: { min: 1, max: 10, log: true, label: 'n (log scale)' }, y: { min: 0, max: 1, label: 'θ' } });
            c2.note('Add data to see the posterior learning curve.', { color: COLORS.grey, x: (c2.L + c2.R) / 2, y: (c2.T + c2.B) / 2 - 8, align: 'center' });
            return;
        }
        const cum = new Int32Array(n + 1);
        for (let i = 0; i < n; i++) cum[i + 1] = cum[i] + bb.seq[i];
        const pts = logSpacedInts(1, n, Math.min(n, 120));
        const mu = [], lo = [], hi = [], mle = [];
        for (const j of pts) {
            const ss = spec.type === 'beta' ? betaExact(spec.a + cum[j], spec.b + j - cum[j]) : (() => { const gg = gridPosterior(spec, j, cum[j], true); return summarize(gg.T, gg.post, gg.dT); })();
            mu.push(ss.mean); lo.push(ss.lo); hi.push(ss.hi); mle.push(cum[j] / j);
        }
        const c2 = createChart(c2canvas, { x: { min: 1, max: Math.max(10, n), log: true, label: 'number of observations n (log scale)' }, y: { min: 0, max: 1, label: 'θ' } });
        c2.band(pts, lo, hi, { color: COLORS.blue, alpha: 0.2 });
        c2.line(pts, mle, { color: COLORS.orange, width: 1.4, dash: [3, 3] });
        c2.line(pts, mu, { color: COLORS.blue, width: 2.4 });
        if (bb.fromSim) c2.hline(+$('bb-true').value, { color: COLORS.green, width: 2 });
        const leg2 = [{ label: 'posterior mean', color: COLORS.blue }, { label: '95% credible band', color: COLORS.blue, kind: 'box', alpha: 0.3 }, { label: 'running MLE k/n', color: COLORS.orange, dash: [3, 3] }];
        if (bb.fromSim) leg2.push({ label: 'true θ', color: COLORS.green });
        c2.legend(leg2, mu[mu.length - 1] > 0.5 ? 'br' : 'tr');
    }

    // =========================================================================
    // 12. LAB C: NORMAL-NORMAL
    // =========================================================================

    const nn = {};

    function nnUpdate() {
        const mu0 = +$('nn-mu0').value, tau0 = +$('nn-tau0').value, sigma = +$('nn-sigma').value, n = +$('nn-n').value, xbar = +$('nn-xbar').value;
        ['mu0', 'tau0', 'sigma', 'n', 'xbar'].forEach((id) => { $('nn-' + id + '-val').textContent = $('nn-' + id).value; });
        const prec = 1 / (tau0 * tau0) + n / (sigma * sigma);
        const taun = Math.sqrt(1 / prec);
        const mun = (mu0 / (tau0 * tau0) + n * xbar / (sigma * sigma)) / prec;
        const wData = (n / (sigma * sigma)) / prec;
        const n0 = sigma * sigma / (tau0 * tau0);
        Object.assign(nn, { mu0, tau0, sigma, n, xbar, taun, mun, wData, n0 });
        $('nn-mun').textContent = fx(mun, 3);
        $('nn-w').textContent = 'weight on data: ' + fx(wData, 3);
        $('nn-taun').textContent = fx(taun, 3);
        $('nn-n0').textContent = 'prior worth n₀ = σ²/τ₀² = ' + fx(n0, 2) + ' obs.';
        $('nn-cri').textContent = '[' + fx(mun - 1.96 * taun, 2) + ', ' + fx(mun + 1.96 * taun, 2) + ']';
        let pConf = NaN;
        if (n > 0) {
            const se = sigma / Math.sqrt(n);
            $('nn-ci').textContent = '[' + fx(xbar - 1.96 * se, 2) + ', ' + fx(xbar + 1.96 * se, 2) + ']';
            const zc = (xbar - mu0) / Math.sqrt(tau0 * tau0 + sigma * sigma / n);
            pConf = 2 * normSf(Math.abs(zc));
            $('nn-conf').textContent = fp(pConf);
        } else {
            $('nn-ci').textContent = 'n/a (n = 0)';
            $('nn-conf').textContent = 'n/a';
        }
        let html = '<h4 style="color:#1e8449;">Shrinkage as precision weighting</h4><p>';
        if (n === 0) {
            html += 'With n = 0 the posterior is the prior N(' + mu0 + ', ' + tau0 + '²).';
        } else {
            html += 'The prior carries precision 1/τ₀² = ' + fx(1 / (tau0 * tau0), 4) + ' and the data carry n/σ² = ' + fx(n / (sigma * sigma), 4) + '. The posterior mean ' + fx(mun, 3) + ' is the precision-weighted average ' +
                fx(1 - wData, 3) + ' × ' + mu0 + ' + ' + fx(wData, 3) + ' × ' + xbar + ': the data estimate is <strong>shrunk</strong> towards the prior mean by ' + pct(1 - wData, 1) + '. ' +
                'The posterior sd ' + fx(taun, 3) + ' = σ/√(n₀ + n) is smaller than both the prior sd ' + tau0 + ' and the standard error σ/√n = ' + fx(sigma / Math.sqrt(n), 3) + ', because precisions add. ';
            if (pConf < 0.05) html += '</p><p style="color:#922b21;"><strong>Prior–data conflict:</strong> under the prior predictive distribution x̄ ~ N(μ₀, τ₀² + σ²/n), the observed x̄ = ' + xbar + ' has p = ' + fp(pConf) + '. The prior and the data disagree; the posterior is a compromise that may describe neither well. A conjugate Normal prior has light tails and keeps pulling towards μ₀; a heavy-tailed (Student-t) prior would instead let the data dominate. The conflict should be investigated, not averaged away.';
            else html += 'The prior-predictive check (p = ' + fp(pConf) + ') shows no conflict between prior and data.';
        }
        html += '</p>';
        $('nn-interpret').innerHTML = html;
        nnDraw();
    }

    function nnDraw() {
        if (nn.mu0 === undefined) return;
        const { mu0, tau0, sigma, n, xbar, taun, mun } = nn;
        const se = n > 0 ? sigma / Math.sqrt(n) : NaN;
        let lo = Math.min(mu0 - 3.5 * tau0, mun - 4 * taun), hi = Math.max(mu0 + 3.5 * tau0, mun + 4 * taun);
        if (n > 0) { lo = Math.min(lo, xbar - 3.5 * se); hi = Math.max(hi, xbar + 3.5 * se); }
        const dens = (x, m, s) => normPdf((x - m) / s) / s;
        const xs = [], pr = [], li = [], po = [];
        for (let i = 0; i <= 600; i++) {
            const x = lo + (hi - lo) * i / 600;
            xs.push(x); pr.push(dens(x, mu0, tau0)); po.push(dens(x, mun, taun)); li.push(n > 0 ? dens(x, xbar, se) : NaN);
        }
        let ymax = 0;
        for (const v of pr.concat(po, li)) if (Number.isFinite(v)) ymax = Math.max(ymax, v);
        const ch = createChart($('nn-plot'), { x: { min: lo, max: hi, label: 'θ (hours)' }, y: { min: 0, max: ymax * 1.1, label: 'density' } });
        ch.line(xs, pr, { color: COLORS.grey, width: 2, dash: [6, 4] });
        if (n > 0) ch.line(xs, li, { color: COLORS.orange, width: 2 });
        ch.line(xs, po, { color: COLORS.blue, width: 2.6 });
        const leg = [{ label: 'prior N(μ₀, τ₀²)', color: COLORS.grey, dash: [6, 4] }];
        if (n > 0) leg.push({ label: 'likelihood N(x̄, σ²/n)', color: COLORS.orange });
        leg.push({ label: 'posterior N(μₙ, τₙ²)', color: COLORS.blue });
        ch.legend(leg, mun > (lo + hi) / 2 ? 'tl' : 'tr');

        // shrinkage path over n
        const NM = 200;
        const ns = [], m = [], l = [], h = [], cl = [], chh = [];
        for (let k = 0; k <= NM; k++) {
            const pr2 = 1 / (tau0 * tau0) + k / (sigma * sigma);
            const t = Math.sqrt(1 / pr2), mm = (mu0 / (tau0 * tau0) + k * xbar / (sigma * sigma)) / pr2;
            ns.push(k); m.push(mm); l.push(mm - 1.96 * t); h.push(mm + 1.96 * t);
            cl.push(k > 0 ? xbar - 1.96 * sigma / Math.sqrt(k) : NaN); chh.push(k > 0 ? xbar + 1.96 * sigma / Math.sqrt(k) : NaN);
        }
        let ylo = Math.min(Math.min.apply(null, l), xbar - 1.96 * sigma / Math.sqrt(5)), yhi = Math.max(Math.max.apply(null, h), xbar + 1.96 * sigma / Math.sqrt(5));
        const pad = 0.05 * (yhi - ylo);
        const c2 = createChart($('nn-path'), { x: { min: 0, max: NM, label: 'sample size n' }, y: { min: ylo - pad, max: yhi + pad, label: 'θ (hours)' } });
        c2.band(ns, l, h, { color: COLORS.blue, alpha: 0.2 });
        c2.line(ns, cl, { color: COLORS.orange, width: 1.4, dash: [4, 3] });
        c2.line(ns, chh, { color: COLORS.orange, width: 1.4, dash: [4, 3] });
        c2.hline(mu0, { color: COLORS.grey, width: 1.5, dash: [6, 4] });
        c2.hline(xbar, { color: COLORS.orange, width: 1.5 });
        c2.line(ns, m, { color: COLORS.blue, width: 2.4 });
        c2.vline(n, { color: COLORS.red, width: 1.5, dash: [3, 3] });
        c2.legend([
            { label: 'posterior mean μₙ', color: COLORS.blue },
            { label: '95% credible band', color: COLORS.blue, kind: 'box', alpha: 0.3 },
            { label: '95% confidence band', color: COLORS.orange, dash: [4, 3] },
            { label: 'prior mean μ₀', color: COLORS.grey, dash: [6, 4] },
            { label: 'current n', color: COLORS.red, dash: [3, 3] }
        ], xbar > (ylo + yhi) / 2 ? 'br' : 'tr');
    }

    // =========================================================================
    // 13. LAB D: JEFFREYS-LINDLEY PARADOX
    // =========================================================================

    const lp = {};

    function lindleyAt(n, z, a, pi0) {
        let k = Math.round(n / 2 + z * Math.sqrt(n) / 2);
        k = Math.max(0, Math.min(n, k));
        const zAct = (k - n / 2) / (Math.sqrt(n) / 2);
        const p = 2 * normSf(Math.abs(zAct));
        const logBF01 = logBeta(a, a) - n * Math.LN2 - logBeta(k + a, n - k + a);
        const logPost0 = -Math.log1p(Math.exp(Math.log((1 - pi0) / pi0) - logBF01));
        const pi1half = Math.exp((2 - 2 * a) * Math.LN2 - logBeta(a, a));
        const approxBF = Math.sqrt(2 * n / Math.PI) * Math.exp(-zAct * zAct / 2) / pi1half;
        return { n, k, zAct, p, logBF01, BF01: Math.exp(logBF01), post0: Math.exp(logPost0), approxBF, approxPost: pi0 * approxBF / (pi0 * approxBF + 1 - pi0) };
    }

    function lpUpdate() {
        const z = +$('lp-z').value, a = +$('lp-a').value, pi0 = +$('lp-pi0').value;
        $('lp-z-val').textContent = z.toFixed(2); $('lp-a-val').textContent = a.toFixed(1); $('lp-pi0-val').textContent = pi0.toFixed(2);
        const ns = logSpacedInts(10, 1e7, 220);
        const rows = ns.map((n) => lindleyAt(n, z, a, pi0));
        Object.assign(lp, { z, a, pi0, rows });
        const tabNs = [10, 100, 1000, 1e4, 1e5, 1e6, 1e7];
        let html = '<table class="data-table" style="min-width:560px;"><thead><tr><th>n</th><th>k</th><th>p-value</th><th>B₀₁ exact</th><th>B₀₁ Laplace</th><th>P(H₀ | data)</th></tr></thead><tbody>';
        for (const n of tabNs) {
            const r = lindleyAt(n, z, a, pi0);
            html += '<tr' + (r.post0 > 0.5 ? ' class="highlight"' : '') + '><td class="num">' + fint(n) + '</td><td class="num">' + fint(r.k) + '</td><td class="num">' + fp(r.p) + '</td><td class="num">' + fsmart(r.BF01) + '</td><td class="num">' + fsmart(r.approxBF) + '</td><td class="num"><strong>' + fx(r.post0, 4) + '</strong></td></tr>';
        }
        html += '</tbody></table><p class="muted" style="font-size:0.83rem;">Highlighted rows: H₀ is more probable than H₁ a posteriori although the p-value is below or near the nominal threshold.</p>';
        $('lp-table').innerHTML = html;
        let cross = null;
        for (const r of rows) if (r.post0 > 0.5) { cross = r.n; break; }
        const pFixed = 2 * normSf(z);
        $('lp-interpret').innerHTML = '<h4 style="color:#a04000;">Same evidence, opposite conclusions</h4><p>With z = ' + z.toFixed(2) + ' the two-sided p-value is ' + fp(pFixed) + ' at every sample size (up to the rounding of k to an integer, which causes the small-n wiggles in the plot)' + (pFixed < 0.05 ? ', so a frequentist test at α = 0.05 rejects H₀ for essentially every n.' : '.') + ' ' +
            'The posterior probability of H₀, however, increases with n' + (cross ? ' and exceeds 1/2 from n ≈ ' + fint(cross) + ' onwards' : '') + '. ' +
            'For large n a deviation of fixed z corresponds to an estimate θ̂ − 1/2 = z/(2√n) that is tiny: it is far better explained by θ = 1/2 than by an alternative that spreads its prior mass over the whole interval (0, 1). ' +
            'Increasing a concentrates the prior under H₁ near 1/2 and weakens the effect; it never disappears, because B₀₁ grows like √n.</p>' +
            '<p><strong>Lessons:</strong> (i) a p-value is P(data at least this extreme | H₀), not P(H₀ | data); (ii) for testing a point hypothesis the prior under the alternative keeps influencing the conclusion at every sample size, unlike in estimation; (iii) with very large samples statistical significance must be paired with effect size, since tiny departures become "significant".</p>';
        lpDraw();
    }

    function lpDraw() {
        if (!lp.rows) return;
        const xs = lp.rows.map((r) => r.n);
        const ch = createChart($('lp-plot'), { x: { min: 10, max: 1e7, log: true, label: 'sample size n (log scale)' }, y: { min: 0, max: 1, label: 'probability' } });
        ch.hline(0.05, { color: COLORS.red, width: 1, dash: [3, 3] });
        ch.hline(0.5, { color: COLORS.grey, width: 1, dash: [3, 3] });
        ch.line(xs, lp.rows.map((r) => r.approxPost), { color: COLORS.blue, width: 1.5, dash: [6, 4], alpha: 0.7 });
        ch.line(xs, lp.rows.map((r) => r.post0), { color: COLORS.blue, width: 2.6 });
        ch.line(xs, lp.rows.map((r) => r.p), { color: COLORS.red, width: 2.4 });
        ch.legend([
            { label: 'P(H₀ | data), exact', color: COLORS.blue },
            { label: 'P(H₀ | data), Laplace approx.', color: COLORS.blue, dash: [6, 4] },
            { label: 'two-sided p-value', color: COLORS.red },
            { label: 'α = 0.05', color: COLORS.red, dash: [3, 3], width: 1 }
        ], 'tl');
    }

    // =========================================================================
    // 14. INITIALIZATION & EVENTS
    // =========================================================================

    function bindRange(id, valId, digits, cb) {
        const el = $(id);
        el.addEventListener('input', () => { if (valId) $(valId).textContent = (+el.value).toFixed(digits); if (cb) cb(); });
    }

    function init() {
        // Counterexamples
        cxResample();
        cxConfig();
        $('cx-select').addEventListener('change', () => { cxConfig(); cxUpdate(); });
        $('cx-param').addEventListener('input', cxUpdate);
        $('cx-eps').addEventListener('input', cxUpdate);
        $('cx-N').addEventListener('change', cxUpdate);
        $('cx-resample').addEventListener('click', () => { cxResample(); cxUpdate(); });
        cxUpdate();

        // LLN
        $('lln-dist').addEventListener('change', () => {
            const d = DISTS[$('lln-dist').value];
            $('lln-eps').value = d.epsDefault; $('lln-eps-val').textContent = d.epsDefault.toFixed(3);
            llnRun();
        });
        bindRange('lln-n', 'lln-n-val', 0);
        bindRange('lln-m', 'lln-m-val', 0);
        bindRange('lln-eps', 'lln-eps-val', 3);
        ['lln-n', 'lln-m', 'lln-eps'].forEach((id) => $(id).addEventListener('change', llnRun));
        $('lln-run').addEventListener('click', llnRun);

        // CLT
        bindRange('clt-n', 'clt-n-val', 0);
        bindRange('clt-m', 'clt-m-val', 0);
        ['clt-n', 'clt-m', 'clt-dist'].forEach((id) => $(id).addEventListener('change', cltRun));
        $('clt-run').addEventListener('click', cltRun);
        document.querySelectorAll('.clt-preset').forEach((b) => b.addEventListener('click', () => {
            $('clt-n').value = b.dataset.n; $('clt-n-val').textContent = b.dataset.n; cltRun();
        }));

        // Dependence
        depConfig();
        $('dep-model').addEventListener('change', () => { depConfig(); depRun(); });
        bindRange('dep-param', 'dep-param-val', 2);
        bindRange('dep-n', 'dep-n-val', 0);
        bindRange('dep-m', 'dep-m-val', 0);
        ['dep-param', 'dep-n', 'dep-m'].forEach((id) => $(id).addEventListener('change', depRun));
        $('dep-run').addEventListener('click', depRun);

        // Sample size
        ['ss-sigma', 'ss-margin', 'ss-conf'].forEach((id) => { $(id).addEventListener('input', ssUpdate); $(id).addEventListener('change', ssUpdate); });
        ssUpdate();

        // Diagnostic
        $('dx-preset').addEventListener('change', () => { dxApplyPreset(); dxUpdate(); });
        ['dx-prev', 'dx-sens', 'dx-spec'].forEach((id) => $(id).addEventListener('input', () => { $('dx-preset').value = 'custom'; dxUpdate(); }));
        $('dx-seq').addEventListener('input', dxUpdate);
        dxApplyPreset();
        dxUpdate();

        // Beta-Binomial
        bbFromInputs();
        $('bb-prior').addEventListener('change', bbUpdate);
        ['bb-a', 'bb-b', 'bb-thr'].forEach((id) => $(id).addEventListener('input', bbUpdate));
        ['bb-n', 'bb-k'].forEach((id) => $(id).addEventListener('change', () => { bbStop(); bbFromInputs(); bbUpdate(); }));
        $('bb-true').addEventListener('input', () => { $('bb-true-val').textContent = (+$('bb-true').value).toFixed(2); bbDraw(); });
        $('bb-target').addEventListener('input', () => { $('bb-target-val').textContent = $('bb-target').value; });
        $('bb-stream').addEventListener('click', bbStream);
        $('bb-step').addEventListener('click', bbStep);
        $('bb-reset').addEventListener('click', bbReset);
        bbUpdate();

        // Normal-Normal
        ['nn-mu0', 'nn-tau0', 'nn-sigma', 'nn-n', 'nn-xbar'].forEach((id) => $(id).addEventListener('input', nnUpdate));
        nnUpdate();

        // Lindley
        ['lp-z', 'lp-a', 'lp-pi0'].forEach((id) => $(id).addEventListener('input', lpUpdate));
        lpUpdate();

        // Simulations
        llnRun();
        cltRun();
        depRun();

        // Responsive redraw
        let resizeTimer = null, lastW = window.innerWidth;
        window.addEventListener('resize', () => {
            if (window.innerWidth === lastW) return;
            lastW = window.innerWidth;
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(() => { cxDraw(); llnDraw(); cltDraw(); depDraw(); dxDraw(); bbDraw(); nnDraw(); lpDraw(); }, 150);
        });
    }

    // Expose numerical core for verification in the console / tests
    window.HW8 = { betaInc, betaExact, fullSummary, logGamma, gammaP, gammaQ, normCdf, normInv, binomialExact, gammaExact, depVarS, lindleyAt, gridPosterior, summarize, DISTS, makeRng };

    if (document.readyState === 'loading') window.addEventListener('DOMContentLoaded', init);
    else init();

})();
