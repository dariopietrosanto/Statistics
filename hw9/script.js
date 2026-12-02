/**
 * Homework 9: Correlation, Linear Regression & Independence
 * Author: Dario Pietrosanto (Matricola: 2055042)
 * Master's Degree Course in Applied Statistics & Cybersecurity
 *
 * Modules:
 *  1. Numerical core: xoshiro128** PRNG, Box-Muller Normal sampler, Lanczos log-Gamma,
 *     regularized incomplete gamma and beta functions, Normal CDF and quantile.
 *  2. Formatting and DOM helpers.
 *  3. HiDPI canvas plotting library with inverse coordinate maps for pointer editing.
 *  4. Statistical helpers: Student-t p-values and quantiles, ranks, distance correlation
 *     with permutation test, chi-square test on binned tables.
 *  5. Laboratory A: correlation explorer (standardized scatter, vector geometry, sampling law of r).
 *  6. Regression engine (both regression lines, geometric-mean verification, inference) and data parser.
 *  7. Laboratory B: regression on any dataset with point editing.
 *  8. Laboratory C: least-squares loss surface and gradient descent.
 *  9. Laboratory D: uncorrelated versus independent.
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
        const XI = (px) => xa.min + (px - L) / (R - L) * (xa.max - xa.min);
        const YI = (py) => ya.min + (B - py) / (B - T) * (ya.max - ya.min);
        const fontSize = w < 420 ? 10 : 11;

        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, w, h);
        ctx.font = fontSize + 'px "Segoe UI", Tahoma, sans-serif';
        ctx.lineJoin = 'round';

        if (!opt.bare) {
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
        }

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
            ctx, w, h, L, R, T, B, X, Y, XI, YI,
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
    // 4. STATISTICAL HELPERS
    // =========================================================================

    /** Two-sided p-value of Student's t with df degrees of freedom: I_{df/(df+t^2)}(df/2, 1/2) */
    function tPValue(t, df) {
        if (!(df > 0) || Number.isNaN(t)) return NaN;
        if (!Number.isFinite(t)) return 0;
        return betaInc(df / (df + t * t), df / 2, 0.5);
    }

    /** Quantile of Student's t for p in (0.5, 1) by inversion of the incomplete beta function */
    function tQuantile(p, df) {
        const x = betaQuantile(2 * (1 - p), df / 2, 0.5);
        return Math.sqrt(df * (1 - x) / x);
    }

    function chiSqSf(x, df) { return gammaQ(df / 2, x / 2); }

    function moments(x, y) {
        const n = x.length;
        let mx = 0, my = 0;
        for (let i = 0; i < n; i++) { mx += x[i]; my += y[i]; }
        mx /= n; my /= n;
        let Sxx = 0, Syy = 0, Sxy = 0;
        for (let i = 0; i < n; i++) {
            const dx = x[i] - mx, dy = y[i] - my;
            Sxx += dx * dx; Syy += dy * dy; Sxy += dx * dy;
        }
        return { n, mx, my, Sxx, Syy, Sxy };
    }

    function pearson(x, y) {
        const m = moments(x, y);
        if (!(m.Sxx > 0) || !(m.Syy > 0)) return NaN;
        return Math.max(-1, Math.min(1, m.Sxy / Math.sqrt(m.Sxx * m.Syy)));
    }

    /** Ranks 1..n with average ranks for ties */
    function ranks(a) {
        const n = a.length;
        const idx = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[i] - a[j]);
        const r = new Float64Array(n);
        let i = 0;
        while (i < n) {
            let j = i;
            while (j + 1 < n && a[idx[j + 1]] === a[idx[i]]) j++;
            const avg = (i + j) / 2 + 1;
            for (let k = i; k <= j; k++) r[idx[k]] = avg;
            i = j + 1;
        }
        return r;
    }

    function shuffleInPlace(arr, rng) {
        for (let i = arr.length - 1; i > 0; i--) {
            const j = Math.floor(rng() * (i + 1));
            const t = arr[i]; arr[i] = arr[j]; arr[j] = t;
        }
    }

    /** Distance correlation (Szekely, Rizzo & Bakirov 2007) with a permutation test */
    function distanceCorrelation(x, y, B, rng) {
        const n = x.length;
        function centred(v) {
            const D = new Float64Array(n * n);
            const rowMean = new Float64Array(n);
            let grand = 0;
            for (let i = 0; i < n; i++) {
                let s = 0;
                for (let j = 0; j < n; j++) { const d = Math.abs(v[i] - v[j]); D[i * n + j] = d; s += d; }
                rowMean[i] = s / n; grand += s;
            }
            grand /= n * n;
            for (let i = 0; i < n; i++) {
                for (let j = 0; j < n; j++) D[i * n + j] += grand - rowMean[i] - rowMean[j];
            }
            return D;
        }
        const A = centred(x), Bm = centred(y);
        let sAB = 0, sAA = 0, sBB = 0;
        for (let k = 0; k < n * n; k++) { sAB += A[k] * Bm[k]; sAA += A[k] * A[k]; sBB += Bm[k] * Bm[k]; }
        const denom = Math.sqrt(sAA * sBB);
        const dcor = denom > 0 ? Math.sqrt(Math.max(0, sAB) / denom) : NaN;
        let exceed = 0;
        if (B > 0 && denom > 0) {
            const perm = Int32Array.from({ length: n }, (_, i) => i);
            const thr = sAB - 1e-10 * Math.abs(sAB);
            for (let b = 0; b < B; b++) {
                shuffleInPlace(perm, rng);
                let s = 0;
                for (let i = 0; i < n; i++) {
                    const ra = i * n, rb = perm[i] * n;
                    for (let j = 0; j < n; j++) s += A[ra + j] * Bm[rb + perm[j]];
                }
                if (s >= thr) exceed++;
            }
        }
        return { dcor, p: B > 0 && denom > 0 ? (1 + exceed) / (B + 1) : NaN };
    }

    /** Category codes: distinct values when there are few of them, otherwise k equal-frequency bins */
    function binCodes(v, k) {
        const n = v.length;
        const uniq = Array.from(new Set(Array.from(v))).sort((a, b) => a - b);
        const codes = new Int32Array(n);
        if (uniq.length <= 6) {
            const map = new Map(uniq.map((u, i) => [u, i]));
            for (let i = 0; i < n; i++) codes[i] = map.get(v[i]);
            return { codes, levels: uniq.length, byValue: true };
        }
        const idx = Array.from({ length: n }, (_, i) => i).sort((i, j) => v[i] - v[j]);
        for (let r = 0; r < n; r++) codes[idx[r]] = Math.min(k - 1, Math.floor(r * k / n));
        return { codes, levels: k, byValue: false };
    }

    function chiSqIndependence(x, y, k) {
        const bx = binCodes(x, k), by = binCodes(y, k);
        const R = bx.levels, C = by.levels, n = x.length;
        const O = Array.from({ length: R }, () => new Float64Array(C));
        for (let i = 0; i < n; i++) O[bx.codes[i]][by.codes[i]]++;
        const rs = O.map((row) => row.reduce((s, v) => s + v, 0));
        const cs = new Float64Array(C);
        for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) cs[j] += O[i][j];
        let stat = 0, minE = Infinity;
        for (let i = 0; i < R; i++) {
            for (let j = 0; j < C; j++) {
                const E = rs[i] * cs[j] / n;
                if (E > 0) { stat += (O[i][j] - E) * (O[i][j] - E) / E; minE = Math.min(minE, E); }
            }
        }
        const df = (R - 1) * (C - 1);
        return { stat, df, p: df > 0 ? chiSqSf(stat, df) : NaN, R, C, minE };
    }

    function fg(v, p) {
        if (p === undefined) p = 6;
        if (v === Infinity) return '∞';
        if (v === -Infinity) return '−∞';
        if (!Number.isFinite(v)) return 'n/a';
        if (v === 0) return '0';
        const a = Math.abs(v);
        let s;
        if (a >= 1e6 || a < 1e-4) s = v.toExponential(Math.max(0, p - 1)).replace(/\.?0+e/, 'e');
        else s = String(Number(v.toPrecision(p)));
        return s.replace('-', '−');
    }

    function fe(v) {
        if (!Number.isFinite(v)) return 'n/a';
        if (v === 0) return '0 (exact)';
        return v.toExponential(2).replace('-', '−').replace('e+', 'e');
    }

    function fpv(p) {
        if (!Number.isFinite(p)) return 'n/a';
        if (p < 1e-4) return p === 0 ? '< 1e−300' : p.toExponential(2).replace('-', '−');
        return p.toFixed(4);
    }

    function signChar(v) { return v > 0 ? '+' : (v < 0 ? '−' : '0'); }

    function metricCard(label, val, sub, color) {
        return '<div class="metric-card" style="border-top:3px solid ' + (color || '#2c3e50') + ';"><div class="metric-label">' + label +
            '</div><div class="metric-val">' + val + '</div>' + (sub ? '<small>' + sub + '</small>' : '') + '</div>';
    }

    function verdictBox(title, text, ok) {
        return '<div class="verdict ' + (ok ? 'yes' : 'no') + '"><span class="v-mode">' + title + '</span>' + text + '</div>';
    }

    function histogram(vals, lo, hi, bins) {
        const counts = new Float64Array(bins);
        const w = (hi - lo) / bins;
        let used = 0;
        for (const v of vals) {
            const k = Math.floor((v - lo) / w);
            if (k >= 0 && k < bins) { counts[k]++; used++; }
            else if (v === hi) { counts[bins - 1]++; used++; }
        }
        return { counts, w, used };
    }

    function quantileSorted(sorted, q) {
        if (!sorted.length) return NaN;
        const pos = (sorted.length - 1) * q, i = Math.floor(pos), f = pos - i;
        return i + 1 < sorted.length ? sorted[i] * (1 - f) + sorted[i + 1] * f : sorted[i];
    }

    // =========================================================================
    // 5. LABORATORY A: CORRELATION EXPLORER
    // =========================================================================

    const CE = { seed: freshSeed(), data: null };

    function ceDrawZ(rng, nrm, marg) {
        if (marg === 'unif') return (rng() - 0.5) * Math.sqrt(12);
        if (marg === 'exp') { let u = rng(); while (u === 0) u = rng(); return -Math.log(u) - 1; }
        return nrm();
    }

    function ceSample(rho, n, marg, rng, nrm, xs, ys) {
        const c = Math.sqrt(Math.max(0, 1 - rho * rho));
        for (let i = 0; i < n; i++) {
            const z1 = ceDrawZ(rng, nrm, marg), z2 = ceDrawZ(rng, nrm, marg);
            xs[i] = z1; ys[i] = rho * z1 + c * z2;
        }
    }

    function ceGenerate() {
        const rho = +$('ce-rho').value, n = +$('ce-n').value, marg = $('ce-marg').value;
        const rng = makeRng(CE.seed), nrm = makeNormal(rng);
        const x = new Float64Array(n), y = new Float64Array(n);
        ceSample(rho, n, marg, rng, nrm, x, y);
        const rClean = pearson(x, y);
        let xs = Array.from(x), ys = Array.from(y);
        const outlier = $('ce-outlier').checked;
        if (outlier) {
            const m = moments(x, y);
            const sx = Math.sqrt(m.Sxx / (n - 1)), sy = Math.sqrt(m.Syy / (n - 1));
            const s = rho >= 0 ? 1 : -1;
            xs.push(m.mx + 4 * sx); ys.push(m.my - 4 * s * sy);
        }
        const m = moments(xs, ys);
        const N = xs.length;
        const sx = Math.sqrt(m.Sxx / (N - 1)), sy = Math.sqrt(m.Syy / (N - 1));
        const zx = xs.map((v) => (v - m.mx) / sx), zy = ys.map((v) => (v - m.my) / sy);
        let pos = 0, neg = 0, conc = 0;
        for (let i = 0; i < N; i++) {
            const p = zx[i] * zy[i];
            if (p > 0) { pos += p; conc++; } else neg += p;
        }
        const r = Math.max(-1, Math.min(1, m.Sxy / Math.sqrt(m.Sxx * m.Syy)));
        CE.data = { rho, n, N, marg, outlier, zx, zy, r, rClean, pos, neg, conc, sxy: m.Sxy / (N - 1) };

        // Sampling distribution of r (no outlier)
        const M = 2000;
        const rng2 = makeRng(CE.seed ^ 0x5bd1e995), nrm2 = makeNormal(rng2);
        const rs = [];
        for (let k = 0; k < M; k++) {
            ceSample(rho, n, marg, rng2, nrm2, x, y);
            const rv = pearson(x, y);
            if (Number.isFinite(rv)) rs.push(rv);
        }
        rs.sort((a, b) => a - b);
        CE.samp = { rs, M };
    }

    function ceUpdate() {
        ceGenerate();
        ceRender();
    }

    function ceRender() {
        const d = CE.data;
        if (!d) return;
        const theta = Math.acos(d.r) * 180 / Math.PI;
        let html = '';
        html += metricCard('Sample r', fx(d.r, 4), d.outlier ? 'without outlier: ' + fx(d.rClean, 4) : 'population ρ = ' + fx(d.rho, 2), '#2980b9');
        html += metricCard('Σ positive z_x z_y', fx(d.pos, 2), d.conc + ' concordant of ' + d.N, '#27ae60');
        html += metricCard('Σ negative z_x z_y', fx(d.neg, 2), (d.N - d.conc) + ' discordant', '#c0392b');
        html += metricCard('r = Σ z_x z_y / (n − 1)', fx((d.pos + d.neg) / (d.N - 1), 4), '(' + fx(d.pos, 2) + ' ' + (d.neg < 0 ? '− ' : '+ ') + fx(Math.abs(d.neg), 2) + ') / ' + (d.N - 1), '#2c3e50');
        html += metricCard('Angle θ = arccos r', fx(theta, 2) + '°', 'between centred data vectors', '#8e44ad');
        html += metricCard('R² = r²', fx(d.r * d.r, 4), 'variance explained by either line', '#e67e22');
        $('ce-metrics').innerHTML = html;
        ceDrawScatter();
        ceDrawVector();
        ceDrawSampling();
        ceInterp();
    }

    function ceDrawScatter() {
        const d = CE.data;
        let lim = 3.5;
        for (let i = 0; i < d.N; i++) lim = Math.max(lim, Math.abs(d.zx[i]) * 1.06, Math.abs(d.zy[i]) * 1.06);
        lim = Math.min(Math.ceil(lim * 2) / 2, 12);
        const ch = createChart($('ce-scatter'), { x: { min: -lim, max: lim, label: 'z_x = (x − x̄)/s_x' }, y: { min: -lim, max: lim, label: 'z_y = (y − ȳ)/s_y' } });
        ch.rect(0, lim, 0, lim, { color: COLORS.green, alpha: 0.07 });
        ch.rect(-lim, 0, -lim, 0, { color: COLORS.green, alpha: 0.07 });
        ch.rect(-lim, 0, 0, lim, { color: COLORS.red, alpha: 0.07 });
        ch.rect(0, lim, -lim, 0, { color: COLORS.red, alpha: 0.07 });
        ch.hline(0, { color: COLORS.axis, width: 1 });
        ch.vline(0, { color: COLORS.axis, width: 1 });
        ch.segment(-lim, -lim, lim, lim, { color: COLORS.grey, width: 1.2, dash: [5, 4] });
        const pxs = [], pys = [], nxs = [], nys = [];
        for (let i = 0; i < d.N; i++) {
            if (d.zx[i] * d.zy[i] > 0) { pxs.push(d.zx[i]); pys.push(d.zy[i]); } else { nxs.push(d.zx[i]); nys.push(d.zy[i]); }
        }
        const rad = d.N > 200 ? 2.4 : 3.2;
        ch.points(pxs, pys, { color: COLORS.green, r: rad, alpha: 0.8 });
        ch.points(nxs, nys, { color: COLORS.red, r: rad, alpha: 0.8 });
        if (d.outlier) {
            const i = d.N - 1;
            ch.ctx.save(); ch.ctx.strokeStyle = COLORS.ink; ch.ctx.lineWidth = 1.5;
            ch.ctx.beginPath(); ch.ctx.arc(ch.X(d.zx[i]), ch.Y(d.zy[i]), 7, 0, 2 * Math.PI); ch.ctx.stroke(); ch.ctx.restore();
        }
        const items = [];
        if ($('ce-lines').checked) {
            ch.segment(-lim, -d.r * lim, lim, d.r * lim, { color: COLORS.blue, width: 2.2 });
            ch.segment(-d.r * lim, -lim, d.r * lim, lim, { color: COLORS.orange, width: 2.2 });
            items.push({ label: 'Y on X: z_y = r z_x', color: COLORS.blue });
            items.push({ label: 'X on Y: z_x = r z_y', color: COLORS.orange });
        }
        items.push({ label: 'diagonal', color: COLORS.grey, dash: [5, 4], width: 1.2 });
        if (ch.w >= 480) ch.legend(items, d.r >= 0 ? 'tl' : 'tr');
    }

    function ceDrawVector() {
        const d = CE.data, cv = $('ce-vector');
        const ratio = parseFloat(cv.dataset.ratio) || 0.82;
        const cssW = Math.max(260, Math.floor(cv.clientWidth || 520));
        const cssH = Math.max(230, Math.round(cssW * ratio));
        const m = { l: 12, r: 12, t: 12, b: 12 };
        const pw = cssW - m.l - m.r, ph = cssH - m.t - m.b;
        const xmin = -1.3, xmax = 1.3;
        const ySpan = (xmax - xmin) * ph / pw;
        const ymin = -0.32 * ySpan, ymax = ymin + ySpan;
        const ch = createChart(cv, { bare: true, margin: m, x: { min: xmin, max: xmax }, y: { min: ymin, max: ymax } });
        const ctx = ch.ctx, X = ch.X, Y = ch.Y;
        const th = Math.acos(d.r);
        // unit circle
        ctx.save();
        ctx.strokeStyle = '#d5dbdb'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.arc(X(0), Y(0), X(1) - X(0), 0, 2 * Math.PI); ctx.stroke();
        ctx.setLineDash([]);
        ctx.strokeStyle = COLORS.light;
        ctx.beginPath(); ctx.moveTo(X(xmin), Y(0)); ctx.lineTo(X(xmax), Y(0)); ctx.stroke();
        ctx.restore();
        function arrow(x1, y1, color, label, lx, ly, align) {
            ctx.save();
            ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2.6;
            ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(x1), Y(y1)); ctx.stroke();
            const ang = Math.atan2(Y(y1) - Y(0), X(x1) - X(0));
            ctx.beginPath();
            ctx.moveTo(X(x1), Y(y1));
            ctx.lineTo(X(x1) - 11 * Math.cos(ang - 0.35), Y(y1) - 11 * Math.sin(ang - 0.35));
            ctx.lineTo(X(x1) - 11 * Math.cos(ang + 0.35), Y(y1) - 11 * Math.sin(ang + 0.35));
            ctx.closePath(); ctx.fill();
            ctx.font = 'bold 12px "Segoe UI", Tahoma, sans-serif';
            ctx.textAlign = align || 'left'; ctx.textBaseline = 'middle';
            ctx.fillText(label, X(lx), Y(ly));
            ctx.restore();
        }
        const ux = Math.cos(th), uy = Math.sin(th);
        // projection
        ctx.save();
        ctx.strokeStyle = COLORS.grey; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(X(ux), Y(uy)); ctx.lineTo(X(ux), Y(0)); ctx.stroke();
        ctx.setLineDash([]);
        ctx.strokeStyle = COLORS.green; ctx.lineWidth = 5; ctx.globalAlpha = 0.85;
        ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(ux), Y(0)); ctx.stroke();
        ctx.restore();
        arrow(1, 0, COLORS.blue, 'x̃ / ‖x̃‖', 1.02, -0.15, 'right');
        const lab = uy > 0.25 ? [ux * 1.08, uy * 1.08 + 0.04] : [ux * 1.08, uy + 0.12];
        arrow(ux, uy, COLORS.orange, 'ỹ / ‖ỹ‖', lab[0], lab[1], ux >= 0 ? 'left' : 'right');
        // angle arc
        ctx.save();
        ctx.strokeStyle = COLORS.purple; ctx.lineWidth = 1.6;
        const rad = (X(1) - X(0)) * 0.22;
        ctx.beginPath(); ctx.arc(X(0), Y(0), rad, -th, 0); ctx.stroke();
        ctx.fillStyle = COLORS.purple; ctx.font = 'bold 12px "Segoe UI", Tahoma, sans-serif';
        ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
        const ma = th / 2;
        ctx.fillText('θ = ' + (th * 180 / Math.PI).toFixed(1) + '°', X(0) + (rad + 6) * Math.cos(ma), Y(0) - (rad + 6) * Math.sin(ma));
        ctx.restore();
        ch.note('green segment: projection of length r = cos θ = ' + fx(d.r, 3), { x: ch.L + 6, y: ch.B - 22, color: COLORS.green, bold: true });
        ch.note('in data units: ⟨x̃, ỹ⟩ / ‖x̃‖² = b_yx, the regression slope', { x: ch.L + 6, y: ch.T + 4, color: COLORS.grey });
    }

    function ceDrawSampling() {
        const d = CE.data, s = CE.samp, cv = $('ce-samp');
        const rs = s.rs;
        let lo = rs[0], hi = rs[rs.length - 1];
        if (!(hi - lo > 1e-9)) {
            const ch = createChart(cv, { x: { min: -1, max: 1, label: 'r' }, y: { min: 0, max: 1, label: 'density' } });
            ch.note('All replications give r = ' + fx(lo, 4) + ': the relation is exactly linear (|ρ| = 1).', { color: COLORS.ink, bold: true });
            $('ce-samp-metrics').innerHTML = '';
            return;
        }
        const pad = 0.08 * (hi - lo);
        lo = Math.max(-1, lo - pad); hi = Math.min(1, hi + pad);
        const bins = 50;
        const h = histogram(rs, lo, hi, bins);
        const dens = Array.from(h.counts, (c) => c / (rs.length * h.w));
        const n = d.n;
        const fisherOk = n >= 4 && Math.abs(d.rho) < 1;
        const xs = [], fs = [];
        let fmax = 0;
        if (fisherOk) {
            const mu = Math.atanh(d.rho), sq = Math.sqrt(n - 3);
            for (let i = 0; i <= 300; i++) {
                const r = lo + (hi - lo) * i / 300;
                const f = Math.abs(r) < 1 ? normPdf((Math.atanh(r) - mu) * sq) * sq / (1 - r * r) : 0;
                xs.push(r); fs.push(f); fmax = Math.max(fmax, f);
            }
        }
        const ymax = Math.max(fmax, Math.max(...dens)) * 1.15;
        const ch = createChart(cv, { x: { min: lo, max: hi, label: 'sample correlation r' }, y: { min: 0, max: ymax, label: 'density' } });
        for (let k = 0; k < bins; k++) {
            if (dens[k] > 0) ch.rect(lo + k * h.w, lo + (k + 1) * h.w, 0, dens[k], { color: '#aed6f1', alpha: 1, stroke: '#5dade2' });
        }
        if (fisherOk) ch.line(xs, fs, { color: COLORS.ink, width: 2 });
        ch.vline(d.rho, { color: COLORS.green, width: 2 });
        ch.vline(d.r, { color: COLORS.red, width: 1.6, dash: [5, 3] });
        if (ch.w >= 480) ch.legend([
            { label: 'simulated r', kind: 'box', color: '#5dade2' },
            { label: 'Fisher z approximation', color: COLORS.ink },
            { label: 'ρ', color: COLORS.green },
            { label: 'r of the sample above', color: COLORS.red, dash: [5, 3] }
        ], d.rho > (lo + hi) / 2 ? 'tl' : 'tr');

        let mean = 0;
        for (const v of rs) mean += v;
        mean /= rs.length;
        let ss = 0;
        for (const v of rs) ss += (v - mean) * (v - mean);
        const sd = Math.sqrt(ss / (rs.length - 1));
        const op = d.rho * (1 - (1 - d.rho * d.rho) / (2 * n));
        const q1 = quantileSorted(rs, 0.025), q2 = quantileSorted(rs, 0.975);
        const f1 = fisherOk ? Math.tanh(Math.atanh(d.rho) - 1.959964 / Math.sqrt(n - 3)) : NaN;
        const f2 = fisherOk ? Math.tanh(Math.atanh(d.rho) + 1.959964 / Math.sqrt(n - 3)) : NaN;
        let html = '';
        html += metricCard('Mean of r', fx(mean, 4), 'ρ = ' + fx(d.rho, 2) + '; Olkin–Pratt: ' + fx(op, 4), '#2980b9');
        html += metricCard('sd of r', fx(sd, 4), 'asymptotic (1 − ρ²)/√n = ' + fx((1 - d.rho * d.rho) / Math.sqrt(n), 4), '#8e44ad');
        html += metricCard('Central 95% of r', '[' + fx(q1, 3) + ', ' + fx(q2, 3) + ']', 'Fisher: [' + fx(f1, 3) + ', ' + fx(f2, 3) + ']', '#27ae60');
        html += metricCard('Replications', fint(rs.length), 'n = ' + n + ' each, ' + ($('ce-marg').selectedOptions[0].text), '#7f8c8d');
        $('ce-samp-metrics').innerHTML = html;
        CE.sampStats = { mean, sd, q1, q2 };
    }

    function ceInterp() {
        const d = CE.data;
        const theta = Math.acos(d.r) * 180 / Math.PI;
        let t = '<strong>Reading the sample.</strong> The ' + d.N + ' standardized points contribute ' + fx(d.pos, 2) + ' from concordant pairs and ' + fx(d.neg, 2) +
            ' from discordant pairs, so r = ' + fx(d.r, 4) + '. The centred data vectors form an angle of ' + fx(theta, 1) + '°' +
            (Math.abs(d.r) > 0.999 ? ', i.e. they are essentially parallel: the points lie on a line.' : (Math.abs(d.r) < 0.1 ? ', close to orthogonal: almost no linear association.' : '.'));
        if ($('ce-lines').checked) {
            t += ' In standardized units both regression lines have slope controlled by r alone: the Y-on-X line has slope r = ' + fx(d.r, 3) +
                ' and the X-on-Y line, drawn in the same axes, has slope 1/r' + (Math.abs(d.r) > 1e-9 ? ' = ' + fx(1 / d.r, 3) : ' (vertical)') +
                '; they are mirror images in the diagonal and coincide only when |r| = 1.';
        }
        if (d.outlier) {
            t += ' <strong>Outlier effect:</strong> a single point placed 4 standard deviations from the centre, against the trend, moves r from ' + fx(d.rClean, 4) + ' to ' + fx(d.r, 4) +
                ' (' + (d.N <= 30 ? 'a dramatic change with so few points' : 'its influence decreases as n grows') + ').';
        }
        if (CE.sampStats) {
            t += ' <strong>Sampling variability:</strong> across 2,000 samples of size ' + d.n + ', r has standard deviation ' + fx(CE.sampStats.sd, 3) +
                '; the distribution is skewed toward zero when |ρ| is large, which is why confidence intervals for ρ are built on Fisher\'s z scale.';
        }
        $('ce-interp').innerHTML = t;
    }

    // =========================================================================
    // 6. REGRESSION ENGINE AND DATA INPUT
    // =========================================================================

    function nearlyConstant(S, v) {
        let maxAbs = 0;
        for (let i = 0; i < v.length; i++) maxAbs = Math.max(maxAbs, Math.abs(v[i]));
        if (maxAbs === 0) return true;
        return S <= v.length * Math.pow(maxAbs * 1e-13, 2);
    }

    /** Complete least-squares analysis of a bivariate dataset (both regression lines) */
    function fitAll(x, y) {
        const n = x.length;
        const f = { n, hasYX: false, hasXY: false, hasR: false, inf: null };
        if (n < 2) { f.msg = 'At least two points are required.'; return f; }
        const m = moments(x, y);
        Object.assign(f, m);
        let Sx = 0, Sy = 0, Sx2 = 0, Sy2 = 0, Sxyr = 0;
        for (let i = 0; i < n; i++) { Sx += x[i]; Sy += y[i]; Sx2 += x[i] * x[i]; Sy2 += y[i] * y[i]; Sxyr += x[i] * y[i]; }
        f.raw = { Sx, Sy, Sx2, Sy2, Sxy: Sxyr };
        f.sx = Math.sqrt(m.Sxx / (n - 1)); f.sy = Math.sqrt(m.Syy / (n - 1)); f.sxy = m.Sxy / (n - 1);
        f.degX = nearlyConstant(m.Sxx, x);
        f.degY = nearlyConstant(m.Syy, y);
        if (f.degX && f.degY) { f.msg = 'All points coincide: no line is determined.'; return f; }
        if (!f.degX) {
            f.hasYX = true;
            f.byx = m.Sxy / m.Sxx; f.ayx = m.my - f.byx * m.mx;
            const det = n * Sx2 - Sx * Sx;
            f.cramer = { det, bnum: n * Sxyr - Sx * Sy, anum: Sx2 * Sy - Sx * Sxyr };
            f.cramer.b = f.cramer.bnum / det; f.cramer.a = f.cramer.anum / det;
            f.yhat = new Float64Array(n); f.e = new Float64Array(n);
            let SSE = 0, SSR = 0, se = 0, sxe = 0;
            for (let i = 0; i < n; i++) {
                f.yhat[i] = f.ayx + f.byx * x[i];
                f.e[i] = y[i] - f.yhat[i];
                SSE += f.e[i] * f.e[i]; SSR += (f.yhat[i] - m.my) * (f.yhat[i] - m.my);
                se += f.e[i]; sxe += x[i] * f.e[i];
            }
            f.SSE = SSE; f.SSR = SSR; f.sumE = se; f.sumXE = sxe;
        }
        if (!f.degY) {
            f.hasXY = true;
            f.bxy = m.Sxy / m.Syy; f.axy = m.mx - f.bxy * m.my;
            f.xhat = new Float64Array(n); f.ex = new Float64Array(n);
            let SSEx = 0;
            for (let i = 0; i < n; i++) { f.xhat[i] = f.axy + f.bxy * y[i]; f.ex[i] = x[i] - f.xhat[i]; SSEx += f.ex[i] * f.ex[i]; }
            f.SSEx = SSEx;
        }
        if (f.degX) f.msg = 'All x values are equal (S_xx = 0): the slope of Y on X is not identifiable and r is undefined. Only the line of X on Y (x = x̄) exists.';
        if (f.degY) f.msg = 'All y values are equal (S_yy = 0): the line of Y on X is horizontal (b_yx = 0), the line of X on Y and r are undefined.';
        if (f.hasYX && f.hasXY) {
            f.hasR = true;
            f.r = Math.max(-1, Math.min(1, m.Sxy / Math.sqrt(m.Sxx * m.Syy)));
            f.r2 = f.r * f.r;
            f.prod = f.byx * f.bxy;
            f.prodDisc = Math.abs(f.prod - f.r2);
            f.gm = Math.sign(f.byx) * Math.sqrt(f.prod);
            f.gmDisc = Math.abs(f.r - f.gm);
            f.signOK = Math.sign(f.byx) === Math.sign(f.bxy) && Math.sign(f.bxy) === Math.sign(f.r);
            f.verified = f.signOK && f.gmDisc <= 1e-12 * Math.max(1, Math.abs(f.r)) && f.prodDisc <= 1e-12 * Math.max(1, f.r2);
            f.am = (Math.abs(f.byx) + Math.abs(f.bxy)) / 2;
            f.R2 = f.SSR / m.Syy;
            if (f.r !== 0) {
                f.tanTheta = (1 - f.r2) / Math.abs(f.r) * f.sx * f.sy / (f.sx * f.sx + f.sy * f.sy);
                const m1 = f.byx, m2 = 1 / f.bxy;
                f.tanTheta2 = Math.abs((m2 - m1) / (1 + m1 * m2));
                f.theta = Math.atan(f.tanTheta) * 180 / Math.PI;
                f.rmaSlope = Math.sign(f.r) * f.sy / f.sx;
                f.rmaInt = m.my - f.rmaSlope * m.mx;
            } else {
                f.tanTheta = Infinity; f.tanTheta2 = Infinity; f.theta = 90;
            }
        }
        // Inference
        if (f.hasR && n >= 3) {
            const df = n - 2;
            const inf = { df, tq: tQuantile(0.975, df) };
            const perfect = f.hasR ? (1 - f.r2) <= 1e-15 : f.SSE <= 1e-28 * Math.max(1, m.Syy);
            inf.perfect = perfect;
            inf.s2 = f.SSE / df; inf.se = Math.sqrt(inf.s2);
            inf.seB = Math.sqrt(inf.s2 / m.Sxx);
            inf.seA = Math.sqrt(inf.s2 * (1 / n + m.mx * m.mx / m.Sxx));
            if (f.hasR) {
                inf.t = perfect ? (f.r > 0 ? Infinity : -Infinity) : f.r * Math.sqrt(df / (1 - f.r2));
            } else {
                inf.t = 0;
            }
            inf.tB = perfect ? inf.t : f.byx / inf.seB;
            inf.tA = perfect ? (f.ayx === 0 ? NaN : Math.sign(f.ayx) * Infinity) : f.ayx / inf.seA;
            inf.p = tPValue(inf.t, df);
            inf.pA = tPValue(inf.tA, df);
            inf.ciB = [f.byx - inf.tq * inf.seB, f.byx + inf.tq * inf.seB];
            inf.ciA = [f.ayx - inf.tq * inf.seA, f.ayx + inf.tq * inf.seA];
            if (f.hasXY) {
                inf.s2x = f.SSEx / df;
                inf.seBx = Math.sqrt(inf.s2x / m.Syy);
                inf.seAx = Math.sqrt(inf.s2x * (1 / n + m.my * m.my / m.Syy));
                inf.tBx = perfect ? inf.t : f.bxy / inf.seBx;
                inf.tAx = perfect ? (f.axy === 0 ? NaN : Math.sign(f.axy) * Infinity) : f.axy / inf.seAx;
                inf.pAx = tPValue(inf.tAx, df);
                inf.ciBx = [f.bxy - inf.tq * inf.seBx, f.bxy + inf.tq * inf.seBx];
                inf.ciAx = [f.axy - inf.tq * inf.seAx, f.axy + inf.tq * inf.seAx];
            }
            if (f.hasR && n >= 4 && !perfect) {
                const z = Math.atanh(f.r), h = 1.959963984540054 / Math.sqrt(n - 3);
                inf.fisher = [Math.tanh(z - h), Math.tanh(z + h)];
                inf.fisherZ = z;
            }
            f.inf = inf;
        }
        return f;
    }

    const NUM_RE = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;
    const DEC_COMMA_RE = /^[-+]?(\d+,?\d*|,\d+)([eE][-+]?\d+)?$/;

    function parseNum(tok, allowComma) {
        let t = tok.trim();
        if (allowComma) t = t.replace(',', '.');
        if (!NUM_RE.test(t)) return NaN;
        return parseFloat(t);
    }

    /** Tolerant parser: comma, semicolon, tab or whitespace separators, decimal commas, header lines */
    function parseData(text) {
        const lines = String(text).split(/\r\n|\r|\n/);
        const x = [], y = [], rejected = [];
        let header = 0, firstContent = true;
        lines.forEach((raw, idx) => {
            const line = raw.trim();
            if (!line || line.charAt(0) === '#') return;
            let parts, allowComma = false;
            if (line.indexOf(';') >= 0) { parts = line.split(';'); allowComma = true; }
            else if (line.indexOf('\t') >= 0) { parts = line.split('\t'); allowComma = true; }
            else if (line.indexOf(',') >= 0) {
                const toks = line.split(/\s+/);
                if (toks.length === 2 && DEC_COMMA_RE.test(toks[0]) && DEC_COMMA_RE.test(toks[1]) && (toks[0].indexOf(',') >= 0 || toks[1].indexOf(',') >= 0)) {
                    parts = toks; allowComma = true;
                } else parts = line.split(',');
            } else parts = line.split(/\s+/);
            parts = parts.map((p) => p.trim()).filter((p, i) => p !== '' || i < 2);
            const a = parts.length >= 2 ? parseNum(parts[0], allowComma) : NaN;
            const b = parts.length >= 2 ? parseNum(parts[1], allowComma) : NaN;
            if (Number.isFinite(a) && Number.isFinite(b)) { x.push(a); y.push(b); }
            else if (firstContent && /[A-Za-z]/.test(line)) header++;
            else rejected.push(idx + 1);
            firstContent = false;
        });
        return { x, y, rejected, header };
    }

    const DATASETS = {
        worked: { x: [1, 2, 3, 4, 5], y: [2, 4, 5, 4, 5], note: 'The hand-computed example of Section 7: every value in the worksheet and in the verification table can be checked against the text.' },
        negative: { x: [1, 2, 3, 4, 5], y: [10, 8, 9, 5, 3], note: 'Both regression coefficients are negative, so r is the negative square root of their product.' },
        ans1: { x: [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], y: [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68], note: 'Anscombe I is the only member of the quartet for which the linear model is adequate: the residuals form a structureless band.' },
        ans2: { x: [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], y: [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74], note: 'Anscombe II lies exactly on a parabola: the residual plot is a clean inverted U. A high r does not mean that the relation is linear.' },
        ans3: { x: [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], y: [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73], note: 'Anscombe III is an exact line except for one outlier at x = 13, which tilts the fit and lowers r from 1 to 0.816. Drag that point onto the line through the other ten to see r jump to essentially 1.' },
        ans4: { x: [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], y: [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89], note: 'Anscombe IV: ten points share x = 8, so the slope is determined entirely by the single point at x = 19 (leverage h = 1). Delete it and S_xx becomes 0: the slope is no longer identifiable.' },
        load: { x: [50, 80, 110, 140, 170, 200, 230, 260, 290, 320, 350, 380, 410, 440, 470], y: [24.1, 26.8, 27.5, 31.9, 33.0, 36.2, 37.1, 41.8, 43.0, 46.9, 49.5, 52.8, 57.9, 61.2, 67.4], note: 'Synthetic data: latency grows with load and accelerates near saturation, visible as a U-shaped residual pattern despite a very high r.' },
        training: { x: [0, 1, 2, 2, 3, 4, 5, 6, 6, 8, 10, 12], y: [31.5, 27.0, 24.8, 29.1, 21.3, 19.6, 18.0, 14.2, 17.5, 12.1, 9.8, 8.7], note: 'Synthetic data: a strong negative association; b_yx is in percentage points per hour, b_xy in hours per percentage point, and their product is r².' }
    };

    // =========================================================================
    // 7. LABORATORY B: REGRESSION ON ANY DATASET
    // =========================================================================

    const RG = { x: [], y: [], fit: null, range: null, chart: null, drag: -1, frozen: false, rng: makeRng(freshSeed()), note: '' };

    function fmtData(v) { return String(Number(v.toPrecision(10))); }

    function rgWriteText() {
        const lines = ['x, y'];
        for (let i = 0; i < RG.x.length; i++) lines.push(fmtData(RG.x[i]) + ', ' + fmtData(RG.y[i]));
        $('rg-data').value = lines.join('\n');
    }

    function rgSetData(x, y, note, writeText) {
        RG.x = x.slice(); RG.y = y.slice(); RG.note = note || '';
        RG.range = null;
        if (writeText) rgWriteText();
        rgUpdate(true);
    }

    function rgLoadPreset() {
        const key = $('rg-preset').value;
        if (key === 'custom') return;
        const d = DATASETS[key];
        rgSetData(d.x, d.y, d.note, true);
        rgStatus(d.x.length + ' points loaded from the preset.', false);
    }

    function rgStatus(msg, err) {
        const el = $('rg-status');
        el.textContent = msg;
        el.className = 'status-line' + (err ? ' err' : '');
    }

    function rgFromText(text, origin) {
        const p = parseData(text);
        if (p.x.length === 0) { rgStatus('No valid (x, y) pairs found' + (origin ? ' in ' + origin : '') + '.', true); return; }
        $('rg-preset').value = 'custom';
        let msg = p.x.length + (p.x.length === 1 ? ' point' : ' points') + ' loaded' + (origin ? ' from ' + origin : '') + '.';
        if (p.header) msg += ' Header line skipped.';
        if (p.rejected.length) msg += ' Ignored ' + p.rejected.length + ' invalid line' + (p.rejected.length > 1 ? 's' : '') + ' (line ' + p.rejected.slice(0, 8).join(', ') + (p.rejected.length > 8 ? ', …' : '') + ').';
        rgSetData(p.x, p.y, '', false);
        rgStatus(msg, p.rejected.length > 0);
    }

    function rgGenerate() {
        const rho = +$('rg-gen-rho').value, n = +$('rg-gen-n').value;
        const sx = +$('rg-gen-sx').value, sy = +$('rg-gen-sy').value;
        const nrm = makeNormal(RG.rng);
        const c = Math.sqrt(1 - rho * rho);
        const x = [], y = [];
        for (let i = 0; i < n; i++) {
            const z1 = nrm(), z2 = nrm();
            x.push(Math.round((50 + sx * z1) * 100) / 100);
            y.push(Math.round((100 + sy * (rho * z1 + c * z2)) * 100) / 100);
        }
        $('rg-preset').value = 'custom';
        rgSetData(x, y, 'Bivariate Normal sample with ρ = ' + rho.toFixed(2) + ', μ = (50, 100), σ = (' + sx + ', ' + sy + '); population lines: Y on X slope ρσ_Y/σ_X = ' + fg(rho * sy / sx, 4) + ', X on Y slope ρσ_X/σ_Y = ' + fg(rho * sx / sy, 4) + '.', true);
        rgStatus(n + ' points generated.', false);
    }

    function rgComputeRange() {
        function rng1(v) {
            if (!v.length) return [0, 10];
            let lo = Infinity, hi = -Infinity;
            for (const t of v) { lo = Math.min(lo, t); hi = Math.max(hi, t); }
            if (hi - lo < 1e-12 * Math.max(1, Math.abs(hi))) { const pad = Math.max(1, Math.abs(lo) * 0.1); return [lo - pad, hi + pad]; }
            const pad = 0.1 * (hi - lo);
            return [lo - pad, hi + pad];
        }
        RG.range = { x: rng1(RG.x), y: rng1(RG.y) };
    }

    function rgUpdate(full) {
        RG.fit = fitAll(RG.x, RG.y);
        if (!RG.range || (!RG.frozen && full)) rgComputeRange();
        rgDrawPlot();
        rgDrawResid();
        rgTables();
        if (full) lsReset();
    }

    function rgDrawPlot() {
        const f = RG.fit, rx = RG.range.x, ry = RG.range.y;
        const ch = createChart($('rg-plot'), { x: { min: rx[0], max: rx[1], label: 'x' }, y: { min: ry[0], max: ry[1], label: 'y' } });
        RG.chart = ch;
        const items = [];
        if ($('rg-show-band').checked && f.inf && f.hasYX && !f.inf.perfect) {
            const xs = [], lo = [], hi = [];
            for (let i = 0; i <= 160; i++) {
                const xv = rx[0] + (rx[1] - rx[0]) * i / 160;
                const yv = f.ayx + f.byx * xv;
                const h = f.inf.tq * f.inf.se * Math.sqrt(1 / f.n + (xv - f.mx) * (xv - f.mx) / f.Sxx);
                xs.push(xv); lo.push(yv - h); hi.push(yv + h);
            }
            ch.band(xs, lo, hi, { color: COLORS.blue, alpha: 0.14 });
            items.push({ label: '95% band, mean response', kind: 'box', color: COLORS.blue, alpha: 0.25 });
        }
        if ($('rg-show-resid').checked && f.hasYX) {
            for (let i = 0; i < f.n; i++) ch.segment(RG.x[i], RG.y[i], RG.x[i], f.yhat[i], { color: COLORS.red, width: 1.2, alpha: 0.8 });
            items.push({ label: 'residuals e_i', color: COLORS.red, width: 1.2 });
        }
        if ($('rg-show-rma').checked && f.hasR && f.r !== 0) {
            ch.segment(rx[0], f.rmaInt + f.rmaSlope * rx[0], rx[1], f.rmaInt + f.rmaSlope * rx[1], { color: COLORS.green, width: 1.8, dash: [6, 4] });
            items.push({ label: 'reduced major axis', color: COLORS.green, dash: [6, 4] });
        }
        if ($('rg-show-yx').checked && f.hasYX) {
            ch.segment(rx[0], f.ayx + f.byx * rx[0], rx[1], f.ayx + f.byx * rx[1], { color: COLORS.blue, width: 2.4 });
            items.push({ label: 'Y on X', color: COLORS.blue, width: 2.4 });
        }
        if ($('rg-show-xy').checked && f.hasXY) {
            ch.segment(f.axy + f.bxy * ry[0], ry[0], f.axy + f.bxy * ry[1], ry[1], { color: COLORS.orange, width: 2.4 });
            items.push({ label: 'X on Y', color: COLORS.orange, width: 2.4 });
        }
        ch.points(RG.x, RG.y, { color: COLORS.ink, r: RG.x.length > 150 ? 2.6 : 4 });
        if (RG.drag >= 0 && RG.drag < RG.x.length) ch.points([RG.x[RG.drag]], [RG.y[RG.drag]], { color: COLORS.red, r: 6 });
        if (f.n >= 1) {
            const ctx = ch.ctx;
            ctx.save();
            ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(ch.X(f.mx), ch.Y(f.my), 7, 0, 2 * Math.PI); ctx.fill();
            ctx.fillStyle = '#000000'; ctx.beginPath(); ctx.arc(ch.X(f.mx), ch.Y(f.my), 4.5, 0, 2 * Math.PI); ctx.fill();
            ctx.restore();
            items.push({ label: 'centroid (x̄, ȳ)', kind: 'dot', color: '#000000' });
        }
        if (items.length) ch.legend(items, f.hasR && f.r < 0 ? 'tr' : 'tl');
        if (f.n < 2) ch.note('Add at least two points (click on the plot).', { x: ch.L + 8, y: ch.B - 22, color: COLORS.red, bold: true });
    }

    function rgDrawResid() {
        const f = RG.fit, cv = $('rg-resplot');
        const rx = RG.range.x;
        if (!f.hasYX) {
            const ch = createChart(cv, { x: { min: rx[0], max: rx[1], label: 'x' }, y: { min: -1, max: 1, label: 'residual e_i' } });
            ch.note('Residuals of Y on X are undefined for this dataset.', { color: COLORS.red, bold: true });
            return;
        }
        let m = 0;
        for (let i = 0; i < f.n; i++) m = Math.max(m, Math.abs(f.e[i]));
        const s2 = f.inf ? 2 * f.inf.se : 0;
        m = Math.max(m, s2) * 1.2;
        if (!(m > 1e-12 * Math.max(1, Math.abs(f.my)))) m = 1;
        const ch = createChart(cv, { x: { min: rx[0], max: rx[1], label: 'x' }, y: { min: -m, max: m, label: 'residual e_i = y_i − ŷ_i' } });
        ch.hline(0, { color: COLORS.blue, width: 1.6 });
        if (f.inf && s2 > 0) {
            ch.hline(s2, { color: COLORS.grey, dash: [5, 4], width: 1.2 });
            ch.hline(-s2, { color: COLORS.grey, dash: [5, 4], width: 1.2 });
        }
        for (let i = 0; i < f.n; i++) ch.segment(RG.x[i], 0, RG.x[i], f.e[i], { color: COLORS.light, width: 1 });
        ch.points(RG.x, Array.from(f.e), { color: COLORS.red, r: f.n > 150 ? 2.4 : 3.6 });
        ch.note('Σ e_i = ' + fg(f.sumE, 3) + ',  Σ x_i e_i = ' + fg(f.sumXE, 3), { x: ch.L + 8, y: ch.T + 6, color: COLORS.ink });
    }

    function row(cells, cls) {
        return '<tr' + (cls ? ' class="' + cls + '"' : '') + '>' + cells.map((c, i) => '<td' + (i === 0 ? ' class="left"' : ' class="num"') + '>' + c + '</td>').join('') + '</tr>';
    }

    function rgTables() {
        const f = RG.fit;
        // Metrics
        let mh = '';
        mh += metricCard('n', String(f.n), RG.x.length ? 'pairs' : 'no data', '#7f8c8d');
        mh += metricCard('x̄, ȳ', f.n ? fg(f.mx, 5) + ', ' + fg(f.my, 5) : 'n/a', 'centroid', '#2c3e50');
        mh += metricCard('s_x, s_y', f.n >= 2 ? fg(f.sx, 5) + ', ' + fg(f.sy, 5) : 'n/a', 'divisor n − 1', '#16a085');
        mh += metricCard('s_xy', f.n >= 2 ? fg(f.sxy, 5) : 'n/a', 'sample covariance', '#8e44ad');
        mh += metricCard('r', f.hasR ? fx(f.r, 6) : 'n/a', 'S_xy / √(S_xx S_yy)', '#2980b9');
        mh += metricCard('R² = SSR / SST', f.hasR ? fx(f.R2, 6) : 'n/a', f.hasR ? 'r² = ' + fx(f.r2, 6) : '', '#e67e22');
        $('rg-metrics').innerHTML = mh;

        if (f.n < 2 || (!f.hasYX && !f.hasXY)) {
            const msg = '<div class="danger-callout">' + (f.msg || 'Not enough data.') + '</div>';
            ['rg-lines', 'rg-verify', 'rg-normal', 'rg-infer', 'rg-sheet'].forEach((id) => { $(id).innerHTML = ''; });
            $('rg-verdict').innerHTML = msg;
            $('rg-interp').innerHTML = 'Load or draw a dataset with at least two distinct points.';
            return;
        }

        // Lines
        let lh = '';
        if (f.hasYX) lh += '<div class="eq-line">Y on X:  ŷ = ' + fg(f.ayx) + (f.byx < 0 ? ' − ' : ' + ') + fg(Math.abs(f.byx)) + '·x      b_yx = S_xy / S_xx = ' + fg(f.Sxy) + ' / ' + fg(f.Sxx) + ' = ' + fg(f.byx) + ',  a = ȳ − b_yx·x̄ = ' + fg(f.ayx) + '</div>';
        else lh += '<div class="eq-line">Y on X: undefined (S_xx = 0).</div>';
        if (f.hasXY) lh += '<div class="eq-line">X on Y:  x̂ = ' + fg(f.axy) + (f.bxy < 0 ? ' − ' : ' + ') + fg(Math.abs(f.bxy)) + '·y      b_xy = S_xy / S_yy = ' + fg(f.Sxy) + ' / ' + fg(f.Syy) + ' = ' + fg(f.bxy) + ',  a′ = x̄ − b_xy·ȳ = ' + fg(f.axy) + '</div>';
        else lh += '<div class="eq-line">X on Y: undefined (S_yy = 0).</div>';
        if (f.hasR && f.r !== 0) {
            lh += '<div class="eq-line">X on Y solved for y:  y = ' + fg(-f.axy / f.bxy) + (1 / f.bxy < 0 ? ' − ' : ' + ') + fg(Math.abs(1 / f.bxy)) + '·x   (slope 1/b_xy);   reduced major axis:  y = ' + fg(f.rmaInt) + (f.rmaSlope < 0 ? ' − ' : ' + ') + fg(Math.abs(f.rmaSlope)) + '·x</div>';
        }
        if (f.msg) lh += '<div class="alert-callout" style="margin:0.6rem 0;">' + f.msg + '</div>';
        $('rg-lines').innerHTML = lh;

        // Verification table
        if (f.hasR) {
            let vh = '<table class="data-table"><thead><tr><th>Quantity</th><th>Definition</th><th>Value</th></tr></thead><tbody>';
            vh += '<tr><td class="left">b_yx</td><td class="left">S_xy / S_xx</td><td class="num">' + fg(f.byx, 10) + '</td></tr>';
            vh += '<tr><td class="left">b_xy</td><td class="left">S_xy / S_yy</td><td class="num">' + fg(f.bxy, 10) + '</td></tr>';
            vh += '<tr><td class="left">b_yx · b_xy</td><td class="left">product of the two regression coefficients</td><td class="num">' + fg(f.prod, 12) + '</td></tr>';
            vh += '<tr><td class="left">r²</td><td class="left">S_xy² / (S_xx S_yy)</td><td class="num">' + fg(f.r2, 12) + '</td></tr>';
            vh += '<tr><td class="left">|b_yx b_xy − r²|</td><td class="left">absolute discrepancy</td><td class="num">' + fe(f.prodDisc) + '</td></tr>';
            vh += '<tr><td class="left">Signs of b_yx, b_xy, r</td><td class="left">must coincide (sign of S_xy)</td><td class="num">' + signChar(f.byx) + ', ' + signChar(f.bxy) + ', ' + signChar(f.r) + '</td></tr>';
            vh += '<tr class="highlight"><td class="left">sgn(b_yx) · √(b_yx b_xy)</td><td class="left">signed geometric mean</td><td class="num">' + fg(f.gm, 12) + '</td></tr>';
            vh += '<tr class="highlight"><td class="left">r</td><td class="left">computed directly, S_xy / √(S_xx S_yy)</td><td class="num">' + fg(f.r, 12) + '</td></tr>';
            vh += '<tr><td class="left">|r − sgn(b_yx)√(b_yx b_xy)|</td><td class="left">absolute discrepancy</td><td class="num">' + fe(f.gmDisc) + '</td></tr>';
            vh += '<tr><td class="left">(|b_yx| + |b_xy|) / 2</td><td class="left">arithmetic mean ≥ |r| (AM–GM)</td><td class="num">' + fg(f.am, 8) + ' ≥ ' + fg(Math.abs(f.r), 8) + '</td></tr>';
            vh += '<tr><td class="left">Angle between the lines</td><td class="left">tan θ = (1 − r²)/|r| · s_x s_y/(s_x² + s_y²)</td><td class="num">' +
                (Number.isFinite(f.tanTheta) ? 'tan θ = ' + fg(f.tanTheta, 8) + ' (from slopes: ' + fg(f.tanTheta2, 8) + '),  θ = ' + fx(f.theta, 4) + '°' : 'θ = 90° (r = 0: lines y = ȳ and x = x̄)') + '</td></tr>';
            vh += '</tbody></table>';
            $('rg-verify').innerHTML = vh;
            const ok = f.verified;
            $('rg-verdict').innerHTML = '<div class="verdict-grid">' +
                verdictBox('Product identity', ok ? 'b_yx · b_xy = r² verified' : 'discrepancy above tolerance', f.prodDisc <= 1e-12 * Math.max(1, f.r2)) +
                verdictBox('Common sign', f.signOK ? 'b_yx, b_xy and r agree' : 'signs disagree', f.signOK) +
                verdictBox('Geometric mean', ok ? 'r = sgn · √(b_yx b_xy) to machine precision' : 'not verified', ok) +
                '</div>';
        } else {
            $('rg-verify').innerHTML = '';
            $('rg-verdict').innerHTML = '<div class="danger-callout">The geometric-mean identity requires S_xx &gt; 0 and S_yy &gt; 0; ' + (f.msg || '') + '</div>';
        }

        // Normal equations
        if (f.hasYX) {
            const R = f.raw, C = f.cramer;
            let nh = '<div class="eq-line">n·a + (Σx)·b = Σy          →   ' + f.n + '·a + ' + fg(R.Sx) + '·b = ' + fg(R.Sy) + '</div>';
            nh += '<div class="eq-line">(Σx)·a + (Σx²)·b = Σxy     →   ' + fg(R.Sx) + '·a + ' + fg(R.Sx2) + '·b = ' + fg(R.Sxy) + '</div>';
            nh += '<div class="eq-line">det = nΣx² − (Σx)² = ' + fg(C.det) + '   (n·S_xx = ' + fg(f.n * f.Sxx) + ')</div>';
            nh += '<div class="eq-line">b = (nΣxy − ΣxΣy) / det = ' + fg(C.bnum) + ' / ' + fg(C.det) + ' = ' + fg(C.b, 10) + ';    a = (Σx²Σy − ΣxΣxy) / det = ' + fg(C.anum) + ' / ' + fg(C.det) + ' = ' + fg(C.a, 10) + '</div>';
            const db = Math.abs(C.b - f.byx), da = Math.abs(C.a - f.ayx);
            nh += '<p style="font-size:0.88rem;" class="muted">Raw-sum (Cramer) solution vs. two-pass centred solution: |Δb| = ' + fe(db) + ', |Δa| = ' + fe(da) +
                '. Differences beyond about 1e−15 relative to the coefficients are rounding error caused by cancellation in the raw sums, which grows when the means are large relative to the spread.</p>';
            $('rg-normal').innerHTML = nh;
        } else {
            $('rg-normal').innerHTML = '<div class="alert-callout">det(XᵀX) = n·S_xx = 0: the normal equations are singular and have infinitely many solutions.</div>';
        }

        // Inference
        const inf = f.inf;
        if (inf) {
            let ih = '<table class="data-table"><thead><tr><th>Parameter</th><th>Estimate</th><th>Std. error</th><th>t (df = ' + inf.df + ')</th><th>p (two-sided)</th><th>95% CI</th></tr></thead><tbody>';
            const ci = (c) => '[' + fg(c[0], 5) + ', ' + fg(c[1], 5) + ']';
            ih += row(['Intercept a (Y on X)', fg(f.ayx), fg(inf.seA, 5), fg(inf.tA, 5), fpv(inf.pA), ci(inf.ciA)]);
            ih += row(['Slope b_yx (Y on X)', fg(f.byx), fg(inf.seB, 5), fg(inf.tB, 5), fpv(inf.p), ci(inf.ciB)], 'highlight');
            if (f.hasXY) {
                ih += row(['Intercept a′ (X on Y)', fg(f.axy), fg(inf.seAx, 5), fg(inf.tAx, 5), fpv(inf.pAx), ci(inf.ciAx)]);
                ih += row(['Slope b_xy (X on Y)', fg(f.bxy), fg(inf.seBx, 5), fg(inf.tBx, 5), fpv(inf.p), ci(inf.ciBx)], 'highlight');
            }
            if (f.hasR) {
                ih += row(['Correlation ρ', fx(f.r, 6), 'Fisher z: 1/√(n−3)', 'r√(n−2)/√(1−r²) = ' + fg(inf.t, 5), fpv(inf.p), inf.fisher ? ci(inf.fisher) : (inf.perfect ? 'degenerate (|r| = 1)' : 'requires n ≥ 4')], 'highlight');
            }
            ih += row(['Residual sd s_e', fg(inf.se, 6), '', '', '', 's_e² = SSE/(n−2) = ' + fg(inf.s2, 6)]);
            ih += '</tbody></table>';
            ih += '<p style="font-size:0.88rem;" class="muted">The three highlighted rows share the same t statistic and p-value (Theorem 9.1): testing either slope is testing ρ = 0. t quantile t<sub>' + inf.df + ', 0.975</sub> = ' + fg(inf.tq, 6) + '.</p>';
            $('rg-infer').innerHTML = ih;
        } else {
            $('rg-infer').innerHTML = '<p class="muted">Inference requires n ≥ 3, S_xx &gt; 0 and S_yy &gt; 0 (with n = 2 the line passes through both points and there are no residual degrees of freedom).</p>';
        }

        // Worksheet
        const maxRows = 30;
        let sh = '<table class="data-table"><thead><tr><th>i</th><th>x_i</th><th>y_i</th><th>x_i − x̄</th><th>y_i − ȳ</th><th>(x_i − x̄)²</th><th>(y_i − ȳ)²</th><th>(x_i − x̄)(y_i − ȳ)</th><th>ŷ_i</th><th>e_i = y_i − ŷ_i</th><th>x̂_i</th><th>x_i − x̂_i</th></tr></thead><tbody>';
        const n = f.n;
        for (let i = 0; i < Math.min(n, maxRows); i++) {
            const dx = RG.x[i] - f.mx, dy = RG.y[i] - f.my;
            sh += '<tr><td>' + (i + 1) + '</td><td class="num">' + fg(RG.x[i]) + '</td><td class="num">' + fg(RG.y[i]) + '</td><td class="num">' + fg(dx, 5) + '</td><td class="num">' + fg(dy, 5) +
                '</td><td class="num">' + fg(dx * dx, 5) + '</td><td class="num">' + fg(dy * dy, 5) + '</td><td class="num">' + fg(dx * dy, 5) +
                '</td><td class="num">' + (f.hasYX ? fg(f.yhat[i], 5) : 'n/a') + '</td><td class="num">' + (f.hasYX ? fg(f.e[i], 5) : 'n/a') +
                '</td><td class="num">' + (f.hasXY ? fg(f.xhat[i], 5) : 'n/a') + '</td><td class="num">' + (f.hasXY ? fg(f.ex[i], 5) : 'n/a') + '</td></tr>';
        }
        if (n > maxRows) sh += '<tr><td colspan="12" class="muted">… ' + (n - maxRows) + ' further rows not shown; the totals below include all ' + n + ' observations.</td></tr>';
        sh += '<tr class="sum"><td>Σ</td><td class="num">' + fg(f.raw.Sx) + '</td><td class="num">' + fg(f.raw.Sy) + '</td><td class="num">≈ 0</td><td class="num">≈ 0</td><td class="num">S_xx = ' + fg(f.Sxx) +
            '</td><td class="num">S_yy = ' + fg(f.Syy) + '</td><td class="num">S_xy = ' + fg(f.Sxy) + '</td><td class="num">' + (f.hasYX ? fg(f.raw.Sy) : '') +
            '</td><td class="num">' + (f.hasYX ? 'SSE = ' + fg(f.SSE) : '') + '</td><td class="num">' + (f.hasXY ? fg(f.raw.Sx) : '') + '</td><td class="num">' + (f.hasXY ? 'SSE_x = ' + fg(f.SSEx) : '') + '</td></tr>';
        sh += '</tbody></table>';
        $('rg-sheet').innerHTML = sh;

        // Interpretation
        let t = '';
        if (f.hasR) {
            t += '<strong>Summary.</strong> r = ' + fx(f.r, 4) + ', so the line of Y on X explains R² = ' + pct(f.r2, 1) + ' of the variance of y (SSR = ' + fg(f.SSR, 5) + ', SSE = ' + fg(f.SSE, 5) + ', SST = ' + fg(f.Syy, 5) + '). ';
            t += 'The two regression coefficients are b_yx = ' + fg(f.byx, 5) + ' and b_xy = ' + fg(f.bxy, 5) + '; their product ' + fg(f.prod, 8) + ' equals r² and the signed geometric mean reproduces r with discrepancy ' + fe(f.gmDisc) + '. ';
            if (Math.abs(f.r) > 1 - 1e-12) t += 'Since |r| = 1 the two lines coincide. ';
            else t += 'The lines meet at the centroid at an angle of ' + fx(f.theta, 2) + '°; the Y-on-X line is the flatter one, as Corollary 8.3 requires. ';
            if (f.inf) t += 'Test of ρ = 0 (equivalently β = 0): t = ' + fg(f.inf.t, 4) + ' on ' + f.inf.df + ' df, p = ' + fpv(f.inf.p) + (f.inf.p < 0.05 ? ' (significant at 5%).' : ' (not significant at 5%).');
        } else {
            t += f.msg || '';
        }
        if (RG.note) t += '<br><strong>About this dataset.</strong> ' + RG.note;
        $('rg-interp').innerHTML = t;
    }

    function rgPointer(ev) {
        const cv = $('rg-plot');
        const rect = cv.getBoundingClientRect();
        return { px: ev.clientX - rect.left, py: ev.clientY - rect.top };
    }

    function rgNearest(px, py, tol) {
        const ch = RG.chart;
        let best = -1, bd = tol * tol;
        for (let i = 0; i < RG.x.length; i++) {
            const dx = ch.X(RG.x[i]) - px, dy = ch.Y(RG.y[i]) - py;
            const d2 = dx * dx + dy * dy;
            if (d2 <= bd) { bd = d2; best = i; }
        }
        return best;
    }

    function rgRound(v, span) {
        const dec = Math.max(0, Math.min(8, -Math.floor(Math.log10(span / 1000))));
        return Number(v.toFixed(dec));
    }

    function rgBindEditing() {
        const cv = $('rg-plot');
        cv.addEventListener('pointerdown', (ev) => {
            if (!$('rg-edit').checked || !RG.chart) return;
            const { px, py } = rgPointer(ev);
            const ch = RG.chart;
            const tol = ev.pointerType === 'touch' ? 16 : 9;
            const i = rgNearest(px, py, tol);
            if (i >= 0) {
                RG.drag = i; RG.frozen = true; RG.moved = false;
                try { cv.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
                ev.preventDefault();
                rgUpdate(false);
                return;
            }
            if (px < ch.L || px > ch.R || py < ch.T || py > ch.B) return;
            const xv = rgRound(ch.XI(px), RG.range.x[1] - RG.range.x[0]);
            const yv = rgRound(ch.YI(py), RG.range.y[1] - RG.range.y[0]);
            RG.x.push(xv); RG.y.push(yv);
            $('rg-preset').value = 'custom'; RG.note = '';
            RG.frozen = true;
            rgUpdate(false);
            RG.frozen = false;
            rgWriteText();
            rgStatus(RG.x.length + ' points (point added at ' + fg(xv) + ', ' + fg(yv) + ').', false);
            lsReset();
            ev.preventDefault();
        });
        cv.addEventListener('pointermove', (ev) => {
            if (RG.drag < 0) return;
            RG.moved = true;
            const { px, py } = rgPointer(ev);
            const ch = RG.chart;
            const cx = Math.max(ch.L, Math.min(ch.R, px)), cy = Math.max(ch.T, Math.min(ch.B, py));
            RG.x[RG.drag] = rgRound(ch.XI(cx), RG.range.x[1] - RG.range.x[0]);
            RG.y[RG.drag] = rgRound(ch.YI(cy), RG.range.y[1] - RG.range.y[0]);
            rgUpdate(false);
            ev.preventDefault();
        });
        const end = () => {
            if (RG.drag < 0) return;
            const i = RG.drag;
            RG.drag = -1; RG.frozen = false;
            if (!RG.moved) { rgDrawPlot(); return; }
            $('rg-preset').value = 'custom'; RG.note = '';
            rgWriteText();
            rgUpdate(true);
            rgStatus('Point ' + (i + 1) + ' moved to (' + fg(RG.x[i]) + ', ' + fg(RG.y[i]) + ').', false);
        };
        cv.addEventListener('pointerup', end);
        cv.addEventListener('pointercancel', end);
        cv.addEventListener('dblclick', (ev) => {
            if (!$('rg-edit').checked || !RG.chart) return;
            const { px, py } = rgPointer(ev);
            const i = rgNearest(px, py, 10);
            if (i < 0) return;
            RG.x.splice(i, 1); RG.y.splice(i, 1);
            RG.drag = -1; RG.frozen = false;
            $('rg-preset').value = 'custom'; RG.note = '';
            rgWriteText();
            rgUpdate(true);
            rgStatus('Point removed; ' + RG.x.length + ' points remain.', false);
        });
    }

    // =========================================================================
    // 8. LABORATORY C: LOSS SURFACE AND GRADIENT DESCENT
    // =========================================================================

    const LS = { start: null, run: null, timer: null, setup: null, heat: null };
    const LS_MAX_ITER = 200000, LS_TOL = 1e-20;

    function lsSetup() {
        const f = RG.fit;
        if (!f || !f.hasYX || f.n < 2) return null;
        const mode = $('ls-param').value;
        const n = f.n;
        const s = mode === 'std' ? f.sx : 1;
        const shift = mode === 'raw' ? 0 : f.mx;
        let Su = 0, Suu = 0;
        for (let i = 0; i < n; i++) { const u = (RG.x[i] - shift) / s; Su += u; Suu += u * u; }
        if (mode !== 'raw') Su = 0;
        const beta = f.byx * s;
        const alpha = f.ayx + f.byx * shift;
        const detA = n * f.Sxx / (s * s);
        const tr = n + Suu;
        const mu1 = tr / 2 + Math.sqrt(Math.pow((n - Suu) / 2, 2) + Su * Su);
        const mu2 = detA / mu1;
        let v1;
        if (Math.abs(Su) < 1e-300) v1 = n >= Suu ? [1, 0] : [0, 1];
        else { const a = Su, b = mu1 - n, nn = Math.hypot(a, b); v1 = [a / nn, b / nn]; }
        const v2 = [-v1[1], v1[0]];
        const c = f.Syy > 0 ? f.Syy : 1;
        return {
            mode, s, shift, n, Su, Suu, alpha, beta, detA, mu1, mu2, v1, v2,
            lamMax: 2 * mu1, lamMin: 2 * mu2, kappa: mu1 / mu2, c,
            dA: Math.sqrt(c * Suu / detA), dB: Math.sqrt(c * n / detA)
        };
    }

    function lsGap(st, da, db) { return st.n * da * da + 2 * st.Su * da * db + st.Suu * db * db; }

    function lsReset() {
        LS.start = null;
        if (LS.timer) { clearTimeout(LS.timer); LS.timer = null; }
        lsCompute();
        lsDraw(1);
    }

    function lsCompute() {
        const st = lsSetup();
        LS.setup = st;
        if (!st) { LS.run = null; return; }
        if (!LS.start) LS.start = [st.alpha + 0.9 * st.dA, st.beta + 0.9 * st.dB];
        const mult = +$('ls-eta').value;
        const eta = mult / st.lamMax;
        let da = LS.start[0] - st.alpha, db = LS.start[1] - st.beta;
        const gap0 = lsGap(st, da, db);
        const path = [[da, db]], gaps = [gap0];
        const tol = LS_TOL * st.c;
        let status = 'max', k = 0;
        if (gap0 <= tol) status = 'converged';
        while (status === 'max' && k < LS_MAX_ITER) {
            const ga = 2 * (st.n * da + st.Su * db), gb = 2 * (st.Su * da + st.Suu * db);
            da -= eta * ga; db -= eta * gb;
            k++;
            const g = lsGap(st, da, db);
            path.push([da, db]); gaps.push(g);
            if (!Number.isFinite(g) || g > 1e10 * Math.max(gap0, st.c)) { status = 'diverged'; break; }
            if (g <= tol) { status = 'converged'; break; }
        }
        const rho = Math.max(Math.abs(1 - eta * st.lamMin), Math.abs(1 - eta * st.lamMax));
        const est = rho < 1 && gap0 > tol ? Math.ceil(Math.log(tol / gap0) / (2 * Math.log(rho))) : NaN;
        LS.run = { eta, mult, path, gaps, iters: k, status, rho, est, gap0, tol };
    }

    function lsDraw(frac) {
        const st = LS.setup, run = LS.run;
        const cv = $('ls-heat'), cv2 = $('ls-conv');
        if (!st || !run) {
            const ch = createChart(cv, { x: { min: 0, max: 1, label: 'intercept' }, y: { min: 0, max: 1, label: 'slope' } });
            ch.note('Laboratory B needs a dataset with S_xx > 0.', { color: COLORS.red, bold: true });
            createChart(cv2, { x: { min: 0, max: 1, label: 'iteration k' }, y: { min: 0, max: 1 } });
            $('ls-metrics').innerHTML = ''; $('ls-interp').innerHTML = '';
            return;
        }
        let a0 = st.alpha - 1.15 * st.dA, a1 = st.alpha + 1.15 * st.dA;
        let b0 = st.beta - 1.15 * st.dB, b1 = st.beta + 1.15 * st.dB;
        a0 = Math.min(a0, LS.start[0] - 0.1 * st.dA); a1 = Math.max(a1, LS.start[0] + 0.1 * st.dA);
        b0 = Math.min(b0, LS.start[1] - 0.1 * st.dB); b1 = Math.max(b1, LS.start[1] + 0.1 * st.dB);
        const names = { raw: ['intercept a', 'slope b'], center: ['intercept α of y = α + β(x − x̄)', 'slope β'], std: ['intercept α of y = α + β z_x', 'slope β (per sd of x)'] };
        const ch = createChart(cv, { x: { min: a0, max: a1, label: names[st.mode][0] }, y: { min: b0, max: b1, label: names[st.mode][1] } });
        LS.chart = ch;
        // heat map rendered pixel by pixel into a cached off-screen canvas
        const hctx = ch.ctx;
        const dpr = window.devicePixelRatio || 1;
        const pw = Math.max(1, Math.round((ch.R - ch.L) * dpr)), ph = Math.max(1, Math.round((ch.B - ch.T) * dpr));
        const key = [st.mode, a0, a1, b0, b1, pw, ph, st.alpha, st.beta, st.c, st.n, st.Su, st.Suu].join('|');
        if (!LS.heat || LS.heat.key !== key) {
            const off = document.createElement('canvas');
            off.width = pw; off.height = ph;
            const octx = off.getContext('2d');
            const img = octx.createImageData(pw, ph);
            const lo = [26, 82, 118], hi = [244, 249, 252];
            for (let j = 0; j < ph; j++) {
                const bv = b1 - (b1 - b0) * (j + 0.5) / ph - st.beta;
                for (let i = 0; i < pw; i++) {
                    const av = a0 + (a1 - a0) * (i + 0.5) / pw - st.alpha;
                    const g = lsGap(st, av, bv) / st.c;
                    const tt = Math.min(1, Math.sqrt(Math.max(0, g)) / 1.6);
                    const o = 4 * (j * pw + i);
                    img.data[o] = lo[0] + (hi[0] - lo[0]) * tt;
                    img.data[o + 1] = lo[1] + (hi[1] - lo[1]) * tt;
                    img.data[o + 2] = lo[2] + (hi[2] - lo[2]) * tt;
                    img.data[o + 3] = 255;
                }
            }
            octx.putImageData(img, 0, 0);
            LS.heat = { key, canvas: off };
        }
        hctx.drawImage(LS.heat.canvas, ch.L, ch.T, ch.R - ch.L, ch.B - ch.T);
        hctx.strokeStyle = COLORS.axis; hctx.lineWidth = 1;
        hctx.strokeRect(ch.L + 0.5, ch.T + 0.5, ch.R - ch.L - 1, ch.B - ch.T - 1);
        // exact elliptical level sets
        [0.02, 0.08, 0.2, 0.45, 0.8, 1.3, 2].forEach((lv) => {
            const L = lv * st.c, ra = Math.sqrt(L / st.mu1), rb = Math.sqrt(L / st.mu2);
            const xs = [], ys = [];
            for (let t = 0; t <= 200; t++) {
                const ang = 2 * Math.PI * t / 200, c1 = ra * Math.cos(ang), c2 = rb * Math.sin(ang);
                xs.push(st.alpha + c1 * st.v1[0] + c2 * st.v2[0]);
                ys.push(st.beta + c1 * st.v1[1] + c2 * st.v2[1]);
            }
            ch.line(xs, ys, { color: '#ffffff', width: 1, alpha: 0.55 });
        });
        const total = run.path.length;
        const upto = Math.max(1, Math.round(frac * (total - 1)) + 1);
        const step = Math.max(1, Math.ceil(upto / 3000));
        const pxs = [], pys = [];
        for (let k = 0; k < upto; k += step) { pxs.push(st.alpha + run.path[k][0]); pys.push(st.beta + run.path[k][1]); }
        pxs.push(st.alpha + run.path[upto - 1][0]); pys.push(st.beta + run.path[upto - 1][1]);
        ch.line(pxs, pys, { color: COLORS.red, width: 1.8 });
        const mk = Math.min(upto, 25);
        ch.points(run.path.slice(0, mk).map((p) => st.alpha + p[0]), run.path.slice(0, mk).map((p) => st.beta + p[1]), { color: COLORS.red, r: 2.6 });
        const ctx = ch.ctx;
        ctx.save();
        ctx.strokeStyle = COLORS.red; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(ch.X(LS.start[0]), ch.Y(LS.start[1]), 6, 0, 2 * Math.PI); ctx.stroke();
        ctx.fillStyle = '#ffffff'; ctx.strokeStyle = COLORS.ink; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(ch.X(st.alpha), ch.Y(st.beta), 5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
        ctx.restore();
        ch.note('start', { x: Math.min(ch.R - 40, ch.X(LS.start[0]) + 9), y: Math.max(ch.T + 2, ch.Y(LS.start[1]) - 7), color: COLORS.red, bold: true });

        // convergence plot
        const gs = run.gaps;
        let gmin = Infinity, gmax = 0;
        for (let k = 0; k < upto; k++) { const g = gs[k] / st.c; if (g > 0) { gmin = Math.min(gmin, g); gmax = Math.max(gmax, g); } }
        if (!Number.isFinite(gmin)) { gmin = 1e-14; gmax = 1; }
        const ymin = Math.max(1e-300, Math.min(gmin, run.tol / st.c) / 5), ymax = Math.max(gmax * 5, ymin * 100);
        const xmax = Math.max(10, total - 1);
        const kfmt = (v) => (v === 0 ? '0' : (xmax >= 10000 ? fint(v / 1000) + 'k' : fint(v)));
        const e0 = Math.ceil(Math.log10(ymin) - 1e-9), e1 = Math.floor(Math.log10(ymax) + 1e-9);
        const estep = Math.max(1, Math.ceil((e1 - e0 + 1) / ((cv2.clientWidth || 520) < 420 ? 5 : 8)));
        const yTicks = [];
        for (let e = e1; e >= e0; e -= estep) yTicks.push({ v: Math.pow(10, e), label: e === 0 ? '1' : '1e' + String(e).replace('-', '−') });
        const ch2 = createChart(cv2, { margin: { l: 60 }, x: { min: 0, max: xmax, label: 'iteration k', fmt: kfmt }, y: { min: ymin, max: ymax, log: true, label: '(S(θ_k) − S_min) / SST', tickLabels: yTicks } });
        for (const tk of yTicks) ch2.hline(tk.v, { color: COLORS.grid, width: 1 });
        const cx = [], cy = [];
        const st2 = Math.max(1, Math.ceil(upto / 2500));
        for (let k = 0; k < upto; k += st2) { cx.push(k); cy.push(Math.max(gs[k] / st.c, ymin)); }
        cx.push(upto - 1); cy.push(Math.max(gs[upto - 1] / st.c, ymin));
        if (run.rho < 1) {
            const tx = [], ty = [];
            for (let i = 0; i <= 200; i++) {
                const k = xmax * i / 200;
                tx.push(k); ty.push(Math.max(ymin, run.gap0 / st.c * Math.pow(run.rho, 2 * k)));
            }
            ch2.line(tx, ty, { color: COLORS.grey, width: 1.4, dash: [6, 4] });
        }
        ch2.line(cx, cy, { color: COLORS.red, width: 2 });
        ch2.hline(run.tol / st.c, { color: COLORS.green, width: 1, dash: [3, 3] });
        ch2.legend([
            { label: 'gradient descent', color: COLORS.red },
            { label: 'bound gap₀·ρ^(2k)', color: COLORS.grey, dash: [6, 4] },
            { label: 'stopping tolerance', color: COLORS.green, dash: [3, 3] }
        ], 'tr');

        if (frac >= 1) lsMetrics();
    }

    function lsMetrics() {
        const st = LS.setup, run = LS.run, f = RG.fit;
        const last = run.path[run.path.length - 1];
        const aT = st.alpha + last[0], bT = st.beta + last[1];
        const b = bT / st.s, a = aT - b * st.shift;
        const statusTxt = run.status === 'converged' ? fint(run.iters) + ' iterations' : (run.status === 'diverged' ? 'diverged after ' + fint(run.iters) : 'not converged in ' + fint(LS_MAX_ITER));
        let h = '';
        h += metricCard('λ_min, λ_max of H', fg(st.lamMin, 4) + ', ' + fg(st.lamMax, 4), 'H = 2 XᵀX', '#2c3e50');
        h += metricCard('Condition number κ', fg(st.kappa, 5), st.mode === 'raw' ? 'raw x' : (st.mode === 'center' ? 'centred x: H diagonal' : 'standardized: κ = n/(n − 1)'), '#8e44ad');
        h += metricCard('Step size η', fg(run.eta, 4), 'η·λ_max = ' + fx(run.mult, 2), '#2980b9');
        h += metricCard('Contraction ρ', fx(run.rho, 6), 'max |1 − η λ_i|' + (run.rho >= 1 ? ' ≥ 1: no convergence' : ''), run.rho >= 1 ? '#c0392b' : '#16a085');
        h += metricCard('Result', statusTxt, Number.isFinite(run.est) ? 'predicted ≈ ' + fint(run.est) + ' iterations' : (run.status === 'diverged' ? 'η too large' : ''), run.status === 'converged' ? '#27ae60' : '#c0392b');
        h += metricCard('Final (a, b) on the x scale', fg(a, 6) + ', ' + fg(b, 6), 'closed form: ' + fg(f.ayx, 6) + ', ' + fg(f.byx, 6), '#e67e22');
        $('ls-metrics').innerHTML = h;
        let t = '<strong>Reading the surface.</strong> ';
        if (st.mode === 'raw') {
            t += 'With raw x (x̄ = ' + fg(f.mx, 4) + '), intercept and slope are coupled through Σx = ' + fg(st.Su, 5) + ': the level sets are ellipses tilted along the direction in which increasing the slope can be compensated by decreasing the intercept, and κ = ' + fg(st.kappa, 4) + '. ';
        } else if (st.mode === 'center') {
            t += 'After centring, Σ(x − x̄) = 0, the Hessian is diagonal, the ellipse axes are parallel to the coordinate axes and the intercept estimate is simply ȳ = ' + fg(f.my, 5) + ' whatever the slope. The remaining condition number κ = max(n, S_xx)/min(n, S_xx) = ' + fg(st.kappa, 4) + ' reflects only the scale of x. ';
        } else {
            t += 'After standardization both diagonal entries of H are of order n, κ = ' + fg(st.kappa, 6) + ' ≈ 1, the level sets are almost circles and the gradient points straight at the minimum. ';
        }
        if (run.status === 'converged') t += 'Gradient descent reached the stopping tolerance in ' + fint(run.iters) + ' iterations' + (Number.isFinite(run.est) ? ' (the bound predicts at most about ' + fint(run.est) + ')' : '') + ' and recovered the closed-form solution of Theorem 5.1.';
        else if (run.status === 'diverged') t += 'With η·λ_max = ' + fx(run.mult, 2) + ' > 2 the component along the steepest direction is multiplied by |1 − ηλ_max| = ' + fx(Math.abs(1 - run.eta * st.lamMax), 3) + ' > 1 at every step and the iterates diverge.';
        else t += 'After ' + fint(LS_MAX_ITER) + ' iterations the iterates are still crawling along the valley: the slowest mode contracts by only ' + fx(run.rho, 8) + ' per step' + (Number.isFinite(run.est) ? ', so about ' + fint(run.est) + ' iterations would be needed' : '') + '. Centring or standardizing x removes this ill-conditioning, a standard preprocessing step for iterative optimizers.';
        $('ls-interp').innerHTML = t;
    }

    function lsAnimate() {
        if (LS.timer) { clearTimeout(LS.timer); LS.timer = null; }
        lsCompute();
        if (!LS.run) { lsDraw(1); return; }
        lsMetrics();
        let frame = 0;
        const frames = 60;
        const stepFn = () => {
            frame++;
            const fr = frame / frames;
            lsDraw(fr * fr);
            if (frame < frames) LS.timer = setTimeout(stepFn, 20);
            else LS.timer = null;
        };
        stepFn();
    }

    function lsBindClick() {
        $('ls-heat').addEventListener('click', (ev) => {
            if (!LS.chart || !LS.setup) return;
            const rect = $('ls-heat').getBoundingClientRect();
            const px = ev.clientX - rect.left, py = ev.clientY - rect.top;
            const ch = LS.chart;
            if (px < ch.L || px > ch.R || py < ch.T || py > ch.B) return;
            LS.start = [ch.XI(px), ch.YI(py)];
            lsAnimate();
        });
    }

    // =========================================================================
    // 9. LABORATORY D: UNCORRELATED VERSUS INDEPENDENT
    // =========================================================================

    const NOISE = (max, def) => ({ label: 'Noise σ', min: 0, max, step: 0.01, def });

    const IND_MODELS = {
        indep_norm: {
            param: null,
            gen(n, p, rng, nrm, x, y) { for (let i = 0; i < n; i++) { x[i] = nrm(); y[i] = nrm(); } },
            rho: () => 0, indep: () => true, meanIndep: () => true, v: () => 1,
            text: 'X and Y are independent, so every test of independence should reject only about 5% of the time.'
        },
        indep_skew: {
            param: null,
            gen(n, p, rng, nrm, x, y) {
                for (let i = 0; i < n; i++) { let u = rng(); while (u === 0) u = rng(); x[i] = -Math.log(u); y[i] = rng(); }
            },
            rho: () => 0, indep: () => true, meanIndep: () => true, v: () => 1,
            text: 'Independent but non-Normal margins: by the argument of Section 12, √n·r is still asymptotically N(0, 1), so the standard test remains valid for large n.'
        },
        gauss: {
            param: { label: 'Correlation ρ', min: -0.95, max: 0.95, step: 0.01, def: 0.3 },
            gen(n, p, rng, nrm, x, y) { const c = Math.sqrt(1 - p * p); for (let i = 0; i < n; i++) { const z1 = nrm(), z2 = nrm(); x[i] = z1; y[i] = p * z1 + c * z2; } },
            rho: (p) => p, indep: (p) => Math.abs(p) < 1e-12, meanIndep: (p) => Math.abs(p) < 1e-12, v: (p) => (1 - p * p) * (1 - p * p),
            text: 'For jointly Normal variables, ρ = 0 is equivalent to independence (Theorem 13.7). With ρ ≠ 0 the rejection rate is the power of the test.'
        },
        parab: {
            param: NOISE(2, 0.3),
            gen(n, p, rng, nrm, x, y) { for (let i = 0; i < n; i++) { const z = nrm(); x[i] = z; y[i] = z * z + p * nrm(); } },
            rho: () => 0, indep: () => false, meanIndep: () => false, v: (p) => (10 + p * p) / (2 + p * p),
            text: 'Y depends on X through X², an even function: Cov(X, X²) = E[X³] = 0, yet the conditional mean of Y is a parabola.'
        },
        circle: {
            param: NOISE(0.5, 0.05),
            gen(n, p, rng, nrm, x, y) { for (let i = 0; i < n; i++) { const th = 2 * Math.PI * rng(); x[i] = Math.cos(th) + p * nrm(); y[i] = Math.sin(th) + p * nrm(); } },
            rho: () => 0, indep: () => false, meanIndep: () => true, v: (p) => (0.125 + p * p + Math.pow(p, 4)) / Math.pow(0.5 + p * p, 2),
            text: 'Points on a circle: E[Y | X] = 0 by symmetry (mean independence), but the conditional spread of Y is largest at X = 0 and smallest at X = ±1.'
        },
        signflip: {
            param: NOISE(1, 0),
            gen(n, p, rng, nrm, x, y) { for (let i = 0; i < n; i++) { const z = nrm(), w = rng() < 0.5 ? -1 : 1; x[i] = z; y[i] = w * z + p * nrm(); } },
            rho: () => 0, indep: () => false, meanIndep: () => true, v: (p) => (3 + p * p) / (1 + p * p),
            text: 'Example 13.4: both margins are standard Normal and Cov(X, Y) = 0, but |Y| = |X| (for σ = 0): the points lie on the two diagonals.'
        },
        hetero: {
            param: NOISE(1, 0),
            gen(n, p, rng, nrm, x, y) { for (let i = 0; i < n; i++) { const z = nrm(); x[i] = z; y[i] = z * nrm() + p * nrm(); } },
            rho: () => 0, indep: () => false, meanIndep: () => true, v: (p) => (3 + p * p) / (1 + p * p),
            text: 'Example 13.5: E[Y | X] = 0 for every X, but Var(Y | X) = X² + σ² grows with |X|, producing a funnel.'
        },
        discrete: {
            param: NOISE(1, 0),
            gen(n, p, rng, nrm, x, y) { for (let i = 0; i < n; i++) { const v = Math.min(2, Math.floor(3 * rng())) - 1; x[i] = v; y[i] = v * v + p * nrm(); } },
            rho: () => 0, indep: () => false, meanIndep: () => false, v: (p) => (2 / 27 + 2 * p * p / 3) / ((2 / 3) * (2 / 9 + p * p)),
            text: 'Example 13.1: X uniform on {−1, 0, 1} and Y = X² (plus optional noise). Y is a function of X, yet Cov(X, Y) = E[X³] = 0.'
        }
    };

    const IND = { seed: freshSeed(), last: null, timer: null };

    function indConfig() {
        const m = IND_MODELS[$('ind-model').value];
        const g = $('ind-param-group');
        if (!m.param) { g.style.display = 'none'; return; }
        g.style.display = '';
        const el = $('ind-param');
        el.min = m.param.min; el.max = m.param.max; el.step = m.param.step; el.value = m.param.def;
        $('ind-param-label').textContent = m.param.label;
        $('ind-param-val').textContent = (+el.value).toFixed(2);
    }

    function indParam() {
        const m = IND_MODELS[$('ind-model').value];
        return m.param ? +$('ind-param').value : 0;
    }

    function indAnalyse(x, y, rng) {
        const n = x.length;
        const res = { n };
        const m = moments(x, y);
        res.cov = m.Sxy / (n - 1);
        res.r = pearson(x, y);
        res.t = res.r * Math.sqrt((n - 2) / Math.max(1e-300, 1 - res.r * res.r));
        res.p = tPValue(res.t, n - 2);
        res.rs = pearson(ranks(x), ranks(y));
        res.ts = res.rs * Math.sqrt((n - 2) / Math.max(1e-300, 1 - res.rs * res.rs));
        res.ps = tPValue(res.ts, n - 2);
        const x2 = new Float64Array(n), y2 = new Float64Array(n);
        for (let i = 0; i < n; i++) { x2[i] = (x[i] - m.mx) * (x[i] - m.mx); y2[i] = (y[i] - m.my) * (y[i] - m.my); }
        res.rq = pearson(x2, y2);
        res.tq = res.rq * Math.sqrt((n - 2) / Math.max(1e-300, 1 - res.rq * res.rq));
        res.pq = tPValue(res.tq, n - 2);
        const nd = Math.min(n, 400);
        const dc = distanceCorrelation(x.slice(0, nd), y.slice(0, nd), 199, rng);
        res.dcor = dc.dcor; res.pd = dc.p; res.nd = nd;
        const k = n >= 250 ? 5 : (n >= 80 ? 4 : 3);
        res.chi = chiSqIndependence(x, y, k);
        return res;
    }

    function indMonteCarlo(model, p, n, M, rng, nrm) {
        const x = new Float64Array(n), y = new Float64Array(n);
        const vals = [];
        let rej = 0, sumR = 0;
        const tq = tQuantile(0.975, n - 2);
        for (let k = 0; k < M; k++) {
            model.gen(n, p, rng, nrm, x, y);
            const r = pearson(x, y);
            if (!Number.isFinite(r)) continue;
            sumR += r;
            vals.push(Math.sqrt(n) * r);
            const t = r * Math.sqrt((n - 2) / Math.max(1e-300, 1 - r * r));
            if (Math.abs(t) > tq) rej++;
        }
        const cnt = vals.length;
        let mean = 0;
        for (const v of vals) mean += v;
        mean /= cnt;
        let ss = 0;
        for (const v of vals) ss += (v - mean) * (v - mean);
        return { vals, cnt, rej: rej / cnt, meanR: sumR / cnt, sdT: Math.sqrt(ss / (cnt - 1)) };
    }

    function indRun() {
        const key = $('ind-model').value, model = IND_MODELS[key];
        const p = indParam(), n = +$('ind-n').value;
        const rng = makeRng(IND.seed), nrm = makeNormal(rng);
        const x = new Float64Array(n), y = new Float64Array(n);
        model.gen(n, p, rng, nrm, x, y);
        const res = indAnalyse(x, y, rng);
        const mc = indMonteCarlo(model, p, n, 1000, rng, nrm);
        IND.last = { key, model, p, n, x, y, res, mc };
        indRender();
    }

    function indRender() {
        const L = IND.last;
        if (!L) return;
        const { model, p, n, res, mc } = L;
        const rho = model.rho(p), indep = model.indep(p), mi = model.meanIndep(p), v = model.v(p);
        $('ind-truth').innerHTML =
            verdictBox('Population Cov(X, Y)', rho === 0 ? '0 (uncorrelated)' : fx(rho, 2) + ' (correlated)', rho === 0) +
            verdictBox('E[Y | X] = E[Y]', mi ? 'holds' : 'fails', mi) +
            verdictBox('X and Y independent', indep ? 'yes' : 'no', indep) +
            verdictBox('Asymptotic var. v of √n(r − ρ)', fx(v, 4) + (Math.abs(v - 1) < 1e-12 ? ' (as under independence)' : ''), Math.abs(v - 1) < 1e-12);

        const dec = (pv) => Number.isFinite(pv) ? (pv < 0.05 ? '<strong>reject</strong>' : 'do not reject') : 'n/a';
        let h = '<table class="data-table"><thead><tr><th>Statistic</th><th>Value</th><th>Null hypothesis of the test</th><th>p-value</th><th>Decision at 5%</th><th>Sensitive to</th></tr></thead><tbody>';
        h += '<tr><td class="left">Sample covariance s_xy</td><td class="num">' + fg(res.cov, 4) + '</td><td class="left">population value: ' + fx(rho, 2) + '</td><td></td><td></td><td class="left">linear co-movement (unit-dependent)</td></tr>';
        h += '<tr><td class="left">Pearson r (t-test, df = ' + (n - 2) + ')</td><td class="num">' + fx(res.r, 4) + '</td><td class="left">ρ = 0, null law derived under independence</td><td class="num">' + fpv(res.p) + '</td><td>' + dec(res.p) + '</td><td class="left">linear association only</td></tr>';
        h += '<tr><td class="left">Spearman r_s</td><td class="num">' + fx(res.rs, 4) + '</td><td class="left">independence (rank correlation)</td><td class="num">' + fpv(res.ps) + '</td><td>' + dec(res.ps) + '</td><td class="left">monotone association</td></tr>';
        h += '<tr><td class="left">r of squared deviations (X − X̄)², (Y − Ȳ)²</td><td class="num">' + fx(res.rq, 4) + '</td><td class="left">independence (Corollary 12.4 with f = g = square)</td><td class="num">' + fpv(res.pq) + '</td><td>' + dec(res.pq) + '</td><td class="left">dependence in spread; v − 1 = Cov(X̃², Ỹ²)/(σ_X²σ_Y²)</td></tr>';
        h += '<tr><td class="left">Distance correlation' + (res.nd < n ? ' (first ' + res.nd + ' points)' : '') + '</td><td class="num">' + fx(res.dcor, 4) + '</td><td class="left">independence (199 permutations)</td><td class="num">' + fpv(res.pd) + '</td><td>' + dec(res.pd) + '</td><td class="left">any form of dependence (consistent test)</td></tr>';
        h += '<tr><td class="left">χ² on ' + res.chi.R + ' × ' + res.chi.C + ' binned table (df = ' + res.chi.df + ')</td><td class="num">' + fg(res.chi.stat, 5) + '</td><td class="left">independence (Homework 7); min. expected count ' + fg(res.chi.minE, 3) + '</td><td class="num">' + fpv(res.chi.p) + '</td><td>' + dec(res.chi.p) + '</td><td class="left">any dependence visible at the bin resolution</td></tr>';
        h += '</tbody></table>';
        $('ind-tests').innerHTML = h;

        indDrawScatter();
        indDrawHist();

        const sizeAsym = 2 * (1 - normCdf(1.959963984540054 / Math.sqrt(v)));
        const mcse = Math.sqrt(mc.rej * (1 - mc.rej) / mc.cnt);
        let mh = '';
        mh += metricCard('Mean of r over samples', fx(mc.meanR, 4), 'population ρ = ' + fx(rho, 2), '#2980b9');
        mh += metricCard('sd of √n·r (simulated)', fx(mc.sdT, 4), 'asymptotic √v = ' + fx(Math.sqrt(v), 4), '#8e44ad');
        mh += metricCard(rho === 0 ? 'Rejection rate of "ρ = 0" at 5%' : 'Power of the test of ρ = 0', pct(mc.rej, 1), '± ' + pct(1.96 * mcse, 1) + ' (Monte Carlo 95%)', rho === 0 && mc.rej > 0.075 ? '#c0392b' : '#27ae60');
        mh += metricCard(rho === 0 ? 'Asymptotic rejection rate' : 'Nominal level', rho === 0 ? pct(sizeAsym, 1) : '5%', rho === 0 ? '2(1 − Φ(1.96/√v))' : 'size if ρ were 0', '#e67e22');
        $('ind-mc').innerHTML = mh;

        // Interpretation
        let t = '<strong>Model.</strong> ' + model.text + ' ';
        t += '<strong>This sample.</strong> r = ' + fx(res.r, 3) + ' (p = ' + fpv(res.p) + '), distance correlation ' + fx(res.dcor, 3) + ' (p = ' + fpv(res.pd) + '), χ² p = ' + fpv(res.chi.p) + '. ';
        if (rho === 0 && !indep) {
            const detected = [res.pd < 0.05 ? 'distance correlation' : null, res.chi.p < 0.05 ? 'the χ² test' : null, res.pq < 0.05 ? 'the correlation of squared deviations' : null].filter(Boolean);
            const list = detected.length > 1 ? detected.slice(0, -1).join(', ') + ' and ' + detected[detected.length - 1] : detected[0];
            t += detected.length ? 'The dependence is detected by ' + list + ', although the population correlation is exactly zero. ' : 'At this sample size and noise level none of the tests detects the dependence; increase n or reduce σ. ';
            t += '<strong>Monte Carlo.</strong> Across ' + fint(mc.cnt) + ' samples, √n·r has standard deviation ' + fx(mc.sdT, 3) + ' instead of 1, close to √v = ' + fx(Math.sqrt(v), 3) + '. ';
            t += 'The nominal 5% test of ρ = 0 rejects ' + pct(mc.rej, 1) + ' of the time although ρ = 0 is true' + (v > 1 ? ': it is anti-conservative, because the squared deviations are positively correlated.' : (v < 1 ? ': it is conservative, because the squared deviations are negatively correlated.' : '.')) +
                ' A rejection therefore signals dependence, not necessarily correlation.';
        } else if (indep) {
            t += 'Under independence ρ = 0 and v = 1: the simulated rejection rate ' + pct(mc.rej, 1) + ' should be close to the nominal 5%, and the histogram should match the N(0, 1) reference.';
        } else {
            t += 'Here ρ = ' + fx(rho, 2) + ' ≠ 0, so X and Y are correlated and therefore dependent (contrapositive of Theorem 12.3). The test of ρ = 0 rejects with simulated power ' + pct(mc.rej, 1) + '.';
        }
        $('ind-interp').innerHTML = t;
    }

    function indDrawScatter() {
        const L = IND.last, x = L.x, y = L.y, n = L.n;
        let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
        for (let i = 0; i < n; i++) { x0 = Math.min(x0, x[i]); x1 = Math.max(x1, x[i]); y0 = Math.min(y0, y[i]); y1 = Math.max(y1, y[i]); }
        const px = 0.06 * (x1 - x0 || 1), py = 0.06 * (y1 - y0 || 1);
        const ch = createChart($('ind-scatter'), { x: { min: x0 - px, max: x1 + px, label: 'x' }, y: { min: y0 - py, max: y1 + py, label: 'y' } });
        ch.points(x, y, { color: COLORS.grey, r: n > 800 ? 1.6 : 2.3, alpha: 0.45 });
        const f = fitAll(x, y);
        if (f.hasYX) ch.segment(x0 - px, f.ayx + f.byx * (x0 - px), x1 + px, f.ayx + f.byx * (x1 + px), { color: COLORS.blue, width: 2.2 });
        // conditional means / sds
        const uniq = new Set(Array.from(x));
        const groups = [];
        if (uniq.size <= 8) {
            Array.from(uniq).sort((a, b) => a - b).forEach((u) => {
                const ys = [];
                for (let i = 0; i < n; i++) if (x[i] === u) ys.push(y[i]);
                groups.push({ xm: u, ys });
            });
        } else {
            const idx = Array.from({ length: n }, (_, i) => i).sort((i, j) => x[i] - x[j]);
            const B = 8;
            for (let b = 0; b < B; b++) {
                const lo = Math.floor(b * n / B), hi = Math.floor((b + 1) * n / B);
                let sx = 0; const ys = [];
                for (let r = lo; r < hi; r++) { sx += x[idx[r]]; ys.push(y[idx[r]]); }
                groups.push({ xm: sx / (hi - lo), ys });
            }
        }
        const gx = [], gy = [];
        for (const g of groups) {
            const m = g.ys.reduce((s, v) => s + v, 0) / g.ys.length;
            let ss = 0;
            for (const v of g.ys) ss += (v - m) * (v - m);
            const sd = g.ys.length > 1 ? Math.sqrt(ss / (g.ys.length - 1)) : 0;
            ch.segment(g.xm, m - sd, g.xm, m + sd, { color: COLORS.ink, width: 2.2 });
            ch.segment(g.xm - (x1 - x0) * 0.012, m - sd, g.xm + (x1 - x0) * 0.012, m - sd, { color: COLORS.ink, width: 2 });
            ch.segment(g.xm - (x1 - x0) * 0.012, m + sd, g.xm + (x1 - x0) * 0.012, m + sd, { color: COLORS.ink, width: 2 });
            gx.push(g.xm); gy.push(m);
        }
        ch.line(gx, gy, { color: COLORS.ink, width: 1.2, dash: [4, 3] });
        ch.points(gx, gy, { color: COLORS.ink, r: 4.5 });
        if (ch.w >= 480) ch.legend([
            { label: 'least-squares line', color: COLORS.blue },
            { label: 'bin mean ± sd of Y', color: COLORS.ink, width: 2.2 }
        ], 'tl');
    }

    function indDrawHist() {
        const L = IND.last, mc = L.mc, n = L.n;
        const rho = L.model.rho(L.p), v = L.model.v(L.p);
        const centre = Math.sqrt(n) * rho, sd = Math.sqrt(v);
        let lo = Math.min(-4, centre - 4.5 * sd), hi = Math.max(4, centre + 4.5 * sd);
        for (const t of mc.vals) { lo = Math.min(lo, t); hi = Math.max(hi, t); }
        const span = hi - lo;
        lo -= 0.02 * span; hi += 0.02 * span;
        const bins = 50;
        const h = histogram(mc.vals, lo, hi, bins);
        const dens = Array.from(h.counts, (c) => c / (mc.vals.length * h.w));
        const xs = [], f1 = [], f0 = [];
        for (let i = 0; i <= 400; i++) {
            const t = lo + (hi - lo) * i / 400;
            xs.push(t); f1.push(normPdf((t - centre) / sd) / sd); f0.push(normPdf(t));
        }
        const narrow = ($('ind-hist').clientWidth || 520) < 480;
        const ymax = Math.max(Math.max(...dens), Math.max(...f1), Math.max(...f0)) * (narrow ? 1.7 : 1.18);
        const ch = createChart($('ind-hist'), { x: { min: lo, max: hi, label: '√n · r' }, y: { min: 0, max: ymax, label: 'density' } });
        for (let k = 0; k < bins; k++) {
            if (dens[k] > 0) ch.rect(lo + k * h.w, lo + (k + 1) * h.w, 0, dens[k], { color: '#d6eaf8', alpha: 1, stroke: '#85c1e9' });
        }
        ch.line(xs, f1, { color: COLORS.blue, width: 2.2 });
        ch.line(xs, f0, { color: COLORS.red, width: 1.8, dash: [6, 4] });
        const tq = 1.959963984540054;
        ch.vline(-tq, { color: COLORS.grey, width: 1, dash: [2, 3] });
        ch.vline(tq, { color: COLORS.grey, width: 1, dash: [2, 3] });
        ch.legend([
            { label: 'simulated √n·r', kind: 'box', color: '#85c1e9' },
            { label: 'N(√n ρ, v): this model', color: COLORS.blue },
            { label: 'N(0, 1): independence', color: COLORS.red, dash: [6, 4] }
        ], centre > (lo + hi) / 2 ? 'tl' : 'tr');
    }

    // =========================================================================
    // 10. INITIALIZATION
    // =========================================================================

    function bindRange(id, valId, dec) {
        const el = $(id), out = $(valId);
        const upd = () => { out.textContent = (+el.value).toFixed(dec); };
        el.addEventListener('input', upd);
        upd();
    }

    function init() {
        // Laboratory A
        bindRange('ce-rho', 'ce-rho-val', 2);
        bindRange('ce-n', 'ce-n-val', 0);
        ['ce-rho', 'ce-n', 'ce-marg', 'ce-outlier'].forEach((id) => $(id).addEventListener('change', ceUpdate));
        $('ce-lines').addEventListener('change', ceRender);
        $('ce-new').addEventListener('click', () => { CE.seed = freshSeed(); ceUpdate(); });
        ceUpdate();

        // Laboratory B
        bindRange('rg-gen-rho', 'rg-gen-rho-val', 2);
        bindRange('rg-gen-n', 'rg-gen-n-val', 0);
        bindRange('rg-gen-sx', 'rg-gen-sx-val', 0);
        bindRange('rg-gen-sy', 'rg-gen-sy-val', 0);
        $('rg-preset').addEventListener('change', rgLoadPreset);
        $('rg-load').addEventListener('click', () => rgFromText($('rg-data').value, 'the text box'));
        $('rg-file').addEventListener('change', (ev) => {
            const file = ev.target.files && ev.target.files[0];
            if (!file) return;
            if (file.size > 5 * 1024 * 1024) { rgStatus('File too large (limit 5 MB).', true); return; }
            const reader = new FileReader();
            reader.onload = () => { $('rg-data').value = String(reader.result); rgFromText(String(reader.result), '"' + file.name + '"'); };
            reader.onerror = () => rgStatus('The file could not be read.', true);
            reader.readAsText(file);
            ev.target.value = '';
        });
        $('rg-gen').addEventListener('click', rgGenerate);
        ['rg-show-yx', 'rg-show-xy', 'rg-show-rma', 'rg-show-resid', 'rg-show-band'].forEach((id) => $(id).addEventListener('change', rgDrawPlot));
        rgBindEditing();

        // Laboratory C
        bindRange('ls-eta', 'ls-eta-val', 2);
        $('ls-param').addEventListener('change', () => { LS.start = null; lsAnimate(); });
        $('ls-eta').addEventListener('change', lsAnimate);
        $('ls-run').addEventListener('click', lsAnimate);
        $('ls-reset').addEventListener('click', () => { LS.start = null; lsAnimate(); });
        lsBindClick();

        rgLoadPreset();

        // Laboratory D
        indConfig();
        $('ind-model').addEventListener('change', () => { indConfig(); indRun(); });
        $('ind-param').addEventListener('input', () => { $('ind-param-val').textContent = (+$('ind-param').value).toFixed(2); });
        $('ind-param').addEventListener('change', indRun);
        bindRange('ind-n', 'ind-n-val', 0);
        $('ind-n').addEventListener('change', indRun);
        $('ind-run').addEventListener('click', () => { IND.seed = freshSeed(); indRun(); });
        indRun();

        let resizeTimer = null, lastW = window.innerWidth;
        window.addEventListener('resize', () => {
            if (window.innerWidth === lastW) return;
            lastW = window.innerWidth;
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(() => {
                ceDrawScatter(); ceDrawVector(); ceDrawSampling();
                rgDrawPlot(); rgDrawResid();
                lsDraw(1);
                indDrawScatter(); indDrawHist();
            }, 150);
        });
    }

    // Exposed for verification in the console and in automated tests
    window.HW9 = { fitAll, parseData, tPValue, tQuantile, pearson, ranks, distanceCorrelation, chiSqIndependence, IND_MODELS, DATASETS, normCdf, betaInc, gammaQ, makeRng, makeNormal, lsSetup, lsCompute, LS, RG, CE, IND };

    if (document.readyState === 'loading') window.addEventListener('DOMContentLoaded', init);
    else init();

})();
