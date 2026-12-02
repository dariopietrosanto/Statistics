/**
 * Homework 9: Correlation, Linear Regression & Independence
 * Author: Dario Pietrosanto (Matricola: 2055042)
 * Master's Degree Course in Applied Statistics & Cybersecurity
 *
 * Modules:
 *  1. Random number generation: xoshiro128** PRNG seeded by SplitMix32, Box-Muller Normal sampler.
 *  2. Formatting and DOM helpers.
 *  3. HiDPI canvas plotting library with inverse coordinate maps for pointer editing.
 *  4. Statistical helpers: two-pass moments and Pearson correlation.
 *  5. Laboratory A: correlation explorer (standardized scatter, r = cos(theta) geometry).
 *  6. Regression engine (both regression lines, geometric-mean verification) and data parser.
 *  7. Laboratory B: both regression lines for any dataset, with point editing.
 *  8. Initialization.
 */

(function () {
    'use strict';

    // =========================================================================
    // 1. RANDOM NUMBER GENERATION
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

    function pct(v, d) { return (100 * v).toFixed(d === undefined ? 2 : d) + '%'; }


    // =========================================================================
    // 3. CANVAS PLOTTING LIBRARY
    // =========================================================================

    const COLORS = {
        ink: '#2c3e50', grid: '#edf1f4', axis: '#95a5a6', label: '#566573',
        blue: '#2980b9', purple: '#8e44ad', red: '#c0392b', orange: '#e67e22',
        green: '#27ae60', teal: '#16a085', grey: '#7f8c8d', light: '#bdc3c7'
    };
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

    function signChar(v) { return v > 0 ? '+' : (v < 0 ? '−' : '0'); }

    function metricCard(label, val, sub, color) {
        return '<div class="metric-card" style="border-top:3px solid ' + (color || '#2c3e50') + ';"><div class="metric-label">' + label +
            '</div><div class="metric-val">' + val + '</div>' + (sub ? '<small>' + sub + '</small>' : '') + '</div>';
    }

    function verdictBox(title, text, ok) {
        return '<div class="verdict ' + (ok ? 'yes' : 'no') + '"><span class="v-mode">' + title + '</span>' + text + '</div>';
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
        const f = { n, hasYX: false, hasXY: false, hasR: false };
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
        ans1: { x: [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], y: [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68], note: 'Anscombe I is the only member of the quartet for which a straight line is an adequate summary: with the vertical residuals enabled, they scatter without pattern around the line.' },
        ans2: { x: [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], y: [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74], note: 'Anscombe II lies exactly on a parabola: the vertical residuals are negative at both ends and positive in the middle. A high r does not mean that the relation is linear.' },
        ans3: { x: [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], y: [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73], note: 'Anscombe III is an exact line except for one outlier at x = 13, which tilts the fit and lowers r from 1 to 0.816. Drag that point onto the line through the other ten to see r jump to essentially 1.' },
        ans4: { x: [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], y: [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89], note: 'Anscombe IV: ten points share x = 8, so the slope is determined entirely by the single point at x = 19, through which the fitted line passes exactly. Delete it and S_xx becomes 0: the slope is no longer identifiable.' },
        load: { x: [50, 80, 110, 140, 170, 200, 230, 260, 290, 320, 350, 380, 410, 440, 470], y: [24.1, 26.8, 27.5, 31.9, 33.0, 36.2, 37.1, 41.8, 43.0, 46.9, 49.5, 52.8, 57.9, 61.2, 67.4], note: 'Synthetic data: latency grows with load and accelerates near saturation, visible in the vertical residuals, positive at both ends and negative in the middle, despite a very high r.' },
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
        rgTables();
    }

    function rgDrawPlot() {
        const f = RG.fit, rx = RG.range.x, ry = RG.range.y;
        const ch = createChart($('rg-plot'), { x: { min: rx[0], max: rx[1], label: 'x' }, y: { min: ry[0], max: ry[1], label: 'y' } });
        RG.chart = ch;
        const items = [];
        if ($('rg-show-resid').checked && f.hasYX) {
            for (let i = 0; i < f.n; i++) ch.segment(RG.x[i], RG.y[i], RG.x[i], f.yhat[i], { color: COLORS.red, width: 1.2, alpha: 0.8 });
            items.push({ label: 'residuals e_i', color: COLORS.red, width: 1.2 });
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
            ['rg-lines', 'rg-verify', 'rg-normal', 'rg-sheet'].forEach((id) => { $(id).innerHTML = ''; });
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
            lh += '<div class="eq-line">X on Y solved for y:  y = ' + fg(-f.axy / f.bxy) + (1 / f.bxy < 0 ? ' − ' : ' + ') + fg(Math.abs(1 / f.bxy)) + '·x   (slope 1/b_xy in the (x, y) plane)</div>';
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
            else if (f.r === 0) t += 'Since r = 0 both slopes vanish: the lines are y = ȳ and x = x̄, perpendicular to each other. ';
            else t += 'The two lines meet at the centroid; in the (x, y) plane the Y-on-X line, with slope ' + fg(f.byx, 4) + ', is flatter than the X-on-Y line, with slope 1/b_xy = ' + fg(1 / f.bxy, 4) + ', because their ratio is r² < 1 (Section 8). ';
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
    // 8. INITIALIZATION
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
        ['rg-show-yx', 'rg-show-xy', 'rg-show-resid'].forEach((id) => $(id).addEventListener('change', rgDrawPlot));
        rgBindEditing();

        rgLoadPreset();

        let resizeTimer = null, lastW = window.innerWidth;
        window.addEventListener('resize', () => {
            if (window.innerWidth === lastW) return;
            lastW = window.innerWidth;
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(() => {
                ceDrawScatter(); ceDrawVector();
                rgDrawPlot();
            }, 150);
        });
    }

    // Exposed for verification in the console and in automated tests
    window.HW9 = { fitAll, parseData, moments, pearson, DATASETS, makeRng, makeNormal, RG, CE };

    if (document.readyState === 'loading') window.addEventListener('DOMContentLoaded', init);
    else init();

})();
