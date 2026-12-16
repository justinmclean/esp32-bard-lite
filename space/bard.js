// Bard Lite in the browser: the board's model file, run with the board's arithmetic.
// A port of llm.h as the board runs it (int8 activations, the 8-bit/16-bit attention
// cache), in 32-bit floats: every operation is rounded with Math.fround as C rounds it.
(function (root) {
  "use strict";
  const f = Math.fround;
  const F1E8 = f(1e-8), INV_SQRT2 = f(0.70710678), RMS_EPS = f(1e-6);

  // lrintf: round to nearest, halves to even
  function rint(v) {
    const r = Math.round(v);
    return (r - v === 0.5 && r % 2 !== 0) ? r - 1 : r;
  }
  function clamp(q, m) { return q > m ? m : (q < -m ? -m : q); }

  // erf in double precision (fdlibm s_erf.c), rounded to float like erff
  const erx = 8.45062911510467529297e-01, efx8 = 1.02703333676410069053e+00,
    pp = [1.28379167095512558561e-01, -3.25042107247001499370e-01, -2.84817495755985104766e-02,
      -5.77027029648944159157e-03, -2.37630166566501626084e-05],
    qq = [3.97917223959155352819e-01, 6.50222499887672944485e-02, 5.08130628187576562776e-03,
      1.32494738004321644526e-04, -3.96022827877536812320e-06],
    pa = [-2.36211856075265944077e-03, 4.14856118683748331666e-01, -3.72207876035701323847e-01,
      3.18346619901161753674e-01, -1.10894694282396677476e-01, 3.54783043256182359371e-02,
      -2.16637559486879084300e-03],
    qa = [1.06420880400844228286e-01, 5.40397917702171048937e-01, 7.18286544141962662868e-02,
      1.26171219808761642112e-01, 1.36370839120290507362e-02, 1.19844998467991074170e-02],
    ra = [-9.86494403484714822705e-03, -6.93858572707181764372e-01, -1.05586262253232909814e+01,
      -6.23753324503260060396e+01, -1.62396669462573470355e+02, -1.84605092906711035994e+02,
      -8.12874355063065934246e+01, -9.81432934416914548592e+00],
    sa = [1.96512716674392571292e+01, 1.37657754143519042600e+02, 4.34565877475229228821e+02,
      6.45387271733267880336e+02, 4.29008140027567833386e+02, 1.08635005541779435134e+02,
      6.57024977031928170135e+00, -6.04244152148580987438e-02],
    rb = [-9.86494292470009928597e-03, -7.99283237680523006574e-01, -1.77579549177547519889e+01,
      -1.60636384855821916062e+02, -6.37566443368389627722e+02, -1.02509513161107724954e+03,
      -4.83519191608651397019e+02],
    sb = [3.03380607434824582924e+01, 3.25792512996573918826e+02, 1.53672958608443695994e+03,
      3.19985821950859553908e+03, 2.55305040643316442583e+03, 4.74528541206955367215e+02,
      -2.24409524465858183362e+01];
  function poly(c, x) { let r = 0; for (let i = c.length - 1; i >= 0; i--) r = r * x + c[i]; return r; }
  function erf(x) {
    const ax = Math.abs(x), s = x < 0 ? -1 : 1;
    if (ax < 0.84375) {
      if (ax < 3.7252902984e-09) return 0.125 * (8 * x + efx8 * x);
      const z = x * x, r = poly(pp, z), sq = 1 + z * poly(qq, z);
      return x + x * (r / sq);
    }
    if (ax < 1.25) {
      const t = ax - 1, P = poly(pa, t), Q = 1 + t * poly(qa, t);
      return s * (erx + P / Q);
    }
    if (ax >= 6) return s * (1 - 1e-300);
    const t = 1 / (ax * ax);
    let R, S;
    if (ax < 1 / 0.35) { R = poly(ra, t); S = 1 + t * poly(sa, t); }
    else { R = poly(rb, t); S = 1 + t * poly(sb, t); }
    const buf = new DataView(new ArrayBuffer(8));
    buf.setFloat64(0, ax); buf.setUint32(4, 0);
    const z = buf.getFloat64(0);
    const r = Math.exp(-z * z - 0.5625) * Math.exp((z - ax) * (z + ax) + R / S);
    return s * (1 - r / ax);
  }

  function half(h) {
    const sgn = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) return sgn * m * Math.pow(2, -24);
    if (e === 31) return m ? NaN : sgn * Infinity;
    return sgn * (1 + m / 1024) * Math.pow(2, e - 15);
  }

  // ---- the model file ----
  function load(buf) {
    const dv = new DataView(buf), u8 = new Uint8Array(buf);
    const u32 = (o) => dv.getUint32(o, true), i32 = (o) => dv.getInt32(o, true);
    if (u32(0) !== 0x00454c50) throw new Error("not a Bard Lite model file");
    const version = u32(4), headerBytes = u32(8), flags = u32(12);
    const c = {
      vocab: u32(16), outVocab: u32(20), dim: i32(24), layers: i32(28), heads: i32(32),
      ffn: i32(36), ple: i32(40), seq: i32(44), group: i32(48), theta: dv.getFloat32(52, true),
    };
    c.kvHeads = version >= 2 ? i32(56) : c.heads;
    let p = headerBytes;
    // A 4-bit tensor, unpacked once to int8 codes (-8..7) and float group scales.
    function q(rows, cols) {
      const group = i32(p); p += 4;
      const ng = Math.ceil(cols / group), rb = (cols + 1) >> 1;
      const w = new Int8Array(rows * cols), sc = new Float32Array(rows * ng);
      for (let r = 0; r < rows; r++)
        for (let j = 0; j < cols; j++) {
          const b = u8[p + r * rb + (j >> 1)];
          w[r * cols + j] = ((j & 1) ? b >> 4 : b & 15) - 8;
        }
      p += rows * rb;
      for (let i = 0; i < rows * ng; i++) sc[i] = half(dv.getUint16(p + 2 * i, true));
      p += rows * ng * 2;
      return { w, sc, rows, cols, group, ng };
    }
    function v(n) {
      const a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = dv.getFloat32(p + 4 * i, true);
      p += 4 * n; return a;
    }
    const D = c.dim, L = c.layers, P = c.ple, F = c.ffn, V = c.vocab, Dh = D / c.heads;
    const m = { c, layer: [] };
    m.emb = q(V, D);
    m.pleProj = q(L * P, D);
    m.pleProjNorm = v(P);
    m.pleTable = q(V, L * P);
    for (let l = 0; l < L; l++)
      m.layer.push({
        attnNorm: v(D), qkv: q(D + 2 * Dh * c.kvHeads, D), proj: q(D, D), ffnNorm: v(D),
        gate: q(F, D), up: q(F, D), down: q(D, F), pleGate: q(P, D), pleOut: q(D, P), pleNorm: v(D),
      });
    m.outNorm = v(D);
    m.head = (flags & 1) ? Object.assign({}, m.emb, { rows: c.outVocab }) : q(c.outVocab, D);
    return m;
  }

  // ---- arithmetic, as llm.h does it ----
  function quantize(x, n, xq) {            // quantize_act
    let xmax = F1E8;
    for (let j = 0; j < n; j++) { const a = Math.abs(x[j]); if (a > xmax) xmax = a; }
    const inv = f(127 / xmax);
    for (let j = 0; j < n; j++) xq[j] = clamp(rint(f(x[j] * inv)), 127);
    return f(xmax / 127);
  }
  const XQ = new Int8Array(4096);
  function matvec(t, x, y) {               // matvec_q8_range
    const xs = quantize(x, t.cols, XQ), { w, sc, cols, group, ng } = t;
    for (let r = 0; r < t.rows; r++) {
      let acc = 0;
      const base = r * cols;
      for (let gi = 0; gi < ng; gi++) {
        const b = gi * group, e = Math.min(b + group, cols);
        let g = 0;
        for (let j = b; j < e; j++) g += w[base + j] * XQ[j];
        acc = f(acc + f(g * sc[r * ng + gi]));
      }
      y[r] = f(acc * xs);
    }
  }
  function deqRow(t, r, out) {
    const { w, sc, cols, group, ng } = t;
    for (let j = 0; j < cols; j++) out[j] = f(w[r * cols + j] * sc[r * ng + ((j / group) | 0)]);
  }
  function rmsnorm(x, xo, w, n, out, oo) {
    let ss = 0;
    for (let i = 0; i < n; i++) ss = f(ss + f(x[xo + i] * x[xo + i]));
    const inv = f(1 / f(Math.sqrt(f(f(ss / n) + RMS_EPS))));
    for (let i = 0; i < n; i++) out[oo + i] = f(f(w[i] * x[xo + i]) * inv);
  }
  const gelu = (x) => f(f(f(0.5 * x) * f(1 + f(erf(f(x * INV_SQRT2)))))),
    silu = (x) => f(x / f(1 + f(Math.exp(-x))));

  // ---- one step ----
  function session(m) {
    const c = m.c, D = c.dim, L = c.layers, P = c.ple, F = c.ffn, H = c.heads, S = c.seq;
    const KV = c.kvHeads, Dh = D / H, KVD = KV * Dh, rep = H / KV;
    const x = new Float32Array(D), h = new Float32Array(Math.max(F, D)),
      qkv = new Float32Array(D + 2 * KVD), att = new Float32Array(D), g1 = new Float32Array(F),
      g2 = new Float32Array(Math.max(P, F)), ple = new Float32Array(L * P),
      tmpP = new Float32Array(L * P), trow = new Float32Array(L * P), sc = new Float32Array(S),
      logits = new Float32Array(c.outVocab), rc = new Float32Array(Dh / 2), rs = new Float32Array(Dh / 2);
    const k8 = new Int8Array(L * S * KV * Dh), ks = new Float32Array(L * S * KV),
      v16t = new Int16Array(L * KV * Dh * S), vs = new Float32Array(L * S * KV),
      q8 = new Int8Array(Dh), w16 = new Int16Array(S);
    const ascale = f(1 / f(Math.sqrt(Dh))), dscale = f(1 / f(Math.sqrt(D))), sp = f(Math.sqrt(P));

    function attend(l, pos) {
      for (let hh = 0; hh < H; hh++) {
        const qo = hh * Dh;
        let qmax = F1E8;
        for (let i = 0; i < Dh; i++) { const a = Math.abs(qkv[qo + i]); if (a > qmax) qmax = a; }
        const qinv = f(127 / qmax);
        for (let i = 0; i < Dh; i++) q8[i] = clamp(rint(f(qkv[qo + i] * qinv)), 127);
        const qs = f(f(qmax / 127) * ascale), kh = (hh / rep) | 0;
        let maxs = -1e30;
        for (let t = 0; t <= pos; t++) {
          const slot = (l * S + t) * KV + kh, ko = slot * Dh;
          let d = 0;
          for (let i = 0; i < Dh; i++) d += q8[i] * k8[ko + i];
          const dot = f(f(d * qs) * ks[slot]);
          sc[t] = dot;
          if (dot > maxs) maxs = dot;
        }
        let denom = 0, wmax = 0;
        for (let t = 0; t <= pos; t++) {
          const w = f(Math.exp(f(sc[t] - maxs)));
          denom = f(denom + w);
          const wv = f(w * vs[(l * S + t) * KV + kh]);
          sc[t] = wv;
          if (wv > wmax) wmax = wv;
        }
        const winv = f(32767 / wmax);
        for (let t = 0; t <= pos; t++) w16[t] = rint(f(sc[t] * winv));
        const os = f(f(wmax / 32767) / denom), vo = (l * KV + kh) * Dh * S;
        for (let i = 0; i < Dh; i++) {
          let d = 0;
          const ro = vo + i * S;
          for (let t = 0; t <= pos; t++) d += v16t[ro + t] * w16[t];
          att[qo + i] = f(f(d) * os);
        }
      }
    }

    function forward(token, pos) {
      deqRow(m.emb, token, x);
      matvec(m.pleProj, x, tmpP);
      for (let i = 0; i < L * P; i++) tmpP[i] = f(tmpP[i] * dscale);
      for (let l = 0; l < L; l++) rmsnorm(tmpP, l * P, m.pleProjNorm, P, tmpP, l * P);
      deqRow(m.pleTable, token, trow);
      for (let i = 0; i < L * P; i++) ple[i] = f(f(tmpP[i] + f(trow[i] * sp)) * INV_SQRT2);
      for (let i = 0; i < Dh / 2; i++) {
        const fr = f(Math.pow(c.theta, f(f(-2 * i) / Dh))), a = f(pos * fr);
        rc[i] = f(Math.cos(a)); rs[i] = f(Math.sin(a));
      }
      for (let l = 0; l < L; l++) {
        const ly = m.layer[l];
        rmsnorm(x, 0, ly.attnNorm, D, h, 0);
        matvec(ly.qkv, h, qkv);
        const rope = (o) => {
          for (let i = 0; i < Dh / 2; i++) {
            const a = qkv[o + i], b = qkv[o + i + Dh / 2];
            qkv[o + i] = f(f(a * rc[i]) - f(b * rs[i]));
            qkv[o + i + Dh / 2] = f(f(b * rc[i]) + f(a * rs[i]));
          }
        };
        for (let hh = 0; hh < H; hh++) rope(hh * Dh);
        for (let hh = 0; hh < KV; hh++) rope(D + hh * Dh);
        for (let hh = 0; hh < KV; hh++) {
          const ko = D + hh * Dh, vo = D + KVD + hh * Dh;
          let kmax = F1E8, vmax = F1E8;
          for (let i = 0; i < Dh; i++) {
            let a = Math.abs(qkv[ko + i]); if (a > kmax) kmax = a;
            a = Math.abs(qkv[vo + i]); if (a > vmax) vmax = a;
          }
          const slot = (l * S + pos) * KV + hh, kinv = f(127 / kmax), vinv = f(32767 / vmax);
          for (let i = 0; i < Dh; i++) k8[slot * Dh + i] = clamp(rint(f(qkv[ko + i] * kinv)), 127);
          ks[slot] = f(kmax / 127);
          const vt = (l * KV + hh) * Dh * S;
          for (let i = 0; i < Dh; i++) v16t[vt + i * S + pos] = clamp(rint(f(qkv[vo + i] * vinv)), 32767);
          vs[slot] = f(vmax / 32767);
        }
        attend(l, pos);
        matvec(ly.proj, att, h);
        for (let i = 0; i < D; i++) x[i] = f(x[i] + h[i]);
        rmsnorm(x, 0, ly.ffnNorm, D, h, 0);
        matvec(ly.gate, h, g1);
        matvec(ly.up, h, g2);
        for (let i = 0; i < F; i++) g1[i] = f(silu(g1[i]) * g2[i]);
        matvec(ly.down, g1, h);
        for (let i = 0; i < D; i++) x[i] = f(x[i] + h[i]);
        matvec(ly.pleGate, x, g2);
        for (let i = 0; i < P; i++) g2[i] = f(gelu(g2[i]) * ple[l * P + i]);
        matvec(ly.pleOut, g2, h);
        rmsnorm(h, 0, ly.pleNorm, D, h, 0);
        for (let i = 0; i < D; i++) x[i] = f(x[i] + h[i]);
      }
      rmsnorm(x, 0, m.outNorm, D, x, 0);
      matvec(m.head, x, logits);
      return logits;
    }
    return { forward, logits };
  }

  // llm_sample_top_k, heap and all, so ties and order match the board
  const heap = new Int32Array(256), pr = new Float32Array(256);
  function sampleTopK(lg, n, k, temp, r) {
    if (temp <= 0 || k <= 1) {
      let best = 0;
      for (let v = 1; v < n; v++) if (lg[v] > lg[best]) best = v;
      return best;
    }
    k = Math.min(k, 256, n);
    let m = 0;
    for (let v = 0; v < n; v++) {
      const x = lg[v];
      let i;
      if (m < k) {
        i = m++;
        while (i > 0 && lg[heap[(i - 1) >> 1]] > x) { heap[i] = heap[(i - 1) >> 1]; i = (i - 1) >> 1; }
      } else if (x > lg[heap[0]]) {
        i = 0;
        for (;;) {
          let ch = 2 * i + 1;
          if (ch >= k) break;
          if (ch + 1 < k && lg[heap[ch + 1]] < lg[heap[ch]]) ch++;
          if (lg[heap[ch]] >= x) break;
          heap[i] = heap[ch]; i = ch;
        }
      } else continue;
      heap[i] = v;
    }
    let mx = lg[heap[0]], sum = 0;
    for (let i = 1; i < k; i++) if (lg[heap[i]] > mx) mx = lg[heap[i]];
    for (let i = 0; i < k; i++) { pr[i] = f(Math.exp(f(f(lg[heap[i]] - mx) / temp))); sum = f(sum + pr[i]); }
    r = f(r * sum);
    for (let i = 0; i < k; i++) { r = f(r - pr[i]); if (r <= 0) return heap[i]; }
    return heap[k - 1];
  }

  // xorshift32, 24 bits as a float in [0, 1): the same numbers as the C check
  function rng(seed) {
    let s = (seed >>> 0) || 1;
    return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return (s >>> 8) / 16777216; };
  }

  // Token text from the tokeniser's byte-level vocabulary.
  function tokenBytes(tokenizer) {
    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
    const dec = new Map();
    bs.forEach((b, i) => dec.set(String.fromCharCode(cs[i]), b));
    const out = [];
    for (const [tok, id] of Object.entries(tokenizer.model.vocab))
      out[id] = Uint8Array.from([...tok].map((ch) => dec.get(ch)));
    for (const a of tokenizer.added_tokens || []) out[a.id] = new Uint8Array(0);
    return out;
  }

  const api = { load, session, sampleTopK, rng, tokenBytes };
  if (typeof module !== "undefined") module.exports = api; else root.BardLite = api;
})(this);
