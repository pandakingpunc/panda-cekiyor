// Panda Çekiyor motoru: model.py'deki MinikVideoUNet'in saf JavaScript karşılığı + Rectified Flow Euler.
// Hazır kütüphane yok. Tarayıcıda (Web Worker) ve Node'da (eşlik testi) aynı kod çalışır.
// Tensörler FCHW düzende Float32Array: eleman (f, c, y, x) -> ((f * C + c) * H + y) * W + x.
(function (root) {
  'use strict';

  function Model(pack) {
    this.cfg = pack.cfg;
    const W = {};
    for (const k in pack.tensors) {
      const t = pack.tensors[k];
      const n = t.shape.reduce((a, b) => a * b, 1);
      W[k] = pack.f32.subarray(t.off, t.off + n);
    }
    this.W = W;
    this.buf = new Map();
  }

  let COL = new Float32Array(0);
  function ensureCol(n) {
    if (COL.length < n) COL = new Float32Array(n);
    return COL;
  }

  // 4x4 bloklu matris çarpımı: col [N, K], w [Cout, K], b [Cout] -> out [Cout, N] (oOff tabanlı)
  // Önkoşul: N % 4 === 0.
  function gemm4x4(col, N, K, w, b, Cout, out, oOff) {
    let co = 0;
    for (; co + 4 <= Cout; co += 4) {
      const w0 = co * K, w1 = w0 + K, w2 = w1 + K, w3 = w2 + K;
      const b0 = b[co], b1 = b[co + 1], b2 = b[co + 2], b3 = b[co + 3];
      const o0 = oOff + co * N, o1 = o0 + N, o2 = o1 + N, o3 = o2 + N;
      for (let i = 0; i < N; i += 4) {
        const p0 = i * K, p1 = p0 + K, p2 = p1 + K, p3 = p2 + K;
        let a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
        let a20 = 0, a21 = 0, a22 = 0, a23 = 0, a30 = 0, a31 = 0, a32 = 0, a33 = 0;
        for (let q = 0; q < K; q++) {
          const c0 = col[p0 + q], c1 = col[p1 + q], c2 = col[p2 + q], c3 = col[p3 + q];
          let v = w[w0 + q]; a00 += v * c0; a01 += v * c1; a02 += v * c2; a03 += v * c3;
          v = w[w1 + q]; a10 += v * c0; a11 += v * c1; a12 += v * c2; a13 += v * c3;
          v = w[w2 + q]; a20 += v * c0; a21 += v * c1; a22 += v * c2; a23 += v * c3;
          v = w[w3 + q]; a30 += v * c0; a31 += v * c1; a32 += v * c2; a33 += v * c3;
        }
        out[o0 + i] = a00 + b0; out[o0 + i + 1] = a01 + b0; out[o0 + i + 2] = a02 + b0; out[o0 + i + 3] = a03 + b0;
        out[o1 + i] = a10 + b1; out[o1 + i + 1] = a11 + b1; out[o1 + i + 2] = a12 + b1; out[o1 + i + 3] = a13 + b1;
        out[o2 + i] = a20 + b2; out[o2 + i + 1] = a21 + b2; out[o2 + i + 2] = a22 + b2; out[o2 + i + 3] = a23 + b2;
        out[o3 + i] = a30 + b3; out[o3 + i + 1] = a31 + b3; out[o3 + i + 2] = a32 + b3; out[o3 + i + 3] = a33 + b3;
      }
    }
    for (; co < Cout; co++) {
      const w0 = co * K, o0 = oOff + co * N, b0 = b[co];
      for (let i = 0; i < N; i += 4) {
        const p0 = i * K, p1 = p0 + K, p2 = p1 + K, p3 = p2 + K;
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (let q = 0; q < K; q++) {
          const v = w[w0 + q];
          a0 += v * col[p0 + q]; a1 += v * col[p1 + q]; a2 += v * col[p2 + q]; a3 += v * col[p3 + q];
        }
        out[o0 + i] = a0 + b0; out[o0 + i + 1] = a1 + b0; out[o0 + i + 2] = a2 + b0; out[o0 + i + 3] = a3 + b0;
      }
    }
  }

  // Kare başına 2D evrişim (F, Cin, H, W) -> (F, Cout, Ho, Wo)
  function conv2dF(x, Fm, Cin, H, Wd, w, b, Cout, k, stride, out) {
    const Ho = stride === 2 ? H >> 1 : H, Wo = stride === 2 ? Wd >> 1 : Wd;
    const HWi = H * Wd, HWo = Ho * Wo, K = Cin * k * k;
    const col = ensureCol(K * HWo);
    const inStride = Cin * HWi, outStride = Cout * HWo;
    for (let f = 0; f < Fm; f++) {
      const xf = f * inStride;
      if (k === 1) {
        for (let ci = 0; ci < Cin; ci++) {
          const xi = xf + ci * HWo;
          for (let i = 0; i < HWo; i++) col[i * K + ci] = x[xi + i];
        }
      } else {
        for (let yy = 0; yy < Ho; yy++) for (let xx = 0; xx < Wo; xx++) {
          let p = (yy * Wo + xx) * K;
          for (let ci = 0; ci < Cin; ci++) {
            const xi = xf + ci * HWi;
            for (let ky = 0; ky < 3; ky++) {
              const iy = yy * stride + ky - 1;
              if (iy < 0 || iy >= H) { col[p] = 0; col[p + 1] = 0; col[p + 2] = 0; p += 3; continue; }
              const r = xi + iy * Wd, ix = xx * stride - 1;
              col[p] = ix >= 0 ? x[r + ix] : 0;
              col[p + 1] = x[r + ix + 1];
              col[p + 2] = ix + 2 < Wd ? x[r + ix + 2] : 0;
              p += 3;
            }
          }
        }
      }
      gemm4x4(col, HWo, K, w, b, Cout, out, f * outStride);
    }
    return out;
  }

  // Zaman boyunca 1D evrişim (k=3, pad=1): x (F, C, HW) -> out (F, C, HW)
  // Her kare f için (f-1, f, f+1) im2col1d kurulur; w düzeni [Cout][Cin][3].
  function conv1dT(x, Fm, C, HW, w, b, out) {
    const K = C * 3, fStride = C * HW;
    const col = ensureCol(K * HW);
    for (let f = 0; f < Fm; f++) {
      const f0 = f - 1, f1 = f, f2 = f + 1;
      for (let ci = 0; ci < C; ci++) {
        const cOff = ci * HW, q0 = ci * 3;
        if (f0 >= 0) {
          const b0 = f0 * fStride + cOff;
          for (let p = 0; p < HW; p++) col[p * K + q0] = x[b0 + p];
        } else {
          for (let p = 0; p < HW; p++) col[p * K + q0] = 0;
        }
        const b1 = f1 * fStride + cOff;
        for (let p = 0; p < HW; p++) col[p * K + q0 + 1] = x[b1 + p];
        if (f2 < Fm) {
          const b2 = f2 * fStride + cOff;
          for (let p = 0; p < HW; p++) col[p * K + q0 + 2] = x[b2 + p];
        } else {
          for (let p = 0; p < HW; p++) col[p * K + q0 + 2] = 0;
        }
      }
      gemm4x4(col, HW, K, w, b, C, out, f * fStride);
    }
    return out;
  }

  // Kare başına GroupNorm (eps 1e-5) + SiLU
  function gnSiluF(x, Fm, C, HW, G, g, b, out) {
    const cpg = C / G, n = cpg * HW, fStride = C * HW;
    for (let f = 0; f < Fm; f++) {
      const xf = f * fStride;
      for (let gi = 0; gi < G; gi++) {
        const s = xf + gi * n;
        let m = 0;
        for (let i = 0; i < n; i++) m += x[s + i];
        m /= n;
        let v = 0;
        for (let i = 0; i < n; i++) { const d = x[s + i] - m; v += d * d; }
        const inv = 1 / Math.sqrt(v / n + 1e-5);
        for (let c = 0; c < cpg; c++) {
          const ch = gi * cpg + c, gg = g[ch] * inv, bb = b[ch] - m * gg, o = s + c * HW;
          for (let i = 0; i < HW; i++) {
            const z = x[o + i] * gg + bb;
            out[o + i] = z / (1 + Math.exp(-z));
          }
        }
      }
    }
    return out;
  }

  function linear(x, w, b, nin, nout, out) {
    for (let o = 0; o < nout; o++) {
      let s = b[o];
      const wo = o * nin;
      for (let i = 0; i < nin; i++) s += w[wo + i] * x[i];
      out[o] = s;
    }
    return out;
  }
  const silu = (v) => v / (1 + Math.exp(-v));

  function concatF(a, Ca, b, Cb, Fm, HW, out) {
    const sa = Ca * HW, sb = Cb * HW, so = (Ca + Cb) * HW;
    for (let f = 0; f < Fm; f++) {
      const o = f * so;
      out.set(a.subarray(f * sa, (f + 1) * sa), o);
      out.set(b.subarray(f * sb, (f + 1) * sb), o + sa);
    }
    return out;
  }

  function up2F(x, Fm, C, H, Wd, out) {
    const H2 = H * 2, W2 = Wd * 2, FC = Fm * C;
    for (let fc = 0; fc < FC; fc++) {
      const ib = fc * H * Wd, ob = fc * H2 * W2;
      for (let y = 0; y < H2; y++) {
        const irow = ib + (y >> 1) * Wd, orow = ob + y * W2;
        for (let xx = 0; xx < W2; xx++) out[orow + xx] = x[irow + (xx >> 1)];
      }
    }
    return out;
  }

  Model.prototype.tmp = function (name, n) {
    let b = this.buf.get(name);
    if (!b || b.length < n) { b = new Float32Array(n); this.buf.set(name, b); }
    return b.length === n ? b : b.subarray(0, n);
  };

  Model.prototype.res = function (p, x, cin, cout, H, Wd, emb, outName) {
    const W = this.W, G = this.cfg.groups, Fm = this.cfg.F, HW = H * Wd, E = this.cfg.edim;
    const a = gnSiluF(x, Fm, cin, HW, G, W[p + '.n1.weight'], W[p + '.n1.bias'], this.tmp('rA', Fm * cin * HW));
    const h = conv2dF(a, Fm, cin, H, Wd, W[p + '.c1.weight'], W[p + '.c1.bias'], cout, 3, 1, this.tmp('rH', Fm * cout * HW));
    const e = linear(emb, W[p + '.e.weight'], W[p + '.e.bias'], E, cout, this.tmp('rE', cout));
    const fStride = cout * HW;
    for (let f = 0; f < Fm; f++) {
      const hf = f * fStride;
      for (let c = 0; c < cout; c++) {
        const ev = e[c], o = hf + c * HW;
        for (let i = 0; i < HW; i++) h[o + i] += ev;
      }
    }
    const a2 = gnSiluF(h, Fm, cout, HW, G, W[p + '.n2.weight'], W[p + '.n2.bias'], this.tmp('rA2', Fm * cout * HW));
    const out = conv2dF(a2, Fm, cout, H, Wd, W[p + '.c2.weight'], W[p + '.c2.bias'], cout, 3, 1, this.tmp(outName, Fm * cout * HW));
    const tot = Fm * cout * HW;
    if (cin !== cout) {
      const sk = conv2dF(x, Fm, cin, H, Wd, W[p + '.skip.weight'], W[p + '.skip.bias'], cout, 1, 1, this.tmp('rS', tot));
      for (let i = 0; i < tot; i++) out[i] += sk[i];
    } else {
      for (let i = 0; i < tot; i++) out[i] += x[i];
    }
    // zamansal karıştırma (zero-init residual Conv1d k=3)
    const at = gnSiluF(out, Fm, cout, HW, G, W[p + '.nt.weight'], W[p + '.nt.bias'], this.tmp('rAt', tot));
    const ht = conv1dT(at, Fm, cout, HW, W[p + '.ct.weight'], W[p + '.ct.bias'], this.tmp('rHt', tot));
    for (let i = 0; i < tot; i++) out[i] += ht[i];
    return out;
  };

  // Hız tahmini v = eps - x0: x (F*3*H*H), t [0, 1], y (0..n_cls)
  Model.prototype.forward = function (x, t, y) {
    const W = this.W, cfg = this.cfg, Fm = cfg.F, H = cfg.H;
    const H1 = H >> 1, H2 = H >> 2, HW = H * H, HW1 = H1 * H1, HW2 = H2 * H2;
    const [c0, c1, c2] = cfg.ch, E = cfg.edim, TD = cfg.tdim;

    // sinüzoidal zaman gömmesi (t * 1000)
    const half = TD / 2, te = this.tmp('te', TD);
    const ts = t * 1000;
    for (let i = 0; i < half; i++) {
      const f = Math.exp(-Math.log(10000) * i / half), a = ts * f;
      te[i] = Math.sin(a); te[i + half] = Math.cos(a);
    }
    const h1 = linear(te, W['t1.weight'], W['t1.bias'], TD, E, this.tmp('h1', E));
    for (let i = 0; i < E; i++) h1[i] = silu(h1[i]);
    const emb = linear(h1, W['t2.weight'], W['t2.bias'], E, E, this.tmp('emb', E));
    const se = W['sinif.weight'];
    for (let i = 0; i < E; i++) emb[i] = silu(emb[i] + se[y * E + i]);

    const g = conv2dF(x, Fm, 3, H, H, W['giris.weight'], W['giris.bias'], c0, 3, 1, this.tmp('g', Fm * c0 * HW));
    const pos = W['pos'];
    for (let f = 0; f < Fm; f++) {
      const gf = f * c0 * HW, pf = f * c0;
      for (let c = 0; c < c0; c++) {
        const pv = pos[pf + c], o = gf + c * HW;
        for (let i = 0; i < HW; i++) g[o + i] += pv;
      }
    }

    const s0 = this.res('d0', g, c0, c0, H, H, emb, 's0');
    const q0 = conv2dF(s0, Fm, c0, H, H, W['ds0.weight'], W['ds0.bias'], c1, 3, 2, this.tmp('q0', Fm * c1 * HW1));
    const s1 = this.res('d1', q0, c1, c1, H1, H1, emb, 's1');
    const q1 = conv2dF(s1, Fm, c1, H1, H1, W['ds1.weight'], W['ds1.bias'], c2, 3, 2, this.tmp('q1', Fm * c2 * HW2));
    const s2 = this.res('d2', q1, c2, c2, H2, H2, emb, 's2');

    const m1 = this.res('m1', s2, c2, c2, H2, H2, emb, 'm1');
    const m2 = this.res('m2', m1, c2, c2, H2, H2, emb, 'm2');

    const k2 = concatF(m2, c2, s2, c2, Fm, HW2, this.tmp('k2', Fm * 2 * c2 * HW2));
    const u2 = this.res('u2', k2, 2 * c2, c2, H2, H2, emb, 'u2');
    const p2 = up2F(u2, Fm, c2, H2, H2, this.tmp('p2', Fm * c2 * HW1));
    const v1 = conv2dF(p2, Fm, c2, H1, H1, W['us1.weight'], W['us1.bias'], c1, 1, 1, this.tmp('v1', Fm * c1 * HW1));

    const k1 = concatF(v1, c1, s1, c1, Fm, HW1, this.tmp('k1', Fm * 2 * c1 * HW1));
    const u1 = this.res('u1', k1, 2 * c1, c1, H1, H1, emb, 'u1');
    const p1 = up2F(u1, Fm, c1, H1, H1, this.tmp('p1', Fm * c1 * HW));
    const v0 = conv2dF(p1, Fm, c1, H, H, W['us0.weight'], W['us0.bias'], c0, 1, 1, this.tmp('v0', Fm * c0 * HW));

    const k0 = concatF(v0, c0, s0, c0, Fm, HW, this.tmp('k0', Fm * 2 * c0 * HW));
    const u0 = this.res('u0', k0, 2 * c0, c0, H, H, emb, 'u0');

    const a = gnSiluF(u0, Fm, c0, HW, cfg.groups, W['cn.weight'], W['cn.bias'], this.tmp('cnA', Fm * c0 * HW));
    return conv2dF(a, Fm, c0, H, H, W['cikis.weight'], W['cikis.bias'], 3, 3, 1, this.tmp('out', Fm * 3 * HW));
  };

  function rng(seed) {
    let s = seed >>> 0;
    const u = () => {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    return () => {
      let a = u();
      if (a < 1e-12) a = 1e-12;
      return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * u());
    };
  }

  function zamanCizelgesi(adim, shift = 1.5) {
    const ts = [];
    for (let i = 0; i <= adim; i++) {
      const u = 1 - i / adim;
      ts.push(shift !== 1 ? (shift * u) / (1 + (shift - 1) * u) : u);
    }
    ts[0] = 1;
    ts[adim] = 0;
    return ts;
  }

  function gurultu(n, seed) {
    const rand = rng(seed), x = new Float32Array(n);
    for (let i = 0; i < n; i++) x[i] = rand();
    return x;
  }

  // Tek iş parçacıklı Rectified Flow Euler + CFG
  Model.prototype.sample = function (opt) {
    const { sinif, adim = 12, w = 3.5, shift = 1.5, seed = 1, onStep } = opt;
    const N = this.cfg.F * 3 * this.cfg.H * this.cfg.H;
    const bos = this.cfg.n_cls;
    const x = gurultu(N, seed);
    const ts = zamanCizelgesi(adim, shift);
    const vc = new Float32Array(N), x0 = new Float32Array(N);
    for (let i = 0; i < adim; i++) {
      const t = ts[i], dt = t - ts[i + 1];
      vc.set(this.forward(x, t, sinif));
      const vu = w !== 1 ? this.forward(x, t, bos) : null;
      for (let j = 0; j < N; j++) {
        const vel = vu ? vu[j] + w * (vc[j] - vu[j]) : vc[j];
        let est = x[j] - t * vel;
        x0[j] = est < -1 ? -1 : est > 1 ? 1 : est;
        x[j] -= dt * vel;
      }
      if (onStep) onStep(i, adim, x0);
    }
    for (let j = 0; j < N; j++) x[j] = x[j] < -1 ? -1 : x[j] > 1 ? 1 : x[j];
    return x;
  };

  const SINIFLAR = ['roket', 'ufo', 'yanardag', 'havai', 'gemi', 'araba', 'top', 'kedi', 'simsek', 'panda'];
  const api = { Model, rng, gurultu, zamanCizelgesi, SINIFLAR };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.PandaVideoMotor = api;
})(typeof self !== 'undefined' ? self : this);
