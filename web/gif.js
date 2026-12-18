// Sıfır kütüphaneli saf JavaScript GIF89a kodlayıcı (median-cut 256 renk + LZW).
// Girdi: frames = Float32Array (F * 3 * H * W, [-1, 1], FCHW), F, H, W, scale, fps.
// Çıktı: Uint8Array (geçerli GIF89a baytları, sonsuz döngülü).
(function (root) {
  'use strict';

  function medianCut(pixels, maxColors) {
    // pixels: Uint8Array(N * 3)
    const n = pixels.length / 3;
    const idx = new Int32Array(n);
    for (let i = 0; i < n; i++) idx[i] = i;

    function kutu(start, end) {
      let r0 = 255, r1 = 0, g0 = 255, g1 = 0, b0 = 255, b1 = 0;
      for (let i = start; i < end; i++) {
        const p = idx[i] * 3;
        const r = pixels[p], g = pixels[p + 1], b = pixels[p + 2];
        if (r < r0) r0 = r; if (r > r1) r1 = r;
        if (g < g0) g0 = g; if (g > g1) g1 = g;
        if (b < b0) b0 = b; if (b > b1) b1 = b;
      }
      const dr = r1 - r0, dg = g1 - g0, db = b1 - b0;
      const axis = dr >= dg && dr >= db ? 0 : (dg >= db ? 1 : 2);
      return { start, end, range: Math.max(dr, dg, db), axis };
    }

    const boxes = [kutu(0, n)];
    while (boxes.length < maxColors) {
      let best = -1, bestScore = 0;
      for (let i = 0; i < boxes.length; i++) {
        const bx = boxes[i], cnt = bx.end - bx.start;
        if (cnt < 2 || bx.range === 0) continue;
        const sc = bx.range * Math.sqrt(cnt);
        if (sc > bestScore) { bestScore = sc; best = i; }
      }
      if (best < 0) break;
      const bx = boxes.splice(best, 1)[0];
      const sub = idx.subarray(bx.start, bx.end);
      const ax = bx.axis;
      sub.sort((a, b) => pixels[a * 3 + ax] - pixels[b * 3 + ax]);
      const mid = (bx.start + bx.end) >> 1;
      boxes.push(kutu(bx.start, mid), kutu(mid, bx.end));
    }

    const pal = new Uint8Array(maxColors * 3);
    for (let i = 0; i < boxes.length; i++) {
      const bx = boxes[i], cnt = bx.end - bx.start;
      let sr = 0, sg = 0, sb = 0;
      for (let j = bx.start; j < bx.end; j++) {
        const p = idx[j] * 3;
        sr += pixels[p]; sg += pixels[p + 1]; sb += pixels[p + 2];
      }
      pal[i * 3] = Math.round(sr / cnt);
      pal[i * 3 + 1] = Math.round(sg / cnt);
      pal[i * 3 + 2] = Math.round(sb / cnt);
    }
    return { pal, count: boxes.length };
  }

  let DICT = null;

  function lzwEncode(indices, minCodeSize, out) {
    const clear = 1 << minCodeSize;
    const eoi = clear + 1;
    out.push(minCodeSize);

    let codeSize = minCodeSize + 1;
    let nextCode = eoi + 1;
    let bitBuf = 0, bitCnt = 0;
    const block = [];

    function flushBlock() {
      if (!block.length) return;
      out.push(block.length);
      for (let i = 0; i < block.length; i++) out.push(block[i]);
      block.length = 0;
    }
    function writeCode(code) {
      bitBuf |= code << bitCnt;
      bitCnt += codeSize;
      while (bitCnt >= 8) {
        block.push(bitBuf & 255);
        bitBuf >>= 8;
        bitCnt -= 8;
        if (block.length === 255) flushBlock();
      }
    }

    if (!DICT) { DICT = new Int32Array(4096 * 256); DICT.fill(-1); }
    const dict = DICT;
    const used = [];
    function reset() {
      for (let i = 0; i < used.length; i++) dict[used[i]] = -1;
      used.length = 0;
      codeSize = minCodeSize + 1;
      nextCode = eoi + 1;
    }

    writeCode(clear);
    let prefix = indices[0];
    for (let i = 1; i < indices.length; i++) {
      const k = indices[i];
      const key = (prefix << 8) | k;
      const found = dict[key];
      if (found !== -1) {
        prefix = found;
      } else {
        writeCode(prefix);
        if (nextCode < 4096) {
          dict[key] = nextCode++;
          used.push(key);
          if (nextCode > (1 << codeSize) && codeSize < 12) codeSize++;
        } else {
          writeCode(clear);
          reset();
        }
        prefix = k;
      }
    }
    writeCode(prefix);
    writeCode(eoi);
    if (bitCnt > 0) block.push(bitBuf & 255);
    flushBlock();
    out.push(0); // blok sonlandırıcı
    for (let i = 0; i < used.length; i++) dict[used[i]] = -1;
  }

  function encodeGif(clipF32, Fm, H, W, scale = 10, fps = 8) {
    const HW = H * W;
    const rgb = new Uint8Array(Fm * HW * 3);
    for (let f = 0; f < Fm; f++) {
      const fb = f * 3 * HW, ob = f * HW * 3;
      for (let p = 0; p < HW; p++) {
        for (let c = 0; c < 3; c++) {
          const v = Math.round((clipF32[fb + c * HW + p] + 1) * 127.5);
          rgb[ob + p * 3 + c] = v < 0 ? 0 : v > 255 ? 255 : v;
        }
      }
    }
    const { pal, count } = medianCut(rgb, 256);
    const smallIdx = new Uint8Array(Fm * HW);
    for (let i = 0; i < Fm * HW; i++) {
      const r = rgb[i * 3], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2];
      let bi = 0, bd = 1e9;
      for (let k = 0; k < count; k++) {
        const dr = r - pal[k * 3], dg = g - pal[k * 3 + 1], db = b - pal[k * 3 + 2];
        const d = dr * dr + dg * dg + db * db;
        if (d < bd) { bd = d; bi = k; if (d === 0) break; }
      }
      smallIdx[i] = bi;
    }

    const Wo = W * scale, Ho = H * scale;
    const delayCs = Math.max(2, Math.round(100 / fps));
    const out = [];
    const str = (s) => { for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i)); };
    const u16 = (v) => { out.push(v & 255, (v >> 8) & 255); };

    // başlık + mantıksal ekran + global 256 renk tablosu
    str('GIF89a');
    u16(Wo); u16(Ho);
    out.push(0xF7, 0, 0); // GCT var, 8-bit renk, 2^(7+1)=256 giriş
    for (let i = 0; i < pal.length; i++) out.push(pal[i]);

    // Netscape 2.0 sonsuz döngü
    out.push(0x21, 0xFF, 11);
    str('NETSCAPE2.0');
    out.push(3, 1, 0, 0, 0);

    const big = new Uint8Array(Wo * Ho);
    for (let f = 0; f < Fm; f++) {
      const fb = f * HW;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const ci = smallIdx[fb + y * W + x];
          const y0 = y * scale, x0 = x * scale;
          for (let dy = 0; dy < scale; dy++) {
            const row = (y0 + dy) * Wo + x0;
            for (let dx = 0; dx < scale; dx++) big[row + dx] = ci;
          }
        }
      }
      // Graphic Control Extension
      out.push(0x21, 0xF9, 4, 0x04);
      u16(delayCs);
      out.push(0, 0);
      // Image Descriptor
      out.push(0x2C);
      u16(0); u16(0); u16(Wo); u16(Ho);
      out.push(0);
      lzwEncode(big, 8, out);
    }
    out.push(0x3B); // GIF sonu
    return new Uint8Array(out);
  }

  const api = { encodeGif };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.PandaGif = api;
})(typeof self !== 'undefined' ? self : this);
