// web/* + web/weights/panda-cekiyor.{bin,json} -> tek dosya index.html (ağırlıklar float16, base64)
//   node build.mjs
import { readFileSync, writeFileSync, existsSync } from 'node:fs';

const oku = (p) => readFileSync(p, 'utf8');
const binYol = 'web/weights/panda-cekiyor.bin', metaYol = 'web/weights/panda-cekiyor.json';
if (!existsSync(binYol) || !existsSync(metaYol)) {
  console.error('Ağırlık yok. Önce: python export.py runs/final/<checkpoint>.pt');
  process.exit(1);
}

// float32 -> float16 (en yakına yuvarlama)
function f16(f32) {
  const out = new Uint16Array(f32.length), fv = new Float32Array(1), iv = new Uint32Array(fv.buffer);
  for (let i = 0; i < f32.length; i++) {
    fv[0] = f32[i];
    const x = iv[0], s = (x >>> 16) & 0x8000;
    let e = ((x >>> 23) & 0xff) - 127 + 15, m = x & 0x7fffff;
    if (e >= 31) { out[i] = s | 0x7c00; continue; }
    if (e <= 0) {
      if (e < -10) { out[i] = s; continue; }
      m = (m | 0x800000) >> (1 - e);
      out[i] = s | ((m + 0x1000) >> 13);
      continue;
    }
    let h = s | (e << 10) | (m >> 13);
    if (m & 0x1000) h++;
    out[i] = h;
  }
  return out;
}

const meta = JSON.parse(oku(metaYol));
const buf = readFileSync(binYol);
const w = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength >> 2);
const h = f16(w);
const veri = { meta, f16: Buffer.from(h.buffer).toString('base64') };

const kac = (s) => s.replace(/<\/script/gi, '<\\/script');
let html = oku('web/template.html')
  .replace('<!--PANDA:STYLE-->', () => `<style>\n${oku('web/style.css')}</style>`)
  .replace('<!--PANDA:SCRIPTS-->', () =>
    `<script id="motorKod">\n${kac(oku('web/engine.js'))}</script>\n` +
    `<script>\n${kac(oku('web/gif.js'))}</script>\n` +
    `<script>window.PANDA_VERI = ${JSON.stringify(veri)};</script>\n` +
    `<script>\n${kac(oku('web/app.js'))}</script>`);
writeFileSync('index.html', html);
console.log(`index.html: ${(html.length / 1e6).toFixed(2)} MB · ${meta.params.toLocaleString('tr-TR')} parametre · adım ${meta.step}`);
