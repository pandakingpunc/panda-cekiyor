// JS motoru PyTorch ile aynı sayıları veriyor mu? (export.py'nin yazdığı parity.json ile)
//   node dev/parity.mjs
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { Model } = require('../web/engine.js');

const meta = JSON.parse(readFileSync('web/weights/panda-cekiyor.json', 'utf8'));
const buf = readFileSync('web/weights/panda-cekiyor.bin');
const f32 = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength >> 2);
const m = new Model({ cfg: meta.cfg, tensors: meta.tensors, f32 });
const P = JSON.parse(readFileSync('web/weights/parity.json', 'utf8'));
const x = Float32Array.from(P.x);
let kotu = 0;
for (const c of P.cases) {
  const out = m.forward(x, c.t, c.y);
  let maxd = 0, maxv = 0;
  for (let i = 0; i < out.length; i++) {
    maxd = Math.max(maxd, Math.abs(out[i] - c.out[i]));
    maxv = Math.max(maxv, Math.abs(c.out[i]));
  }
  const ok = maxd < 1e-3 * Math.max(1, maxv);
  if (!ok) kotu++;
  console.log(`t=${c.t} y=${c.y}: en büyük fark ${maxd.toExponential(2)} (ölçek ${maxv.toFixed(3)}) ${ok ? 'TAMAM' : 'HATALI'}`);
}
// ısınma + hız ölçümü
m.forward(x, 0.5, 0);
const t0 = performance.now();
const N = 5;
for (let i = 0; i < N; i++) m.forward(x, 0.5, 0);
console.log(`bir ileri geçiş: ${((performance.now() - t0) / N).toFixed(1)} ms`);
process.exit(kotu ? 1 : 0);
