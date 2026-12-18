"""Eğitim boyunca tek bir sahnenin gelişimini alt alta birleştirir (README için).

    python dev/gelisim.py --sinif ufo --adimlar 1000,2000,5000,10000,20000 --out docs/gelisim-ufo.png
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import SINIFLAR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sinif", default="ufo")
    ap.add_argument("--dir", default="runs/final/samples")
    ap.add_argument("--smoke", default="runs/smoke/samples/adim_000300.png")
    ap.add_argument("--adimlar", default="1000,2000,5000,10000,20000")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--pad", type=int, default=2)
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ci = SINIFLAR.index(a.sinif)
    hs = a.H * a.scale
    pad = a.pad
    adimlar = [int(x) for x in a.adimlar.split(",") if x.strip()]
    kaynaklar = []
    if a.smoke and os.path.exists(a.smoke):
        kaynaklar.append((300, a.smoke))
    for st in adimlar:
        yol = os.path.join(a.dir, f"adim_{st:06d}.png")
        if os.path.exists(yol):
            kaynaklar.append((st, yol))
    assert kaynaklar, "hiç örnek şerit bulunamadı"

    satirlar = []
    for st, yol in kaynaklar:
        im = Image.open(yol).convert("RGB")
        y0 = pad + ci * (hs + pad)
        crop = im.crop((0, y0, im.width, y0 + hs))
        satirlar.append((st, crop))

    etiket_w = 78
    W = satirlar[0][1].width + etiket_w
    H_tot = len(satirlar) * (hs + pad) + pad
    tuval = Image.new("RGB", (W, H_tot), (16, 18, 16))
    draw = ImageDraw.Draw(tuval)
    for i, (st, crop) in enumerate(satirlar):
        y = pad + i * (hs + pad)
        tuval.paste(crop, (etiket_w, y))
        draw.text((8, y + hs // 2 - 6), f"{st:,}".replace(",", "."), fill=(180, 220, 160))

    out = a.out or f"docs/gelisim-{a.sinif}.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tuval.save(out)
    print(f"kaydedildi: {out} ({len(satirlar)} satır)")


if __name__ == "__main__":
    main()
