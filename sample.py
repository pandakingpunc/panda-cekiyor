"""Eğitilmiş modelden Türkçe sınıf adıyla video (GIF + PNG film şeridi) üretir.

    python sample.py --class ufo --n 4
    python sample.py --class hepsi --n 1 --ckpt runs/final/ema_030000.pt --w 4 --steps 16
"""
import argparse
import os

import numpy as np
from PIL import Image
import torch

from dataset import serit_kaydet
from model import CFG, MinikVideoUNet, SINIFLAR, flow_ornekle


def gif_kaydet(clip_u8, yol, scale=8, fps=8):
    # clip_u8: (F, 3, H, W) uint8
    kareler = []
    for f in range(clip_u8.shape[0]):
        fr = np.transpose(clip_u8[f], (1, 2, 0))
        fr = np.repeat(np.repeat(fr, scale, axis=0), scale, axis=1)
        kareler.append(Image.fromarray(fr).convert("P", palette=Image.ADAPTIVE, colors=256))
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    kareler[0].save(yol, save_all=True, append_images=kareler[1:], duration=int(1000 / fps), loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="sinif", default="hepsi")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--w", type=float, default=3.5)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ckpt", default="model/panda-cekiyor-20000.pt")
    ap.add_argument("--out", default="cekilenler")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = ck.get("cfg", CFG)
    m = MinikVideoUNet(**cfg).to(dev).eval()
    m.load_state_dict(ck["ema"])

    if a.sinif == "hepsi":
        y = torch.arange(len(SINIFLAR), device=dev).repeat_interleave(a.n)
        adlar = [f"{s}_{i}" for s in SINIFLAR for i in range(a.n)]
    else:
        assert a.sinif in SINIFLAR, f"bilinmeyen sınıf: {a.sinif} ({', '.join(SINIFLAR)})"
        ci = SINIFLAR.index(a.sinif)
        y = torch.full((a.n,), ci, device=dev, dtype=torch.long)
        adlar = [f"{a.sinif}_{i}" for i in range(a.n)]

    g = torch.Generator(device=dev).manual_seed(a.seed)
    x = flow_ornekle(m, y, adim=a.steps, w=a.w, shift=1.5, device=dev, gen=g)
    u8 = ((x + 1.0) * 127.5 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()

    os.makedirs(a.out, exist_ok=True)
    serit_kaydet(u8, os.path.join(a.out, f"{a.sinif}-serit.png"), scale=4, pad=2)
    for i, ad in enumerate(adlar):
        gif_kaydet(u8[i], os.path.join(a.out, f"{ad}.gif"), scale=8, fps=a.fps)
    print(f"kaydedildi: {len(adlar)} GIF + şerit -> {a.out}/")


if __name__ == "__main__":
    main()
