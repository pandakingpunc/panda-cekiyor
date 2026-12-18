"""Panda Çekiyor eğitimi: 10 komik sahne üzerinde (2+1)D Rectified Flow video modeli.

    python train.py --steps 300 --out runs/smoke --grid 150 --ckpt 300 --warmup 50
    python train.py --steps 30000 --out runs/final --grid 1000 --ckpt 2000
    python train.py --steps 30000 --out runs/final --resume
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from dataset import serit_kaydet, veri_uret
from model import BOS_SINIF, CFG, MinikVideoUNet, SINIFLAR, flow_ornekle, parametre_say


def veri_yukle(yol, n_per_class, device):
    if not os.path.exists(yol):
        print(f"veri yok, üretiliyor ({n_per_class}/sınıf)...", flush=True)
        X, Y = veri_uret(n_per_class=n_per_class, Fm=CFG["F"], H=CFG["H"], seed=42, device=device)
        os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
        torch.save({"X": X, "Y": Y, "F": CFG["F"], "H": CFG["H"], "seed": 42, "siniflar": SINIFLAR}, yol)
    else:
        d = torch.load(yol, map_location="cpu", weights_only=True)
        X, Y = d["X"], d["Y"]
    assert X.shape[1] == CFG["F"] and X.shape[3] == CFG["H"], f"veri şekli uyumsuz: {tuple(X.shape)} vs {CFG}"
    Y = Y.long()
    on_gpu = False
    if device == "cuda":
        free_b, _ = torch.cuda.mem_get_info()
        need_b = X.numel() + Y.numel() * 8
        # aktivasyon ve EMA için en az 3 GB boşluk bırak
        if free_b - need_b > 3.0 * (1024 ** 3):
            X = X.to(device)
            Y = Y.to(device)
            on_gpu = True
        else:
            X = X.pin_memory()
            Y = Y.pin_memory()
    return X, Y, on_gpu


def ornek_kaydet(ema, yol, device, adim=16, w=3.5):
    g = torch.Generator(device=device).manual_seed(1234)
    y = torch.arange(CFG["n_cls"], device=device)
    ema.eval()
    x = flow_ornekle(ema, y, adim=adim, w=w, shift=1.5, device=device, gen=g)
    u8 = ((x + 1.0) * 127.5 + 0.5).clamp(0, 255).to(torch.uint8)
    serit_kaydet(u8, yol, scale=4, pad=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--p_uncond", type=float, default=0.12)
    ap.add_argument("--out", default="runs/final")
    ap.add_argument("--data", default="data/clips.pt")
    ap.add_argument("--n_per_class", type=int, default=10000)
    ap.add_argument("--ckpt", type=int, default=2000)
    ap.add_argument("--grid", type=int, default=1000)
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    if device == "cuda":
        torch.backends.cudnn.benchmark = a.benchmark
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(os.path.join(a.out, "samples"), exist_ok=True)

    X, Y, on_gpu = veri_yukle(a.data, a.n_per_class, device)
    model = MinikVideoUNet(**CFG).to(device)
    ema = MinikVideoUNet(**CFG).to(device)
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, fused=(device == "cuda"))

    adim0 = 0
    son = os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(son):
        ck = torch.load(son, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        adim0 = ck["step"]
        torch.set_rng_state(ck["rng"].cpu())
        print(f"devam: adım {adim0}", flush=True)

    n_param = parametre_say(model)
    print(f"cihaz: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})", flush=True)
    print(f"parametre: {n_param:,} (fp16 ~{n_param * 2 / 1e6:.2f} MB, html ~{n_param * 2 * 1.34 / 1e6:.2f} MB)", flush=True)
    print(f"veri: {X.shape[0]:,} klip, {CFG['F']}x{CFG['H']}x{CFG['H']} ({'VRAM' if on_gpu else 'CPU->GPU'}), bs {a.bs}, hedef {a.steps}", flush=True)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = (s - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))))

    log = open(os.path.join(a.out, "log.jsonl"), "a", encoding="utf-8")
    t_bas = time.time()
    kayip_top, kayip_n = 0.0, 0
    model.train()
    idx_dev = device if on_gpu else "cpu"

    for s in range(adim0, a.steps):
        idx = torch.randint(0, X.shape[0], (a.bs,), device=idx_dev)
        xb = X[idx]
        yb = Y[idx]
        if not on_gpu and device == "cuda":
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
        x0 = xb.float().mul_(1.0 / 127.5).sub_(1.0)
        # rastgele yatay aynalama
        flip = torch.rand(a.bs, device=device) < 0.5
        x0 = torch.where(flip[:, None, None, None, None], x0.flip(4), x0)

        y = yb.clone()
        y[torch.rand(a.bs, device=device) < a.p_uncond] = BOS_SINIF

        # %85 logit-normal(0, 1) + %15 üniform(0, 1): uçlar da ortalar da net
        t_ln = torch.sigmoid(torch.randn(a.bs, device=device))
        t_u = torch.rand(a.bs, device=device)
        t = torch.where(torch.rand(a.bs, device=device) < 0.85, t_ln, t_u).clamp(1e-4, 1.0 - 1e-4)

        eps = torch.randn_like(x0)
        tv = t[:, None, None, None, None]
        xt = (1.0 - tv) * x0 + tv * eps
        hedef = eps - x0

        cur_lr = lr_at(s)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = model(xt, t, y)
        loss = F.mse_loss(pred.float(), hedef)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            d = min(a.ema, (1 + s) / (10 + s))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1.0 - d)

        if s % 25 == 0 or s == a.steps - 1:
            kayip_top += loss.item()
            kayip_n += 1
        adim = s + 1
        if adim % 100 == 0 or adim == a.steps:
            gecen = time.time() - t_bas
            hiz = (adim - adim0) / gecen
            kalan = (a.steps - adim) / hiz
            ort = kayip_top / max(1, kayip_n)
            print(f"adım {adim:6d}/{a.steps}  kayıp {ort:.4f}  lr {cur_lr:.2e}  {hiz:.1f} adım/sn  kalan ~{kalan/60:.1f} dk", flush=True)
            log.write(json.dumps({"step": adim, "loss": round(ort, 5), "lr": cur_lr, "sec": round(gecen, 1)}) + "\n")
            log.flush()
            kayip_top, kayip_n = 0.0, 0
        if adim % a.grid == 0 or adim == a.steps:
            yol = os.path.join(a.out, "samples", f"adim_{adim:06d}.png")
            ornek_kaydet(ema, yol, device)
            model.train()
            print(f"  şerit: {yol}", flush=True)
        if adim % a.ckpt == 0 or adim == a.steps:
            ck = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                  "step": adim, "rng": torch.get_rng_state(), "cfg": CFG}
            torch.save(ck, son + ".tmp")
            os.replace(son + ".tmp", son)
            torch.save({"ema": ema.state_dict(), "step": adim, "cfg": CFG},
                       os.path.join(a.out, f"ema_{adim:06d}.pt"))
    log.close()
    print(f"bitti: {(time.time() - t_bas) / 60:.1f} dk", flush=True)


if __name__ == "__main__":
    main()
