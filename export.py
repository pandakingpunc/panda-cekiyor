"""Seçilen checkpoint'in EMA ağırlıklarını tarayıcı için dışa aktarır.

    python export.py runs/final/ema_030000.pt

Çıktı: web/weights/panda-cekiyor.bin (float32 düz) + .json (tensör adı/şekil/ofset)
       web/weights/parity.json (JS motoru için eşlik testi)
"""
import json
import os
import sys

import numpy as np
import torch

from model import CFG, MinikVideoUNet, SINIFLAR, parametre_say


def main():
    yol = sys.argv[1] if len(sys.argv) > 1 else "runs/final/last.pt"
    ck = torch.load(yol, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", CFG)
    m = MinikVideoUNet(**cfg).eval()
    m.load_state_dict(ck["ema"])
    os.makedirs("web/weights", exist_ok=True)

    tens, parcalar, off = {}, [], 0
    for k, v in m.state_dict().items():
        a = v.float().numpy().ravel()
        tens[k] = {"shape": list(v.shape), "off": off}
        parcalar.append(a)
        off += a.size
    flat = np.concatenate(parcalar).astype(np.float32)
    flat.tofile("web/weights/panda-cekiyor.bin")
    meta = {
        "cfg": {
            "F": int(cfg["F"]), "H": int(cfg["H"]),
            "ch": [int(c) for c in cfg["ch"]],
            "tdim": int(cfg["tdim"]), "edim": int(cfg["edim"]),
            "groups": int(cfg["groups"]), "n_cls": int(cfg.get("n_cls", 10)),
        },
        "siniflar": SINIFLAR,
        "tensors": tens,
        "params": int(parametre_say(m)),
        "step": int(ck.get("step", 0)),
        "kaynak": os.path.basename(yol),
    }
    with open("web/weights/panda-cekiyor.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    # eşlik testi: sabit girdi
    g = torch.Generator().manual_seed(7)
    x = torch.randn(1, cfg["F"], 3, cfg["H"], cfg["H"], generator=g)
    vakalar = []
    for t, y in [(0.95, 0), (0.50, 10), (0.12, 9)]:
        with torch.no_grad():
            v = m(x, torch.tensor([float(t)]), torch.tensor([y]))
        vakalar.append({"t": t, "y": y, "out": v.numpy().ravel().tolist()})
    with open("web/weights/parity.json", "w", encoding="utf-8") as f:
        json.dump({"x": x.numpy().ravel().tolist(), "cases": vakalar}, f)
    print(f"dışa aktarıldı: {meta['params']:,} parametre, adım {meta['step']} -> web/weights/")


if __name__ == "__main__":
    main()
