"""Panda Çekiyor: minik, sınıf koşullu (2+1)D Video U-Net (Rectified Flow / Flow Matching).

Mimari bilerek sade tutuldu: dikkat (attention) katmanı yok; her artık blokta
kare başına 2D evrişim (uzamsal) + zaman boyunca 1D evrişim (zamansal) + GroupNorm + SiLU.
Böylece aynı ağ tarayıcıda saf JavaScript ile birebir çalıştırılabiliyor (web/engine.js).
Bu dosyadaki her değişiklik web/engine.js'e de yansıtılmalı.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SINIFLAR = [
    "roket", "ufo", "yanardag", "havai", "gemi",
    "araba", "top", "kedi", "simsek", "panda",
]
BOS_SINIF = 10

# Hız/kalite ölçümüne göre güncellenebilir varsayılan yapılandırma
CFG = dict(F=12, H=24, ch=(16, 48, 96), tdim=128, edim=256, groups=8, n_cls=10)


def zaman_gomme(t, dim):
    """Sinüzoidal zaman gömmesi. t: (B,) float [0, 1]. JS'de aynı formül var."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


class ResBlok21D(nn.Module):
    def __init__(self, cin, cout, edim, groups):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.e = nn.Linear(edim, cout)
        self.n2 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else None
        # zamansal karıştırma (zero-init residual: eğitim başında kararlılık)
        self.nt = nn.GroupNorm(groups, cout)
        self.ct = nn.Conv1d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.ct.weight)
        nn.init.zeros_(self.ct.bias)

    def forward(self, x, emb, B, Fm):
        # x: (B*F, cin, H, W), emb: (B*F, edim) (SiLU sonrası)
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.e(emb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        h = h + (self.skip(x) if self.skip is not None else x)
        _, C, H, W = h.shape
        ht = F.silu(self.nt(h))
        ht = ht.view(B, Fm, C, H * W).permute(0, 3, 2, 1).reshape(B * H * W, C, Fm)
        ht = self.ct(ht)
        ht = ht.view(B, H, W, C, Fm).permute(0, 4, 3, 1, 2).reshape(B * Fm, C, H, W)
        return h + ht


class MinikVideoUNet(nn.Module):
    def __init__(self, F=12, H=24, ch=(16, 48, 96), tdim=128, edim=256, groups=8, n_cls=10):
        super().__init__()
        c0, c1, c2 = ch
        self.Fm = F
        self.H = H
        self.tdim = tdim
        self.n_cls = n_cls

        self.t1 = nn.Linear(tdim, edim)
        self.t2 = nn.Linear(edim, edim)
        self.sinif = nn.Embedding(n_cls + 1, edim)
        # kare konum gömmesi (başlangıç/orta/son ayrımı için)
        self.pos = nn.Parameter(torch.zeros(1, F, c0, 1, 1))

        self.giris = nn.Conv2d(3, c0, 3, padding=1)
        # aşağı
        self.d0 = ResBlok21D(c0, c0, edim, groups)
        self.ds0 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)
        self.d1 = ResBlok21D(c1, c1, edim, groups)
        self.ds1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.d2 = ResBlok21D(c2, c2, edim, groups)
        # orta
        self.m1 = ResBlok21D(c2, c2, edim, groups)
        self.m2 = ResBlok21D(c2, c2, edim, groups)
        # yukarı
        self.u2 = ResBlok21D(c2 * 2, c2, edim, groups)
        self.us1 = nn.Conv2d(c2, c1, 1)
        self.u1 = ResBlok21D(c1 * 2, c1, edim, groups)
        self.us0 = nn.Conv2d(c1, c0, 1)
        self.u0 = ResBlok21D(c0 * 2, c0, edim, groups)

        self.cn = nn.GroupNorm(groups, c0)
        self.cikis = nn.Conv2d(c0, 3, 3, padding=1)
        nn.init.zeros_(self.cikis.weight)
        nn.init.zeros_(self.cikis.bias)

    def forward(self, x, t, y):
        # x: (B, F, 3, H, W), t: (B,) [0, 1], y: (B,) long
        B, Fm, C, H, W = x.shape
        emb = F.silu(self.t2(F.silu(self.t1(zaman_gomme(t, self.tdim)))) + self.sinif(y))
        emb_f = emb.repeat_interleave(Fm, dim=0)

        h = self.giris(x.reshape(B * Fm, C, H, W)).view(B, Fm, -1, H, W) + self.pos
        h = h.reshape(B * Fm, -1, H, W)

        s0 = self.d0(h, emb_f, B, Fm)
        s1 = self.d1(self.ds0(s0), emb_f, B, Fm)
        s2 = self.d2(self.ds1(s1), emb_f, B, Fm)

        h = self.m2(self.m1(s2, emb_f, B, Fm), emb_f, B, Fm)

        h = self.u2(torch.cat([h, s2], 1), emb_f, B, Fm)
        h = self.us1(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.u1(torch.cat([h, s1], 1), emb_f, B, Fm)
        h = self.us0(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.u0(torch.cat([h, s0], 1), emb_f, B, Fm)
        out = self.cikis(F.silu(self.cn(h)))
        return out.view(B, Fm, 3, H, W)


def zaman_cizelgesi(adim, shift=1.5):
    """1.0 (saf gürültü) -> 0.0 (temiz) arasında hafif yüksek-gürültü kaydırmalı adımlar."""
    u = torch.linspace(1.0, 0.0, adim + 1, dtype=torch.float64)
    if shift != 1.0:
        ts = (shift * u) / (1.0 + (shift - 1.0) * u)
    else:
        ts = u
    ts[0] = 1.0
    ts[-1] = 0.0
    return ts.tolist()


@torch.no_grad()
def flow_ornekle(model, y, adim=16, w=3.5, shift=1.5, device="cuda", gen=None, ara=None):
    """Rectified Flow Euler örnekleyici + CFG. Çıktı (B, F, 3, H, W) [-1, 1]."""
    B = y.shape[0]
    Fm, H = model.Fm, model.H
    x = torch.randn(B, Fm, 3, H, H, device=device, generator=gen)
    ts = zaman_cizelgesi(adim, shift=shift)
    bos = torch.full_like(y, model.n_cls)
    for i in range(adim):
        t = ts[i]
        t_next = ts[i + 1]
        dt = t - t_next
        tt = torch.full((B,), t, device=device, dtype=torch.float32)
        if w != 1.0:
            v = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, bos]))
            vc, vu = v.chunk(2)
            vel = vu + w * (vc - vu)
        else:
            vel = model(x, tt, y)
        if ara is not None:
            ara(i, (x - t * vel).clamp(-1.0, 1.0))
        x = x - dt * vel
    return x.clamp(-1.0, 1.0)


def parametre_say(m):
    return sum(p.numel() for p in m.parameters())
