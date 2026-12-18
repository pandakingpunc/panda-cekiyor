"""Panda Çekiyor: 10 komik sahne için GPU/CPU vektörize prosedürel video üreteci.

Tüm sahneler normalize [0, 1] koordinatlarda, yumuşak kenarlı SDF/primitiflerle
PyTorch üzerinde toplu (batch) olarak çizilir. Gerçek kamera görüntüsü değildir;
sıfırdan video difüzyonu eğitmek için bol çeşitlilikli, lisanssız (CC BY-NC-SA 4.0
olarak yayınlanacak kendi üretimimiz) mini klipler üretir.

    python dataset.py --n 10000 --F 12 --H 24 --out data/clips.pt --preview docs/veri-ornek.png
"""
import argparse
import math
import os
import time

import numpy as np
from PIL import Image
import torch

SINIFLAR = [
    "roket", "ufo", "yanardag", "havai", "gemi",
    "araba", "top", "kedi", "simsek", "panda",
]
BOS_SINIF = 10


# ---- temel çizim yardımcıları ----
# Koordinatlar: xx, yy şekli (1, 1, H, W) veya (B, F, H, W), [0, 1] (y aşağı).
# Renkler: (B, F, 3, 1, 1) veya (B, 1, 3, 1, 1) veya (1, 1, 3, 1, 1) ya da (r, g, b) tuple.

def _col(c, dev):
    if isinstance(c, (tuple, list)):
        return torch.tensor(c, device=dev, dtype=torch.float32).view(1, 1, 3, 1, 1)
    if c.ndim == 2:  # (B, 3)
        return c[:, None, :, None, None]
    if c.ndim == 3:  # (B, F, 3)
        return c[:, :, :, None, None]
    return c


def paint(img, mask, color, alpha=1.0):
    """mask: (..., H, W) -> (B, F, 1, H, W). alpha: float veya tensor."""
    m = mask.unsqueeze(-3).clamp(0.0, 1.0)
    if not isinstance(alpha, (int, float)) or alpha != 1.0:
        a = alpha
        if torch.is_tensor(a):
            while a.ndim < 5:
                a = a.unsqueeze(-1)
        m = m * a
    c = _col(color, img.device)
    img.mul_(1.0 - m).add_(c * m)


def glow(img, mask, color, strength=1.0):
    m = mask.unsqueeze(-3).clamp(0.0, 1.0) * strength
    c = _col(color, img.device)
    img.add_(c * m).clamp_(0.0, 1.0)


def circle(xx, yy, cx, cy, r, aa):
    d = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + 1e-8)
    return ((r - d) / aa + 0.5).clamp(0.0, 1.0)


def ellipse(xx, yy, cx, cy, rx, ry, aa):
    nx = (xx - cx) / rx.clamp(min=1e-4)
    ny = (yy - cy) / ry.clamp(min=1e-4)
    d = (torch.sqrt(nx * nx + ny * ny + 1e-8) - 1.0) * torch.minimum(rx, ry)
    return (-d / aa + 0.5).clamp(0.0, 1.0)


def rect(xx, yy, cx, cy, hw, hh, aa):
    dx = (xx - cx).abs() - hw
    dy = (yy - cy).abs() - hh
    d = torch.maximum(dx, dy)
    return (-d / aa + 0.5).clamp(0.0, 1.0)


def rot_rect(xx, yy, cx, cy, hw, hh, ang, aa):
    ca = torch.cos(ang)
    sa = torch.sin(ang)
    tx = (xx - cx) * ca + (yy - cy) * sa
    ty = -(xx - cx) * sa + (yy - cy) * ca
    d = torch.maximum(tx.abs() - hw, ty.abs() - hh)
    return (-d / aa + 0.5).clamp(0.0, 1.0)


def seg(xx, yy, x0, y0, x1, y1, r, aa):
    pax, pay = xx - x0, yy - y0
    bax, bay = x1 - x0, y1 - y0
    h = ((pax * bax + pay * bay) / (bax * bax + bay * bay + 1e-8)).clamp(0.0, 1.0)
    d = torch.sqrt((pax - bax * h) ** 2 + (pay - bay * h) ** 2 + 1e-8)
    return ((r - d) / aa + 0.5).clamp(0.0, 1.0)


def _edge(xx, yy, ax, ay, bx, by):
    ex, ey = bx - ax, by - ay
    ln = torch.sqrt(ex * ex + ey * ey + 1e-8)
    return ((xx - ax) * ey - (yy - ay) * ex) / ln


def tri(xx, yy, x0, y0, x1, y1, x2, y2, aa):
    # yön bağımsız iç/dış (işaretli üçgen kenar mesafesi)
    e0 = _edge(xx, yy, x0, y0, x1, y1)
    e1 = _edge(xx, yy, x1, y1, x2, y2)
    e2 = _edge(xx, yy, x2, y2, x0, y0)
    s_pos = torch.minimum(torch.minimum(e0, e1), e2)
    s_neg = torch.minimum(torch.minimum(-e0, -e1), -e2)
    # köşe sırasına göre doğru işareti seç
    area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    d = torch.where(area < 0, s_pos, s_neg)
    return (d / aa + 0.5).clamp(0.0, 1.0)


def sky_grad(B, Fm, H, W, yy, top, bot, dev):
    # top, bot: (B, 3)
    t = yy.unsqueeze(2)  # (1, 1, 1, H, W)
    c0 = top[:, None, :, None, None]
    c1 = bot[:, None, :, None, None]
    return (c0 * (1.0 - t) + c1 * t).expand(B, Fm, 3, H, W).clone()


def pick(pal, idx):
    # pal: (K, 3), idx: (B,)
    return pal[idx]


def rand_u(B, lo, hi, dev):
    return lo + (hi - lo) * torch.rand(B, 1, 1, 1, device=dev)


def rand_b(B, p, dev):
    return (torch.rand(B, 1, 1, 1, device=dev) < p).float()


def add_stars(img, xx, yy, t, B, n_stars, aa, vis=None):
    dev = img.device
    for _ in range(n_stars):
        sx = rand_u(B, 0.04, 0.96, dev)
        sy = rand_u(B, 0.04, 0.62, dev)
        ph = rand_u(B, 0.0, 6.28, dev)
        tw = 0.45 + 0.55 * (0.5 + 0.5 * torch.sin(t * 10.0 + ph))
        if vis is not None:
            tw = tw * vis
        m = circle(xx, yy, sx, sy, 0.018, aa)
        glow(img, m * tw, (1.0, 0.98, 0.88), 0.95)


def add_cloud(img, xx, yy, t, cx0, cy, spd, sc, col, aa):
    cx = (cx0 + spd * t) % 1.3 - 0.15
    m = torch.maximum(
        ellipse(xx, yy, cx, cy, 0.11 * sc, 0.048 * sc, aa),
        torch.maximum(
            ellipse(xx, yy, cx - 0.06 * sc, cy + 0.012 * sc, 0.065 * sc, 0.036 * sc, aa),
            ellipse(xx, yy, cx + 0.065 * sc, cy + 0.014 * sc, 0.065 * sc, 0.034 * sc, aa),
        ),
    )
    paint(img, m, col, 0.9)


# ---- 10 sahne ----

def sahne_roket(B, Fm, H, W, xx, yy, t, dev):
    aa = 0.72 / H
    # gökyüzü modu: gündüz / gün batımı / gece
    mode = torch.randint(0, 3, (B,), device=dev)
    tops = torch.tensor([[0.12, 0.42, 0.88], [0.22, 0.14, 0.42], [0.03, 0.06, 0.18]], device=dev)
    bots = torch.tensor([[0.58, 0.84, 0.98], [0.98, 0.48, 0.24], [0.09, 0.15, 0.34]], device=dev)
    top = tops[mode] + (torch.rand(B, 3, device=dev) - 0.5) * 0.08
    bot = bots[mode] + (torch.rand(B, 3, device=dev) - 0.5) * 0.08
    img = sky_grad(B, Fm, H, W, yy, top.clamp(0, 1), bot.clamp(0, 1), dev)

    # gece yıldızları + gündüz bulutu
    is_night = (mode == 2).float().view(B, 1, 1, 1)
    add_stars(img, xx, yy, t, B, 9, aa, vis=is_night)
    if True:
        add_cloud(img, xx, yy, t, rand_u(B, 0.0, 1.0, dev), rand_u(B, 0.14, 0.34, dev),
                  rand_u(B, 0.05, 0.12, dev), rand_u(B, 0.7, 1.1, dev) * (1.0 - is_night).clamp(min=0.001), (0.94, 0.96, 0.99), aa)

    # zemin + fırlatma rampası
    gy = rand_u(B, 0.78, 0.87, dev)
    gcol = pick(torch.tensor([[0.22, 0.52, 0.22], [0.46, 0.42, 0.36], [0.14, 0.28, 0.18]], device=dev), mode)
    paint(img, ((yy - gy) / aa + 0.5), gcol)

    # roket yörüngesi (hafif eğimli ve ivmeli kalkış + sarsıntı)
    x0 = rand_u(B, 0.28, 0.72, dev)
    tilt = rand_u(B, -0.26, 0.26, dev)  # bazen komik eğik!
    accel = rand_u(B, 0.85, 1.35, dev)
    sc = rand_u(B, 0.82, 1.18, dev)
    prog = 0.08 * t + accel * (t ** 2.15)
    shake = torch.sin(t * 53.0 + rand_u(B, 0, 6.28, dev)) * 0.012 * (1.0 - 0.5 * t)
    rx = x0 + tilt * prog + shake
    ry = (gy - 0.10 * sc) - 0.92 * prog

    # fırlatma kulesi (sabit)
    side = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.5, -1.0, 1.0)
    tx = x0 + side * 0.14 * sc
    paint(img, rect(xx, yy, tx, gy - 0.12, torch.full_like(sc, 0.016), torch.full_like(sc, 0.13), aa), (0.45, 0.48, 0.52))
    paint(img, rect(xx, yy, x0, gy - 0.01, 0.12 * sc, torch.full_like(sc, 0.022), aa), (0.32, 0.34, 0.38))

    # duman bulutları (rampada yayılan ve yükselen)
    for k in range(8):
        dt = (t - k * 0.07).clamp(min=0.0)
        act = (t > k * 0.04).float()
        sx = x0 + rand_u(B, -0.22, 0.22, dev) * (0.2 + dt * 1.4)
        sy = gy - rand_u(B, 0.01, 0.09, dev) - dt * rand_u(B, 0.02, 0.16, dev)
        sr = (0.045 + dt * rand_u(B, 0.08, 0.16, dev)) * sc
        m = circle(xx, yy, sx, sy, sr, aa) * act * (1.0 - 0.55 * dt)
        shade = rand_u(B, 0.72, 0.92, dev)
        paint(img, m, torch.cat([shade, shade, shade], dim=1)[:, :, 0, 0], 0.65)

    # roket rengi
    body_pal = torch.tensor([[0.94, 0.95, 0.97], [0.95, 0.86, 0.22], [0.85, 0.92, 0.98], [0.96, 0.30, 0.25]], device=dev)
    nose_pal = torch.tensor([[0.92, 0.18, 0.18], [0.16, 0.50, 0.95], [0.98, 0.54, 0.10], [0.20, 0.80, 0.42]], device=dev)
    bcol = body_pal[torch.randint(0, len(body_pal), (B,), device=dev)]
    ncol = nose_pal[torch.randint(0, len(nose_pal), (B,), device=dev)]

    ang = -tilt * 0.8
    ca, sa = torch.cos(ang), torch.sin(ang)
    # roket lokal koordinatları
    lx = (xx - rx) * ca + (yy - ry) * sa
    ly = -(xx - rx) * sa + (yy - ry) * ca

    # alev (titreyen)
    flen = (0.14 + 0.09 * torch.sin(t * 47.0 + rand_u(B, 0, 6.28, dev)) + 0.10 * t) * sc
    f_out = tri(lx, ly, -0.055 * sc, 0.08 * sc, 0.055 * sc, 0.08 * sc, 0.0, 0.08 * sc + flen, aa)
    f_in = tri(lx, ly, -0.032 * sc, 0.08 * sc, 0.032 * sc, 0.08 * sc, 0.0, 0.08 * sc + flen * 0.62, aa)
    glow(img, f_out, (1.0, 0.36, 0.05), 0.95)
    glow(img, f_in, (1.0, 0.92, 0.32), 0.95)

    # yan kanatçıklar
    fl = tri(lx, ly, -0.05 * sc, 0.02 * sc, -0.115 * sc, 0.105 * sc, -0.045 * sc, 0.088 * sc, aa)
    fr = tri(lx, ly, 0.05 * sc, 0.02 * sc, 0.115 * sc, 0.105 * sc, 0.045 * sc, 0.088 * sc, aa)
    paint(img, fl, ncol)
    paint(img, fr, ncol)

    # gövde + burun + pencere
    paint(img, rect(lx, ly, 0.0, 0.0, 0.062 * sc, 0.092 * sc, aa), bcol)
    paint(img, tri(lx, ly, -0.064 * sc, -0.088 * sc, 0.064 * sc, -0.088 * sc, 0.0, -0.20 * sc, aa), ncol)
    paint(img, circle(lx, ly, 0.0, -0.02 * sc, 0.032 * sc, aa), (0.20, 0.78, 0.98))
    return img


def sahne_ufo(B, Fm, H, W, xx, yy, t, dev):
    aa = 0.72 / H
    tops = torch.tensor([[0.03, 0.04, 0.16], [0.09, 0.04, 0.22], [0.02, 0.10, 0.16]], device=dev)
    bots = torch.tensor([[0.08, 0.16, 0.34], [0.22, 0.10, 0.36], [0.06, 0.24, 0.28]], device=dev)
    m_i = torch.randint(0, 3, (B,), device=dev)
    img = sky_grad(B, Fm, H, W, yy, tops[m_i], bots[m_i], dev)
    add_stars(img, xx, yy, t, B, 10, aa)

    # ay
    mx, my = rand_u(B, 0.12, 0.88, dev), rand_u(B, 0.12, 0.30, dev)
    paint(img, circle(xx, yy, mx, my, rand_u(B, 0.055, 0.09, dev), aa) * rand_b(B, 0.75, dev), (0.98, 0.96, 0.80))

    # çimen zemin (hafif tepe)
    gy = rand_u(B, 0.76, 0.84, dev) + 0.03 * torch.sin(xx * 5.0 + rand_u(B, 0, 6.28, dev))
    paint(img, (yy - gy) / aa + 0.5, (0.10, 0.32, 0.14))

    # UFO giriş ve konum
    target_x = rand_u(B, 0.32, 0.68, dev)
    from_left = rand_b(B, 0.5, dev)
    start_x = torch.where(from_left > 0.5, target_x - 0.52, target_x + 0.52)
    arrive = (t / 0.32).clamp(0.0, 1.0)
    ease = 1.0 - (1.0 - arrive) ** 3
    ux = start_x + (target_x - start_x) * ease + 0.018 * torch.sin(t * 14.0)
    uy = rand_u(B, 0.22, 0.34, dev) + 0.025 * torch.sin(t * 9.0 + rand_u(B, 0, 6.28, dev))
    sc = rand_u(B, 0.85, 1.15, dev)

    # UFO çekim ışını (t > 0.24)
    beam_on = ((t - 0.24) / 0.14).clamp(0.0, 1.0)
    beam_pal = torch.tensor([[0.25, 1.0, 0.45], [0.22, 0.92, 1.0], [0.92, 1.0, 0.30]], device=dev)
    bcol = beam_pal[torch.randint(0, len(beam_pal), (B,), device=dev)]
    bw = (0.04 + 0.19 * beam_on) * sc
    beam = tri(xx, yy, ux, uy + 0.02 * sc, ux - bw, 0.84, ux + bw, 0.84, aa) * (yy >= uy).float() * (yy <= 0.86).float()
    pulse = 0.26 + 0.16 * torch.sin(t * 28.0 - yy * 16.0)
    glow(img, beam * beam_on * pulse, bcol, 0.88)

    # kaçırılan inek!
    lift = ((t - 0.32) / 0.65).clamp(0.0, 1.0) ** 1.3
    cx = target_x + 0.035 * torch.sin(t * 18.0) * lift
    cy = 0.77 * (1.0 - lift) + (uy + 0.07 * sc) * lift
    ang = lift * rand_u(B, 2.0, 5.0, dev) * torch.where(from_left > 0.5, 1.0, -1.0)
    ca, sa = torch.cos(ang), torch.sin(ang)
    lx = (xx - cx) * ca + (yy - cy) * sa
    ly = -(xx - cx) * sa + (yy - cy) * ca
    vis_cow = (1.0 - ((t - 0.88) / 0.12).clamp(0.0, 1.0))
    paint(img, ellipse(lx, ly, 0.0, 0.0, torch.full_like(sc, 0.068), torch.full_like(sc, 0.044), aa) * vis_cow, (0.96, 0.96, 0.96))
    paint(img, circle(lx, ly, 0.02, -0.008, 0.024, aa) * vis_cow, (0.10, 0.10, 0.12))
    paint(img, circle(lx, ly, -0.025, 0.012, 0.018, aa) * vis_cow, (0.10, 0.10, 0.12))
    paint(img, circle(lx, ly, 0.072, -0.018, 0.032, aa) * vis_cow, (0.96, 0.95, 0.93))

    # UFO gövde + kubbe + ışıklar
    dome = ellipse(xx, yy, ux, uy - 0.04 * sc, 0.095 * sc, 0.072 * sc, aa)
    paint(img, dome, bcol)
    disk = ellipse(xx, yy, ux, uy, 0.185 * sc, 0.062 * sc, aa)
    paint(img, disk, (0.72, 0.76, 0.82))
    rim = ellipse(xx, yy, ux, uy + 0.012 * sc, 0.16 * sc, 0.032 * sc, aa)
    paint(img, rim, (0.48, 0.52, 0.60))
    for k, ox in enumerate([-0.11, 0.0, 0.11]):
        blink = (0.5 + 0.5 * torch.sin(t * 28.0 + k * 2.1)).clamp(0.2, 1.0)
        glow(img, circle(xx, yy, ux + ox * sc, uy + 0.005 * sc, 0.026 * sc, aa) * blink, (1.0, 0.92, 0.25), 0.95)
    return img


def sahne_yanardag(B, Fm, H, W, xx, yy, t, dev):
    aa = 0.72 / H
    mode = torch.randint(0, 3, (B,), device=dev)
    tops = torch.tensor([[0.18, 0.16, 0.22], [0.22, 0.08, 0.12], [0.16, 0.30, 0.48]], device=dev)
    bots = torch.tensor([[0.68, 0.34, 0.18], [0.78, 0.24, 0.10], [0.84, 0.52, 0.28]], device=dev)
    img = sky_grad(B, Fm, H, W, yy, tops[mode], bots[mode], dev)

    # patlama sarsıntısı + gökyüzü kızarması
    erupt = ((t - 0.12) / 0.18).clamp(0.0, 1.0)
    sx = torch.sin(t * 71.0) * 0.018 * erupt
    sy = torch.cos(t * 63.0) * 0.014 * erupt
    x = xx + sx
    y = yy + sy
    glow(img, (1.0 - y).clamp(0, 1) * erupt * 0.28, (1.0, 0.28, 0.06), 1.0)

    vx = rand_u(B, 0.36, 0.64, dev)
    vy = rand_u(B, 0.44, 0.56, dev)
    bw = rand_u(B, 0.38, 0.52, dev)

    # yükselen duman
    for k in range(7):
        dt = (t - k * 0.09).clamp(min=0.0)
        act = (t > k * 0.05).float()
        dx = vx + rand_u(B, -0.35, 0.35, dev) * dt
        dy = vy - 0.05 - dt * rand_u(B, 0.42, 0.72, dev)
        dr = 0.055 + dt * 0.14
        paint(img, circle(x, y, dx, dy, dr, aa) * act * (1.0 - 0.45 * dt), (0.24, 0.22, 0.24), 0.78)

    # dağ
    m_col = pick(torch.tensor([[0.28, 0.20, 0.16], [0.22, 0.18, 0.20], [0.34, 0.22, 0.16]], device=dev), mode)
    paint(img, tri(x, y, vx, vy - 0.03, vx - bw, 1.06, vx + bw, 1.06, aa), m_col)
    # krater ağzı
    paint(img, ellipse(x, y, vx, vy, torch.full_like(vx, 0.08), torch.full_like(vx, 0.028), aa), (1.0, 0.42, 0.08))

    # yamaçtan akan lav
    flow_len = (0.08 + 0.46 * t) * rand_u(B, 0.7, 1.15, dev)
    side = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.5, -1.0, 1.0)
    lx1 = vx + side * flow_len * 0.55
    ly1 = vy + flow_len * 0.92
    paint(img, seg(x, y, vx + side * 0.02, vy + 0.01, lx1, ly1, 0.032, aa), (1.0, 0.32, 0.04))
    paint(img, seg(x, y, vx + side * 0.02, vy + 0.01, lx1, ly1, 0.016, aa), (1.0, 0.80, 0.16))

    # fışkıran lav parçacıkları
    for k in range(14):
        t0 = rand_u(B, 0.0, 0.55, dev)
        dt = (t - t0).clamp(min=0.0)
        act = (t >= t0).float()
        pvx = rand_u(B, -0.58, 0.58, dev)
        pvy = rand_u(B, -1.15, -0.52, dev)
        px = vx + pvx * dt
        py = vy + pvy * dt + 1.55 * dt * dt
        m = circle(x, y, px, py, rand_u(B, 0.024, 0.042, dev), aa) * act
        col = (1.0, 0.88, 0.24) if k % 2 == 0 else (1.0, 0.34, 0.06)
        glow(img, m, col, 1.0)
    return img


def sahne_havai(B, Fm, H, W, xx, yy, t, dev):
    aa = 0.72 / H
    tops = torch.tensor([[0.02, 0.03, 0.12], [0.07, 0.02, 0.16], [0.02, 0.05, 0.10]], device=dev)
    bots = torch.tensor([[0.06, 0.10, 0.24], [0.14, 0.06, 0.26], [0.05, 0.12, 0.22]], device=dev)
    mi = torch.randint(0, 3, (B,), device=dev)
    img = sky_grad(B, Fm, H, W, yy, tops[mi], bots[mi], dev)
    add_stars(img, xx, yy, t, B, 7, aa)

    # 2 havai fişek (ardışık)
    pal = torch.tensor([
        [1.0, 0.28, 0.52], [1.0, 0.84, 0.18], [0.24, 0.96, 0.88],
        [0.42, 1.0, 0.36], [1.0, 0.48, 0.16], [0.76, 0.42, 1.0],
    ], device=dev)
    for fw in range(2):
        bx = rand_u(B, 0.22, 0.78, dev)
        by = rand_u(B, 0.20, 0.48, dev)
        tb = rand_u(B, 0.24, 0.40, dev) if fw == 0 else rand_u(B, 0.46, 0.64, dev)
        col = pal[torch.randint(0, len(pal), (B,), device=dev)]
        col2 = pal[torch.randint(0, len(pal), (B,), device=dev)]
        # yükselen iz
        up = (t / tb).clamp(0.0, 1.0)
        rising = (t < tb).float() * (t > tb - 0.36).float()
        ry = 0.92 * (1.0 - up) + by * up
        glow(img, seg(xx, yy, bx, ry + 0.08, bx, ry, 0.020, aa) * rising, (1.0, 0.94, 0.72), 0.95)
        # patlama parıltısı
        dt = (t - tb).clamp(min=0.0)
        burst = (t >= tb).float()
        fade = (1.0 - dt * 1.10).clamp(0.0, 1.0)
        flash = torch.exp(-dt * 12.0) * burst
        glow(img, circle(xx, yy, bx, by, 0.14 + 0.10 * dt, aa * 2.5) * flash, (1.0, 0.98, 0.90), 0.90)
        # 14 kıvılcım
        n_sp = 14
        spd_base = rand_u(B, 0.44, 0.68, dev)
        for k in range(n_sp):
            ang = 2.0 * math.pi * k / n_sp + rand_u(B, -0.18, 0.18, dev)
            sp = spd_base * rand_u(B, 0.65, 1.15, dev)
            drag = 1.0 - torch.exp(-dt * 3.0)
            px = bx + torch.cos(ang) * sp * drag * 0.72
            py = by + torch.sin(ang) * sp * drag * 0.72 + 0.42 * dt * dt
            m = circle(xx, yy, px, py, 0.033 * (0.55 + 0.45 * fade), aa) * burst * fade
            glow(img, m, col if k % 2 == 0 else col2, 1.0)

    # alt şehir silueti
    for k in range(6):
        cx = 0.08 + k * 0.168 + rand_u(B, -0.02, 0.02, dev)
        bh = rand_u(B, 0.08, 0.19, dev)
        paint(img, rect(xx, yy, cx, 1.0 - bh * 0.5, torch.full_like(bh, 0.075), bh * 0.5, aa), (0.06, 0.07, 0.11))
        if k % 2 == 0:
            paint(img, rect(xx, yy, cx, 1.0 - bh * 0.65, torch.full_like(bh, 0.018), torch.full_like(bh, 0.020), aa), (1.0, 0.88, 0.36))
    return img


def sahne_gemi(B, Fm, H, W, xx, yy, t, dev):
    aa = 0.72 / H
    mode = torch.randint(0, 3, (B,), device=dev)
    tops = torch.tensor([[0.18, 0.52, 0.94], [0.36, 0.18, 0.52], [0.22, 0.30, 0.38]], device=dev)
    bots = torch.tensor([[0.66, 0.88, 1.00], [0.99, 0.56, 0.32], [0.56, 0.64, 0.70]], device=dev)
    img = sky_grad(B, Fm, H, W, yy, tops[mode], bots[mode], dev)

    # güneş / bulut
    sun_x = rand_u(B, 0.14, 0.86, dev)
    sun_y = rand_u(B, 0.14, 0.34, dev)
    paint(img, circle(xx, yy, sun_x, sun_y, rand_u(B, 0.07, 0.10, dev), aa) * (mode != 2).float().view(B, 1, 1, 1), (1.0, 0.92, 0.42))
    add_cloud(img, xx, yy, t, rand_u(B, 0, 1, dev), rand_u(B, 0.14, 0.30, dev), rand_u(B, 0.08, 0.20, dev), rand_u(B, 0.8, 1.2, dev), (0.94, 0.96, 0.99), aa)

    # arka deniz
    wy = rand_u(B, 0.58, 0.68, dev)
    w_back = wy + 0.025 * torch.sin(xx * 9.0 + t * 5.0)
    sea1 = pick(torch.tensor([[0.08, 0.42, 0.78], [0.18, 0.26, 0.58], [0.10, 0.28, 0.42]], device=dev), mode)
    sea2 = sea1 * 0.72
    paint(img, (yy - w_back) / aa + 0.5, sea1)

    # gemi
    direction = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.5, 1.0, -1.0)
    gx = 0.5 - direction * 0.24 + direction * 0.48 * t
    bob = 0.032 * torch.sin(t * 10.0 + rand_u(B, 0, 6.28, dev))
    gy = wy - 0.028 + bob
    roll = 0.11 * torch.cos(t * 10.0)
    sc = rand_u(B, 0.98, 1.24, dev)
    ca, sa = torch.cos(roll), torch.sin(roll)
    lx = ((xx - gx) * ca + (yy - gy) * sa) * direction
    ly = -(xx - gx) * sa + (yy - gy) * ca

    # baca dumanı
    for k in range(4):
        dt = (t * 2.0 + k * 0.25) % 1.0
        sx = gx - direction * (0.04 + dt * 0.22) * sc
        sy = gy - (0.16 + dt * 0.14) * sc
        paint(img, circle(xx, yy, sx, sy, (0.03 + dt * 0.04) * sc, aa) * (1.0 - dt), (0.86, 0.88, 0.90), 0.7)

    hull_pal = torch.tensor([[0.78, 0.18, 0.18], [0.48, 0.28, 0.14], [0.16, 0.24, 0.46], [0.18, 0.56, 0.36]], device=dev)
    hcol = hull_pal[torch.randint(0, len(hull_pal), (B,), device=dev)]
    # gövde + kabin + baca
    paint(img, rect(lx, ly, 0.0, 0.01 * sc, 0.16 * sc, 0.055 * sc, aa), hcol)
    paint(img, tri(lx, ly, 0.15 * sc, -0.045 * sc, 0.23 * sc, -0.045 * sc, 0.15 * sc, 0.065 * sc, aa), hcol)
    paint(img, rect(lx, ly, -0.02 * sc, -0.075 * sc, 0.095 * sc, 0.045 * sc, aa), (0.96, 0.97, 0.98))
    paint(img, rect(lx, ly, -0.04 * sc, -0.14 * sc, 0.032 * sc, 0.042 * sc, aa), hcol)

    # ön dalga (geminin altını örter)
    w_front = wy + 0.045 + 0.030 * torch.sin(xx * 11.0 - t * 6.5)
    paint(img, (yy - w_front) / aa + 0.5, sea2)
    foam = ((yy - w_front).abs() < 0.016).float() * 0.55
    paint(img, foam, (0.92, 0.97, 1.0))
    return img


def sahne_araba(B, Fm, H, W, xx, yy, t, dev):
    aa = 0.72 / H
    mode = torch.randint(0, 3, (B,), device=dev)
    tops = torch.tensor([[0.18, 0.56, 0.96], [0.34, 0.16, 0.44], [0.04, 0.06, 0.16]], device=dev)
    bots = torch.tensor([[0.68, 0.90, 1.00], [0.99, 0.54, 0.26], [0.10, 0.14, 0.28]], device=dev)
    img = sky_grad(B, Fm, H, W, yy, tops[mode], bots[mode], dev)
    is_night = (mode == 2).float().view(B, 1, 1, 1)
    add_stars(img, xx, yy, t, B, 7, aa, vis=is_night)

    ry = rand_u(B, 0.62, 0.70, dev)
    direction = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.5, 1.0, -1.0)
    spd = rand_u(B, 0.9, 1.5, dev)

    # çimen + kayan ağaçlar
    grass = pick(torch.tensor([[0.22, 0.62, 0.24], [0.34, 0.44, 0.20], [0.08, 0.22, 0.12]], device=dev), mode)
    paint(img, (yy - (ry - 0.10)) / aa + 0.5, grass)
    for k in range(3):
        tx = (k * 0.36 + rand_u(B, 0, 0.2, dev) - direction * spd * 0.55 * t) % 1.2 - 0.1
        paint(img, rect(xx, yy, tx, ry - 0.11, torch.full_like(ry, 0.020), torch.full_like(ry, 0.055), aa), (0.38, 0.24, 0.14))
        paint(img, circle(xx, yy, tx, ry - 0.18, 0.068, aa), grass * 0.78)

    # asfalt yol + kayan şerit
    paint(img, (yy - ry) / aa + 0.5, (0.20, 0.21, 0.24))
    dash = (((xx + direction * spd * t) * 4.0) % 1.0 < 0.48).float()
    paint(img, dash * ((yy - (ry + 0.14)).abs() < 0.022).float(), (0.96, 0.88, 0.26))

    # araba
    ax = 0.5 - direction * 0.18 + direction * 0.36 * t
    bounce = 0.015 * torch.sin(t * 28.0)
    ay = ry + 0.03 + bounce
    sc = rand_u(B, 0.88, 1.16, dev)
    lx = (xx - ax) * direction
    ly = yy - ay

    # gece farı
    beam = tri(lx, ly, 0.17 * sc, -0.02 * sc, 0.44 * sc, -0.09 * sc, 0.44 * sc, 0.06 * sc, aa)
    glow(img, beam * is_night * 0.48, (1.0, 0.96, 0.68), 1.0)

    # egzoz
    for k in range(3):
        dt = (t * 2.5 + k * 0.33) % 1.0
        paint(img, circle(lx, ly, -0.20 * sc - dt * 0.16, 0.02 * sc - dt * 0.05, (0.024 + dt * 0.03) * sc, aa) * (1.0 - dt), (0.80, 0.82, 0.84), 0.65)

    cpal = torch.tensor([
        [0.92, 0.18, 0.18], [0.98, 0.78, 0.12], [0.16, 0.48, 0.95],
        [0.18, 0.78, 0.38], [0.98, 0.46, 0.14], [0.92, 0.30, 0.72],
    ], device=dev)
    ccol = cpal[torch.randint(0, len(cpal), (B,), device=dev)]
    paint(img, rect(lx, ly, 0.0, -0.02 * sc, 0.18 * sc, 0.058 * sc, aa), ccol)
    paint(img, rect(lx, ly, -0.01 * sc, -0.095 * sc, 0.105 * sc, 0.048 * sc, aa), ccol)
    paint(img, rect(lx, ly, 0.015 * sc, -0.092 * sc, 0.068 * sc, 0.032 * sc, aa), (0.64, 0.88, 1.0))
    # tekerlekler
    for wx in [-0.105, 0.105]:
        paint(img, circle(lx, ly, wx * sc, 0.042 * sc, 0.052 * sc, aa), (0.08, 0.08, 0.10))
        paint(img, circle(lx, ly, wx * sc, 0.042 * sc, 0.022 * sc, aa), (0.80, 0.82, 0.85))
    return img


def sahne_top(B, Fm, H, W, xx, yy, t, dev):
    aa = 0.72 / H
    wpal = torch.tensor([[0.18, 0.24, 0.38], [0.88, 0.84, 0.74], [0.22, 0.38, 0.32], [0.34, 0.20, 0.36]], device=dev)
    fpal = torch.tensor([[0.58, 0.38, 0.22], [0.24, 0.56, 0.30], [0.26, 0.34, 0.52], [0.68, 0.48, 0.26]], device=dev)
    wi = torch.randint(0, len(wpal), (B,), device=dev)
    fi = torch.randint(0, len(fpal), (B,), device=dev)
    img = sky_grad(B, Fm, H, W, yy, wpal[wi], (wpal[wi] * 0.82).clamp(0, 1), dev)

    fy = rand_u(B, 0.72, 0.82, dev)
    paint(img, (yy - fy) / aa + 0.5, fpal[fi])
    paint(img, rect(xx, yy, 0.5, fy, torch.full_like(fy, 0.6), torch.full_like(fy, 0.012), aa), (0.12, 0.12, 0.14), 0.35)

    # 2 sekme parabolik fizik
    direction = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.5, 1.0, -1.0)
    bx = 0.5 - direction * 0.30 + direction * 0.60 * t
    r0 = rand_u(B, 0.095, 0.135, dev)
    phase = t * rand_u(B, 1.9, 2.5, dev)
    k = torch.floor(phase)
    f = phase - k
    amp = rand_u(B, 0.36, 0.48, dev) * (0.68 ** k)
    h = amp * 4.0 * f * (1.0 - f)
    # squash-and-stretch
    squash = torch.exp(-((f - 0.0) * 9.0) ** 2) + torch.exp(-((f - 1.0) * 9.0) ** 2)
    rx = r0 * (1.0 + 0.28 * squash)
    ry = r0 * (1.0 - 0.24 * squash)
    by = fy - ry - h

    # gölge
    sh_s = (1.0 - h * 1.1).clamp(0.3, 1.0)
    paint(img, ellipse(xx, yy, bx, fy + 0.015, r0 * 1.05 * sh_s, r0 * 0.28 * sh_s, aa), (0.05, 0.05, 0.07), 0.48)

    bpal = torch.tensor([
        [0.96, 0.46, 0.10], [0.92, 0.18, 0.22], [0.18, 0.62, 0.98],
        [0.98, 0.84, 0.14], [0.24, 0.82, 0.40], [0.94, 0.28, 0.66],
    ], device=dev)
    bcol = bpal[torch.randint(0, len(bpal), (B,), device=dev)]
    paint(img, ellipse(xx, yy, bx, by, rx, ry, aa), bcol)
    # parlama
    paint(img, circle(xx, yy, bx - rx * 0.32, by - ry * 0.34, r0 * 0.26, aa), (1.0, 1.0, 1.0), 0.78)
    return img


def sahne_kedi(B, Fm, H, W, xx, yy, t, dev):
    aa = 0.72 / H
    tops = torch.tensor([[0.28, 0.64, 0.96], [0.96, 0.62, 0.42], [0.88, 0.82, 0.68]], device=dev)
    bots = torch.tensor([[0.72, 0.92, 1.00], [0.99, 0.84, 0.62], [0.76, 0.68, 0.54]], device=dev)
    mi = torch.randint(0, 3, (B,), device=dev)
    img = sky_grad(B, Fm, H, W, yy, tops[mi], bots[mi], dev)

    gy = rand_u(B, 0.70, 0.80, dev)
    gcol = pick(torch.tensor([[0.26, 0.68, 0.26], [0.36, 0.54, 0.22], [0.54, 0.38, 0.24]], device=dev), mi)
    paint(img, (yy - gy) / aa + 0.5, gcol)

    direction = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.5, 1.0, -1.0)
    cx = 0.5 - direction * 0.24 + direction * 0.48 * t
    jump = torch.abs(torch.sin(t * math.pi * rand_u(B, 1.5, 2.2, dev)))
    cy = gy - 0.11 - jump * rand_u(B, 0.22, 0.32, dev)
    sc = rand_u(B, 0.90, 1.18, dev)
    lx = (xx - cx) * direction
    ly = yy - cy

    # gölge
    paint(img, ellipse(xx, yy, cx, gy + 0.01, 0.12 * sc * (1.0 - 0.4 * jump), torch.full_like(sc, 0.028), aa), (0.06, 0.10, 0.06), 0.4)

    cpal = torch.tensor([
        [0.96, 0.54, 0.14], [0.16, 0.16, 0.20], [0.95, 0.94, 0.92],
        [0.56, 0.58, 0.62], [0.62, 0.40, 0.24],
    ], device=dev)
    ci = torch.randint(0, len(cpal), (B,), device=dev)
    ccol = cpal[ci]
    eye_col = torch.where((ci == 1).unsqueeze(1), torch.tensor([0.96, 0.92, 0.20], device=dev), torch.tensor([0.08, 0.10, 0.08], device=dev))

    # kuyruk (sallanan)
    tw = 0.05 * torch.sin(t * 20.0)
    paint(img, seg(lx, ly, -0.09 * sc, -0.01 * sc, -0.17 * sc, (-0.11 + tw) * sc, 0.024 * sc, aa), ccol)
    # bacaklar
    leg = 0.04 * torch.sin(t * 18.0)
    paint(img, seg(lx, ly, -0.06 * sc, 0.04 * sc, (-0.08 - leg) * sc, 0.11 * sc, 0.024 * sc, aa), ccol)
    paint(img, seg(lx, ly, 0.06 * sc, 0.04 * sc, (0.08 + leg) * sc, 0.11 * sc, 0.024 * sc, aa), ccol)
    # gövde + kafa + sivri kulaklar
    paint(img, ellipse(lx, ly, 0.0, 0.01 * sc, 0.11 * sc, 0.072 * sc, aa), ccol)
    paint(img, circle(lx, ly, 0.105 * sc, -0.055 * sc, 0.068 * sc, aa), ccol)
    paint(img, tri(lx, ly, 0.055 * sc, -0.095 * sc, 0.095 * sc, -0.105 * sc, 0.062 * sc, -0.165 * sc, aa), ccol)
    paint(img, tri(lx, ly, 0.110 * sc, -0.105 * sc, 0.155 * sc, -0.090 * sc, 0.145 * sc, -0.162 * sc, aa), ccol)
    paint(img, circle(lx, ly, 0.132 * sc, -0.062 * sc, 0.018 * sc, aa), eye_col)
    return img


def sahne_simsek(B, Fm, H, W, xx, yy, t, dev):
    aa = 0.72 / H
    img = sky_grad(B, Fm, H, W, yy,
                   torch.tensor([[0.09, 0.11, 0.17]], device=dev).expand(B, 3),
                   torch.tensor([[0.20, 0.24, 0.34]], device=dev).expand(B, 3), dev)

    # 1 veya 2 şimşek çakma anı
    t1 = rand_u(B, 0.18, 0.48, dev)
    t2 = rand_u(B, 0.58, 0.88, dev)
    f1 = ((t - t1).abs() < 0.062).float()
    f2 = ((t - t2).abs() < 0.062).float() * rand_b(B, 0.65, dev)
    flash = (f1 + f2).clamp(0.0, 1.0)
    glow(img, torch.ones_like(xx) * flash * 0.45, (0.82, 0.88, 1.0), 1.0)

    # yağmur damlaları
    for k in range(14):
        rx = (rand_u(B, 0, 1, dev) - t * 0.65) % 1.0
        ry = (rand_u(B, 0, 1, dev) + t * 2.2) % 1.0
        paint(img, seg(xx, yy, rx, ry, rx - 0.032, ry + 0.095, 0.011, aa), (0.66, 0.78, 0.94), 0.72)

    # şimşek zikzakları
    for bx_lo, bx_hi, fl in [(0.20, 0.55, f1), (0.45, 0.80, f2)]:
        bx0 = rand_u(B, bx_lo, bx_hi, dev)
        bx1 = bx0 + rand_u(B, -0.14, 0.14, dev)
        bx2 = bx1 + rand_u(B, -0.14, 0.14, dev)
        bx3 = bx2 + rand_u(B, -0.12, 0.12, dev)
        bolt = torch.maximum(
            seg(xx, yy, bx0, 0.24, bx1, 0.46, 0.024, aa),
            torch.maximum(seg(xx, yy, bx1, 0.46, bx2, 0.64, 0.022, aa), seg(xx, yy, bx2, 0.64, bx3, 0.86, 0.018, aa)),
        )
        glow(img, bolt * fl, (1.0, 0.98, 0.76), 1.0)

    # koyu fırtına bulutları
    for k in range(3):
        add_cloud(img, xx, yy, t, 0.15 + k * 0.35 + rand_u(B, -0.08, 0.08, dev),
                  rand_u(B, 0.14, 0.24, dev), rand_u(B, 0.06, 0.14, dev),
                  rand_u(B, 1.35, 1.85, dev), (0.18, 0.20, 0.26), aa)

    # zemin + minik ışıklı ev
    gy = rand_u(B, 0.78, 0.86, dev)
    paint(img, (yy - gy) / aa + 0.5, (0.09, 0.18, 0.10))
    hx = rand_u(B, 0.20, 0.80, dev)
    paint(img, rect(xx, yy, hx, gy - 0.07, torch.full_like(hx, 0.085), torch.full_like(hx, 0.075), aa), (0.28, 0.24, 0.26))
    paint(img, tri(xx, yy, hx - 0.11, gy - 0.14, hx + 0.11, gy - 0.14, hx, gy - 0.23, aa), (0.48, 0.18, 0.16))
    paint(img, rect(xx, yy, hx, gy - 0.07, torch.full_like(hx, 0.032), torch.full_like(hx, 0.032), aa), (1.0, 0.88, 0.32))
    return img


def sahne_panda(B, Fm, H, W, xx, yy, t, dev):
    aa = 0.72 / H
    disco = rand_b(B, 0.5, dev)
    # arka plan: bambu ormanı vs disko
    bg_bamboo_t = torch.tensor([[0.10, 0.32, 0.16]], device=dev).expand(B, 3)
    bg_bamboo_b = torch.tensor([[0.22, 0.56, 0.26]], device=dev).expand(B, 3)
    bg_disco_t = torch.tensor([[0.09, 0.04, 0.20]], device=dev).expand(B, 3)
    bg_disco_b = torch.tensor([[0.22, 0.08, 0.34]], device=dev).expand(B, 3)
    d2 = disco.view(B, 1)
    img = sky_grad(B, Fm, H, W, yy, bg_bamboo_t * (1 - d2) + bg_disco_t * d2, bg_bamboo_b * (1 - d2) + bg_disco_b * d2, dev)

    # bambu sapları
    for k in range(5):
        bx = 0.08 + k * 0.21 + rand_u(B, -0.04, 0.04, dev)
        paint(img, rect(xx, yy, bx, 0.5, torch.full_like(bx, 0.028), torch.full_like(bx, 0.55), aa) * (1 - disco), (0.34, 0.74, 0.28), 0.75)

    # disko renkli spotları
    sp1 = tri(xx, yy, 0.2, 0.0, 0.0 + 0.5 * (0.5 + 0.5 * torch.sin(t * 14.0)), 1.0, 0.4 + 0.5 * (0.5 + 0.5 * torch.sin(t * 14.0)), 1.0, aa)
    sp2 = tri(xx, yy, 0.8, 0.0, 0.6 - 0.5 * (0.5 + 0.5 * torch.cos(t * 14.0)), 1.0, 1.0 - 0.5 * (0.5 + 0.5 * torch.cos(t * 14.0)), 1.0, aa)
    glow(img, sp1 * disco * 0.36, (1.0, 0.22, 0.72), 1.0)
    glow(img, sp2 * disco * 0.36, (0.20, 0.90, 1.0), 1.0)

    # zemin (diskoda koyu mor-mavi)
    fc_bam = torch.tensor([[0.14, 0.28, 0.14]], device=dev).expand(B, 3)
    fc_dis = torch.tensor([[0.12, 0.08, 0.24]], device=dev).expand(B, 3)
    paint(img, (yy - 0.80) / aa + 0.5, fc_bam * (1 - d2) + fc_dis * d2)

    # dans eden panda!
    freq = rand_u(B, 10.0, 16.0, dev)
    ph = rand_u(B, 0.0, 6.28, dev)
    sway = 0.075 * torch.sin(t * freq + ph)
    hop = 0.085 * torch.abs(torch.sin(t * freq + ph))
    px = rand_u(B, 0.42, 0.58, dev) + sway
    py = 0.58 - hop
    sc = rand_u(B, 0.92, 1.16, dev)
    lx = xx - px
    ly = yy - py

    # kollar (sırayla havaya kalkar)
    al = -0.14 * sc + 0.16 * sc * (0.5 + 0.5 * torch.sin(t * freq + ph))
    ar = -0.14 * sc + 0.16 * sc * (0.5 - 0.5 * torch.sin(t * freq + ph))
    paint(img, seg(lx, ly, -0.11 * sc, 0.01 * sc, -0.22 * sc, al, 0.044 * sc, aa), (0.08, 0.08, 0.10))
    paint(img, seg(lx, ly, 0.11 * sc, 0.01 * sc, 0.22 * sc, ar, 0.044 * sc, aa), (0.08, 0.08, 0.10))
    # bacaklar
    ll = 0.04 * torch.sin(t * freq + ph) * sc
    paint(img, seg(lx, ly, -0.07 * sc, 0.12 * sc, (-0.11 - ll) * sc, 0.21 * sc, 0.046 * sc, aa), (0.08, 0.08, 0.10))
    paint(img, seg(lx, ly, 0.07 * sc, 0.12 * sc, (0.11 - ll) * sc, 0.21 * sc, 0.046 * sc, aa), (0.08, 0.08, 0.10))
    # gövde + siyah omuz bandı
    paint(img, ellipse(lx, ly, 0.0, 0.05 * sc, 0.145 * sc, 0.125 * sc, aa), (0.96, 0.97, 0.98))
    paint(img, rect(lx, ly, 0.0, -0.02 * sc, 0.135 * sc, 0.036 * sc, aa), (0.08, 0.08, 0.10))
    # kulaklar + kafa
    paint(img, circle(lx, ly, -0.105 * sc, -0.225 * sc, 0.052 * sc, aa), (0.08, 0.08, 0.10))
    paint(img, circle(lx, ly, 0.105 * sc, -0.225 * sc, 0.052 * sc, aa), (0.08, 0.08, 0.10))
    paint(img, ellipse(lx, ly, 0.0, -0.14 * sc, 0.14 * sc, 0.12 * sc, aa), (0.97, 0.98, 0.99))
    # göz lekeleri + göz bebekleri + burun
    paint(img, circle(lx, ly, -0.055 * sc, -0.148 * sc, 0.038 * sc, aa), (0.08, 0.08, 0.10))
    paint(img, circle(lx, ly, 0.055 * sc, -0.148 * sc, 0.038 * sc, aa), (0.08, 0.08, 0.10))
    paint(img, circle(lx, ly, -0.050 * sc, -0.152 * sc, 0.015 * sc, aa), (1.0, 1.0, 1.0))
    paint(img, circle(lx, ly, 0.050 * sc, -0.152 * sc, 0.015 * sc, aa), (1.0, 1.0, 1.0))
    paint(img, circle(lx, ly, 0.0, -0.105 * sc, 0.022 * sc, aa), (0.08, 0.08, 0.10))
    return img


URETECLER = [
    sahne_roket, sahne_ufo, sahne_yanardag, sahne_havai, sahne_gemi,
    sahne_araba, sahne_top, sahne_kedi, sahne_simsek, sahne_panda,
]


@torch.no_grad()
def uret_batch(sinif_idx, B, Fm, H, device="cuda"):
    coords = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H
    yy = coords.view(1, 1, H, 1).expand(1, 1, H, H)
    xx = coords.view(1, 1, 1, H).expand(1, 1, H, H)
    t = torch.linspace(0.0, 1.0, Fm, device=device).view(1, Fm, 1, 1)
    img = URETECLER[sinif_idx](B, Fm, H, H, xx, yy, t, device)
    # hafif rastgele renk/parlaklık sapması
    tint = 1.0 + (torch.rand(B, 1, 3, 1, 1, device=device) - 0.5) * 0.10
    img = (img * tint).clamp(0.0, 1.0)
    return (img * 255.0 + 0.5).to(torch.uint8)


def veri_uret(n_per_class=8000, Fm=12, H=24, seed=42, batch=512, device="cuda"):
    torch.manual_seed(seed)
    n_cls = len(URETECLER)
    X = torch.empty((n_cls * n_per_class, Fm, 3, H, H), dtype=torch.uint8)
    Y = torch.empty((n_cls * n_per_class,), dtype=torch.uint8)
    pos = 0
    for c in range(n_cls):
        kalan = n_per_class
        while kalan > 0:
            b = min(batch, kalan)
            X[pos:pos + b] = uret_batch(c, b, Fm, H, device=device).cpu()
            Y[pos:pos + b] = c
            pos += b
            kalan -= b
    return X, Y


def serit_kaydet(clips_u8, yol, scale=4, pad=2):
    """clips_u8: (R, F, 3, H, W) uint8 -> PNG film şeridi (her satır 1 klip)."""
    if torch.is_tensor(clips_u8):
        clips_u8 = clips_u8.detach().cpu().numpy()
    R, Fm, _, H, W = clips_u8.shape
    hs, ws = H * scale, W * scale
    out = np.full((R * hs + (R + 1) * pad, Fm * ws + (Fm + 1) * pad, 3), 18, dtype=np.uint8)
    for r in range(R):
        for f in range(Fm):
            fr = np.transpose(clips_u8[r, f], (1, 2, 0))
            fr = np.repeat(np.repeat(fr, scale, axis=0), scale, axis=1)
            y0 = pad + r * (hs + pad)
            x0 = pad + f * (ws + pad)
            out[y0:y0 + hs, x0:x0 + ws] = fr
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    Image.fromarray(out).save(yol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8000, help="sınıf başına klip sayısı")
    ap.add_argument("--F", type=int, default=12)
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/clips.pt")
    ap.add_argument("--preview", default="docs/veri-ornek.png")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    X, Y = veri_uret(a.n, a.F, a.H, a.seed, device=dev)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"X": X, "Y": Y, "F": a.F, "H": a.H, "seed": a.seed, "siniflar": SINIFLAR}, a.out)
    mb = X.numel() / 1e6
    print(f"üretildi: {X.shape[0]} klip ({a.n}/sınıf), {a.F}x{a.H}x{a.H}, {mb:.1f} MB -> {a.out} ({time.time()-t0:.1f} sn)")

    # her sınıftan 1 örnek -> film şeridi
    ornek = torch.stack([X[c * a.n] for c in range(len(SINIFLAR))])
    serit_kaydet(ornek, a.preview, scale=4, pad=2)
    # ek çeşitlilik önizlemesi (her sınıftan 2. örnek)
    ornek2 = torch.stack([X[c * a.n + 7] for c in range(len(SINIFLAR))])
    serit_kaydet(ornek2, a.preview.replace(".png", "-2.png"), scale=4, pad=2)
    print(f"önizleme: {a.preview}")


if __name__ == "__main__":
    main()
