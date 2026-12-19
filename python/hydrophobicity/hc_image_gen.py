"""Synthetic hydrophobicity (STRI Guide 92/1, HC1..HC7) spray-test image generator.

Physical basis
--------------
* Droplets: spherical caps from volume V (lognormal) and apparent contact angle theta.
  Base radius a = (3 V sin^3 t / (pi (2 - 3 cos t + cos^3 t)))^(1/3).
  For theta > 90 degrees the top-view radius is R = a / sin t.
  At a low receding angle (theta_r) the droplet edge is pinned.
  In that case the deviation from circularity (Fourier modes) and the elongation
  along the direction of gravity increase.
* Wet areas and water film (theta_r = 0):
  - HC4: runoff traces < 2 cm^2.
  - HC5: at least one area > 2 cm^2, total < 90%.
  - HC6: > 90% wet, with dry islands.
  - HC7: complete film.
* Rendering: normals from the height field with Lambert + Blinn-Phong reflection.
  Also applied: environment reflection via Schlick Fresnel (dark/bright droplet rim),
  refraction (background shift), caustic highlights, and wet-surface darkening.
* Camera: field of view 30-50 mm, rotation +-25 degrees (gravity direction), defocus blur,
  noise, exposure/gamma, white balance, and JPEG compression.

Output: <out>/hc_images.npz (X uint8 [N,S,S,3], y 0..6) + hc_images_meta.csv

Examples (run from any directory; paths default to the repository root):
  python hc_image_gen.py --n_per_class 2400 --out data/raw
  python hc_image_gen.py --examples results/figures/hc_examples.png
"""
import argparse
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

CANVAS = 300          # render canvas (margin for rotation)
CROP = 256            # field of view (fov) corresponds to this many pixels
THETA_R = {1: (80, 100), 2: (50, 80), 3: (20, 50), 4: (5, 30), 5: (5, 30), 6: (5, 25), 7: (0, 0)}
DROP_COV = {1: (0.08, 0.35), 2: (0.12, 0.45), 3: (0.20, 0.55), 4: (0.10, 0.40), 5: (0.10, 0.40),
            6: (0.0, 0.3)}
COLORS = np.array([[0.62, 0.62, 0.62],     # 0 gray silicone
                   [0.33, 0.34, 0.36],     # 1 dark gray
                   [0.55, 0.27, 0.20],     # 2 reddish-brown
                   [0.45, 0.52, 0.60],     # 3 blue-gray
                   [0.82, 0.82, 0.80]])    # 4 light/white
COLOR_NAMES = ['gray', 'dark_gray', 'reddish', 'blue_gray', 'light']
A_LIMIT_MM2 = 200.0   # 2 cm^2


def smooth_field(rng, n, sig_x, sig_y=None):
    """Unit-variance, Gaussian-filtered random field."""
    sig_y = sig_x if sig_y is None else sig_y
    f = rng.standard_normal((n, n)).astype(np.float32)
    f = cv2.GaussianBlur(f, (0, 0), sigmaX=max(sig_x, 0.3), sigmaY=max(sig_y, 0.3),
                         borderType=cv2.BORDER_REFLECT)
    return (f - f.mean()) / (f.std() + 1e-8)


def env_map(rng, n):
    """Reflected environment: dark/mid background + 1-3 bright windows/lamps (soft rectangles)."""
    b = rng.uniform(0.05, 0.35)
    E = np.ones((n, n, 3), np.float32) * b * rng.uniform(0.9, 1.1, 3).astype(np.float32)
    E *= (1 + 0.5 * smooth_field(rng, n, n / 6))[..., None].clip(0.3, None)
    for _ in range(rng.integers(1, 4)):
        w, h = rng.uniform(0.1, 0.5) * n, rng.uniform(0.1, 0.5) * n
        x, y = rng.uniform(0, n), rng.uniform(0, n)
        m = np.zeros((n, n), np.float32)
        cv2.rectangle(m, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), 1, -1)
        m = cv2.GaussianBlur(m, (0, 0), rng.uniform(3, 15))
        E += (rng.uniform(0.5, 1.5) * m)[..., None] * rng.uniform(0.9, 1.1, 3).astype(np.float32)
    return E


def footprint_radius(V, th):
    """Spherical cap: volume V [mm^3], contact angle th [rad] -> base radius a [mm]."""
    c = math.cos(th)
    f = math.pi * (2 - 3 * c + c ** 3) / (3 * math.sin(th) ** 3)
    return (V / f) ** (1 / 3)


def crop_area_mask(mask, pxmm):
    """Areas [mm^2] of components inside the field of view (central 256 square, approximately before rotation)."""
    o = (CANVAS - CROP) // 2
    m = mask[o:o + CROP, o:o + CROP].astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA] * pxmm ** 2 if n > 1 else np.zeros(0)
    return m.mean(), areas


def wet_mask(rng, hc, pxmm):
    """Wet-area (film) mask: redraw until the STRI definition for the given hc is met."""
    n = CANVAS
    if hc <= 3:
        return np.zeros((n, n), bool)
    if hc == 7:
        return np.ones((n, n), bool)
    for _ in range(60):
        if hc == 4:
            m = np.zeros((n, n), np.uint8)
            for _k in range(rng.integers(1, 7)):
                L = rng.uniform(4, 25) / pxmm
                w = max(1, int(round(rng.uniform(0.6, 2.5) / pxmm)))
                x, y = rng.uniform(0, n), rng.uniform(0, n * 0.8)
                pts = [(x, y)]
                steps = max(3, int(L / 6))
                for _s in range(steps):
                    x += rng.normal(0, 2.5)
                    y += L / steps
                    pts.append((x, y))
                cv2.polylines(m, [np.int32(pts)], False, 1, thickness=w)
            for _k in range(rng.integers(0, 5)):        # small wet spots
                r = math.sqrt(rng.uniform(5, 60) / math.pi) / pxmm
                cv2.ellipse(m, (int(rng.uniform(0, n)), int(rng.uniform(0, n))),
                            (max(1, int(r * rng.uniform(0.6, 1.4))), max(1, int(r))),
                            rng.uniform(0, 180), 0, 360, 1, -1)
            mk = m.astype(bool)
            fr, ar = crop_area_mask(mk, pxmm)
            if ar.size and ar.max() < A_LIMIT_MM2 * 0.9 and 0.01 < fr < 0.15:
                return mk
        elif hc == 5:
            L = rng.uniform(3, 9) / pxmm
            f = smooth_field(rng, n, L, L * rng.uniform(1, 2.5))
            target = rng.uniform(0.15, 0.85)
            mk = f > np.quantile(f, 1 - target)
            fr, ar = crop_area_mask(mk, pxmm)
            if ar.size and ar.max() > A_LIMIT_MM2 * 1.15 and 0.12 < fr < 0.88:
                return mk
        elif hc == 6:
            L = rng.uniform(0.8, 3) / pxmm
            f = smooth_field(rng, n, L, L * rng.uniform(1, 3))
            dry = rng.uniform(0.015, 0.09)
            mk = f > np.quantile(f, dry)
            fr, _ = crop_area_mask(mk, pxmm)
            if 0.905 < fr < 0.99:
                return mk
    return mk


def add_droplet(H, occ, rng, cx, cy, V, th_r, pxmm, allow_merge):
    """Add a single droplet height field to H (max). Returns True if placed."""
    th = math.radians(np.clip(th_r + rng.uniform(5, 20) + rng.normal(0, 4), 5, 125))
    a = footprint_radius(V, th)
    if th <= math.pi / 2:
        Rn, zc, rho = 1 / math.sin(th), -math.cos(th) / math.sin(th), a
    else:
        Rn, zc, rho = 1.0, -math.cos(th), a / math.sin(th)
    irr = 0.02 + 0.22 * np.clip((60 - th_r) / 50, 0, 1)
    el = rng.uniform(0, 0.8) * np.clip((70 - th_r) / 60, 0, 1)
    rp = rho / pxmm
    w = int(math.ceil(rp * (1 + el) * (1 + 3 * irr) + 2))
    x0, x1 = int(cx) - w, int(cx) + w + 1
    y0, y1 = int(cy) - w, int(cy) + w + 1
    if x0 < 0 or y0 < 0 or x1 > H.shape[1] or y1 > H.shape[0]:
        return False
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = (yy - cy - 0.3 * el * rp) / (1 + el)
    r = np.hypot(dx, dy)
    ph = np.arctan2(dy, dx)
    edge = np.ones_like(r)
    for m in range(2, 6):
        edge += irr * rng.normal(0, 1) / m ** 0.7 * np.cos(m * ph + rng.uniform(0, 2 * np.pi))
    s = r / (rp * np.maximum(edge, 0.4))
    inside = s < 1
    if not inside.any():
        return False
    if not allow_merge and occ[y0:y1, x0:x1][inside].any():
        return False
    h = np.where(inside, (zc + np.sqrt(np.maximum(Rn ** 2 - s ** 2, 0))) * rho, 0).astype(np.float32)
    np.maximum(H[y0:y1, x0:x1], h, out=H[y0:y1, x0:x1])
    occ[y0:y1, x0:x1] |= cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return True


def render(hc, rng, out_size=128):
    """Generate an image and metadata for one HC class."""
    n = CANVAS
    fov = rng.uniform(30, 50)                    # [mm]
    pxmm = fov / CROP                            # [mm/px]
    meta = dict(hc=hc, fov_mm=fov)

    # ---- surface (albedo) -------------------------------------------------
    cid = int(rng.choice(5, p=[0.35, 0.15, 0.2, 0.15, 0.15]))
    base = COLORS[cid] * rng.uniform(0.85, 1.15) * rng.uniform(0.94, 1.06, 3)
    alb = np.ones((n, n, 3), np.float32) * base.astype(np.float32)
    grain = smooth_field(rng, n, 0.6) * rng.uniform(0.01, 0.05)
    alb *= (1 + grain)[..., None]
    dirt = rng.uniform(0, 0.6)
    if dirt > 0.05:
        fd = smooth_field(rng, n, rng.uniform(1, 6) / pxmm)
        wd = np.clip((fd - rng.uniform(-0.5, 1.0)) * 0.6, 0, 1) * dirt
        dcol = np.array([0.28, 0.22, 0.16], np.float32) * rng.uniform(0.6, 1.3)
        alb = alb * (1 - wd[..., None]) + dcol * wd[..., None]
    meta.update(color_id=cid, dirt=dirt)

    # ---- water: film + droplets --------------------------------------------
    H = np.zeros((n, n), np.float32)          # water height [mm]
    film = wet_mask(rng, hc, pxmm)
    if film.any():
        t = rng.uniform(0.08, 0.4)
        ms = cv2.GaussianBlur(film.astype(np.float32), (0, 0), max(0.3 / pxmm, 0.5))
        rip = 1 + rng.uniform(0.15, 0.6) * smooth_field(rng, n, rng.uniform(2, 5) / pxmm,
                                                         rng.uniform(4, 10) / pxmm) \
                + rng.uniform(0.05, 0.2) * smooth_field(rng, n, rng.uniform(0.5, 1.2) / pxmm)
        H = (t * np.sqrt(np.clip(ms, 0, 1)) * np.clip(rip, 0.3, None)).astype(np.float32)
    occ = cv2.dilate(film.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    nd = 0
    if hc <= 6:
        lo, hi = THETA_R[hc]
        thr = rng.uniform(lo, hi)
        cov_t = rng.uniform(*DROP_COV[hc]) * (1 - film.mean())
        Vmed = rng.uniform(0.8, 6.0)
        merge = hc >= 3 and rng.random() < 0.5
        cov = 0.0
        for _ in range(4000):
            if cov >= cov_t:
                break
            V = Vmed * math.exp(0.8 * rng.normal()) if rng.random() > 0.35 else \
                Vmed * 0.05 * math.exp(0.6 * rng.normal())
            V = float(np.clip(V, 0.02, 60))
            th_i = float(np.clip(thr + rng.normal(0, 5), lo - 5, hi + 5))
            if add_droplet(H, occ, rng, rng.uniform(0, n), rng.uniform(0, n), V, th_i, pxmm, merge):
                nd += 1
                if nd % 10 == 0:
                    cov = (occ & ~film).mean()
        meta.update(theta_r=thr)
    else:
        meta.update(theta_r=0.0)
    fr, ar = crop_area_mask(film, pxmm)
    meta.update(wet_frac=fr, wet_max_mm2=float(ar.max()) if ar.size else 0.0, n_drops=nd,
                water_frac=float((H > 0.005).mean()))

    # ---- rendering ---------------------------------------------------------
    Hp = H / pxmm                                   # height in pixel units
    gx = cv2.Sobel(Hp, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(Hp, cv2.CV_32F, 0, 1, ksize=3) / 8
    nz = 1 / np.sqrt(1 + gx ** 2 + gy ** 2)
    nx, ny = -gx * nz, -gy * nz
    water = np.clip(H / 0.02, 0, 1)

    # refraction: background shift
    k = rng.uniform(0.3, 1.0) * 0.25
    mx, my = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
    bg = cv2.remap(alb, mx + k * Hp * gx, my + k * Hp * gy, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REFLECT)
    wdark = rng.uniform(0.75, 0.93)
    col = bg * (1 - (1 - wdark) * water[..., None])

    # lights
    lights = []
    for _ in range(1 + int(rng.random() < 0.5)):
        el, az = math.radians(rng.uniform(25, 75)), rng.uniform(0, 2 * math.pi)
        lights.append(np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                                math.sin(el)], np.float32))
    amb = rng.uniform(0.35, 0.6)
    kd = 1 - amb
    lam = amb + kd * lights[0][2]
    col = col * lam

    # Fresnel + environment reflection (environment map with windows/lamps, distorted by the normal)
    envm = env_map(rng, n)
    D = rng.uniform(60, 200)
    refl = cv2.remap(envm, mx + D * nx, my + D * ny, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)
    Fb = rng.uniform(0.04, 0.15)
    F = Fb + (1 - Fb) * (1 - nz) ** 5 * rng.uniform(1.0, 3.0)
    F = np.clip(F, 0, 0.95) * water
    col = col * (1 - F[..., None]) + refl * F[..., None]
    rim = (1 - nz) ** 1.5 * water
    col *= (1 - rng.uniform(0.2, 0.7) * rim)[..., None]

    # specular reflection (Blinn-Phong) and caustics
    shin = rng.uniform(80, 400)
    ks = rng.uniform(0.5, 1.2)
    spec = np.zeros((n, n), np.float32)
    for L in lights:
        Hv = L + np.array([0, 0, 1], np.float32)
        Hv /= np.linalg.norm(Hv)
        spec += np.clip(nx * Hv[0] + ny * Hv[1] + nz * Hv[2], 0, 1) ** shin
    col += (ks * spec * water)[..., None]
    L0 = lights[0]
    sh = 0.6 * Hp.max() if Hp.max() > 0 else 0
    Mtr = np.float32([[1, 0, -L0[0] * sh], [0, 1, -L0[1] * sh]])
    caus = cv2.warpAffine(np.clip(Hp / (Hp.max() + 1e-6), 0, 1) * (Hp > 0.3), Mtr, (n, n))
    caus = cv2.GaussianBlur(caus, (0, 0), 1.5) * (H > 0.05)
    col += (rng.uniform(0.05, 0.3) * caus)[..., None] * col

    # illumination gradient / vignette
    g = 1 + rng.uniform(0, 0.25) * ((mx - n / 2) * math.cos(rng.uniform(0, 6.3)) +
                                     (my - n / 2) * math.sin(rng.uniform(0, 6.3))) / n
    col *= g[..., None]

    # ---- camera ---------------------------------------------------------
    ang = rng.uniform(-25, 25)
    R = cv2.getRotationMatrix2D((n / 2, n / 2), ang, 1.0)
    col = cv2.warpAffine(col, R, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    o = (n - CROP) // 2
    col = col[o:o + CROP, o:o + CROP]
    blur = rng.uniform(0, 1.3)
    if blur > 0.2:
        col = cv2.GaussianBlur(col, (0, 0), blur)
    col = cv2.resize(col, (out_size, out_size), interpolation=cv2.INTER_AREA)
    col *= rng.uniform(0.75, 1.25)                              # exposure
    col *= rng.uniform(0.92, 1.08, 3).astype(np.float32)        # white balance
    col = np.clip(col, 0, 1) ** rng.uniform(0.85, 1.2)
    noise = rng.uniform(0.003, 0.03)
    col = col + rng.normal(0, noise, col.shape).astype(np.float32)
    img = (np.clip(col, 0, 1) * 255).astype(np.uint8)
    q = int(rng.uniform(40, 95))
    _, enc = cv2.imencode('.jpg', img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    meta.update(angle=ang, blur=blur, noise=noise, jpeg_q=q, n_lights=len(lights),
                light_el=math.degrees(math.asin(lights[0][2])))
    return img, meta


def _job(args):
    idx, hc, seed, size = args
    rng = np.random.default_rng([seed, idx])
    img, meta = render(hc, rng, size)
    meta['idx'] = idx
    return img, meta


def generate(n_per_class, seed=7, size=128, workers=20):
    jobs = [(i, hc, seed, size) for i, hc in enumerate(np.repeat(np.arange(1, 8), n_per_class))]
    t0 = time.time()
    with Pool(workers) as p:
        res = p.map(_job, jobs, chunksize=16)
    print(f'{len(jobs)} images, {time.time() - t0:.0f} s')
    X = np.stack([r[0] for r in res])
    meta = [r[1] for r in res]
    return X, meta


def example_grid(path, seed=3, per=6, size=128):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(per, 7, figsize=(14, 2.1 * per))
    for hc in range(1, 8):
        for j in range(per):
            img, m = render(hc, np.random.default_rng([seed, hc, j]), size)
            a = ax[j, hc - 1]
            a.imshow(img)
            a.set_xticks([]), a.set_yticks([])
            a.set_title(f"HC{hc} th={m['theta_r']:.0f} w={m['wet_frac']:.2f}", fontsize=8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=110)
    print('Examples:', path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_per_class', type=int, default=2400)
    ap.add_argument('--out', default=str(ROOT / 'data' / 'raw'))
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--size', type=int, default=128)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--examples', default='')
    a = ap.parse_args()
    if a.examples:
        example_grid(a.examples, size=a.size)
    else:
        import pandas as pd
        X, meta = generate(a.n_per_class, a.seed, a.size, a.workers)
        y = np.array([m['hc'] for m in meta]) - 1
        os.makedirs(a.out, exist_ok=True)
        np.savez(os.path.join(a.out, 'hc_images.npz'), X=X, y=y)
        pd.DataFrame(meta).to_csv(os.path.join(a.out, 'hc_images_meta.csv'), index=False)
        print('Saved:', a.out, X.shape)
