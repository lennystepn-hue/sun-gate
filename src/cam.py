# cam.py: the camera of the drone. from light to picture as a small sensor behind a small wide lens would see it
import numpy as np, math, io
from scipy import ndimage as nd
from PIL import Image

LU = np.array([0.25, 0.62, 0.13], np.float32)
G = lambda q, s: nd.gaussian_filter(q, (s, s, 0) if q.ndim == 3 else s, mode="nearest", truncate=3.5)


def balance(f):
    k = float(np.interp(f, [0, 38, 64, 130, 520, 590], [1, 1, 0.75, 0.1, 0.1, 1]))
    k = k * k * (3 - 2 * k)
    return np.array([1.17, 1.0, 0.74], np.float32) * (1 - k) + np.array([1.0, 1.0, 1.0], np.float32) * k


def expo(a, key=0.20, hold=0.62):
    l = np.minimum(a[::6, ::6].astype(np.float32) @ LU, 60)
    m = float(np.exp(np.log(l + 0.02).mean()))
    return key / (m**hold * 2.2 ** (1 - hold))


def wide(q, H, W):
    return np.stack([nd.zoom(q[..., c], (H / q.shape[0], W / q.shape[1]), order=1) for c in range(3)], -1)


def lens(a, ex, sun=None, ghost=1.0, ca=1.0):
    """glare, ghosts of the sun between the lens elements, colour fringes at the edge"""
    H, W = a.shape[:2]
    q_ = np.clip((a.max(-1, keepdims=True) / ex - 14000) / 28000, 0, 1)
    hi = a * (1 + 15 * q_ * q_ * (3 - 2 * q_))
    g = np.zeros_like(a)
    for s, w in ((1.0, 0.09), (4, 0.030), (14, 0.014), (48, 0.0075), (170, 0.0055)):
        k = max(1, int(s / 3))
        q = hi[: H // k * k, : W // k * k].reshape(H // k, k, W // k, k, 3).mean((1, 3)) if k > 1 else hi
        q = G(q, s / k)
        g += w * (wide(q, H, W) if k > 1 else q)
    o = np.minimum(a, 400) * 0.855 + g * np.array([1.0, 0.97, 0.93], np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    l = a.max(-1)
    e = float(np.minimum(l, 60000 * ex)[l > 9000 * ex].sum()) if (l > 9000 * ex).any() else 0
    if ghost and e > 0:
        m = l > 9000 * ex
        sy, sx = float(yy[m].mean()), float(xx[m].mean())
        cx, cy = W / 2, H / 2
        vx, vy = cx - sx, cy - sy
        pw = min(1.0, e / (60000 * ex * 110)) * ghost
        for t, r, col, ring in (
            (0.45, 26, (0.5, 0.9, 0.35), 0.3),
            (0.80, 11, (1, 0.55, 0.25), 0),
            (1.28, 60, (0.30, 0.55, 1), 0.6),
            (1.52, 21, (0.9, 0.35, 0.8), 0.2),
            (1.86, 104, (0.35, 0.9, 0.7), 0.75),
            (2.25, 36, (1, 0.7, 0.3), 0.4),
        ):
            d = np.hypot(xx - (sx + vx * t), yy - (sy + vy * t))
            disc = 1 / (1 + np.exp((d - r) / (1.2 + r * 0.05)))
            disc = disc * (1 - ring + ring * np.clip(d / r, 0, 1) ** 4)
            o += (disc * 0.030 * pw)[..., None] * np.array(col, np.float32)
    r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (H / 2) ** 2
    o *= (1 - 0.20 * np.clip(r2 / 1.64, 0, 1) ** 1.2)[..., None]
    if ca:
        for c, k in ((0, 1 + 0.00085 * ca), (2, 1 - 0.0010 * ca)):
            o[..., c] = nd.map_coordinates(
                o[..., c], [(yy - H / 2) * k + H / 2, (xx - W / 2) * k + W / 2], order=1, mode="nearest"
            )
    return o


def middle(o):
    H, W = o.shape[:2]
    l = np.log2(np.maximum(o @ LU, 1e-4))
    s = np.clip(l[: H // 6 * 6, : W // 6 * 6].reshape(H // 6, 6, W // 6, 6).mean((1, 3)), -9, 4)
    return float(np.median(s)) + 0.5


def even(o, k=0.26, hold=0.34, mid=None):
    """the camera opens the shadows and holds the sky, softly and without halos"""
    H, W = o.shape[:2]
    l = np.log2(np.maximum(o @ LU, 1e-4))
    s = l[: H // 6 * 6, : W // 6 * 6].reshape(H // 6, 6, W // 6, 6).mean((1, 3))
    s = np.clip(s, -9, 4)
    r = 25
    B = lambda q: nd.uniform_filter(q, r, mode="nearest")
    m = B(s)
    v = B(s * s) - m * m
    a_ = v / (v + 0.30)
    b_ = m - a_ * m
    zo = lambda z: nd.zoom(z, (H / z.shape[0], W / z.shape[1]), order=1)
    q = zo(B(a_)) * np.clip(nd.gaussian_filter(l, 0.8), -9, 4) + zo(B(b_))
    mid = middle(o) if mid is None else mid
    d = mid - q
    return o * (2.0 ** (np.clip(d, -3.0, 4.0) * k + hold * np.clip(d + 1.6, -5, 0)))[..., None]


def shoot(a, f=0, style="drone", ex=None, noise=1.0, sharp=1.0, jpeg=0, sat=1.0, mid=None):
    a = a.astype(np.float32)
    ex = ex or expo(a)
    H, W = a.shape[:2]
    r = np.random.default_rng(f)
    o = even(lens(a * ex * balance(f), ex), float(np.interp(f, [0, 80, 500, 580], [0.18, 0.30, 0.30, 0.14])), mid=mid)
    # the sensor: light comes in grains, the chip adds its own, the camera smooths and sharpens again
    s = np.sqrt(np.maximum(o, 0) * 0.0011 + 0.00055**1.0 * 0.0011) * noise
    ch = nd.gaussian_filter(r.standard_normal((H, W, 3)), (0.55, 0.55, 0)).astype(np.float32) * 1.7
    lm = nd.gaussian_filter(r.standard_normal((H, W, 1)), (0.5, 0.5, 0)).astype(np.float32) * 1.6
    o = o + s * (ch * 0.55 + lm * 0.95)
    o = np.maximum(o, 0)
    o = np.maximum(o @ np.array([[0.90, 0.07, 0.03], [0.05, 0.90, 0.05], [0.03, 0.08, 0.89]], np.float32).T, 0)
    if style == "film":
        x = np.log2(np.maximum(o, 1e-6) / 0.18)
        t = 1 / (1 + np.exp(-(x + 0.05) * 0.82))
        t = np.clip((t - 0.018) / 0.955, 0, 1)
    else:  # a video camera: firm blacks, bright mids, highlights that clip
        x = np.log2(np.maximum(o, 1e-6) / 0.18)
        t = 1 / (1 + np.exp(-(x + 0.02) * 0.90))
        t = np.clip((t - 0.024) / 0.935, 0, 1.0)
    lu = t @ LU
    t = lu[..., None] + (t - lu[..., None]) * (1.20 * sat)
    y = t @ LU
    t = t + sharp * (0.85 * (y - G(y, 0.9)) + 0.35 * (y - G(y, 2.2)))[..., None]
    im = Image.fromarray((np.clip(t, 0, 1) * 255 + 0.5).astype(np.uint8))
    if jpeg:
        b = io.BytesIO()
        im.save(b, "JPEG", quality=jpeg, subsampling=2)
        im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return im
