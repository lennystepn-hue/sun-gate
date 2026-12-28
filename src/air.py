# air.py: two things done to the light before the camera sees it: torn cloud that rushes past inside the white, and a sun that does not stutter under water
import numpy as np, os, math
from scipy import ndimage as nd

_T = {}


def tile(s):
    if s not in _T:
        r = np.random.default_rng(900 + s % 12)
        n = 512
        k = np.hypot(*np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n))
        k[0, 0] = 1
        a = k**-1.55 * np.exp(-((k / 90) ** 2)) * (k > 2.5)
        q = np.fft.ifft2(np.fft.fft2(r.standard_normal((n, n))) * a).real
        q /= q.std()
        _T[s % 12] = q.astype(np.float32)
        return _T[s % 12]
    return _T[s]


def track(path):
    P = np.load(path)
    p, dp = P["p"], np.gradient(P["p"], axis=0)
    S = np.cumsum((dp * P["f"]).sum(1))
    X = np.cumsum((dp * P["r"]).sum(1))
    Y = np.cumsum((dp * P["u"]).sum(1))
    return S, X, Y, np.tan(np.radians(P["fov"]) / 2)


def wisps(a, f, path):
    """layers of thin cloud hang in the way, eight metres apart; the camera flies through them at its real speed"""
    sm = lambda x: (lambda q: q * q * (3 - 2 * q))(min(1.0, max(0.0, x)))
    w = sm((f - 798) / 20) * (1 - sm((f - 858) / 24))
    if w <= 0.003:
        return a
    S, X, Y, tf = track(path)
    H, W = a.shape[:2]
    h, v = H // 5, W // 5
    i = np.arange(len(S))
    D = 7.0
    o = 0
    tot = 0
    yy, xx = np.mgrid[0:h, 0:v].astype(np.float32)
    y0, x0 = -((yy + 0.5) / h * 2 - 1), ((xx + 0.5) / v * 2 - 1) * W / H
    for t in np.linspace(-0.26, 0.26, 7):
        s, x, y, tn = (float(np.interp(f + 1 + t, i, q)) for q in (S, X, Y, tf))
        for n in range(int(s // D) + 1, int(s // D) + 10):
            z = n * D - s
            g = math.exp(-z / 24.0) * sm((z - 1.5) / 7.0)
            if g < 0.01:
                continue
            b = tile(n)
            r = np.random.default_rng(n)
            ox, oy = r.uniform(0, 512, 2)
            px, py = (x0 * tn * z + x) * 5.5 + ox, (y0 * tn * z + y) * 5.5 + oy
            q = nd.map_coordinates(b, [np.mod(py, 511), np.mod(px, 511)], order=1)
            o = o + g * q
            tot += g * g
    o = o / math.sqrt(tot * 7 + 1e-9)
    o = nd.gaussian_filter(o, 0.8)
    o = nd.zoom(o, (H / h, W / v), order=1)[:H, :W]
    e = np.exp((0.20 * o - 0.02)[..., None] * w * np.array([1.15, 1.0, 0.82], np.float32))
    return a * e


def calm(f, load, ex):
    """under water: glints and their glow over five pictures, the way an eye would see them"""
    N = [(f + d) % 1080 for d in (-2, -1, 0, 1, 2)]
    ok = [n for n in N if (n <= 37 or n >= 1052)]
    wt = {-2: 1.0, -1: 2.0, 0: 3.0, 1: 2.0, 2: 1.0}
    a = load(f)
    k = 2.2 / ex
    hi = 0
    lo = 0
    tw = 0
    low = lambda q: nd.gaussian_filter(np.minimum(q, k)[::10, ::10].mean(-1), 7)
    for d, n in zip((-2, -1, 0, 1, 2), N):
        if n not in ok:
            continue
        b = a if d == 0 else load(n)
        hi = hi + wt[d] * np.maximum(b - k, 0)
        lo = lo + wt[d] * low(b)
        tw += wt[d]
    H, W = a.shape[:2]
    r = np.clip(lo / tw / np.maximum(low(a), 1e-6), 0.6, 1.7) ** 0.85
    r = nd.zoom(r, (H / r.shape[0], W / r.shape[1]), order=1)[:H, :W, None]
    return np.minimum(a, k) * r + hi / tw
