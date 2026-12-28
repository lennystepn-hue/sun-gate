# view.py: a quick look at the height field from any place (numba). no trees, simple light
from terrain import *


@njit(cache=True)
def hz(h, x, y, x0, y0, dx):
    a = (x - x0) / dx
    b = (y - y0) / dx
    H, W = h.shape
    if a < 0 or b < 0 or a >= W - 1 or b >= H - 1:
        return -50.0
    j = int(a)
    i = int(b)
    u = a - j
    v = b - i
    return h[i, j] * (1 - u) * (1 - v) + h[i, j + 1] * u * (1 - v) + h[i + 1, j] * (1 - u) * v + h[i + 1, j + 1] * u * v


@njit(cache=True)
def v3(a, b, c):
    o = np.empty(3)
    o[0] = a
    o[1] = b
    o[2] = c
    return o


@njit(parallel=True, cache=True)
def cast(h, x0, y0, dx, P, F, R, U, th, W, H, sun, hx, hz0, hr, far):
    o = np.zeros((H, W, 3), np.float32)
    for r in prange(H):
        for c in range(W):
            u = (c + 0.5 - W / 2) / (H / 2) * th
            v = -(r + 0.5 - H / 2) / (H / 2) * th
            d = F + R * u + U * v
            d /= np.sqrt((d**2).sum())
            t = 0.5
            hit = 0
            p = P.copy()
            while t < far:
                p = P + d * t
                g = max(hz(h, p[0], p[1], x0, y0, dx), 0.0)
                e = p[2] - g
                inh = ((p[0] - hx) ** 2 + (p[2] - hz0 - p[1] * sun[2] / sun[1]) ** 2 < hr * hr) and abs(p[1]) < 130
                if e < 0.0 and not inh:
                    hit = 1
                    break
                t += max(e * 0.35, 0.15 + t * 0.0006) if not inh else 0.6
            s = d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2]
            k = max(d[2], 0.0)
            sky = (
                v3(0.30, 0.42, 0.62) * (1 - 0.55 * k**0.5)
                + v3(1.0, 0.62, 0.30) * (0.55 * max(s, 0) ** 6 + 1.2 * max(s, 0) ** 90)
                + (v3(30.0, 24.0, 14.0) * (1.0 if s > 0.99985 else 0.0))
            )
            if hit:
                if p[2] < 0.3:
                    col = v3(0.05, 0.075, 0.10) + 0.35 * v3(0.30, 0.42, 0.62)
                else:
                    e = dx * 0.7
                    nx = hz(h, p[0] - e, p[1], x0, y0, dx) - hz(h, p[0] + e, p[1], x0, y0, dx)
                    ny = hz(h, p[0], p[1] - e, x0, y0, dx) - hz(h, p[0], p[1] + e, x0, y0, dx)
                    n = v3(nx, ny, 2 * e)
                    n /= np.sqrt((n**2).sum())
                    l = max(n[0] * sun[0] + n[1] * sun[1] + n[2] * sun[2], 0.0)
                    if l > 0:
                        q = 3.0
                        while q < 2500:
                            w = p + sun * q
                            if hz(h, w[0], w[1], x0, y0, dx) > w[2] and not (
                                (w[0] - hx) ** 2 + (w[2] - hz0 - w[1] * sun[2] / sun[1]) ** 2 < hr * hr
                                and abs(w[1]) < 130
                            ):
                                l = 0.0
                                break
                            q += 4 + q * 0.01
                    al = v3(0.13, 0.13, 0.10) if n[2] > 0.72 else v3(0.20, 0.19, 0.18)
                    if p[2] > 260 and n[2] > 0.62:
                        al = v3(0.7, 0.72, 0.75)
                    col = al * (v3(0.35, 0.48, 0.75) * (0.35 + 0.65 * n[2]) + v3(5.5, 3.2, 1.5) * l)
                f = 1 - np.exp(-t * 0.00016 - t * 0.0009 * np.exp(-max(p[2], P[2]) / 60))
                col = col * (1 - f) + (v3(0.34, 0.45, 0.60) + v3(1.0, 0.60, 0.30) * 0.5 * max(s, 0) ** 6) * f
            else:
                col = sky
            o[r, c] = col
    return o


def look(h, x0, y0, dx, P, yaw, pitch, fov, W=432, H=540, hole=(0.0, 222.0, 14.0), far=5000.0):
    a, b = math.radians(yaw), math.radians(pitch)
    F = np.array([math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)])
    R = np.array([math.cos(a), -math.sin(a), 0.0])
    U = np.cross(R, F)
    sun = np.array([0.0, math.cos(SUN_EL), math.sin(SUN_EL)])
    c = cast(
        h.astype(np.float32),
        x0,
        y0,
        dx,
        np.array(P, float),
        F,
        R,
        U,
        math.tan(math.radians(fov) / 2),
        W,
        H,
        sun,
        hole[0],
        hole[1],
        hole[2],
        far,
    )
    return (np.clip(c / (c + 0.45) * 1.35, 0, 1) ** (1 / 2.0) * 255).astype(np.uint8)


def sheet(h, x0, y0, dx, V, name, **k):
    from PIL import Image

    I = [look(h, x0, y0, dx, *v, **k) for v in V]
    n = min(4, len(I))
    H, W = I[0].shape[:2]
    s = Image.new("RGB", (n * W, ((len(I) + n - 1) // n) * H))
    [s.paste(Image.fromarray(i), (W * (q % n), H * (q // n))) for q, i in enumerate(I)]
    s.save(name, quality=90)
