# near.py: the skin of the water as the camera meets it. the same waves for Blender (numpy) and for the pictures below the water (cross.py); f = picture
import numpy as np, math


def swell(N, Lm, wind, sd, amp):
    r_ = np.random.default_rng(sd)
    k = np.fft.fftfreq(N, Lm / N) * 2 * np.pi
    kx, ky = np.meshgrid(k, k)
    q = np.hypot(kx, ky)
    q[0, 0] = 1e-6
    Lw = wind**2 / 9.81
    al = (kx * 0.45 - ky * 0.89) / q
    ph = np.exp(-1 / (q * Lw) ** 2) / q**4 * al**2 * np.exp(-((q * Lm / N * 0.55) ** 2)) * np.where(al < 0, 0.25, 1)
    a = (r_.standard_normal((N, N)) + 1j * r_.standard_normal((N, N))) * np.sqrt(ph)
    a[0, 0] = 0
    return dict(a=a, om=np.sqrt(9.81 * q), kx=kx, ky=ky, q=q, L=Lm, N=N, s=amp / np.fft.ifft2(a).real.std())


SW = [swell(512, 211.0, 7.5, 1, 0.22), swell(512, 57.0, 4.4, 2, 0.055), swell(512, 13.0, 2.4, 3, 0.011)]
LW = [swell(512, 61.0, 2.6, 5, 0.016), swell(512, 13.0, 1.7, 6, 0.0065)]
RP = swell(256, 3.4, 0.80, 17, 0.0075)
PORT = 0.25
F1, F2 = (
    46,
    1035,
)  # small quick waves stirred up by the camera itself; distance of the glass; the pictures in which the glass is half in the water


def bil(q, s, X, Y):
    u, v = (X / s["L"] % 1) * s["N"], (Y / s["L"] % 1) * s["N"]
    i0, j0 = v.astype(int) % s["N"], u.astype(int) % s["N"]
    i1, j1 = (i0 + 1) % s["N"], (j0 + 1) % s["N"]
    a_, b_ = v % 1, u % 1
    return q[i0, j0] * (1 - a_) * (1 - b_) + q[i0, j1] * (1 - a_) * b_ + q[i1, j0] * a_ * (1 - b_) + q[i1, j1] * a_ * b_


sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def stir(f):
    """strength of the ripples, height of the water that hangs on the housing (up when it leaves, down when it goes in)"""
    if f < 500:
        return float(sm((f - 34) / 9) * np.exp(-max(0, f - 50) / 20.0)), float(
            0.030 * sm((f - 38) / 5) * (1 - sm((f - 49) / 8))
        )
    return float(sm((f - 1024) / 9) * np.exp(-max(0, f - 1040) / 30.0)), float(
        -0.028 * sm((f - 1027) / 7) * (1 - sm((f - 1040) / 8))
    )


def middle(P, f):
    r = int(f) + 1
    a = f - int(f)
    q = lambda k: P[k][r] * (1 - a) + P[k][min(r + 1, len(P[k]) - 1)] * a
    return q("p") + PORT * q("f")


def add(P, X, Y, f):
    """what the camera does to the surface around it"""
    if not (30 < f < 130 or 1020 < f < 1079):
        return 0 * X
    a, b = stir(f)
    c = middle(P, F1 if f < 500 else F2)
    m = middle(P, int(f))
    T_ = f / 24 + 40
    h = np.fft.ifft2(RP["a"] * np.exp(1j * RP["om"] * T_)).real * RP["s"]
    return a * bil(h, RP, X, Y) * np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2) / 1.5**2) + b * np.exp(
        -((X - m[0]) ** 2 + (Y - m[1]) ** 2) / 0.34**2
    )


def height(X, Y, f, calm, P=None):
    """height of the surface at a place, with the sideways motion of the waves taken back"""
    T_ = f / 24 + 40
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    F = []
    for s in LW if calm else SW:
        A_ = s["a"] * np.exp(1j * s["om"] * T_)
        g = lambda b: np.fft.ifft2(b).real * s["s"]
        F.append((s, g(A_), g(-1j * s["kx"] / s["q"] * A_), g(-1j * s["ky"] / s["q"] * A_)))
    x, y = X.copy(), Y.copy()
    for _ in range(4):
        x, y = (
            X - 0.72 * sum(bil(d, s, x, y) for s, _h, d, _e in F),
            Y - 0.72 * sum(bil(e, s, x, y) for s, _h, _d, e in F),
        )
    return sum(bil(h, s, x, y) for s, h, _d, _e in F) + (add(P, X, Y, f) if P is not None else 0)
