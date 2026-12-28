# ends.py: both ends of the flight: slow through the surface of the lake, and at the end the drone brakes, stands over the sea and sinks. path.npz -> path3.npz
import numpy as np, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("OUT", "out")
from near import *
from scipy.interpolate import PchipInterpolator as PC
from scipy.ndimage import gaussian_filter1d as gf

B = {k: v.copy() for k, v in np.load(f"{OUT}/path.npz").items()}
FR = np.arange(-1, 1081)
p, el, az, roll, fov = (
    B["p"].copy(),
    np.degrees(np.arcsin(B["f"][:, 2])),
    np.degrees(np.arctan2(B["f"][:, 0], B["f"][:, 1])),
    np.degrees(B["roll"]),
    B["fov"],
)
bp = p.copy()
bel, broll = el.copy(), roll.copy()
R = lambda f: f + 1


def quint(f0, s0, f1, s1):
    """the smoothest way between two states (place, speed, acceleration per picture)"""
    T = f1 - f0
    M = np.array(
        [
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 2, 0, 0, 0],
            [1, T, T**2, T**3, T**4, T**5],
            [0, 1, 2 * T, 3 * T**2, 4 * T**3, 5 * T**4],
            [0, 0, 2, 6 * T, 12 * T**2, 20 * T**3],
        ],
        float,
    )
    c = np.linalg.solve(M, np.r_[s0, s1])
    t = np.arange(T + 1)
    return sum(c[i] * t**i for i in range(6))


st = lambda i, f: (
    bp[R(f), i],
    (bp[R(f + 1), i] - bp[R(f - 1), i]) / 2,
    bp[R(f + 1), i] - 2 * bp[R(f), i] + bp[R(f - 1), i],
)
# out of the lake
A, Z = 53, 118
v = PC([-1, 0, 10, 24, 34, 41, 53], [9.4, 9.5, 9.6, 7.0, 3.6, 2.3, 2.3])(np.arange(-1, A + 1)) / 24
y0 = -887.0
p[R(A) : R(Z) + 1, 1] = quint(A, (y0, v[-1], 0.004), Z, st(1, Z))
s = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2)]
p[: R(A) + 1, 1] = y0 - s[-1] + s
p[R(A) : R(Z) + 1, 0] = quint(A, (0.0, 0.0, 0.0), Z, st(0, Z))
p[: R(A), 0] = 0
k = [
    (12, None),
    (20, -4.30),
    (27, -2.60),
    (32, -1.46),
    (36, -0.76),
    (39, -0.36),
    (41, -0.19),
    (46, -0.045),
    (51, 0.10),
    (56, 0.32),
    (62, 0.78),
    (70, 1.70),
    (80, 3.05),
    (92, 4.25),
    (104, 4.72),
    (118, None),
]
kx = [-1, 4, 8] + [a for a, _ in k] + [122, 126]
kz = (
    [bp[R(a), 2] for a in (-1, 4, 8)]
    + [bp[R(a), 2] if b is None else b for a, b in k]
    + [bp[R(a), 2] for a in (122, 126)]
)
q = PC(kx, kz)(np.arange(-1, 127))
w = np.interp(np.arange(-1, 127), [8, 14, 112, 118], [0, 1, 1, 0])
q = gf(q, 1.6)
p[:128, 2] = bp[:128, 2] * (1 - w) + q * w
ek = PC(
    [12, 20, 28, 34, 40, 46, 54, 66, 82, 100, 118],
    [bel[R(12)], 37.5, 29, 20.5, 13.5, 9.8, 8.6, 9.4, 9.8, 8.2, bel[R(118)]],
)(np.arange(12, 119))
el[R(12) : R(118) + 1] = ek
el[:130] = gf(el, 2.2)[:130]
w = sm((FR - 84) / 34)
own = PC([-1, 20, 34, 41, 47, 54, 66, 80, 100, 1080], [0, 0, -1.8, -3.4, -2.2, 1.8, 0.8, -2, 0, 0])(FR)
H = FR < 500
roll[H] = (broll * w + own * (1 - w))[H]
az[H] = (az * w)[H]
# into the sea
A, Z, E = 936, 1024, 1074
v = PC([Z, 1035, 1050, 1060, 1068, E, 1080], [2.2, 0.95, 0.75, 1.6, 4.4, 7.6, 8.6])(np.arange(Z, 1081)) / 24
y1 = bp[R(A), 1] + 66.0
y_ = quint(A, st(1, A), Z, (y1, v[0], -0.004))
p[R(A) : R(Z) + 1, 1] = y_
p[R(Z) :, 1] = y1 + np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2)]
xs = quint(A, st(0, A), Z, (bp[R(A), 0] + 9.5, 0.012, 0.0))
p[R(A) : R(Z) + 1, 0] = xs
p[R(Z) :, 0] = xs[-1] + 0.012 * np.arange(1081 - Z)
kz = [
    (936, None),
    (950, 5.0),
    (965, 4.4),
    (980, 3.5),
    (995, 2.45),
    (1008, 1.5),
    (1018, 0.80),
    (1025, 0.37),
    (1030, 0.135),
    (1035, -0.012),
    (1040, -0.165),
    (1046, -0.50),
    (1052, -1.05),
    (1058, -1.95),
    (1064, -3.25),
    (1070, -4.95),
    (1075, -6.25),
    (1079, None),
    (1080, None),
]
q = PC(
    [926, 931] + [a for a, _ in kz], [bp[R(926), 2], bp[R(931), 2]] + [bp[R(a), 2] if b is None else b for a, b in kz]
)(np.arange(926, 1081))
q = gf(q, 1.6)
w = np.interp(np.arange(926, 1081), [930, 940, 1076, 1080], [0, 1, 1, 0])
p[R(926) :, 2] = bp[R(926) :, 2] * (1 - w) + q * w
ek = PC(
    [960, 985, 1010, 1024, 1032, 1038, 1044, 1050, 1057, 1064, 1070, 1080],
    [bel[R(960)], 3.0, 1.6, 1.8, 3.4, 7.0, 15, 28, 40, 43.5, 42, bel[R(1080)]],
)(np.arange(960, 1081))
el[R(960) :] = ek
el[R(950) :] = gf(el, 2.2)[R(950) :]
w = sm((FR - 940) / 50)
own = PC([-1, 940, 990, 1016, 1028, 1036, 1044, 1056, 1080], [0, 0, -1.2, 0.8, 3.0, 2.0, -1.4, 0, 0.3])(FR)
H = FR > 900
roll[H] = (broll * (1 - w) + own * w)[H]


def axes():
    e, a, r = np.radians(el), np.radians(az), np.radians(roll)
    f = np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)], 1)
    r0 = np.cross(f, [0, 0, 1.0])
    r0 /= np.linalg.norm(r0, axis=1)[:, None]
    u0 = np.cross(r0, f)
    return f, r0 * np.cos(r)[:, None] - u0 * np.sin(r)[:, None], u0 * np.cos(r)[:, None] + r0 * np.sin(r)[:, None]


f_, r_, u_ = axes()
keep = (FR > 118) & (FR < 936)
Q = dict(p=p, f=f_, r=r_, u=u_, fov=fov, roll=np.radians(roll))
# it rides on the waves while it is half in the water
rel = p[:, 2].copy()
lift = np.zeros(len(FR))
for f in list(range(24, 70)) + list(range(996, 1062)):
    m = middle(Q, f)
    lift[R(f)] = float(height(m[0], m[1], f, f < 500))
w = np.interp(FR, [24, 36, 54, 69, 70, 996, 1022, 1044, 1061], [0, 1, 1, 0, 0, 0, 1, 1, 0])
w = gf(w, 2)
p[:, 2] += gf(lift, 1.2) * w
for k in ("p", "f", "r", "u"):
    Q[k][keep] = B[k][keep]
Q["roll"][keep] = B["roll"][keep]
Q["sp"] = np.linalg.norm(np.gradient(p, 1 / 24, axis=0), axis=1)
np.savez(f"{OUT}/path3.npz", **Q)
V = np.gradient(p, 1 / 24, axis=0)
a = np.gradient(V, 1 / 24, axis=0)
print(
    "widest change of the axes at the joints",
    [round(float(np.degrees(np.abs(np.diff(Q[k], axis=0)).max())), 2) for k in "fru"],
    "largest acceleration",
    round(float(np.linalg.norm(a[:125], axis=1).max()), 1),
    round(float(np.linalg.norm(a[930:1078], axis=1).max()), 1),
)
for i in [
    0,
    12,
    24,
    30,
    34,
    38,
    40,
    42,
    44,
    46,
    48,
    50,
    52,
    56,
    62,
    70,
    80,
    90,
    104,
    117,
    118,
    119,
    120,
    935,
    936,
    950,
    970,
    990,
    1010,
    1020,
    1026,
    1030,
    1032,
    1035,
    1038,
    1041,
    1046,
    1052,
    1060,
    1070,
    1079,
    1080,
]:
    print(
        i,
        p[R(i)].round(2),
        "v",
        V[R(i)].round(1),
        "el",
        el[R(i)].round(1),
        "az",
        az[R(i)].round(1),
        "roll",
        roll[R(i)].round(1),
        "above the water",
        (rel[R(i)]).round(2),
        "lift",
        (lift * w)[R(i)].round(3),
    )
