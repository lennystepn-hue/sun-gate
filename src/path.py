# path.py: the flight, picture by picture. writes path.npz: position, camera axes, angle of view (24 pictures a second, 45 s)
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from view import *
from scipy.interpolate import PchipInterpolator as PC, CubicSpline as CS
from scipy.ndimage import gaussian_filter1d as gf

Z = np.load(f"{OUT}/m2.npz")
h, xs, ys = Z["h"], Z["xs"], Z["ys"]
d = 2.0
FPS = 24
N = 1080
PRE = 48
t = (np.arange(N + 2 * PRE) - PRE) / FPS
hs = nd.maximum_filter(np.maximum(h, 0), 5)
hsm = nd.gaussian_filter(np.maximum(h, 0), 6)
ground = lambda x, y, f=hs: nd.map_coordinates(
    f, [(np.asarray(y) - ys[0]) / d, (np.asarray(x) - xs[0]) / d], order=1, mode="nearest"
)
# the valley floor from the foot of the wall down to the lake: the way the water takes
v = []
ty = np.arange(-150, -721, -10)
x = 0.0
cost = hsm[[int((y - ys[0]) / d) for y in ty]][:, 700:900]
px_ = xs[700:900]
D = cost[0] + 0.010 * px_**2
B = []
for c in cost[1:]:
    m = np.stack([np.roll(D, s) + 0.22 * s * s for s in range(-3, 4)])
    m[:, :3] = 1e9
    m[:, -3:] = 1e9
    k = m.argmin(0)
    B.append(k - 3)
    D = m.min(0) + c + 0.0009 * px_**2
i = int(D.argmin())
L = [i]
for k in B[::-1]:
    i = i - k[i]
    L.append(i)
vx = gf(px_[np.array(L[::-1])].astype(float), 5)
vy = ty
valley = lambda y: np.interp(y, vy[::-1], vx[::-1])
tn = math.tan(SUN_EL)
#    t     y      x                 z: number = above ground, ('a', z) = absolute
K = [
    (-2, -1026, 0, ("a", -9.4)),
    (0, -1010, 0, ("a", -7.4)),
    (0.85, -1001, 0, ("a", -4.5)),
    (1.35, -992, 0, ("a", -1.7)),
    (1.62, -984, 0, ("a", 0.1)),
    (2.0, -969, 0, ("a", 3.3)),
    (2.7, -938, 0, ("a", 6.6)),
    (3.6, -884, -1, ("a", 6.2)),
    (4.5, -833, None, ("a", 4.4)),
    (6.3, -752, None, ("a", 4.4)),
    (7.6, -693, None, 6),
    (9.4, -613, None, 7),
    (11.6, -515, None, 7),
    (13.8, -417, None, 8),
    (15.8, -328, None, 10),
    (17.4, -256, None, 14),
    (18.8, -190, None, 17),
    (20.0, -138, 1, 22),
    (21.0, -98, 1, ("a", 184)),
    (21.9, -62, 0, ("a", 212)),
    (22.7, -30, 0, ("a", 224)),
    (24.2, 38, 0, ("a", 238)),
    (25.4, 92, 0, ("a", 248)),
    (27.0, 156, -14, ("a", 262)),
    (29.0, 220, -66, ("a", 272)),
    (31.0, 258, -142, ("a", 262)),
    (32.8, 292, -212, ("a", 222)),
    (34.0, 334, -244, ("a", 150)),
    (35.2, 386, -262, ("a", 78)),
    (36.3, 434, -266, ("a", 31)),
    (37.4, 480, -264, ("a", 10.5)),
    (38.8, 536, -258, ("a", 5.4)),
    (41.0, 622, -246, ("a", 4.6)),
    (42.25, 671, -240, ("a", 4.7)),
    (42.95, 697, -238, ("a", 0.1)),
    (43.45, 712, -237, ("a", -3.3)),
    (45, 728, -236, ("a", -7.4)),
    (47, 744, -235, ("a", -9.4)),
]
tk = np.array([k[0] for k in K], float)
yk = np.array([k[1] for k in K], float)
xk = np.array([valley(k[1]) if k[2] is None else k[2] for k in K], float)
y = gf(PC(tk, yk)(t), 9)
x = gf(PC(tk, xk)(t), 8)
zk = np.array(
    [
        k[3][1]
        if isinstance(k[3], tuple)
        else float(
            np.max(
                ground(
                    PC(tk, xk)(np.linspace(k[0] - 0.25, k[0] + 0.35, 9)),
                    PC(tk, yk)(np.linspace(k[0] - 0.25, k[0] + 0.35, 9)),
                )
            )
        )
        + k[3]
        for k in K
    ]
)
z = PC(tk, zk)(t)
g = ground(x, y)
need = np.where(t < 20.4, g + np.interp(t, [2.4, 3.4, 6.5, 8, 16, 20], [-30, 1.8, 1.8, 4.5, 6, 9]), -9)
lift = np.maximum(need - z, 0)
lift = gf(nd.maximum_filter1d(lift, 15), 7)
z = gf(z + lift, 6)
P = np.stack([x, y, z], 1)
V = np.gradient(P, 1 / FPS, axis=0)
A = gf(np.gradient(V, 1 / FPS, axis=0), 5, axis=0)
sp = np.linalg.norm(V, axis=1)
# where it looks: along its way, a little ahead, and at the gate while it climbs towards it
ah = np.stack([np.interp(np.arange(len(t)) + 16, np.arange(len(t)), P[:, i]) for i in range(3)], 1) - P
ah /= np.linalg.norm(ah, axis=1)[:, None]
gate = np.array([0, -30, 228.0]) - P
gl = np.linalg.norm(gate, axis=1)
gate /= gl[:, None]
wg = np.interp(t, [-2, 3, 6, 9, 15, 18, 20.8, 22.2], [0.0, 0.0, 0.10, 0.10, 0.30, 0.55, 0.60, 0])
lev = np.interp(t, [-2, 0, 5, 7, 23, 26, 30, 33, 36, 39, 45], [1, 1, 0.9, 0.3, 0.2, 0.7, 0.7, 0.1, 0.1, 0.9, 1])
f = ah * (1 - wg[:, None]) + gate * wg[:, None]
f[:, 2] *= 1 - 0.75 * lev
f[:, 2] += np.interp(
    t,
    [-2, 0, 1.15, 1.7, 2.3, 3.1, 4, 7, 10, 22, 25, 28, 31, 33.4, 36.5, 39, 41.7, 42.5, 43.0, 43.6, 44.3, 45, 47],
    [
        0.80,
        0.80,
        0.74,
        0.46,
        0.23,
        0.172,
        0.150,
        0.06,
        0.02,
        0,
        -0.10,
        -0.17,
        -0.20,
        -0.02,
        0.02,
        0.07,
        0.05,
        -0.20,
        -0.30,
        0.12,
        0.66,
        0.92,
        0.86,
    ],
)
turn = np.interp(t, [23.6, 25.5, 28, 30.5, 32.5, 34.5, 36], [0, 0.0, -0.10, -0.06, 0.25, 0.12, 0])
f[:, 0] += turn
f = gf(f, 7, axis=0)
f /= np.linalg.norm(f, axis=1)[:, None]
side = np.stack([V[:, 1], -V[:, 0]], 1) / np.linalg.norm(V[:, :2], axis=1)[:, None]
al = (A[:, :2] * side).sum(1)
roll = np.clip(gf(np.arctan2(al, 9.81), 8) * 0.70, -0.52, 0.52)
w = np.random.default_rng(3)
wob = lambda s, a: a * gf(w.standard_normal(len(t)), s) * math.sqrt(2 * s * math.sqrt(math.pi))
roll += np.radians(wob(16, 0.7))
f[:, 0] += np.radians(wob(14, 0.35))
f[:, 2] += np.radians(wob(12, 0.35))
f /= np.linalg.norm(f, axis=1)[:, None]
r0 = np.cross(f, [0, 0, 1.0])
r0 /= np.linalg.norm(r0, axis=1)[:, None]
u0 = np.cross(r0, f)
R = r0 * np.cos(roll)[:, None] - u0 * np.sin(roll)[:, None]
U = u0 * np.cos(roll)[:, None] + r0 * np.sin(roll)[:, None]
fov = gf(np.interp(t, [-2, 0, 3, 7, 21, 24, 27, 33, 38, 45], [60, 60, 58, 68, 70, 66, 62, 68, 62, 60]), 12)
s = slice(PRE - 1, PRE + N + 1)
np.savez(
    f"{OUT}/path.npz", p=P[s], f=f[s], r=R[s], u=U[s], fov=fov[s], sp=sp[s], roll=roll[s]
)  # picture i is row i + 1
cl = z - ground(x, y, h)
print("valley x", [int(valley(a)) for a in range(-720, -140, 80)])
print("speed", [int(a) for a in sp[PRE::48]], "roll", [int(math.degrees(a)) for a in roll[PRE::48]])
print(
    "clear",
    [round(float(a), 1) for a in cl[PRE : PRE + 530 : 24]],
    "lowest",
    round(float(cl[PRE : PRE + 500].min()), 1),
)
I = []
sun = np.array([0.0, math.cos(SUN_EL), math.sin(SUN_EL)])
from PIL import Image

for q in range(0, N, 45):
    c = cast(
        h,
        xs[0],
        ys[0],
        d,
        P[PRE + q],
        f[PRE + q],
        R[PRE + q],
        U[PRE + q],
        math.tan(math.radians(fov[PRE + q]) / 2),
        240,
        300,
        sun,
        0.0,
        230.0,
        34.0,
        2600.0,
    )
    I.append((np.clip(c / (c + 0.45) * 1.35, 0, 1) ** 0.5 * 255).astype(np.uint8))
S = Image.new("RGB", (8 * 240, 3 * 300))
[S.paste(Image.fromarray(i), (240 * (k % 8), 300 * (k // 8))) for k, i in enumerate(I)]
S.save(f"{OUT}/flight.jpg", quality=90)
