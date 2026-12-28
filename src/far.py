# far.py: islands and ranges on the horizon beyond the sea, 26 x 24 km at 45 m
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from terrain import *

dx = 45.0
xs = np.arange(-14000, 14000, dx)
ys = np.arange(1500, 27000, dx)
X, Y = np.meshgrid(xs, ys)
H, W = X.shape
S = 33
n1, n2, n3 = noise2((H, W), 80, S, 4), noise2((H, W), 40, S + 1, 4), noise2((H, W), 160, S + 2, 3)
open_ = np.exp(-((X / (1500 + 0.16 * (Y - 1500))) ** 2))  # the way to the sun stays open
m = (
    0.55 * n1
    + 0.35 * n2
    + 0.7 * n3
    + 0.55 * np.clip((np.abs(X) - 3000) / 6000, -1, 1)
    + 0.25 * np.clip((Y - 9000) / 9000, 0, 1)
    - 2.2 * open_
    - 0.55
    - 2.5 * np.clip((4200 - Y) / 1500, 0, 1) * (np.abs(X) < 5200)
)
U = np.clip(m + 0.35, 0, 1.6) * 30
sea = m < 0
sea[0] = sea[-1] = True
h, A = grow_mesh(H, W, dx, xs[0], ys[0], U, sea, S, steps=220, K0=0.62, m=0.45, tmin=0.7, tmax=1.5, creep=0.03)
h = np.where(sea, -20, h + 1)
sl = np.hypot(*np.gradient(h, dx))
r = noise2((H, W), 6, 5, 3)
h = h + (h > 5) * 10 * r * np.clip(sl, 0, 1)
i, j = np.nonzero(np.maximum.reduce([h[:-1, :-1], h[1:, :-1], h[:-1, 1:], h[1:, 1:]]) > 0)
a = i * W + j
f = np.stack([a, a + 1, a + W + 1, a, a + W + 1, a + W], 1).reshape(-1, 3)
u, inv = np.unique(f, return_inverse=True)
z = h.ravel()[u]
s = sl.ravel()[u]
sn = np.clip((z - 260) / 200, 0, 1) * np.clip((1.1 - s) / 0.4, 0, 1)
dd = np.hypot(X.ravel()[u], Y.ravel()[u])
z = z - dd**2 / (2 * 6371000 * 1.15)
np.savez(
    f"{OUT}/far.npz",
    v=np.stack([X.ravel()[u], Y.ravel()[u], z], 1).astype(np.float32),
    f=inv.reshape(-1, 3).astype(np.int32),
    a=np.stack([sn, np.clip((0.9 - s) / 0.4, 0, 1) * (1 - sn), 0 * sn], 1).astype(np.float32),
)
print("islands top", round(float(h.max())), "faces", len(i) * 2)
