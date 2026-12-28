# the main massif: 4.8 x 5.6 km at 8 m, then 2 m
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from terrain import *
from view import *

dx = 8.0
xs = np.arange(-2400, 2400, dx)
ys = np.arange(-2600, 3000, dx)
X, Y = np.meshgrid(xs, ys)
H, W = X.shape
t = time.time()
S = int(os.environ.get("SEED", "7"))
n1, n2, n3 = noise2((H, W), 55, S, 4), noise2((H, W), 26, S + 10, 4), noise2((H, W), 90, S + 20, 3)
g = lambda d, s: np.exp(-((d / s) ** 2))
ridge = 40 * n1 * np.clip(np.abs(X) / 260 - 0.25, 0, 1) - 0.00006 * X * X * 0
yr = Y - ridge  # the crest wanders, but not at the gate
sp1, sp2 = X + 620 + 60 * n3 + 0.10 * (Y + 700), X - 700 - 70 * n1 - 0.06 * (Y + 700)
sh1 = X + 980 - 0.35 * (Y - 300) + 60 * n2
sh2 = X - 1120 + 0.30 * (Y - 300) - 60 * n1
U = (
    1.45 * g(yr, 300)
    + 0.95 * g(sp1, 300) * np.clip((260 - Y) / 500, 0, 1) * np.clip((Y + 2700) / 1500, 0, 1)
    + 1.0 * g(sp2, 320) * np.clip((260 - Y) / 500, 0, 1) * np.clip((Y + 2900) / 1500, 0, 1)
    + 0.75 * g(sh1, 260) * np.clip((Y + 100) / 200, 0, 1) * np.clip((1500 - Y) / 1100, 0, 1)
    + 0.80 * g(sh2, 280) * np.clip((Y + 100) / 200, 0, 1) * np.clip((1900 - Y) / 1200, 0, 1)
)
U = np.maximum(U, 0.42 + 0.25 * n1)
val = g(X + 25 * n2, 130) * np.clip((-150 - Y) / 220, 0, 1)
U *= 1 - 0.45 * val
soft = np.exp(0.95 * val - 1.15 * g(yr, 180) - 0.35 * g(sp1, 200) - 0.35 * g(sp2, 200))
U *= 1 + 0.30 * n1 + 0.16 * n2
U = np.clip(U, 0, None) * 16.5  # lower at the gate
shore = -745 + 26 * n2 + 40 * n1 * np.clip(np.abs(X) / 200, 0, 1)
lakeW = 330 + 60 * n1 + np.clip(-Y - 800, 0, 2000) * 0.16
lake = (Y < shore) & (np.abs(X - 20) < lakeW)
sea = Y > 330 + 60 * n1 + 30 * n2 + 900 * (g(sh1, 210) + g(sh2, 230))
water = lake | sea
water[0] = water[-1] = True
h, A = grow_mesh(H, W, dx, xs[0], ys[0], U, water, S, soft=soft)
print("fluvial", round(time.time() - t, 1), "s top", h.max().round())
i0 = np.argmin(np.abs(xs))
j = np.arange(np.argmin(np.abs(ys + 1000)), np.argmin(np.abs(ys - 500)), 6)
print("profile x=0", [(int(ys[a]), int(h[a, i0])) for a in j])
np.savez_compressed(
    f"{OUT}/m8.npz",
    h=h.astype(np.float32),
    A=A.astype(np.float32),
    lake=lake,
    sea=sea,
    xs=xs,
    ys=ys,
    U=U.astype(np.float32),
)
from PIL import Image

s = shade(h, dx) * 0.8 + 0.2
c = np.stack([s, s, s], -1)
c[water] = (0.12, 0.2, 0.32)
hh = np.clip(h / 600, 0, 1)[..., None]
c = c * (1 - 0.35 * hh + 0.0) * np.array([1, 0.97, 0.92])
Image.fromarray((np.clip(c[::-1], 0, 1) * 255).astype(np.uint8)).resize((W * 2, H * 2), Image.LANCZOS).save(
    f"{OUT}/m8.png"
)

j0 = int(np.argmin(np.abs(ys)))
print(
    "crest along x near y=0",
    [
        (int(xs[a]), int(h[j0 - 25 : j0 + 25, a].max()), int(ys[j0 - 25 + h[j0 - 25 : j0 + 25, a].argmax()]))
        for a in range(i0 - 40, i0 + 41, 8)
    ],
)
