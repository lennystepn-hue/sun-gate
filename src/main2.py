# main2.py: the part the drone sees, at 2 m: layers of rock, gullies, rubble, snow. x -1600..1600, y -1500..900
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from view import *

Z = np.load(f"{OUT}/m8.npz")
d = 2.0
xs = np.arange(-1600, 1600, d)
ys = np.arange(-1500, 900, d)
H, W = len(ys), len(xs)
t = time.time()
X, Y = np.meshgrid(xs, ys)
S = 21
up = lambda a, o=3: nd.map_coordinates(
    a.astype(np.float32),
    np.meshgrid((ys - Z["ys"][0]) / 8, (xs - Z["xs"][0]) / 8, indexing="ij"),
    order=o,
    mode="nearest",
).astype(np.float32)
h = up(Z["h"])
wat = up((Z["lake"] | Z["sea"]).astype(np.float32), 1)
h = np.where(wat > 0.5, np.minimum(h, 0), np.maximum(h, 0.05))


def slope(h, s=0):
    g = nd.gaussian_filter(h, s) if s else h
    gy, gx = np.gradient(g, d)
    return np.sqrt(gx**2 + gy**2)


sm = lambda x, a, b: (lambda q: q * q * (3 - 2 * q))(np.clip((x - a) / (b - a), 0, 1))
s0 = slope(h, 3)
st = sm(s0, 0.75, 1.35)
# the crest breaks into teeth, the flanks into ribs
n = [
    noise2((H, W), c, S + i, o, ridged=r)
    for i, (c, o, r) in enumerate(((60, 6, False), (28, 5, True), (90, 5, False), (12, 4, True), (150, 3, False)))
]
tee = 1 + 1.5 * sm(h, 210, 330)
h += st * (6.0 * tee * n[0] + 5.5 * tee * (n[1] - 0.3) + 2.2 * tee * (n[3] - 0.3)) + (1 - st) * (1.1 * n[0]) * sm(
    h, 2, 20
)
h = np.where(wat > 0.5, np.minimum(h, 0), h)
# at the gate the ridge is a wall: rock has fallen away on both sides down to a ledge
yc = nd.gaussian_filter1d(ys[np.clip(h[600:860].argmax(0), 0, 259) + 600].astype(np.float32), 12)[None, :]
top = nd.gaussian_filter1d(h[600:860].max(0), 6)[None, :]
wx = np.exp(-((X / 135) ** 4))
dy_ = np.abs(Y - yc - 2.5 * n[0]) - 7
wall = top - np.maximum(dy_, 0) * (5.2 + 0.9 * n[1]) + 2 * n[0]
floor = (
    np.where(Y < yc, 172 - 0.30 * np.maximum(dy_ - 30, 0), 186 - 0.40 * np.maximum(dy_ - 30, 0)) + 3.0 * n[0] + 2 * n[3]
)
cut = np.maximum(np.minimum(h, wall), np.minimum(h, floor))
h = h * (1 - wx) + cut * wx


# layers: hard bands stand as walls, soft ones as ledges; they dip a little to the left and carry the snow
def layers(h, period, amt, tilt, wob):
    q = (h + tilt[0] * X + tilt[1] * Y + wob) / period
    f = q - np.floor(q)
    k = np.floor(q).astype(int)
    w = np.random.default_rng(S + int(period * 10)).uniform(0.30, 0.75, 4096)[k % 4096]
    r = np.where(f < w, f / w * 0.22, 0.22 + (f - w) / (1 - w) * 0.78)
    return h + (r - f) * period * amt


wob = 9 * n[2] + 4 * n[0]
am = sm(slope(h, 2), 0.8, 1.6)
h = layers(h, 26, 0.62 * am, (0.16, -0.07), wob)
h = layers(h, 7.3, 0.55 * am, (0.16, -0.07), wob)
print("layers", round(time.time() - t, 1), flush=True)
hard = np.clip(1.0 - 0.55 * am + 0.25 * n[4], 0.2, 1.5).astype(np.float32)
h = h.astype(np.float32)
b0 = h.copy()
drops(h, hard, 2600000, 5, 5.0, 0.28, 0.22, 0.10, 0.012, 5.5, 90, 2)
h = np.clip(h, b0 - 9, b0 + 5)
print("rain", round(time.time() - t, 1), flush=True)
h = slump(h.astype(np.float32), (1.05 + 2.6 * am).astype(np.float32), d, 14, 0.12)
h = np.where(wat > 0.5, np.minimum(h, 0), h)
# the shore: dry ground rises out of the water at once, no marsh
land = nd.distance_transform_edt(wat <= 0.5) * d
h = np.where(wat > 0.5, h, np.maximum(h, np.minimum(0.25 + land * 0.055, 2.6) + 0.35 * np.abs(n[3])))
# under water it goes down gently
dist = nd.distance_transform_edt(wat > 0.5) * d
h = np.where(wat > 0.5, -np.minimum(dist * 0.22, 30) - 0.05, np.maximum(h, 0.02))
h = nd.gaussian_filter(h, 0.45)
# where water gathers, where snow stays, where soil lies
s1 = slope(h, 0.8)
s4 = slope(h, 4)
lap = nd.gaussian_filter(h, 5) - h
lap2 = nd.gaussian_filter(h, 14) - h
sn = 205 + 26 * n[2] + 14 * n[0]
snow = sm(h, sn - 35, sn + 70) * sm(-s1, -1.25, -0.72) + 0.85 * sm(lap2, 1.5, 6) * sm(h, 120, 210) * sm(-s1, -1.3, -0.8)
snow = np.clip(nd.gaussian_filter(snow, 0.7), 0, 1)
soil = sm(-s1, -1.05, -0.62) * (1 - snow)
wet = sm(lap, 0.25, 1.6)
print(
    "wall at z 222: y",
    [
        (int(xs[i]), [float(ys[q]) for q in (np.where(h[600:900, i] > 224)[0][[0, -1]] + 600)])
        for i in range(780, 821, 10)
    ],
)
np.savez(
    f"{OUT}/m2.npz",
    h=h.astype(np.float32),
    snow=snow.astype(np.float32),
    soil=soil.astype(np.float32),
    wet=wet.astype(np.float32),
    xs=xs,
    ys=ys,
    water=wat > 0.5,
)
i0 = int(np.argmin(np.abs(xs)))
at = lambda y: float(h[int(np.argmin(np.abs(ys - y))), i0])
print("profile", [(y, round(at(y))) for y in range(-760, 340, 40)], "top", h.max())
V = [
    ((0, -1035, 3), 0, 10, 56),
    ((0, -820, 3), 0, 13, 66),
    ((0, -600, 14 + at(-600)), 0, 14, 75),
    ((0, -300, 20 + at(-300)), 0, 20, 75),
    ((0, 80, 270), 0, -8, 75),
    ((-150, 330, 330), 150, -6, 75),
    ((250, 500, 200), 205, 0, 75),
    ((0, 800, 20), 180, 16, 60),
]
sheet(h, xs[0], ys[0], d, V, f"{OUT}/v2.jpg", far=2600.0)
from PIL import Image

q = shade(h, d)
c = (
    np.stack([q, q, q], -1)
    * (np.array([0.62, 0.58, 0.52]) * (1 - soil[..., None]) + np.array([0.42, 0.46, 0.30]) * soil[..., None])
    * 1.5
)
c = c * (1 - snow[..., None]) + (q[..., None] * 0.6 + 0.45) * snow[..., None]
c[wat > 0.5] = (0.1, 0.18, 0.28)
Image.fromarray((np.clip(c[::-1], 0, 1) * 255).astype(np.uint8)).save(f"{OUT}/m2.jpg", quality=88)
print("all", round(time.time() - t, 1))
