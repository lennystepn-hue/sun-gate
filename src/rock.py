# rock.py: rock from distance fields: overhangs, broken edges, a great arch. fine where the camera comes close, coarse far away. writes world.npz
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from terrain import *
from skimage.measure import marching_cubes
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from multiprocessing import Pool

Z = dict(np.load(f"{OUT}/m2.npz"))
h, xs, ys = Z["h"], Z["xs"], Z["ys"]
d = 2.0
H, W = h.shape
PT = np.load(f"{OUT}/path.npz")["p"]
ce, se = math.cos(SUN_EL), math.sin(SUN_EL)
lat = [
    nd.spline_filter(
        np.random.default_rng(100 + i).standard_normal((48, 48, 48)).astype(np.float32), order=3, mode="grid-wrap"
    ).astype(np.float32)
    for i in range(3)
]


def n3(p, cell, k=0):
    return (
        nd.map_coordinates(
            lat[k % 3],
            [p[:, 0] / cell + 7.3 * k, p[:, 1] / cell + 3.1 * k, p[:, 2] / cell + 5.7 * k],
            order=1,
            mode="grid-wrap",
            prefilter=False,
        ).astype(np.float32)
        * 1.25
    )


PK = np.random.default_rng(77)
NC = 14000
CP, CO, CG = (
    PK.random((NC, 3)).astype(np.float32),
    PK.uniform(-1, 1, NC).astype(np.float32),
    PK.normal(size=(NC, 3)).astype(np.float32),
)
CG /= np.linalg.norm(CG, axis=1)[:, None]
# rock breaks along three directions: the old layers, and two sets of upright joints
E3 = np.array([0.20, -0.12, 0.97])
E3 /= np.linalg.norm(E3)
E1 = np.cross([math.sin(0.55), math.cos(0.55), 0], E3)
E1 /= np.linalg.norm(E1)
E2 = np.cross(E3, E1)
JF = np.stack([E1, E2, E3], 1).astype(np.float32)
_k = np.random.default_rng(5).choice(3, NC, p=[0.42, 0.38, 0.20])
_s = np.random.default_rng(6).choice([-1, 1], NC)
CG = (np.eye(3, dtype=np.float32)[_k] * _s[:, None] + 0.16 * CG).astype(np.float32)
CT = cKDTree(CP, boxsize=1.0)
CN = NC ** (1 / 3)


def blocks(p, size, tall=1.0, k=0, tilt=0.80):
    """broken rock: every block has its own height and its own tilt, with an edge where it meets the next"""
    q = (p @ JF) * np.array([0.82, 1.0, 1.25 / tall], np.float32) + size * 0.10 * np.stack(
        [n3(p, size * 2.2, k), n3(p, size * 2.2, k + 1), n3(p, size * 2.2, k + 2)], 1
    )
    q = q / (size * CN) + 0.137 * k
    q = q - np.floor(q)
    i = CT.query(np.minimum(q, 0.999999), p=np.inf, workers=1)[1]
    v = q - CP[i]
    v = v - np.round(v)
    return (0.62 * CO[i] + tilt * CN * (v * CG[i]).sum(1)).astype(np.float32)


def rough(p, st, c):
    """how far the rock stands out; c = how fine the mesh is there"""
    a = 2.5 * blocks(p, 19, 1.9, 0) + 1.35 * blocks(p, 8.5, 1.5, 2) + 1.2 * n3(p, 30, 0)
    if c < 1.6:
        a = a + 0.60 * blocks(p, 3.7, 1.2, 4)
    if c < 0.9:
        a = a + 0.24 * blocks(p, 1.6, 0.8, 5) + 0.05 * n3(p, 0.9, 5)
    a = np.clip(a, -3.2, 4.2)
    return st * a + (1 - st) * (0.30 * n3(p, 6.0, 2) + (0.12 * n3(p, 1.6, 6) if c < 1.6 else 0))


at = lambda a, x, y, o=1: nd.map_coordinates(a, [(y - ys[0]) / d, (x - xs[0]) / d], order=o, mode="nearest").astype(
    np.float32
)
hs = nd.gaussian_filter(h, 1.5)
gy, gx = np.gradient(hs, d)
sl = np.sqrt(gx**2 + gy**2)
nl = 1 / np.sqrt(sl**2 + 1)
steep = np.clip((sl - 0.62) / 0.6, 0, 1)
dry = np.clip(h / 2.0, 0, 1)
# the arch, seen along the light: a leaning window with a broken roof and a floor of rubble
AN = np.arange(360) / 360 * 2 * np.pi
_r = np.random.default_rng(12)
_w = sum(_r.normal(0, 1) / k**0.9 * np.cos(k * AN + _r.uniform(0, 6)) for k in range(2, 17))
_b = np.sin(AN)
_x = np.cos(AN)
RIM = 1 / ((np.abs(_x) / 31) ** 2.3 + (np.where(_b > 0, _b / 56, -_b / 27)) ** 2.3) ** (1 / 2.3)
RIM = RIM * (1 + 0.085 * _w)
RIM = np.roll(RIM, -9)
AX = 224.0


def tunnel(p):
    s = p[:, 1] * ce + (p[:, 2] - AX) * se
    b = -p[:, 1] * se + (p[:, 2] - AX) * ce
    x = p[:, 0] - 0.10 * b
    r = np.sqrt(x * x + b * b)
    a = (np.arctan2(b, x) / (2 * np.pi) % 1) * 360
    i = a.astype(int) % 360
    f = a - np.floor(a)
    R = RIM[i] * (1 - f) + RIM[(i + 1) % 360] * f
    R = R + 7 * np.exp(-(((s + 45) / 20) ** 2)) + 8 * np.exp(-(((s - 80) / 22) ** 2))
    return R - r, s


def slab(q):
    """one piece of the world as a distance field, turned into a mesh"""
    x0, x1, y0, y1, c, B = q
    X, Y = np.meshgrid(
        np.arange(x0, x1 + c * 0.5, c, np.float32), np.arange(y0, y1 + c * 0.5, c, np.float32), indexing="ij"
    )
    sh = X.shape
    hb, nb, sb, db = (at(a, X.ravel(), Y.ravel()).reshape(sh) for a in (h, nl, steep, dry))
    z0, z1 = max(float((hb - 5.5 / nb).min()) - 2, -5.0), float((hb + 6.5 / nb).max()) + 2
    arch = x1 > -75 and x0 < 75 and y1 > -110 and y0 < 160
    z0 = min(z0, 158.0) if arch else z0
    z0 = math.floor(z0 / c) * c
    zz = (z0 + np.arange(int((z1 - z0) / c) + 1) * c).astype(np.float32)
    F = np.empty((*sh, len(zz)), np.float32)
    e = np.minimum(np.minimum(X - B[0], B[1] - X), np.minimum(Y - B[2], B[3] - Y))
    fe = np.clip(e / 7, 0, 1)
    for k, z in enumerate(zz):
        f = (z - hb) * nb
        w = np.abs(f) < 8.5
        if w.any():
            p = np.stack([X[w], Y[w], np.full(int(w.sum()), z)], 1).astype(np.float32)
            f = f.copy()
            f[w] -= rough(p, sb[w], c) * db[w] * fe[w]
        if arch:
            p = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1).astype(np.float32)
            t, s = tunnel(p)
            w = (np.abs(t) < 9) & (f.ravel() < 3)
            if w.any():
                t[w] += np.clip(
                    2.6 * blocks(p[w], 15, 1.2, 1)
                    + 1.3 * blocks(p[w], 6.5, 1.0, 3)
                    + (0.50 * blocks(p[w], 2.8, 0.9, 6) + 0.16 * blocks(p[w], 1.3, 0.8, 7) if c < 0.9 else 0),
                    -4.5,
                    2.4,
                ) * np.clip(1 - (-t[w] - 1.5) / 3, 0, 1)
            f = np.maximum(f, np.where((s > -95) & (s < 150), t, -30).reshape(sh))
        F[:, :, k] = f
    if F.min() > 0 or F.max() < 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    v, f, _, _ = marching_cubes(F, 0.0, spacing=(c, c, c))
    return (v + [x0, y0, z0]).astype(np.float32), f.astype(np.int32)


def pieces(B, c, n):
    """cut a box into columns that fit in memory; neighbours share a layer of points, so the seams close"""
    x0, x1, y0, y1 = B
    nx = max(1, int(round((x1 - x0) / (n * c))))
    ny = max(1, int(round((y1 - y0) / (n * c))))
    ix = np.round(np.linspace(0, (x1 - x0) / c, nx + 1)) * c + x0
    iy = np.round(np.linspace(0, (y1 - y0) / c, ny + 1)) * c + y0
    return [(ix[i], ix[i + 1], iy[j], iy[j + 1], c, B) for i in range(nx) for j in range(ny)]


def join(P):
    V, Fc, n = [], [], 0
    for v, f in P:
        V.append(v)
        Fc.append(f + n)
        n += len(v)
    v, f = np.concatenate(V), np.concatenate(Fc)
    k = np.round(v * 50).astype(np.int64)
    u, ix, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
    v = v[ix]
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, lb = connected_components(
        coo_matrix(
            (np.ones(len(f) * 2, np.int8), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), shape=(len(v), len(v))
        ),
        directed=False,
    )
    cnt = np.bincount(lb)
    keep = cnt[lb] > 4000
    f = f[keep[f[:, 0]]]
    ix_ = np.cumsum(keep) - 1
    return v[keep], ix_[f]


O = {}
t0 = time.time()


def save(name, v, f):
    O[name + "_v"] = v.astype(np.float32)
    O[name + "_f"] = f.astype(np.int32)
    O[name + "_a"] = np.stack(
        [at(Z["snow"], v[:, 0], v[:, 1]), at(Z["soil"], v[:, 0], v[:, 1]), at(Z["wet"], v[:, 0], v[:, 1])], 1
    )
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    e = e[:, 0].astype(np.int64) * len(v) + e[:, 1]
    _, cnt = np.unique(e, return_counts=True)
    print(name, len(v), len(f), "open edges", int((cnt == 1).sum()), round(time.time() - t0), "s", flush=True)


BOX = {
    "gate": ((-150.0, 150.0, -150.0, 170.0), 0.5, 60),
    "left": ((-640.0, -150.0, -60.0, 440.0), 0.8, 60),
    "right": ((150.0, 560.0, -110.0, 400.0), 1.0, 60),
}
if __name__ == "__main__":
    J = [(n, q) for n, (B, c, k) in BOX.items() for q in pieces(B, c, k)]
    print("pieces", len(J), flush=True)
    with Pool(int(os.environ.get("NP", "16"))) as p:
        R = p.map(slab, [q for _, q in J], chunksize=1)
    for n in BOX:
        v, f = join([r for (m, _), r in zip(J, R) if m == n])
        save(n, v, f)
    v = O["gate_v"]
    q = np.clip(1 - (at(hs, v[:, 0], v[:, 1]) - v[:, 2] - 4) / 6, 0, 1)
    O["gate_a"][:, 0] *= q
    O["gate_a"][:, 1] *= q
    O["gate_a"][:, 2] = np.where(
        q < 1, 0.25 * (1 - q) + O["gate_a"][:, 2] * q, O["gate_a"][:, 2]
    )  # no snow and no grass inside the tunnel
    s = v[:, 1] * ce + (v[:, 2] - AX) * se
    b = -v[:, 1] * se + (v[:, 2] - AX) * ce
    k = (s > -45) & (s < 100) & (np.hypot(v[:, 0], b) < 90)
    inb = tunnel(v[k])[0]
    an, rr = np.arctan2(b[k], v[k, 0]), np.hypot(v[k, 0], b[k])
    ok = np.abs(inb) < 9
    O["rim"] = np.array(
        [
            np.percentile(rr[ok][np.abs((an[ok] - a + np.pi) % (2 * np.pi) - np.pi) < 0.03], 2)
            for a in np.arange(180) / 180 * 2 * np.pi
        ],
        np.float32,
    )
    print("arch from", O["rim"].min().round(1), "to", O["rim"].max().round(1), "m")
    way = PT[(PT[:, 1] > -40) & (PT[:, 1] < 100)]
    print("room for the drone", round(float(cKDTree(v).query(way)[0].min()), 1), "m")
    # the valley floor by the way in 0.4 m, the rest of the massif at 2 m, the range behind at 8 m
    X, Y = np.meshgrid(xs, ys)
    cx, cy = X[:-1, :-1] + 1, Y[:-1, :-1] + 1
    hc = h[:-1, :-1]
    m = (np.abs(cx) < 460) & (cy > -800) & (cy < 0)
    dist = np.full(cx.shape, 1e9, np.float32)
    dist[m] = cKDTree(PT[::3]).query(np.stack([cx[m], cy[m], hc[m]], 1), workers=-1)[0]
    near = dist < 95
    box = np.zeros(cx.shape, bool)
    for n, (B, c, k) in BOX.items():
        box |= (cx > B[0] + 1) & (cx < B[1] - 1) & (cy > B[2] + 1) & (cy < B[3] - 1)
    near &= ~box
    use = ~near & ~box & (hc > -7)
    nz = np.stack([-gx, -gy, np.ones_like(gx)], -1) * nl[..., None]

    def surf(x, y, c, fade=1.0):
        p = np.stack([x, y, at(h, x, y)], 1).astype(np.float32)
        n = np.stack([at(nz[..., i], x, y) for i in range(3)], 1)
        n /= np.linalg.norm(n, axis=1)[:, None]
        return (
            p
            + n
            * (
                rough(p, at(steep, x, y), 2.0) * at(dry, x, y)
                + (
                    0
                    if c > 1.6
                    else fade * at(dry, x, y) * (rough(p, at(steep, x, y), c) - rough(p, at(steep, x, y), 2.0))
                )
            )[:, None]
        )

    i, j = np.nonzero(use)
    a = i * W + j
    f = np.stack([a, a + 1, a + W + 1, a, a + W + 1, a + W], 1).reshape(-1, 3)
    u, inv = np.unique(f, return_inverse=True)
    save("mid", surf(X.ravel()[u], Y.ravel()[u], 2.0), inv.reshape(-1, 3))
    n = 5
    i, j = np.nonzero(near)
    NW = (W - 1) * n + 1
    a = (
        (i[:, None, None] * n + np.arange(n)[None, :, None]) * NW + j[:, None, None] * n + np.arange(n)[None, None, :]
    ).ravel()
    f = np.stack([a, a + 1, a + NW + 1, a, a + NW + 1, a + NW], 1).reshape(-1, 3)
    u, inv = np.unique(f, return_inverse=True)
    x, y = xs[0] + (u % NW) * d / n, ys[0] + (u // NW) * d / n
    fd = np.zeros((H, W), np.float32)
    fd[:-1, :-1] = nd.distance_transform_edt(near)
    save("near", surf(x, y, 0.4, np.clip((at(fd, x - 1, y - 1) - 1.2) / 4, 0, 1)), inv.reshape(-1, 3))
    Q = np.load(f"{OUT}/m8.npz")
    h8, x8, y8 = Q["h"].copy(), Q["xs"], Q["ys"]
    wat = Q["lake"] | Q["sea"]
    h8 = np.where(wat, -np.minimum(nd.distance_transform_edt(wat) * 1.76, 30), h8)
    s8 = np.hypot(*np.gradient(h8, 8.0))
    r8 = noise2(h8.shape, 9, 61, 4)
    h8 = h8 + np.clip((s8 - 0.5) / 0.6, 0, 1) * 7 * r8 * (h8 > 1)
    X8, Y8 = np.meshgrid(x8, y8)
    H8, W8 = h8.shape
    ins = (
        (X8[:-1, :-1] >= xs[0] + 4)
        & (X8[:-1, :-1] < xs[-1] - 10)
        & (Y8[:-1, :-1] >= ys[0] + 4)
        & (Y8[:-1, :-1] < ys[-1] - 10)
    )
    i, j = np.nonzero(~ins & (h8[:-1, :-1] > -8))
    a = i * W8 + j
    f = np.stack([a, a + 1, a + W8 + 1, a, a + W8 + 1, a + W8], 1).reshape(-1, 3)
    u, inv = np.unique(f, return_inverse=True)
    zz = h8.ravel()[u]
    s_ = s8.ravel()[u]
    O["far_v"] = np.stack([X8.ravel()[u], Y8.ravel()[u], zz], 1).astype(np.float32)
    O["far_f"] = inv.reshape(-1, 3).astype(np.int32)
    sn = np.clip((zz - 190 - 25 * r8.ravel()[u]) / 90, 0, 1) * np.clip((1.15 - s_) / 0.4, 0, 1)
    O["far_a"] = np.stack([sn, np.clip((1.0 - s_) / 0.4, 0, 1) * (1 - sn), 0 * sn], 1).astype(np.float32)
    np.savez(f"{OUT}/world.npz", **O)
    print("all", round(time.time() - t0), "s")
