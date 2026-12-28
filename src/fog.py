# fog.py: mist, clouds and air. for each picture every line of sight is walked with torch, and what it gathers is kept in 48 layers of depth
# python fog.py <pictures, comma> <folder>: writes <folder>/fog_0000.exr (light rgb, what still gets through a) and shade_0000.exr (sun left at three heights)
import numpy as np, math, os, sys, time, struct, torch, torch.nn.functional as F
from scipy import ndimage as nd
from scipy.spatial import cKDTree

OUT = os.environ.get("OUT", "out")
SUN_EL = math.radians(12.0)
TN, CS, SN = math.tan(SUN_EL), math.cos(SUN_EL), math.sin(SUN_EL)
AX = 224.0
dev = "cuda"
W, H, NS, NX = int(os.environ.get("FW", "1080")), int(os.environ.get("FW", "1080")) * 5 // 4, 48, 8
D0, DM = 3.0, 30000.0
SUB = int(os.environ.get("SUB", "20"))
FPS = 24


def exr(name, a):
    """a plain half float picture (h, w, 4), first row on top"""
    a = a.astype(np.float16)
    h, w = a.shape[:2]
    st = lambda n, t, d: n.encode() + b"\0" + t.encode() + b"\0" + struct.pack("<i", len(d)) + d
    ch = b"".join(c.encode() + b"\0" + struct.pack("<iBBBBii", 1, 0, 0, 0, 0, 1, 1) for c in "ABGR") + b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    hd = (
        struct.pack("<ii", 20000630, 2)
        + st("channels", "chlist", ch)
        + st("compression", "compression", b"\0")
        + st("dataWindow", "box2i", box)
        + st("displayWindow", "box2i", box)
        + st("lineOrder", "lineOrder", b"\0")
        + st("pixelAspectRatio", "float", struct.pack("<f", 1))
        + st("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0))
        + st("screenWindowWidth", "float", struct.pack("<f", 1))
        + b"\0"
    )
    n = w * 8
    off = len(hd) + 8 * h
    row = np.empty((h, 8 + n), np.uint8)
    row[:, :4] = np.arange(h, dtype="<i4").view(np.uint8).reshape(h, 4)
    row[:, 4:8] = np.frombuffer(struct.pack("<i", n), np.uint8)
    row[:, 8:] = np.ascontiguousarray(a[:, :, [3, 2, 1, 0]].transpose(0, 2, 1)).view(np.uint8).reshape(h, n)
    with open(name + ".part", "wb") as f:
        f.write(hd)
        f.write((off + np.arange(h, dtype="<u8") * (8 + n)).astype("<u8").tobytes())
        f.write(row.tobytes())
    os.replace(name + ".part", name)


T = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)
cl = lambda x, a=0.0, b=1.0: torch.clamp(x, a, b)


def fbm(shape, beta, seed, lo=1.0):
    k = np.meshgrid(*[np.fft.fftfreq(n) * n for n in shape], indexing="ij")
    q = np.sqrt(sum(x**2 for x in k))
    q.flat[0] = 1
    a = q ** (-beta / 2)
    a[q < lo] *= 0.4
    a.flat[0] = 0
    v = np.fft.ifftn(np.fft.fftn(np.random.default_rng(seed).standard_normal(shape)) * a).real
    return ((v - v.mean()) / v.std()).astype(np.float32)


def worley(n, m, seed):
    r = np.random.default_rng(seed)
    g = (np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3) + r.random((m**3, 3))) / m
    q = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) / n
    return (
        (1 - np.clip(cKDTree(g % 1.0, boxsize=1.0).query(q, workers=-1)[0] * m, 0, 1) ** 2)
        .reshape(n, n, n)
        .astype(np.float32)
    )


norm = lambda v: (v - v.mean()) / v.std()


class Air:
    def __init__(s):
        Z = np.load(f"{OUT}/m2.npz")
        Q = np.load(f"{OUT}/m8.npz")
        s.P = np.load(f"{OUT}/{os.environ.get('PTH', 'path3')}.npz")
        k = np.load(f"{OUT}/sky.npz")
        s.E = T(k["sun"])
        sky = k["sky"]
        h_ = sky.shape[0]
        el = (np.arange(h_) + 0.5) / h_ * math.pi - math.pi / 2
        u = el > 0
        s.amb = T((sky[u] * np.cos(el[u])[:, None, None]).sum((0, 1)) / (np.cos(el[u]).sum() * sky.shape[1]))
        # the ground on a 4 m grid, further out to sea than the fine one; and how high the shadow of all that stands towards the sun reaches
        s.x0, s.y0, s.d = -1600.0, -1500.0, 4.0
        X, Y = np.meshgrid(np.arange(-1600, 1600, 4.0), np.arange(-1500, 3000, 4.0))
        h = nd.map_coordinates(Q["h"], [(Y - Q["ys"][0]) / 8, (X - Q["xs"][0]) / 8], order=1, mode="nearest")
        a = np.maximum(Z["h"], 0)[::2, ::2]
        h[: a.shape[0], : a.shape[1]] = a
        h = np.maximum(h, 0)
        ny, nx = h.shape
        cum = lambda q: np.maximum.accumulate((q - Y * TN)[::-1], 0)[::-1]
        m = h.copy()
        m[(np.abs(X) < 44) & (Y > -60) & (Y < 112)] = -9
        s.ny, s.nx = ny, nx
        crest = np.argmax(np.where(np.abs(Y) < 160, h, -1), 0) * 4.0 - 1500
        crest = nd.gaussian_filter1d(crest, 6)
        sea = np.clip((Y - crest[None, :] - 14) / 60, 0, 1)
        lk = nd.map_coordinates(
            nd.gaussian_filter(Q["lake"].astype(np.float32), 3),
            [(Y - Q["ys"][0]) / 8, (X - Q["xs"][0]) / 8],
            order=1,
            mode="nearest",
        )
        s.G = T(np.stack([h, cum(h), cum(m), sea, lk]))[None]
        s.rim = T(np.load(f"{OUT}/world.npz")["rim"])
        s.lo = T(np.stack([fbm((512, 512), 4.6, 40 + i, l) for i, l in enumerate((4, 9, 18, 2))]))[None]
        s.lo = F.pad(s.lo, (1, 1, 1, 1), mode="circular")  # slow swells, 2.6 km wide, repeating
        g_ = lambda v, q: norm(nd.gaussian_filter(v, q, mode="wrap"))
        A = fbm((128,) * 3, 4.4, 1)
        B = g_(worley(128, 5, 2) * 0.62 + worley(128, 11, 3) * 0.38, 1.6)
        Cc = g_(0.40 * fbm((128,) * 3, 4.2, 4) + 0.70 * norm(worley(128, 7, 5)) + 0.34 * norm(worley(128, 14, 6)), 1.4)
        s.pad = [F.pad(T(n)[None, None], (1,) * 6, mode="circular") for n in (A, B, Cc)]

    def tx(s, k, p, size, off=(0, 0, 0)):
        q = torch.stack([p[:, 2] / size + off[2], p[:, 1] / size + off[1], p[:, 0] / size + off[0]], 1)
        q = q - torch.floor(q)
        return F.grid_sample(s.pad[k], ((q * 128 + 1) / 65 - 1).view(1, 1, 1, -1, 3), align_corners=False).view(-1)

    def low(s, x, y):
        q = torch.stack([x / 2600.0, y / 2600.0], -1)
        q = q - torch.floor(q)
        return F.grid_sample(s.lo, ((q * 512 + 1) / 257 - 1).view(1, 1, -1, 2), align_corners=False).view(4, -1)

    def two(s, x, y):
        u = ((x - s.x0) / s.d + 0.5) / s.nx * 2 - 1
        v = ((y - s.y0) / s.d + 0.5) / s.ny * 2 - 1
        g = F.grid_sample(
            s.G, torch.stack([u, v], -1).view(1, 1, -1, 2), align_corners=False, padding_mode="border"
        ).view(5, -1)
        o = (u.abs() > 1) | (v.abs() > 1)
        return torch.stack(
            [
                torch.where(o, 0 * u, g[0]),
                torch.where(o, -1e4 + 0 * u, g[1]),
                torch.where(o, -1e4 + 0 * u, g[2]),
                torch.where(o, (y > 260).float(), g[3]),
                torch.where(o, 0 * u, g[4]),
            ]
        )

    def cloud(s, p, t, lod, sea):
        """the sea of cloud: rounded heads with valleys between them, frayed where they end"""
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        n = s.low(x + t * 2.2, y + t * 0.8)
        top = 124 + 30 * n[0] + 13 * n[1] + 12 * n[3]
        bot = 22 + 9 * n[1] + 6 * n[2]
        out = cl((y - 620) / 500)
        gap = (
            torch.exp(-(((x + 226) / 290) ** 4))
            * cl((y - (690.0 - 90.0 * min(1.0, max(0.0, (t - 30.0) / 4.0)))) / 260)
            * cl((5600 - y) / 2500)
        )
        cov = 0.88 - 0.27 * out * cl((3200 - y) / 1200) + 0.09 * n[0] + 0.05 * n[2] - 0.95 * gap
        pr = cl((z - bot) / 42) * cl((top - z) / 58) ** 0.5
        w = t * 2.2
        ff = cl(1.6 - lod / 60)
        if float(ff.max()) > 0:
            q = p + (5.0 * ff)[:, None] * torch.stack(
                [
                    s.tx(0, p, 230.0, (w / 230, 0, 0.3)),
                    s.tx(0, p, 230.0, (0.37, 0.11, 0.7)),
                    0.55 * s.tx(0, p, 230.0, (0.71, 0.53, 0.2)),
                ],
                1,
            )
            q = q + (1.3 * ff)[:, None] * torch.stack(
                [
                    s.tx(0, q, 61.0, (w / 61, 0.2, 0.3)),
                    s.tx(0, q, 61.0, (0.37, 0.61, 0.7)),
                    0.6 * s.tx(0, q, 61.0, (0.71, 0.53, 0.9)),
                ],
                1,
            )
        else:
            q = p
        v = 0.5 + 0.14 * s.tx(0, p, 620.0, (w / 620, 0, 0)) + 0.31 * s.tx(1, q, 360.0, (w / 360, 0, 0.1))
        v = cl((v * (0.33 + 0.67 * pr) - (1 - cov)) / cl(cov, 0.1, 1)) * cl(pr * 3)
        e = 0.0
        for k, size, amp in ((2, 131.0, 0.062), (2, 47.0, 0.032), (2, 17.0, 0.017), (2, 6.1, 0.009)):
            f = cl(1.7 - lod * 5.5 / size)
            if float(f.max()) > 0:
                e = e + f * amp * s.tx(k, q, size, ((w * 1.2) / size, 0.3 * size, -t * 0.4 / size))
        v = v - (e + 0.10) * cl(1.30 - v * 1.5)
        veil = (
            cl(s.tx(2, q * T([0.42, 1, 2.6]), 88.0, (w / 88, 0, 0.4)) * 0.5 - 0.28)
            * torch.exp(-(((z - top + 6) / 13) ** 2))
            * 0.10
        )
        return cl(v * 2.3) * sea * 0.095

    def mist(s, p, t, G):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        g, sea, lk = G[0], G[3], G[4]
        land = 1 - sea
        e = z - g
        k3 = T([1, 1, 2.2])
        a = s.tx(2, p * k3, 92.0, (t * 0.9 / 92, -t * 0.5 / 92, 0))
        b = s.tx(0, p * T([1, 1, 1.6]), 260.0, (t * 1.3 / 260, 0, 0))
        c = s.tx(2, p * k3, 31.0, (t * 1.1 / 31, 0, 0.2))
        n = s.low(x * 3, y * 3)
        lo = (
            lk * torch.exp(-cl(z, 0, 1e4) / 3.4) * cl(0.35 + 0.7 * a + 0.3 * c + 0.5 * n[2], 0, 3) * 0.0050
        )  # on the lake, thin and torn
        va = (
            land
            * (1 - lk)
            * torch.exp(-cl(e - 6, 0, 1e4) / 20)
            * cl(b * 0.75 + 0.32 * a + 0.22 * c + 0.15 * n[1] - 0.12, 0, 2)
            * 0.0080
            * cl((190 - z) / 90)
        )  # between the trees
        ca = (
            land
            * torch.exp(-(((e - 34) / 26) ** 2))
            * cl((z - 95) / 40)
            * cl(b + 0.4 * a - 0.6, 0, 2)
            * 0.0026
            * (1 - torch.exp(-((x / 90) ** 2)))
        )
        se = sea * torch.exp(-cl(z, 0, 1e4) / 5.0) * cl(0.3 + a + 0.4 * c, 0, 3) * 0.0012 * cl((y - 300) / 200)
        return (lo + va + ca + se) * cl((e + 6) / 5)

    def haze(s, p, sea):
        z = cl(p[:, 2], 0, 1e5)
        return 1.4e-5 * torch.exp(-z / 2200) + torch.exp(-z / 280) * ((1 - sea) * 4.5e-5 + sea * 7.5e-5)

    def edge(s, p):
        """how far inside the arch a line towards the sun passes, in metres"""
        x = p[:, 0]
        b = (p[:, 2] - p[:, 1] * TN - AX) * CS
        a = torch.atan2(b, x) / (2 * math.pi)
        a = (a - torch.floor(a)) * 180
        i = a.long() % 180
        f = a - torch.floor(a)
        return s.rim[i] * (1 - f) + s.rim[(i + 1) % 180] * f - torch.sqrt(x * x + b * b)

    def sun(s, p, G, e):
        q = p[:, 2] - p[:, 1] * TN
        v = cl((q - G[1]) / 5 + 0.5)
        far = cl(-p[:, 1] / 1035, 0.03, 1.1) * 9.6 + 0.5
        ho = cl(e / far + 0.5) * cl((q - G[2]) / 5 + 0.5) * (p[:, 1] < 112)
        return torch.maximum(v, ho * (0.34 + 0.66 * cl((p[:, 1] + 70) / 60)))

    def frame(s, f):
        t0 = time.time()
        t = f / FPS
        r = f + 1
        C = T(s.P["p"][r])
        s.dark(t, C)
        Fw, Ri, Up = T(s.P["f"][r]), T(s.P["r"][r]), T(s.P["u"][r])
        th = math.tan(math.radians(float(s.P["fov"][r])) / 2)
        jj, ii = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
        u = ((ii + 0.5) / W * 2 - 1) * th * W / H
        v = (1 - (jj + 0.5) / H * 2) * th
        D = (Fw + u[..., None] * Ri + v[..., None] * Up).view(-1, 3)
        D = D / D.norm(dim=1, keepdim=True)
        N = W * H
        ed = D0 * (torch.exp(torch.arange(NS, device=dev) / (NS - 1) * math.log(1 + DM / D0)) - 1)
        ed = [float(x) for x in ed]
        L = torch.zeros(N, 3, device=dev)
        Tr = torch.ones(N, device=dev)
        out = torch.zeros(NS, N, 4, device=dev)
        out[0, :, 3] = 1
        mu = D[:, 1] * CS + D[:, 2] * SN
        Sd = T([0, CS, SN])
        M1 = T([1, 1, -1])
        hg = lambda g, m: (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * m) ** 1.5)
        pc = torch.stack(
            [
                (0.16 * hg(0.975, mu) if k == 0 else 0 * mu)
                + (0.56 if k == 0 else 0.72) * hg(0.80 * 0.62**k, mu)
                + 0.28 * hg(-0.18 * 0.62**k, mu)
                for k in range(4)
            ]
        )
        ph = 0.12 * hg(0.965, mu) + 0.66 * hg(0.76, mu) + 0.16 * hg(0.35, mu) + 0.06 / (4 * math.pi)
        pr_ = 3 / (16 * math.pi) * (1 + mu**2)
        gen = torch.Generator(device=dev)
        gen.manual_seed(1000 + f)
        jit = torch.rand(N, device=dev, generator=gen)
        ray = T([5.8e-6, 13.5e-6, 33.1e-6]) * 0.75
        dead = torch.zeros(N, dtype=torch.bool, device=dev)
        so_, src_ = (
            torch.full((N,), 1e-7, device=dev),
            torch.zeros(N, 3, device=dev),
        )  # what the last living step met; a line that has reached the ground goes on in it
        for k in range(1, NS):
            a, b = ed[k - 1], ed[k]
            ds = (b - a) / SUB
            for q in range(SUB):
                live = torch.nonzero(~dead & (Tr > 0.003)).view(-1)
                if len(live):
                    dd = a + (q + (jit[live] + 0.618 * (q + k * SUB)) % 1) * ds
                    p = C + D[live] * dd[:, None]
                    p = torch.where(p[:, 2:3] < 0, p * M1, p)
                    G = s.two(p[:, 0], p[:, 1])
                    e = s.edge(p)
                    arch = (e > -6) & (p[:, 1] > -75) & (p[:, 1] < 130)
                    under = (p[:, 2] < G[0] - 5) & ~arch
                    hz = s.haze(p, G[3])
                    lod = ds * 0.55 + dd * 0.0036
                    mi = torch.zeros_like(hz)
                    cd = torch.zeros_like(hz)
                    od = torch.zeros_like(hz)
                    a_ = torch.nonzero((p[:, 2] < 330) & (p[:, 2] < G[0] + 170) & ~under).view(-1)
                    if len(a_):
                        mi[a_] = s.mist(p[a_], t, G[:, a_])
                    a_ = torch.nonzero((p[:, 2] < 270) & (G[3] > 0) & ~under).view(-1)
                    if len(a_):
                        cd[a_] = s.cloud(p[a_], t, lod[a_], G[3, a_])
                        od[a_] = s.depth(p[a_]) + cd[a_] * 7.0
                        n_ = []
                        if len(n_):
                            o, la, pn = 0.0, 0.0, p[n_]
                            for st in (7.0, 18.0, 40.0, 85.0, 180.0, 380.0):
                                qn = pn + Sd * (la + st) / 2
                                o = o + s.cloud(
                                    qn,
                                    t,
                                    torch.full_like(o if torch.is_tensor(o) else pn[:, 0], (st - la) * 0.7),
                                    s.two(qn[:, 0], qn[:, 1])[3],
                                ) * (st - la)
                                la = st
                            od[n_] = o
                    V = s.sun(p, G, e)
                    E = s.E * V[:, None]
                    pcl = pc[:, live]
                    cs = sum((0.56**o_) * torch.exp(-od * 0.42**o_) * pcl[o_] for o_ in range(4))
                    hf = cl((p[:, 2] - 10) / 150)
                    shine = torch.exp(-od)
                    so = hz + mi + cd
                    ab = s.amb * (0.50 + 0.50 * hf)[:, None]
                    src = (
                        E * (cd * cs + (hz + mi) * ph[live] * shine)[:, None]
                        + ab * (cd * (0.30 + 0.70 * hf) + (hz + mi) * 0.9)[:, None]
                        + ray * torch.exp(-p[:, 2] / 8000)[:, None] * (s.E * (pr_[live] * shine * V)[:, None] + s.amb)
                    )
                    ok = ~under
                    i_ = live[ok]
                    so_[i_] = so[ok]
                    src_[i_] = src[ok]
                    dead[live[under]] = True
                x_ = so_ * ds
                e_ = torch.exp(-x_)
                L = L + src_ * (Tr * torch.where(x_ > 1e-4, (1 - e_) / cl(so_, 1e-9, 9), ds + 0 * so_))[:, None]
                Tr = Tr * e_
            out[k, :, :3] = L
            out[k, :, 3] = Tr
        # far away the single steps are long: what they add is smoothed, what is near stays as it is
        k0 = next(i for i, d_ in enumerate(ed) if d_ > 2200.0)
        far_ = (out[k0 + 1 :] - out[k0 : k0 + 1]).view(-1, H, W, 4).permute(0, 3, 1, 2).reshape(-1, 1, H, W)
        g_ = torch.exp(-(torch.arange(-5, 6, device=dev).float() ** 2) / (2 * 1.9**2))
        g_ = g_ / g_.sum()
        far_ = F.conv2d(F.pad(far_, (5, 5, 0, 0), mode="replicate"), g_.view(1, 1, 1, 11))
        far_ = F.conv2d(F.pad(far_, (0, 0, 5, 5), mode="replicate"), g_.view(1, 1, 11, 1))
        out[k0 + 1 :] = out[k0 : k0 + 1] + far_.view(-1, 4, H, W).permute(0, 2, 3, 1).reshape(-1, N, 4)
        k_ = torch.exp(-(torch.arange(-2, 3, device=dev).float() ** 2) / (2 * 0.62**2))
        k_ = k_ / k_.sum()
        z_ = out.view(NS, H, W, 4).permute(0, 3, 1, 2).reshape(-1, 1, H, W)
        z_ = F.conv2d(F.pad(z_, (2, 2, 0, 0), mode="replicate"), k_.view(1, 1, 1, 5))
        z_ = F.conv2d(F.pad(z_, (0, 0, 2, 2), mode="replicate"), k_.view(1, 1, 5, 1))
        o = z_.view(NS, 4, H, W).permute(0, 2, 3, 1)
        o = o.reshape(NS // NX, NX, H, W, 4).permute(0, 2, 1, 3, 4).reshape(NS // NX * H, NX * W, 4)
        o = torch.cat([o[..., :3], cl((o[..., 3:] - 0.012) / 0.988)], -1)
        return cl(o, 0, 60000).half().cpu().numpy(), s.shells(t), time.time() - t0

    def dark(s, t, C):
        s.vol = []
        for ext, st in (
            (2400.0, (8.0, 22.0, 50.0, 100.0, 190.0, 340.0, 600.0)),
            (24000.0, (60.0, 160.0, 340.0, 700.0, 1300.0)),
        ):
            n, m = 240, 34
            h_ = ext / n
            ox, oy = round(float(C[0]) / h_) * h_ - ext / 2, round(float(C[1]) / h_) * h_ - ext / 2 + ext * 0.15
            a = (torch.arange(n, device=dev) + 0.5) * h_
            zz = torch.arange(m, device=dev) * 8.0
            Z_, Y_, X_ = torch.meshgrid(zz, a + oy, a + ox, indexing="ij")
            p = torch.stack([X_, Y_, Z_], -1).view(-1, 3)
            od = torch.zeros(len(p), device=dev)
            la = 0.0
            for d_ in st:
                q = p + T([0, CS, SN]) * (la + d_) / 2
                k = torch.nonzero(q[:, 2] < 262).view(-1)
                q = q[k]
                od[k] += s.cloud(
                    q, t, torch.full_like(q[:, 0], max((d_ - la) * 0.8, h_ * 0.7)), s.two(q[:, 0], q[:, 1])[3]
                ) * (d_ - la)
                la = d_
            s.vol.append((od.view(1, 1, m, n, n), ox, oy, ext, m * 8.0))

    def depth(s, p):
        o = 0
        keep = torch.ones_like(p[:, 0])
        for v, ox, oy, ext, zt in s.vol:
            g = torch.stack(
                [(p[:, 0] - ox) / ext * 2 - 1, (p[:, 1] - oy) / ext * 2 - 1, (p[:, 2] / zt + 0.5 / 34) * 2 - 1], -1
            )
            ins = ((g[:, 0].abs() < 0.985) & (g[:, 1].abs() < 0.985)).float() if ext < 9000 else keep
            o = o + keep * ins * F.grid_sample(
                v, g.view(1, 1, 1, -1, 3), align_corners=False, padding_mode="border"
            ).view(-1)
            keep = keep * (1 - ins)
        return o

    def shells(s, t):
        """how much sun is left after three layers of cloud, for the sea and the cliffs below"""
        n = 800
        g = (torch.arange(n, device=dev) + 0.5) / n
        Y, X = torch.meshgrid(g * 3200 - 100, g * 3200 - 1600, indexing="ij")
        o = []
        Sd = T([0, 1 / TN, 1.0])
        for a, b in ((12.0, 60.0), (60.0, 110.0), (110.0, 220.0)):
            od = 0
            K = 16
            for i in range(K):
                z = a + (b - a) * (i + 0.5) / K
                p = torch.stack([X, Y, torch.full_like(X, a)], -1).view(-1, 3) + Sd * (z - a)
                od = od + s.cloud(p, t, torch.full_like(p[:, 0], 9.0), s.two(p[:, 0], p[:, 1])[3]) * (b - a) / K / SN
            o.append((0.92 * torch.exp(-od) + 0.08 * torch.exp(-od * 0.2)).view(n, n))
        o.append(torch.ones(n, n, device=dev))
        return torch.stack(o, -1).flip(0).cpu().numpy()


if __name__ == "__main__":
    fr = [int(x) for x in sys.argv[1].split(",")]
    fo = sys.argv[2]
    os.makedirs(fo, exist_ok=True)
    A = Air()
    print("note air ready", flush=True)
    with torch.no_grad():
        for f in fr:
            while len([x for x in os.listdir(fo) if x.startswith("fog_")]) > 2:
                time.sleep(0.05)
            a, sh, dt = A.frame(f)
            exr(f"{fo}/shade_{f:04d}.exr", sh)
            exr(f"{fo}/fog_{f:04d}.exr", a)
            print("note fog", f, round(dt, 2), "s", flush=True)
