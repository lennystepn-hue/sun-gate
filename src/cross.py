# cross.py <pictures> <out> [above]: every picture in which the glass is in the water, or still wet from it. waves, light in the water, bubbles, the line of the water on the glass, the film that runs off
# above = folder with the pictures of the world above (Blender), taken from the same places
import numpy as np, math, os, sys, time, torch, torch.nn.functional as F
from scipy import ndimage as nd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import near

OUT = os.environ.get("OUT", "out")
dev = "cuda"
W, H = 1080, 1350
EL = math.radians(12.0)
CS, SN = math.cos(EL), math.sin(EL)
ETA = 1.333
SW = (0.0, CS / ETA, math.sqrt(1 - (CS / ETA) ** 2))
T = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)
P = dict(np.load(f"{OUT}/{os.environ.get('PTH', 'path3')}.npz"))
K = np.load(f"{OUT}/sky.npz")
E = T(K["sun"])
SKY = T(K["sky"]).permute(2, 0, 1)[None]
N_ = 1080
PORT = near.PORT
C = T([0.42, 0.150, 0.098])
B = T([0.024, 0.036, 0.050])
AMB = T([3.6, 8.0, 14.5])
SD, SWT = T([0, CS, SN]), T(SW)
hg = lambda g, m: (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * m) ** 1.5)
sm = lambda x: x * x * (3 - 2 * x)
cl = lambda x: min(1.0, max(0.0, x))
REF = [P["p"][1].copy(), P["p"][N_] + (P["p"][N_] - P["p"][N_ - 1])]
ref = lambda f: np.r_[REF[int(f > 500)][:2], 0]


def ten(s):
    return dict(
        a=torch.as_tensor(s["a"], dtype=torch.complex64, device=dev),
        om=T(s["om"]),
        kx=T(s["kx"]),
        ky=T(s["ky"]),
        q=T(s["q"]),
        L=s["L"],
        s=s["s"],
    )


def spectrum(N, L, wind, sd):
    r = np.random.default_rng(sd)
    k = np.fft.fftfreq(N, L / N) * 2 * np.pi
    kx, ky = np.meshgrid(k, k)
    q = np.hypot(kx, ky)
    q[0, 0] = 1e-6
    al = (kx * 0.45 - ky * 0.89) / q
    p = np.exp(-1 / (q * wind**2 / 9.81) ** 2) / q**4 * (0.25 + al**2) * np.exp(-((q * L / N * 0.55) ** 2))
    a = (r.standard_normal((N, N)) + 1j * r.standard_normal((N, N))) * np.sqrt(p)
    a[0, 0] = 0
    return ten(dict(a=a, om=np.sqrt(9.81 * q), kx=kx, ky=ky, q=q, L=L, s=1 / np.fft.ifft2(a).real.std()))


SP = [(spectrum(512, 47.0, 2.6, 5), 0.030), (spectrum(512, 11.0, 1.6, 6), 0.0085)]
WV = {True: [ten(s) for s in near.LW], False: [ten(s) for s in near.SW]}
RPT = ten(near.RP)
g_ = lambda b: torch.fft.ifft2(b).real
pad = lambda q: F.pad(q[None], (1, 1, 1, 1), mode="circular")


def tile(t, x, y):
    g, L = t
    u = torch.stack([x / L, y / L], -1)
    u = u - torch.floor(u)
    n = g.shape[-1] - 2
    u = (u * n + 1) / (n + 2) * 2 - 1
    return F.grid_sample(g, u.view(1, 1, -1, 2), align_corners=False, padding_mode="reflection").view(g.shape[1], -1)


class Skin:
    """the surface at one moment. two kinds of waves: those of the deep pictures (the film closes on them), and those that Blender shows from above"""

    def __init__(s, f, sub):
        end = f > 500
        tu = (f + sub - (N_ if end else 0)) / 24
        tw = (f + sub) / 24 + 40
        s.f = f
        s.ref = ref(f)
        s.sp, s.wv = [], []
        s.ww = sm(cl((f - 14) / 16)) if not end else 1 - sm(cl((f - 1050) / 16))
        s.ws = math.sqrt(max(0, 1 - s.ww**2))
        for q, amp in SP:
            a = q["a"] * torch.exp(1j * q["om"] * tu) * q["s"] * amp
            s.sp.append(
                (
                    pad(
                        torch.stack(
                            [
                                g_(a),
                                g_(1j * q["kx"] * a),
                                g_(1j * q["ky"] * a),
                                g_(-(q["q"] ** 2) * a * torch.exp(-((q["q"] * 0.16) ** 2))),
                            ]
                        )
                    ),
                    q["L"],
                )
            )
        for q in WV[not end]:
            a = q["a"] * torch.exp(1j * q["om"] * tw) * q["s"]
            n = a.shape[0]
            L = q["L"]
            X, Y = torch.meshgrid(
                torch.arange(n, device=dev) * L / n, torch.arange(n, device=dev) * L / n, indexing="xy"
            )
            hp = 0.5 * L / n
            D = (pad(torch.stack([g_(a), g_(-1j * q["kx"] / q["q"] * a), g_(-1j * q["ky"] / q["q"] * a)])), L)
            x, y = X, Y
            at = lambda x, y: tile(D, (x + hp).reshape(-1), (y + hp).reshape(-1)).view(3, n, n)
            for _ in range(4):
                d = at(x, y)
                x, y = X - 0.72 * d[1], Y - 0.72 * d[2]
            h = at(x, y)[0]
            gx = (torch.roll(h, -1, 1) - torch.roll(h, 1, 1)) * n / (2 * L)
            gy = (torch.roll(h, -1, 0) - torch.roll(h, 1, 0)) * n / (2 * L)
            s.wv.append((pad(torch.stack([h, gx, gy])), L))
        a = RPT["a"] * torch.exp(1j * RPT["om"] * tw) * RPT["s"]
        s.rp = (pad(torch.stack([g_(a), g_(1j * RPT["kx"] * a), g_(1j * RPT["ky"] * a)])), RPT["L"])
        s.st = near.stir(f) if (30 < f < 130 or 1020 < f < 1079) else (0, 0)
        s.c0 = near.middle(P, near.F1 if not end else near.F2)
        s.m = near.middle(P, f)

    def __call__(s, x, y):
        """x, y in the world: height and slope"""
        o = torch.zeros(3, len(x), device=dev)
        if s.ws > 0:
            o = o + s.ws * sum(tile(t, x - s.ref[0], y - s.ref[1])[:3] for t in s.sp)
        if s.ww > 0:
            o = o + s.ww * sum(tile(t, x + 0.5 * t[1] / 512, y + 0.5 * t[1] / 512) for t in s.wv)
        if s.st[0] > 0.002:
            o = o + s.st[0] * tile(s.rp, x + 0.5 * s.rp[1] / 256, y + 0.5 * s.rp[1] / 256) * torch.exp(
                -((x - s.c0[0]) ** 2 + (y - s.c0[1]) ** 2) / 1.5**2
            )
        if s.st[1]:
            u, v = x - s.m[0], y - s.m[1]
            b = s.st[1] * torch.exp(-(u * u + v * v) / 0.34**2)
            o = o + torch.stack([b, -2 * u / 0.34**2 * b, -2 * v / 0.34**2 * b])
        return o

    def focus(s, x, y):
        return [tile(t, x - s.ref[0], y - s.ref[1])[3] for t in s.sp]


def sky(r):
    az = torch.atan2(r[:, 0], r[:, 1]) / (2 * math.pi) + 0.5
    el = torch.asin(torch.clamp(r[:, 2], -1, 1)) / math.pi + 0.5
    return (
        F.grid_sample(
            SKY, torch.stack([az * 2 - 1, el * 2 - 1], -1).view(1, 1, -1, 2), align_corners=False, padding_mode="border"
        )
        .view(3, -1)
        .T
    )


sm3 = lambda x: x.clamp(0, 1) ** 2 * (3 - 2 * x.clamp(0, 1))
phase = lambda mu: 0.62 * hg(0.90, mu) + 0.30 * hg(0.55, mu) + 0.08 / (4 * math.pi)


def light(S, o, D, gen, NS=72):
    """what comes along the lines D that start at o, in the water"""
    end = S.f > 500
    shal = float(-o[:, 2].mean()) < 1.6
    dz = D[:, 2]
    o = torch.stack([o[:, 0], o[:, 1], torch.minimum(o[:, 2], S(o[:, 0], o[:, 1])[0] - 0.004)], 1) if shal else o
    s = torch.where(dz > 0.004, -o[:, 2] / torch.clamp(dz, 1e-4), torch.full_like(dz, 1e4))
    if shal:  # near the surface the waves stand in the way: walk until the line meets one
        up = torch.nonzero(dz > -0.30).view(-1)
        ou, Du = o[up], D[up]
        g0 = S(ou[:, 0], ou[:, 1])[0] - ou[:, 2]
        prev = torch.zeros(len(up), device=dev)
        done = g0 <= 0
        res = torch.where(done, torch.full_like(g0, 0.002), torch.full_like(g0, -1.0))
        for x1 in np.geomspace(0.015, 16.0, 34):
            x1 = float(x1)
            p = ou + Du * x1
            g1 = S(p[:, 0], p[:, 1])[0] - p[:, 2]
            new = (~done) & (g1 <= 0)
            res = torch.where(new, prev + (x1 - prev) * g0 / torch.clamp(g0 - g1, 1e-6), res)
            done = done | new
            prev = torch.full_like(prev, x1)
            g0 = g1
        s = s.clone()
        s[up] = torch.where(
            res > 0,
            res,
            torch.where(
                Du[:, 2] > 0.004, torch.clamp(-ou[:, 2] / torch.clamp(Du[:, 2], 1e-4), 16.0), torch.full_like(res, 1e4)
            ),
        )
    else:
        for _ in range(3):
            q = torch.clamp(s, 0, 400)
            h = S(o[:, 0] + D[:, 0] * q, o[:, 1] + D[:, 1] * q)[0]
            s = torch.where(dz > 0.06, (h - o[:, 2]) / torch.clamp(dz, 0.06), s)
    sc = torch.clamp(s, 0, 2000.0)
    far = torch.clamp(1 - s / 160, 0, 1)
    g = S(o[:, 0] + D[:, 0] * sc, o[:, 1] + D[:, 1] * sc)
    n = torch.stack([-g[1] * far, -g[2] * far, torch.ones_like(s)], 1)
    n = n / n.norm(dim=1, keepdim=True)
    ci = (n * D).sum(1)
    k = 1 - ETA**2 * (1 - ci**2)
    ok = (k > 0) & (s < 5000) & (ci > 0)
    rr = ETA * D - (ETA * ci - torch.sqrt(torch.clamp(k, 0)))[:, None] * n
    rr = rr / rr.norm(dim=1, keepdim=True)
    ca = torch.clamp((rr * n).sum(1), 0, 1)
    fr = 0.02 + 0.98 * (1 - ca) ** 5
    L = sky(rr)
    low = torch.clamp((rr[:, 2] - 0.02) / 0.30, 0, 1)
    L = L * ((0.25 + 0.75 * low) if not end else (0.55 + 0.45 * low))[:, None]
    q = 1 - (rr * SD).sum(1)
    L = (
        L
        + E
        * (
            torch.exp(-q * 2 / 0.032**2) / (math.pi * 0.032**2) * 0.55
            + torch.exp(-q * 2 / 0.13**2) / (math.pi * 0.13**2) * 0.10
        )[:, None]
    )
    # the underside of the surface is a mirror: in it stands the water below
    Dr = D - 2 * ci[:, None] * n
    dn = torch.clamp(-Dr[:, 2], 0.02)[:, None]
    mur = (Dr * SWT).sum(1)
    refl = B * AMB / (4 * math.pi) * 2.4 / (C * (1 + 0.55 * dn)) * 0.80 + B * E * 1.30 * phase(mur)[:, None] / (
        C * (1 + dn / SW[2])
    )
    op = (sm3(rr[:, 2] / 0.10) * (0.22 + 0.78 * sm3((s - 0.05) / 0.42)))[:, None] if shal else 1.0
    L = torch.where(ok[:, None], op * (L * (1 - fr)[:, None] / 1.777 + refl * fr[:, None]) + (1 - op) * refl, refl)
    # what the water itself shows on the way there
    sx = torch.clamp(s, 0, 55.0)
    ph = phase((D * SWT).sum(1))
    out = torch.zeros_like(D)
    jit = torch.rand(len(D), device=dev, generator=gen)
    prev = torch.zeros_like(sx)
    for i in range(NS):
        x1 = sx * ((i + 1) / NS) ** 1.7
        ds = x1 - prev
        x = prev + ds * jit
        prev = x1
        p = o + D * x[:, None]
        dep = torch.clamp(-p[:, 2], 0)
        l = dep / SW[2]
        g1, g2 = S.focus(p[:, 0] + SW[0] * l, p[:, 1] + SW[1] * l)
        foc = torch.clamp(dep / 3.0, 0, 1.0)
        car = torch.exp(torch.clamp(-(g1 * 1.5 + g2 * 0.9) * (1.6 + 2.6 * foc), -3, 1.9))
        att = torch.exp(-C * (x + l)[:, None])
        out = (
            out
            + B
            * (
                E * 1.30 * (car * ph)[:, None] * att
                + AMB * torch.exp(-(C * 0.55) * dep[:, None] - C * x[:, None]) / (4 * math.pi) * 2.4
            )
            * ds[:, None]
        )
    return L * torch.exp(-C * torch.clamp(s, 0, 300)[:, None]) + out


def cam(f, sub=0.0):
    r = f + 1
    r2 = min(r + 1, len(P["p"]) - 1)
    l = lambda k: P[k][r] * (1 - sub) + P[k][r2] * sub
    return l("p"), l("f"), l("r"), l("u"), math.tan(math.radians(float(P["fov"][r])) / 2)


def rays(f, sub, gen):
    c, fw, ri, up, th = cam(f, sub)
    jj, ii = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    jx, jy = torch.rand(2, H, W, device=dev, generator=gen)
    u = ((ii + jx) / W * 2 - 1) * th * W / H
    v = (1 - (jj + jy) / H * 2) * th
    q = (T(fw) + u[..., None] * T(ri) + v[..., None] * T(up)).view(-1, 3)
    return T(c) + PORT * q, q / q.norm(dim=1, keepdim=True)


def line(f, sub=0.12):
    """the row at which the water stands on the glass, for every column"""
    c, fw, ri, up, th = cam(f, sub)
    u = np.linspace(-1, 1, 271) * th * W / H
    v = np.zeros_like(u) - (c[2] + PORT * fw[2]) / (PORT * up[2])
    for _ in range(5):
        q = c + PORT * (fw + u[:, None] * ri + v[:, None] * up)
        h = near.height(q[:, 0], q[:, 1], f + sub, f < 500, P)
        v = v + (h - q[:, 2]) / (PORT * up[2])
    return np.interp(np.arange(W), np.linspace(0, W - 1, 271), nd.gaussian_filter1d((1 - v / th) / 2 * H, 1.2))


# ---------------------------------------------------------------- air in the water
class Bubbles:
    """the drone takes air with it. half a million bubbles, each with its own size and way; pictures are counted on over the end of the film, so what is left hangs in the first ones"""

    G0 = 1026

    def __init__(s, seed=2):
        g = np.random.default_rng(seed)
        n = (430000, 5200, 2100, 170)
        N = s.n = sum(n)
        r = np.concatenate(
            [
                g.lognormal(math.log(a), b, m)
                for a, b, m in zip((0.13e-3, 0.55e-3, 1.8e-3, 5.2e-3), (0.42, 0.45, 0.42, 0.40), n)
            ]
        ).clip(6e-5, 0.016)
        # torn in puffs, not evenly: each puff has its moment, its place and a push of its own; further back in it the push is weaker, so that it draws out into a tongue
        m = 64
        w = g.lognormal(0, 1.0, m)
        pu = g.choice(m, N, p=w / w.sum())
        pt = 1035.3 + 2.6 * g.standard_normal(m)
        pc = np.stack([g.normal(0, 0.30, m), g.normal(0.44, 0.26, m), g.uniform(-0.14, 0.06, m)], 1)
        pv = np.stack([g.normal(0, 0.55, m), g.normal(0.55, 0.6, m), -np.abs(g.normal(0, 1.5, m)) - 0.35], 1)
        ps = g.lognormal(math.log(0.050), 0.55, m)
        lag = g.random(N) ** 0.8
        off = pc[pu] + g.standard_normal((N, 3)) * (ps[pu] * (0.35 + 0.9 * (1 - lag)))[:, None]
        v0 = pv[pu] * (lag * np.where(r > 3.5e-3, 0.6, 1.0))[:, None] + g.standard_normal((N, 3)) * 0.10
        tb = pt[pu] + 0.7 * g.standard_normal(N)
        # and from a few corners of the housing it goes on pearling out in strings
        shed = g.random(N) < np.r_[np.full(n[0], 0.03), np.full(n[1], 0.16), np.full(n[2], 0.22), np.full(n[3], 0.25)]
        so = np.array(
            [
                [-0.20, 0.34, -0.16],
                [0.23, 0.42, -0.10],
                [0.07, 0.62, -0.24],
                [-0.10, 0.50, -0.26],
                [0.30, 0.70, -0.18],
                [-0.36, 0.66, -0.12],
            ]
        )
        k = g.integers(0, len(so), N)
        off[shed] = (so[k] + g.standard_normal((N, 3)) * 0.008)[shed]
        v0[shed] = (g.standard_normal((N, 3)) * 0.05 + [0, 0.05, -0.05])[shed]
        tb[shed] = (1037 + g.exponential(10.0, N))[shed]
        tb = tb.clip(1028.5, 1095)
        s.r, s.tb = T(r), T(tb)
        s.off, s.v0 = T(off), T(v0)
        s.x = torch.zeros(N, 3, device=dev)
        s.v = torch.zeros(N, 3, device=dev)
        s.on = torch.zeros(N, dtype=torch.bool, device=dev)
        s.dead = s.on.clone()
        s.ph = T(g.uniform(0, 6.283, (N, 3)))
        d = s.r
        s.w = torch.where(
            d < 0.75e-3,
            235 * d,
            torch.where(d < 4e-3, 0.175 + 0.06 * torch.exp(-(d - 0.75e-3) / 6e-4), 0.10 + torch.sqrt(9.81 * d) * 0.55),
        ).clamp(max=0.36)  # how fast they rise, by size
        lam = np.geomspace(0.10, 1.5, 30)
        kk = g.standard_normal((30, 3))
        kk = kk / np.linalg.norm(kk, axis=1)[:, None]
        s.k = T(kk * 2 * np.pi / lam[:, None])
        s.ka = T(np.cross(g.standard_normal((30, 3)), kk) * (lam**0.33)[:, None] * 0.20)
        s.kp = T(g.uniform(0, 6.28, 30))
        s.ko = T(1.6 / lam**0.5)
        s.t = float(s.G0)

    def cam(s, g):
        f = g if g < N_ else g - N_
        i = int(math.floor(f))
        a = f - i
        return P["p"][i + 1] * (1 - a) + P["p"][min(i + 2, len(P["p"]) - 1)] * a - ref(f if g < N_ else 0)

    def flow(s, x, t, age):
        return torch.cos(x @ s.k.T + s.kp + s.ko * t) @ s.ka * (0.12 + 0.88 * torch.exp(-age / 0.75))[:, None]

    def to(s, g, dt=0.5):
        while s.t < g - 1e-6:
            d = min(dt, g - s.t)
            t1 = s.t + d
            i = torch.nonzero((~s.on) & (~s.dead) & (s.tb <= t1)).view(-1)
            if len(i):
                a, b = s.cam(s.t), s.cam(t1)
                w = ((s.tb[i] - s.t) / d).clamp(0, 1)[:, None]
                s.x[i] = T(a) * (1 - w) + T(b) * w + s.off[i]
                s.v[i] = s.v0[i] + T((b - a) * 24 / d) * T([0.8, 0.8, 0.45])
                s.on[i] = True
            i = torch.nonzero(s.on).view(-1)
            if len(i):
                age = (t1 - s.tb[i]).clamp(0) / 24
                h = d / 24
                x, v = s.x[i], s.v[i]
                u = (
                    s.flow(x, s.t / 24, age)
                    + torch.stack([torch.cos(s.ph[i, 0] + age * 34), torch.sin(s.ph[i, 1] + age * 31), 0 * age], 1)
                    * ((s.r[i] > 9e-4) * 0.07)[:, None]
                )
                u[:, 2] += s.w[i]
                tau = 0.10 + 0.26 * torch.exp(-(((s.r[i] * 1e3 - 0.2) / 3) ** 2))
                v = u + (v - u) * torch.exp(-h / tau)[:, None]
                s.v[i] = v
                s.x[i] = x + v * h
                old = i[age > 6.0]
                s.dead[old] = True
                s.on[old] = False
            s.t = t1

    def world(s, g):
        i = torch.nonzero(s.on).view(-1)
        return i, s.x[i] + T(ref(g if g < N_ else 0)), s.v[i]


def env_map(S, c, gen, h=320):
    """all that can be seen from here, in every direction, for the small mirrors and lenses that the bubbles are"""
    w = 2 * h
    el, az = torch.meshgrid(
        (torch.arange(h, device=dev) + 0.5) / h * math.pi - math.pi / 2,
        (torch.arange(w, device=dev) + 0.5) / w * 2 * math.pi - math.pi,
        indexing="ij",
    )
    D = torch.stack([torch.sin(az) * torch.cos(el), torch.cos(az) * torch.cos(el), torch.sin(el)], -1).view(-1, 3)
    e = light(S, T(c).expand_as(D).clone(), D, gen, 40).view(h, w, 3).permute(2, 0, 1)[None]
    dp = max(0.0, -float(c[2]))
    e = e.clamp(max=26.0)
    up = torch.sigmoid((D[:, 2] - 0.60) / 0.07).view(h, w)
    e = (
        e
        + (EB * 0.115 * math.exp(-0.16 * dp)).view(1, 3, 1, 1) * up
        + (AMB * 0.10 * math.exp(-0.10 * dp)).view(1, 3, 1, 1) * (0.35 + 0.65 * (el.sin() * 0.5 + 0.5))
    )
    e = F.avg_pool2d(F.pad(F.pad(e, (2, 2, 0, 0), mode="circular"), (0, 0, 2, 2), mode="replicate"), 5, 1)
    return F.pad(e, (2, 2, 0, 0), mode="circular")


def look(e, D):
    h = e.shape[2]
    w = e.shape[3] - 4
    az = (torch.atan2(D[..., 0], D[..., 1]) / (2 * math.pi) + 0.5) * w + 2
    el = (torch.asin(torch.clamp(D[..., 2], -1, 1)) / math.pi + 0.5) * h
    return (
        F.grid_sample(
            e,
            torch.stack([az / (w + 4) * 2 - 1, el / h * 2 - 1], -1).reshape(1, -1, 1, 2),
            align_corners=False,
            padding_mode="border",
        )
        .view(3, -1)
        .T.reshape(*D.shape[:-1], 3)
    )


EB = E.mean() * T([0.90, 1.0, 1.04])
COC = 0.65  # how soft near things are: pixels times metres


def splat(tau, col, X, Y, sig, w, c):
    """soft points: w = pixels covered, spread over a small spot"""
    for k, lo, hi in ((1, 0, 0.75), (3, 0.75, 1.6), (7, 1.6, 3.4), (15, 3.4, 99)):
        m = torch.nonzero((sig >= lo) & (sig < hi) & (X > -k) & (X < W + k) & (Y > -k) & (Y < H + k)).view(-1)
        d = torch.arange(-k, k + 1, device=dev)
        for q in torch.split(m, 300000 if k < 7 else 60000):
            if not len(q):
                continue
            x, y, sg = X[q], Y[q], sig[q].clamp(max=k * 0.62)[:, None]
            ix, iy = torch.floor(x).long(), torch.floor(y).long()
            gx = torch.exp(-(((ix[:, None] + d + 0.5 - x[:, None]) / sg) ** 2) / 2)
            gy = torch.exp(-(((iy[:, None] + d + 0.5 - y[:, None]) / sg) ** 2) / 2)
            g = gy[:, :, None] * gx[:, None, :]
            g = g / g.sum((1, 2), keepdim=True).clamp(1e-6) * w[q][:, None, None]
            jx = (ix[:, None] + d)[:, None, :].expand_as(g)
            jy = (iy[:, None] + d)[:, :, None].expand_as(g)
            ok = (jx >= 0) & (jx < W) & (jy >= 0) & (jy < H)
            ii = (jy * W + jx)[ok]
            g1 = g[ok]
            tau.index_add_(0, ii, g1)
            col.index_add_(0, ii, c[q][:, None, None, :].expand(*g.shape, 3)[ok] * g1[:, None])


def bubble_light(x, D):
    """a bubble too small to see its shape: how bright it is from here"""
    d = (-x[:, 2]).clamp(0)[:, None]
    th = torch.acos((D * SWT).sum(1).clamp(-1, 1))
    pb = 0.080 * torch.sigmoid((1.45 - th) / 0.05) + 0.035 + 1.9 * torch.exp(-th / 0.17) + 0.35 * torch.exp(-th / 0.5)
    return EB * 0.98 * torch.exp(-C * (d / SW[2])) * pb[:, None] + AMB * 2.4 / (4 * math.pi) * 1.15 * torch.exp(
        -(C * 0.55) * d
    )


def ball(b, Bu, g, x, y, R, rad, i, sz, Rm, Fp, env, z):
    """bubbles whose shape can be seen: flattened by their own rise, tilted, trembling the more the larger they are; light goes through them and is thrown back at their rim"""
    d = torch.arange(-sz, sz + 1, device=dev)
    ix, iy = torch.floor(x).long(), torch.floor(y).long()
    n = len(d)
    px = (ix[:, None] + d + 0.5 - x[:, None])[:, None, :].expand(-1, n, -1)
    py = -(iy[:, None] + d + 0.5 - y[:, None])[:, :, None].expand(-1, -1, n)
    e = lambda q: q[:, None, None]
    p0, p1, p2 = (e(Bu.ph[i, k]) for k in range(3))
    ob = e(1 + 0.85 * (1 - torch.exp(-((rad / 1.7e-3) ** 1.5))))
    ti = 0.45 * torch.sin(p0 + g * 1.15) * e(rad > 8e-4)
    u, w = px * torch.cos(ti) + py * torch.sin(ti), -px * torch.sin(ti) + py * torch.cos(ti)
    u, w = u / ob**0.33, w * ob**0.67
    an = torch.atan2(w, u)
    wob = e((rad / 5e-3).clamp(0, 1) ** 1.2)
    sh = 1 + wob * (
        0.10 * torch.sin(2 * an + p1 + g * 0.9)
        + 0.07 * torch.sin(3 * an + p2 - g * 1.3)
        + 0.035 * torch.sin(5 * an + g * 1.9)
    )
    ro = torch.sqrt(u * u + w * w)
    rh = ro / (e(R) * sh)
    cov = ((1 - rh) * e(R) + 0.5).clamp(0, 1)
    bb = rh.clamp(0, 0.9995)
    t1 = torch.asin(bb)
    si = bb * ETA
    tir = si >= 1
    t2 = torch.asin(si.clamp(0, 1))
    ci, ct = torch.cos(t1), torch.cos(t2)
    rs, rp = (ETA * ci - ct) / (ETA * ci + ct + 1e-6), (ETA * ct - ci) / (ETA * ct + ci + 1e-6)
    Fr = torch.where(tir, torch.ones_like(bb), (0.5 * (rs**2 + rp**2)).clamp(0, 1))
    vx, vy = px / (torch.sqrt(px * px + py * py) + 1e-4), py / (torch.sqrt(px * px + py * py) + 1e-4)
    wv = wob * 0.35 * torch.sin(4 * an + 6 * rh + g * 1.1) * (rh < 0.97)
    rd = vx[..., None] * Rm[0] + vy[..., None] * Rm[1]
    D0 = (x[:, None] - W / 2) / Fp * Rm[0] + (H / 2 - y[:, None]) / Fp * Rm[1] + Rm[2]
    D0 = (D0 / D0.norm(dim=-1, keepdim=True))[:, None, None]
    dv = lambda a: D0 * torch.cos(a)[..., None] + rd * torch.sin(a)[..., None]
    L = (
        look(env, dv(math.pi - 2 * t1 + wv)) * Fr[..., None]
        + look(env, dv(2 * (t2 - t1) + wv)) * ((1 - Fr) ** 2)[..., None] * 0.97
    )
    L = L * torch.exp(-C * z[:, None])[:, None, None]
    jx = (ix[:, None] + d)[:, None, :].expand_as(cov)
    jy = (iy[:, None] + d)[:, :, None].expand_as(cov)
    ok = (jx >= 0) & (jx < W) & (jy >= 0) & (jy < H) & (cov > 0)
    return (jy * W + jx)[ok], cov[ok], L[ok]


LAY = [30.0, 9.0, 5.0, 3.2, 2.2, 1.55, 1.1, 0.78, 0.55, 0.38, 0.28]


def draw(img, S, Bu, g, f, gen, KS=int(os.environ.get("KS", "18"))):
    """bubbles and fine dust over the picture, far ones first"""
    c0 = cam(f, 0.12)[0]
    c1 = c0.copy()
    c1[2] = min(c1[2], float(S(T([c0[0]]), T([c0[1]]))[0]) - 0.06)
    env = env_map(S, c1, gen)
    NL = len(LAY) - 1
    tau = [torch.zeros(H * W, device=dev) for _ in range(NL)]
    col = [torch.zeros(H * W, 3, device=dev) for _ in range(NL)]
    big = []
    i, x0, v = Bu.world(g)
    rad = Bu.r[i]
    gone = x0[:, 2] > S(x0[:, 0], x0[:, 1])[0] - rad * 0.5
    Bu.dead[i[gone]] = True
    Bu.on[i[gone]] = False
    i, x0, v, rad = i[~gone], x0[~gone], v[~gone], rad[~gone]
    # dust: it hangs in the water everywhere, and only shows where it stands against the light
    q = np.random.default_rng(8)
    nd_ = 150000
    box = 9.0
    tm = (f - (N_ if f > 500 else 0)) / 24
    rel = T(c0 - ref(f))
    dx = T(q.uniform(0, 1, (nd_, 3)) * box) + T([0.03, 0.05, 0]) * tm
    dx = rel + (dx - rel + box / 2) % box - box / 2 + T(ref(f))
    dr = T(q.lognormal(math.log(1.1e-4), 0.55, nd_))
    m = dx[:, 2] < -0.03
    dx, dr = dx[m], dr[m]
    for k in range(KS):
        sub = 0.12 + ((k + 0.5) / KS - 0.5) * 0.085
        c, fw, ri, up, th = cam(f, sub)
        Fp = H / 2 / th
        Rm = T(np.stack([ri, up, fw]))
        for xs, rs, kind in ((x0 + v * ((sub - 0.12) / 24), rad, 0), (dx, dr, 1)):
            d = (xs - T(c)) @ Rm.T
            m = torch.nonzero(d[:, 2] > (0.28 if kind == 0 else 0.70)).view(-1)
            d = d[m]
            z = d[:, 2]
            X, Y = W / 2 + d[:, 0] / z * Fp, H / 2 - d[:, 1] / z * Fp
            R = rs[m] / z * Fp
            vis = (X > -300) & (X < W + 300) & (Y > -300) & (Y < H + 300)
            fine = (R < 2.6) | (R < 1.1 * COC / z)
            a = torch.nonzero(vis & fine).view(-1)
            D = d[a] @ Rm
            D = D / D.norm(dim=1, keepdim=True)
            xa = xs[m[a]]
            if kind == 0:
                cc = bubble_light(xa, D)
            else:
                mu = (D * SWT).sum(1)
                cc = (
                    EB
                    * 0.30
                    * torch.exp(-C * ((-xa[:, 2]).clamp(0) / SW[2])[:, None])
                    * (phase(mu) + 0.10 * hg(0.96, mu))[:, None]
                    + AMB * 0.10
                )
            cc = cc * torch.exp(-C * z[a][:, None])
            sig = torch.sqrt(R[a] ** 2 * 0.25 + (COC / z[a] * 0.5) ** 2 + 0.30)
            ar = math.pi * R[a] ** 2 / KS * ((1 - 0.58 * ((R[a] - 0.5) / 1.6).clamp(0, 1)) if kind == 0 else 1)
            for l in range(NL):
                b = torch.nonzero((z[a] <= LAY[l]) & (z[a] > LAY[l + 1])).view(-1)
                if len(b):
                    splat(tau[l], col[l], X[a][b], Y[a][b], sig[b], ar[b], cc[b])
            if kind == 0:
                zn = 0.28 + (1.1 * sm(cl((f - 1048) / 7)) if f > 500 else 1.1)
                b = torch.nonzero(vis & ~fine & (z > zn)).view(-1)
                big.append((k, X[b], Y[b], z[b], R[b], m[b], Rm, Fp))
    for l in range(NL):
        al = 1 - torch.exp(-tau[l])
        img = img * (1 - al)[:, None] + col[l] / tau[l].clamp(1e-6)[:, None] * al[:, None]
        A, Q = torch.zeros(H * W, device=dev), torch.zeros(H * W, 3, device=dev)
        for k, X, Y, z, R, j, Rm, Fp in big:
            an = 2.399963 * k
            lr = math.sqrt((k + 0.5) / KS)
            M = R * 1.45 + 1
            for sz, lo, hi in ((6, 0, 6), (12, 6, 12), (26, 12, 26), (56, 26, 56), (130, 56, 130)):
                b = torch.nonzero((z <= LAY[l]) & (z > LAY[l + 1]) & (M >= lo) & (M < hi)).view(-1)
                for q_ in torch.split(b, max(4, int(2.5e6 / (2 * sz + 1) ** 2))):
                    if len(q_):
                        co = COC / z[q_] * lr
                        ii, cv, L = ball(
                            b,
                            Bu,
                            g,
                            X[q_] + co * math.cos(an),
                            Y[q_] + co * math.sin(an),
                            R[q_],
                            rad[j[q_]],
                            i[j[q_]],
                            sz,
                            Rm,
                            Fp,
                            env,
                            z[q_],
                        )
                        A.index_add_(0, ii, cv / KS)
                        Q.index_add_(0, ii, L * cv[:, None] / KS)
        al = A.clamp(max=1)
        img = img * (1 - al)[:, None] + Q / A.clamp(1e-6)[:, None] * al[:, None]
    return img


# ---------------------------------------------------------------- the glass
def film(f, La):
    """water left on the glass, thickness in pixels. La[g] = the line at picture g; what the line has set free thins out from above, tears, and stays as drops"""
    h2, w2 = H // 2, W // 2
    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
    t0 = np.full((h2, w2), 999.0, np.float32)
    pv = None
    for g in sorted(La):
        l = La[g][::2][None] / 2
        now = yy < l
        if pv is not None:
            k = now & (t0 > 900)
            t0 = np.where(k, g - np.clip((l - yy) / np.maximum(l - pv, 0.5), 0, 1), t0)
        else:
            t0 = np.where(now, g, t0)
        pv = l
    age = np.clip(nd.gaussian_filter(np.clip(f - t0, -4, 90), 3), -4, 99)
    ag = np.maximum(age, 0)
    r = np.random.default_rng(31)

    def nz(sy, sx):
        q = nd.gaussian_filter(r.standard_normal((h2 + 200, w2)), (sy, sx))
        return q / q.std()

    late = max(0.0, f - 66.0)
    uy, ux = (yy - h2 * 0.62) / h2, (xx - w2 * 0.5) / w2
    mv = 0.040 * late**1.75
    sy, sx = yy + 100 - 46 * (1 - np.exp(-ag / 6.0)) - mv * uy - 0.10 * late, xx - mv * ux
    get = lambda q: nd.map_coordinates(q, [np.clip(sy, 0, h2 + 199), np.clip(sx, 0, w2 - 1)], order=1, mode="nearest")
    n = get(1.0 * nz(46, 34) + 0.36 * nz(14, 11) + 0.20 * nz(5.5, 5)) / 1.08
    thr = -2.7 + 5.0 * (1 - np.exp(-ag / 3.4)) + 0.027 * late**1.05
    M = T(np.clip((n - thr) * 5 + 0.5, 0, 1) * (age > 0))[None, None]
    u = torch.zeros_like(M)
    lam = 13.0
    k4 = T([[0, 1, 0], [1, 0, 1], [0, 1, 0]])[None, None]
    for _ in range(420):
        u = (F.conv2d(F.pad(u, (1, 1, 1, 1), mode="replicate"), k4) + 1) / (4 + 1 / lam**2) * M
    hg_ = T(0.42 + 0.62 * (1 - np.exp(-ag / 9.0)))[None, None] * (torch.sqrt(u + 0.02) - math.sqrt(0.02))
    hh = hg_ + T(get(1.0 * nz(40, 26) + 0.22 * nz(15, 10)) * np.exp(-ag / 3.6)) * 2.6 * M
    hh = F.avg_pool2d(F.pad(hh, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return F.interpolate(hh, size=(H, W), mode="bilinear", align_corners=False)[0, 0] * 2


def glass(f, above, under, L, hf, NA=140):
    """the picture behind the glass: above the line through whatever water clings to it, below the line the water itself. so near to the lens nothing is sharp"""
    yy, xx = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij")
    ln = T(L)
    out = torch.zeros(3, H, W, device=dev)
    gs = lambda q, x, y, m="border": F.grid_sample(
        q, torch.stack([(x + 0.5) / W * 2 - 1, (y + 0.5) / H * 2 - 1], -1)[None], align_corners=False, padding_mode=m
    )[0]
    # what Blender shows below its own line is not the world: the rows above are carried on, mirrored
    e = (ln - 7).clamp(min=1)
    j = torch.where(yy > e, 2 * e - yy, yy).abs().clamp(0, H - 1)
    ab = gs(above[None], xx, torch.minimum(j, e.expand(H, W)))[None]
    haze = ab.mean((2, 3))[0][:, None, None]
    ell = 8.0 if f < 500 else 7.0
    hp = (hf if hf is not None else torch.zeros(H, W, device=dev))[None, None]
    Kp = (ETA - 1) * H / 2 / cam(f)[4]
    for k in range(NA):
        r_ = 8.5 * math.sqrt((k + 0.5) / NA)
        a = 2.399963 * k
        qx, qy = xx + r_ * math.cos(a), yy + r_ * math.sin(a)
        l = ln[qx.long().clamp(0, W - 1)]
        wet = qy >= l
        tot = lambda x, y: gs(hp, x, y)[0] + ell * 0.60 * torch.exp(-(l - y).clamp(0) / ell)
        gx, gy = (tot(qx + 1, qy) - tot(qx - 1, qy)) / 2, (tot(qx, qy + 1) - tot(qx, qy - 1)) / 2
        s2 = torch.sqrt(gx * gx + gy * gy)
        lim = 1 / torch.sqrt(1 + (s2 / 1.6) ** 2)
        A = gs(ab, xx + Kp * gx * lim, yy + Kp * gy * lim, "reflection") * (1 - 0.45 * (s2 / (s2 + 1.1)) ** 2)
        mn = torch.exp(-(l - qy).clamp(0) / ell)
        A = torch.where((mn > 0.02)[None], torch.minimum(A, haze * 2.6), A)
        if under is None:
            out += A
            continue
        ed = torch.exp(-(((qy - l - 5) / 5.5) ** 2))
        out += torch.where(wet[None], under * (1 + 0.9 * ed) + 0.09 * haze * ed, A)
    return out / NA


def main():
    FR = [
        i
        for p in sys.argv[1].split(",")
        for i in (range(int(p.split("-")[0]), int(p.split("-")[1]) + 1) if "-" in p else [int(p)])
    ]
    out = sys.argv[2]
    ab = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(f"{OUT}/{out}", exist_ok=True)
    gof = lambda f: f if f > 500 else f + N_
    FR = sorted(FR, key=gof)
    NSUB = int(os.environ.get("NSUB", "6"))
    UG = float(os.environ.get("UG", "1"))
    t0 = time.time()
    La = {g: line(g) for g in range(38, 62)}
    print("line", {g: (int(l.min()), int(l.max())) for g, l in La.items()}, flush=True)
    Bu = Bubbles() if any(f > 1027 or f < 60 for f in FR) else None
    for f in FR:
        L = La[f] if f in La else (line(f) if f > 1015 else np.full(W, 1e5 if f > 61 else -1e5))
        gen = torch.Generator(device=dev)
        gen.manual_seed(f + 7)
        wetp = L.min() < H + 12
        dry = L.max() > -12
        un = av = None
        g = gof(f)
        if wetp:
            un = 0
            for k in range(NSUB):
                sub = (k + 0.5) / NSUB * 0.24
                S = Skin(f, sub)
                o, D = rays(f, sub, gen)
                un = (
                    un
                    + torch.cat([light(S, a, b, gen) for a, b in zip(torch.split(o, 750000), torch.split(D, 750000))])
                    / NSUB
                )
            if g >= Bu.G0:
                Bu.to(g)
                un = draw(un, Skin(f, 0.12), Bu, g, f, gen)
            un = (un * UG * (1 - 0.30 * sm(cl((f - 34) / 8)) if f < 500 else UG)).view(H, W, 3).permute(2, 0, 1)
        if dry:
            p = f"{OUT}/{ab}/f{f:04d}.npy"
            av = (
                T(np.load(p).astype(np.float32)).permute(2, 0, 1)
                if ab and os.path.exists(p)
                else T([2.0, 2.5, 3.0]).view(3, 1, 1).expand(3, H, W).clone()
            )
        im = glass(f, av, un, L, film(f, La) if 40 <= f <= 125 else None) if dry else un
        im = im.permute(1, 2, 0).cpu().numpy()
        np.save(f"{OUT}/{out}/f{f:04d}.npy", np.clip(im, 0, 60000).astype(np.float16))
        print(
            "CROSS",
            f,
            "line",
            int(L.min()),
            int(L.max()),
            "mean",
            round(float(im.mean()), 2),
            "max",
            round(float(im.max()), 1),
            "under",
            None if un is None else round(float(un.mean()), 2),
            "above",
            None if av is None else round(float(av.mean()), 2),
            round(time.time() - t0, 1),
            "s",
            flush=True,
        )


if __name__ == "__main__":
    main()
