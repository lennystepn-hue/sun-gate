# terrain.py: a mountain nobody has ever seen. rock rises, rain cuts it down, for a few hundred thousand years.
# x right, y forward (towards the sun), z up. the lake lies at y < -740, the ridge at y = 0, the sea at y > 300. all z in metres, both waters at z = 0
import numpy as np, math, time, sys, os
from numba import njit, prange
from scipy import ndimage as nd

OUT = os.environ.get("OUT", "out")
os.makedirs(OUT, exist_ok=True)
SUN_EL = math.radians(12.0)
HOLE = np.array([0.0, 0.0, 222.0])


def noise2(shape, cell, seed, oct=5, gain=0.5, lac=2.0, ox=0.0, oy=0.0, ridged=False):
    """value noise with smooth interpolation, sum of octaves; cell in grid steps"""
    H, W = shape
    o = np.zeros(shape, np.float32)
    a = 1.0
    s = 0.0
    r = np.random.default_rng(seed)
    for k in range(oct):
        c = cell / lac**k
        if c < 1.2:
            break
        g = r.standard_normal((int(H / c) + 6, int(W / c) + 6)).astype(np.float32)
        yy = np.arange(H) / c + 2 + r.random()
        xx = np.arange(W) / c + 2 + r.random()
        v = nd.map_coordinates(g, np.meshgrid(yy, xx, indexing="ij"), order=3, mode="mirror").astype(np.float32)
        v = 1 - np.abs(v) * 1.2 if ridged else v
        o += a * v
        s += a * a
        a *= gain
    return o / math.sqrt(s)


@njit(cache=True)
def flood_receivers(h, fixed, sd):
    """who drains to whom, without any pit: priority flood from the water (Barnes 2014). returns receiver and an order from the water upwards"""
    H, W = h.shape
    np.random.seed(sd)
    n = H * W
    rec = np.full(n, -1, np.int32)
    order = np.empty(n, np.int32)
    done = np.zeros(n, np.uint8)
    hk = np.empty(n * 2 + 8, np.float32)
    hi = np.empty(n * 2 + 8, np.int32)
    m = 0
    cnt = 0
    fh = h.ravel()
    ff = fixed.ravel()
    w = fh.copy()
    for i in range(n):
        if ff[i]:
            done[i] = 1
            rec[i] = i
            k = m
            m += 1
            hk[k] = fh[i]
            hi[k] = i
            while k > 0:
                p = (k - 1) >> 1
                if hk[p] <= hk[k]:
                    break
                hk[p], hk[k] = hk[k], hk[p]
                hi[p], hi[k] = hi[k], hi[p]
                k = p
    while m > 0:
        z = hk[0]
        i = hi[0]
        m -= 1
        hk[0] = hk[m]
        hi[0] = hi[m]
        k = 0
        while True:
            l = 2 * k + 1
            if l >= m:
                break
            if l + 1 < m and hk[l + 1] < hk[l]:
                l += 1
            if hk[k] <= hk[l]:
                break
            hk[l], hk[k] = hk[k], hk[l]
            hi[l], hi[k] = hi[k], hi[l]
            k = l
        order[cnt] = i
        cnt += 1
        y = i // W
        x = i % W
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                a = y + dy
                b = x + dx
                if (dx == 0 and dy == 0) or a < 0 or b < 0 or a >= H or b >= W:
                    continue
                j = a * W + b
                if done[j]:
                    continue
                done[j] = 1
                rec[j] = i
                v = fh[j]
                if v < z + 1e-3:
                    v = z + 1e-3
                w[j] = v
                k = m
                m += 1
                hk[k] = v
                hi[k] = j
                while k > 0:
                    p = (k - 1) >> 1
                    if hk[p] <= hk[k]:
                        break
                    hk[p], hk[k] = hk[k], hk[p]
                    hi[p], hi[k] = hi[k], hi[p]
                    k = p
    # where the ground really falls, the steepest way down is taken
    for i in range(n):
        if ff[i] or rec[i] < 0:
            continue
        y = i // W
        x = i % W
        bs = 0.0
        bj = rec[i]
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                a = y + dy
                b = x + dx
                if (dx == 0 and dy == 0) or a < 0 or b < 0 or a >= H or b >= W:
                    continue
                j = a * W + b
                s = (w[i] - w[j]) / math.sqrt(dx * dx + dy * dy) * (0.62 + 0.76 * np.random.random())
                if s > bs:
                    bs = s
                    bj = j
        if bs > 0:
            rec[i] = bj
    return rec, order[:cnt]


@njit(cache=True)
def topo(rec):
    """an order in which every cell comes after its receiver"""
    n = rec.size
    nd_ = np.zeros(n + 1, np.int32)
    for i in range(n):
        if rec[i] >= 0 and rec[i] != i:
            nd_[rec[i] + 1] += 1
    for i in range(n):
        nd_[i + 1] += nd_[i]
    don = np.empty(n, np.int32)
    w = nd_[:-1].copy()
    for i in range(n):
        if rec[i] >= 0 and rec[i] != i:
            don[w[rec[i]]] = i
            w[rec[i]] += 1
    o = np.empty(n, np.int32)
    c = 0
    for i in range(n):
        if rec[i] == i:
            o[c] = i
            c += 1
    k = 0
    while k < c:
        i = o[k]
        k += 1
        for q in range(nd_[i], nd_[i + 1]):
            o[c] = don[q]
            c += 1
    return o[:c]


@njit(cache=True)
def step(h, U, K, tmax, rec, order, dx, dt, m):
    """uplift and river cutting in one stable step (Braun and Willett 2013), slopes held below what the rock can carry (Cordonnier 2016)"""
    H, W = h.shape
    f = h.ravel()
    n = f.size
    A = np.full(n, dx * dx, np.float64)
    for q in range(order.size - 1, -1, -1):
        i = order[q]
        if rec[i] != i:
            A[rec[i]] += A[i]
    u = U.ravel()
    kk = K.ravel()
    tm = tmax.ravel()
    for q in range(order.size):
        i = order[q]
        r = rec[i]
        if r == i:
            continue
        d = dx * (1.41421356 if (abs(i - r) != 1 and abs(i - r) != W) else 1.0)
        F = kk[i] * dt * A[i] ** m / d
        v = (f[i] + dt * u[i] + F * f[r]) / (1 + F)
        if v > f[r] + d * tm[i]:
            v = f[r] + d * tm[i]
        f[i] = v
    return A


@njit(parallel=True, cache=True)
def drops(h, hard, n, seed, cap, ero, dep, inertia, evap, grav, steps, rad):
    """single drops that run down, tear out rock where they are fast and leave it where they slow down"""
    H, W = h.shape
    T = 64
    for th in prange(T):
        np.random.seed(seed + th)
        for _ in range(n // T):
            x = np.random.random() * (W - 3) + 1
            y = np.random.random() * (H - 3) + 1
            vx = 0.0
            vy = 0.0
            sp = 1.0
            wa = 1.0
            se = 0.0
            for s in range(steps):
                i = int(y)
                j = int(x)
                u = x - j
                v = y - i
                a = h[i, j]
                b = h[i, j + 1]
                c = h[i + 1, j]
                d = h[i + 1, j + 1]
                gx = (b - a) * (1 - v) + (d - c) * v
                gy = (c - a) * (1 - u) + (d - b) * u
                z = a * (1 - u) * (1 - v) + b * u * (1 - v) + c * (1 - u) * v + d * u * v
                vx = vx * inertia - gx * (1 - inertia)
                vy = vy * inertia - gy * (1 - inertia)
                l = math.sqrt(vx * vx + vy * vy)
                if l < 1e-9:
                    break
                vx /= l
                vy /= l
                x += vx
                y += vy
                if x < 1 or y < 1 or x >= W - 2 or y >= H - 2:
                    break
                i2 = int(y)
                j2 = int(x)
                u2 = x - j2
                v2 = y - i2
                z2 = (
                    h[i2, j2] * (1 - u2) * (1 - v2)
                    + h[i2, j2 + 1] * u2 * (1 - v2)
                    + h[i2 + 1, j2] * (1 - u2) * v2
                    + h[i2 + 1, j2 + 1] * u2 * v2
                )
                dz = z2 - z
                if z2 < 0.2:
                    break
                ca = max(-dz, 0.01) * sp * wa * cap
                if se > ca or dz > 0:
                    q = min(dz, se) if dz > 0 else (se - ca) * dep
                    se -= q
                    h[i, j] += q * (1 - u) * (1 - v)
                    h[i, j + 1] += q * u * (1 - v)
                    h[i + 1, j] += q * (1 - u) * v
                    h[i + 1, j + 1] += q * u * v
                else:
                    q = min((ca - se) * ero * hard[i, j], -dz)
                    ws = 0.0
                    for a_ in range(-rad, rad + 1):
                        for b_ in range(-rad, rad + 1):
                            w = rad + 0.5 - math.sqrt(a_ * a_ + b_ * b_)
                            if w > 0 and 0 <= i + a_ < H and 0 <= j + b_ < W:
                                ws += w
                    for a_ in range(-rad, rad + 1):
                        for b_ in range(-rad, rad + 1):
                            w = rad + 0.5 - math.sqrt(a_ * a_ + b_ * b_)
                            if w > 0 and 0 <= i + a_ < H and 0 <= j + b_ < W:
                                h[i + a_, j + b_] -= q * w / ws
                    se += q
                sp = math.sqrt(max(sp * sp - dz * grav, 0.01))
                wa *= 1 - evap


@njit(parallel=True, cache=True)
def slump(h, tan, dx, it, k):
    """loose rock slides until it rests"""
    H, W = h.shape
    for _ in range(it):
        g = h.copy()
        for i in prange(1, H - 1):
            for j in range(1, W - 1):
                s = 0.0
                for a, b, l in (
                    (0, 1, 1.0),
                    (1, 0, 1.0),
                    (0, -1, 1.0),
                    (-1, 0, 1.0),
                    (1, 1, 1.41421356),
                    (-1, 1, 1.41421356),
                    (1, -1, 1.41421356),
                    (-1, -1, 1.41421356),
                ):
                    d = g[i + a, j + b] - g[i, j]
                    t = 0.5 * (tan[i, j] + tan[i + a, j + b]) * dx * l
                    if d > t:
                        s += d - t
                    elif d < -t:
                        s += d + t
                h[i, j] = g[i, j] + s * k
    return h


def shade(h, dx, az=315, el=35, z0=None):
    gy, gx = np.gradient(h, dx)
    n = np.sqrt(gx**2 + gy**2 + 1)
    a, e = math.radians(az), math.radians(el)
    L = (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))
    return np.clip((-gx * L[0] - gy * L[1] + L[2]) / n, 0, 1)


def grow(H, W, dx, X, Y, U, water, seed, steps=260, dt=1.0, K0=0.20, m=0.45, tmin=0.9, tmax=2.4, warm=None):
    h = (noise2((H, W), 60, seed + 1) * 3 + 6 + U * 30).astype(np.float64) if warm is None else warm.astype(np.float64)
    h[water] = 0
    K = K0 * np.exp(0.55 * noise2((H, W), 70, seed + 2, 4))
    T = np.clip(1.45 + 0.45 * noise2((H, W), 45, seed + 3, 5), tmin, tmax)
    for i in range(steps):
        rec, _ = flood_receivers(h.astype(np.float32), water, i)
        o = topo(rec)
        A = step(h, U.astype(np.float64), K, T, rec, o, dx, dt, m)
        if i % 65 == 64:
            print("years", i + 1, "top", round(float(h.max())), "mean", round(float(h.mean())), flush=True)
    return h, A.reshape(H, W)


# ---------------------------------------------------------------- the same on scattered points, so that no valley follows a grid
from scipy.spatial import Delaunay, cKDTree


def mesh_points(H, W, dx, x0, y0, seed):
    r = np.random.default_rng(seed)
    j, i = np.meshgrid(np.arange(W), np.arange(H))
    p = np.stack(
        [
            (j + 0.5 * (i % 2) + r.uniform(-0.38, 0.38, j.shape)) * dx + x0,
            (i + r.uniform(-0.38, 0.38, j.shape)) * dx + y0,
        ],
        -1,
    ).reshape(-1, 2)
    D = Delaunay(p)
    s = D.simplices
    e = np.concatenate([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    l = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
    e = e[l < 4 * dx]
    e = np.concatenate([e, e[:, ::-1]])
    e = e[np.argsort(e[:, 0], kind="stable")]
    ptr = np.zeros(len(p) + 1, np.int64)
    np.add.at(ptr, e[:, 0] + 1, 1)
    return p, D, np.cumsum(ptr), e[:, 1].astype(np.int32)


@njit(cache=True)
def g_receivers(h, fixed, ptr, nb, px, py):
    n = h.size
    rec = np.full(n, -1, np.int32)
    done = np.zeros(n, np.uint8)
    hk = np.empty(n * 2 + 8, np.float64)
    hi = np.empty(n * 2 + 8, np.int32)
    m = 0
    w = h.copy()
    for i in range(n):
        if fixed[i]:
            done[i] = 1
            rec[i] = i
            k = m
            m += 1
            hk[k] = h[i]
            hi[k] = i
            while k > 0:
                p = (k - 1) >> 1
                if hk[p] <= hk[k]:
                    break
                hk[p], hk[k] = hk[k], hk[p]
                hi[p], hi[k] = hi[k], hi[p]
                k = p
    while m > 0:
        z = hk[0]
        i = hi[0]
        m -= 1
        hk[0] = hk[m]
        hi[0] = hi[m]
        k = 0
        while True:
            l = 2 * k + 1
            if l >= m:
                break
            if l + 1 < m and hk[l + 1] < hk[l]:
                l += 1
            if hk[k] <= hk[l]:
                break
            hk[l], hk[k] = hk[k], hk[l]
            hi[l], hi[k] = hi[k], hi[l]
            k = l
        for q in range(ptr[i], ptr[i + 1]):
            j = nb[q]
            if done[j]:
                continue
            done[j] = 1
            rec[j] = i
            v = h[j]
            if v < z + 1e-3:
                v = z + 1e-3
            w[j] = v
            k = m
            m += 1
            hk[k] = v
            hi[k] = j
            while k > 0:
                p = (k - 1) >> 1
                if hk[p] <= hk[k]:
                    break
                hk[p], hk[k] = hk[k], hk[p]
                hi[p], hi[k] = hi[k], hi[p]
                k = p
    for i in range(n):
        if fixed[i]:
            continue
        bs = 0.0
        bj = rec[i]
        for q in range(ptr[i], ptr[i + 1]):
            j = nb[q]
            s = (w[i] - w[j]) / math.sqrt((px[i] - px[j]) ** 2 + (py[i] - py[j]) ** 2)
            if s > bs:
                bs = s
                bj = j
        rec[i] = bj
    return rec


@njit(cache=True)
def g_step(h, U, K, tm, rec, order, px, py, area, dt, m):
    n = h.size
    A = np.full(n, area, np.float64)
    for q in range(order.size - 1, -1, -1):
        i = order[q]
        if rec[i] != i:
            A[rec[i]] += A[i]
    for q in range(order.size):
        i = order[q]
        r = rec[i]
        if r == i:
            continue
        d = math.sqrt((px[i] - px[r]) ** 2 + (py[i] - py[r]) ** 2)
        F = K[i] * dt * A[i] ** m / d
        v = (h[i] + dt * U[i] + F * h[r]) / (1 + F)
        if v > h[r] + d * tm[i]:
            v = h[r] + d * tm[i]
        h[i] = v
    return A


def grow_mesh(
    H, W, dx, x0, y0, U, water, seed, steps=300, K0=0.2, m=0.45, tmin=0.9, tmax=2.4, creep=0.05, warm=None, soft=None
):
    """U and water are pictures on the grid; the answer is one too"""
    from scipy.interpolate import LinearNDInterpolator

    p, D, ptr, nb = mesh_points(H, W, dx, x0, y0, seed)
    px, py = p[:, 0].copy(), p[:, 1].copy()
    ii = np.clip((py - y0) / dx, 0, H - 1)
    jj = np.clip((px - x0) / dx, 0, W - 1)
    at = lambda a, o=1: nd.map_coordinates(a.astype(np.float64), [ii, jj], order=o, mode="nearest")
    fx = at(water, 0) > 0.5
    u = at(U)
    K = K0 * np.exp(0.45 * at(noise2((H, W), 70, seed + 2, 4))) * (1 if soft is None else at(soft))
    T = np.clip(1.45 + 0.45 * at(noise2((H, W), 45, seed + 3, 5)), tmin, tmax)
    h = (at(noise2((H, W), 60, seed + 1)) * 3 + 6 + u * 2).astype(np.float64) if warm is None else at(warm)
    h[fx] = 0
    cnt = np.diff(ptr)
    src = np.repeat(np.arange(len(p)), cnt)
    for i in range(steps):
        rec = g_receivers(h, fx, ptr, nb, px, py)
        A = g_step(h, u, K, T, rec, topo(rec), px, py, dx * dx, 1.0, m)
        if creep:
            h = np.where(
                fx, h, h + creep * (np.bincount(src, h[nb], len(p)) / cnt - h)
            )  # soil creeps, crests round off a little
        if i % 75 == 74:
            print("step", i + 1, "top", round(float(h.max())), "mean", round(float(h[~fx].mean())), flush=True)
    X, Y = np.meshgrid(np.arange(W) * dx + x0, np.arange(H) * dx + y0)
    f = LinearNDInterpolator(D, np.stack([h, A], 1))
    r = f(X, Y)
    r = np.nan_to_num(r)
    return r[..., 0], r[..., 1]
