# mix.py: voice only at both ends, the score cut to the flight, animals along the way, both ends under water so that it loops. each bubble rings at a pitch of its own. writes mix.wav (45 s)
import numpy as np, os
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.ndimage import gaussian_filter1d as gf, maximum_filter1d, uniform_filter1d

os.chdir(os.path.dirname(os.path.abspath(__file__)))
SR = 48000
LEN = 45.0
N = int(LEN * SR)
T = np.arange(N) / SR
db = lambda x: 10 ** (x / 20)
L = lambda tt, v: np.interp(T, tt, v)[:, None]
OUT, IN, HIT = 46 / 24, 1037 / 24, 23.90
lp = lambda x, f, n=2: sosfilt(butter(n, f, fs=SR, output="sos"), x, axis=0)
hp = lambda x, f, n=2: sosfilt(butter(n, f, "highpass", fs=SR, output="sos"), x, axis=0)


def rd(p):
    x = wavfile.read(p)[1].astype(float) / 32768
    return np.stack([x, x], 1) if x.ndim == 1 else x


def norm(x, rms=0.1):
    return x / (np.sqrt((x**2).mean()) + 1e-9) * rms


ufl = uniform_filter1d


def uniform_filter1d(x, n):
    return np.maximum(ufl(x, n), 0) if x.min() >= 0 else ufl(x, n)


def lead(x, rms=0.1):
    """level of the part that sounds, not of the silence around it"""
    e = np.sqrt(uniform_filter1d((x**2).mean(1), int(0.05 * SR)))
    return x / (np.sqrt((e[e > e.max() * 0.25] ** 2).mean()) + 1e-9) * rms


def loop(x, k=0.8, n=N):
    m = int(k * SR)
    f = np.sqrt(np.linspace(0, 1, m))[:, None]
    h = x[: len(x) - m].copy()
    h[:m] = h[:m] * f + x[len(x) - m :] * f[::-1]
    return np.tile(h, (int(np.ceil(n / len(h))), 1))[:n]


def at(x, t, g=1.0, fi=0.02, fo=0.3):
    o = np.zeros((N, 2))
    x = x.copy()
    a, b = int(fi * SR), int(fo * SR)
    x[:a] *= np.linspace(0, 1, a)[:, None]
    x[-b:] *= (np.linspace(1, 0, b) ** 1.5)[:, None]
    i = int(t * SR)
    if i < 0:
        x = x[-i:]
        i = 0
    n = min(len(x), N - i)
    o[i : i + n] = x[:n] * g
    return o


rg = np.random.default_rng(1)


def room(sec, decay, lo, hi, pre=0.0):
    q = np.arange(int(sec * SR)) / SR
    r = np.stack([lp(hp(rg.standard_normal(len(q)), lo), hi) * np.exp(-q * decay) for _ in range(2)], 1)
    r /= np.sqrt((r**2).sum(0))
    return np.concatenate([np.zeros((int(pre * SR), 2)), r])


wet = lambda x, ir: np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in (0, 1)], 1)
VAL, HALL = room(3.2, 1.7, 180, 3600, 0.11), room(2.4, 2.9, 220, 4600, 0.02)


def animal(f, t, g, pan, far, cut=20000.0, a=0.0, b=None):
    """one call: it comes from a place, passes from pan[0] to pan[1], and the valley answers"""
    x = rd(f"sfx/{f}.wav")[int(a * SR) : None if b is None else int(b * SR)]
    x = hp(lead(x), 140)
    x = lp(x, cut) if cut < 19000 else x
    x = np.tanh(x / 0.30) * 0.30
    x = np.concatenate([x, np.zeros((int(2.6 * SR), 2))])
    k = np.linspace(pan[0], pan[1], len(x))
    mo = x.mean(1)
    th = (k + 1) * np.pi / 4
    d = np.stack([mo * np.cos(th), mo * np.sin(th)], 1) * 1.25 * 0.75 + x * 0.25
    return at(d * (1 - far * 0.75) + wet(d, VAL) * far * 0.75, t, g, 0.03, 0.8)


P = np.load(os.environ.get("OUT", "../out") + "/path3.npz")
sp = P["sp"][1:1081]
tf = np.arange(1080) / 24
S = {}
dry = L([0, OUT - 0.15, OUT + 0.10, IN - 0.16, IN + 0.10, 45], [0, 0, 1, 1, 0, 0])
drown = 1 - dry
# the score: starts with the first breath of air; six beats are taken out at 3.3 s; the great entry falls on the way out of the rock
raw = rd("music/stimme.wav")
LAG = 2.06
off = HIT - (24.47 - LAG)
one = at(raw, off, 1, 0.001, 0.3)
two = at(raw[int(LAG * SR) :], off, 1, 0.001, 0.3)
c = off + 3.3
w = L([c - 0.15, c + 0.15], [0, np.pi / 2])
m = one * np.cos(w) + two * np.sin(w)
print("score from", round(off, 2), "joined at", round(c, 2))
e = np.sqrt(uniform_filter1d((m**2).mean(1), int(0.02 * SR)))
a, b = int(23.4 * SR), int(24.4 * SR)
st = a + int(np.argmax(np.diff(20 * np.log10(e[a:b:480] + 1e-4), prepend=20 * np.log10(e[a] + 1e-4)))) * 480
print("great entry at", round(st / SR, 2))
mg = L(
    [0, 2.4, 3.0, 7.4, 8.4, 17, 20.5, 23.5, 23.9, 32, 36, 41.0, 45],
    [db(1.5), db(1.5), db(-1), db(-1), db(-2.5), db(-1.0), db(1.5), db(1), db(2.6), db(1.6), db(1.2), db(2.0), db(2.0)],
)
m = m * mg
q_ = L([39.55, 40.05, 42.5, 43.12, 43.2], [0, 1, 1, 0.55, 0.55])
m = m * (1 - q_) + lp(m, 750) * q_ * 0.50
deep = lp(m, 330, 3)
S["music"] = m * dry + deep * drown * L([IN, IN + 0.1, 44.2, 44.95], [1.0, 0.95, 0.55, 0])
suck = lp(raw[int(0.12 * SR) : int(1.32 * SR)][::-1], 1400)
S["suck"] = at(suck, OUT - 1.2, 0.34, 0.5, 0.004) * L([0.38, 1.0, OUT], [0.0, 0.35, 1])
# under water: one piece of sound that runs from the end of the film into its beginning
u = loop(norm(rd("sfx/under.wav")), 1.0, int(4 * SR))
wl = lead(rd("sfx/whale.wav"))[int(0.35 * SR) :]
wl = lp(wl, 1500)
wl = wl * 0.6 + wet(wl, HALL) * 0.6
tail = LEN - IN
ub = np.zeros((N, 2))
wh = np.zeros((N, 2))
i = int(IN * SR)
ub[i:] = u[: N - i]
ub[: int((OUT + 0.1) * SR)] = u[N - i : N - i + int((OUT + 0.1) * SR)]
wh[i:] = wl[: N - i]
wh[: int((OUT + 0.1) * SR)] = wl[N - i : N - i + int((OUT + 0.1) * SR)]
S["under"] = ub * drown * 1.15 * L([0, OUT - 0.5, OUT, IN, IN + 0.5, 45], [1, 1, 0.7, 0.5, 1, 1])
S["whale"] = wh * drown * 0.42
S["breach"] = at(lead(rd("sfx/breach.wav")), OUT - 0.16, 1.05, 0.05, 0.8)
S["plunge"] = at(lead(rd("sfx/plunge.wav")), IN - 0.14, 1.15, 0.06, 0.6) * L(
    [IN - 0.14, IN + 0.45, IN + 1.4, 45], [1, 0.8, 0.35, 0.12]
)


def drops(times, radii, gains, pans, rise, damp):
    """a bubble of air rings like a small bell: the smaller, the higher (3.26 / radius). one tone for each"""
    o = np.zeros((N, 2))
    for t, r, g_, p, q, d in zip(times, radii, gains, pans, rise, damp):
        f0 = 3.26 / r
        n = int(min(0.35, 7 / d) * SR)
        i = int(t * SR)
        if i < 0 or i + n >= N:
            continue
        k = np.arange(n) / SR
        y = np.sin(2 * np.pi * (f0 * k + 0.5 * f0 * q * k * k)) * np.exp(-d * k) * np.minimum(1, k / 0.0012)
        th = (p + 1) * np.pi / 4
        o[i : i + n] += (y * g_)[:, None] * [np.cos(th), np.sin(th)]
    return o


rb = np.random.default_rng(12)
n_ = 1500
tb = np.where(rb.random(n_) < 0.72, IN - 0.02 + rb.gamma(2.2, 0.11, n_), IN + rb.exponential(0.75, n_))
rr_ = rb.lognormal(np.log(1.7e-3), 0.62, n_).clip(0.5e-3, 1.1e-2)
S["fizz"] = (
    lp(
        drops(
            tb,
            rr_,
            0.034 * (rr_ / 2e-3) ** 0.9 * rb.uniform(0.3, 1, n_),
            rb.uniform(-0.9, 0.9, n_),
            rb.uniform(0, 3, n_),
            9 + 0.13 * 3.26 / rr_ * 0.4,
        ),
        5200,
    )
    * 1.0
)
n_ = 70
tb = OUT + 0.12 + rb.gamma(1.7, 0.55, n_)
rr_ = rb.lognormal(np.log(2.1e-3), 0.42, n_).clip(0.9e-3, 6e-3)
S["drip"] = drops(
    tb,
    rr_,
    0.120 * rb.uniform(0.2, 1, n_) * np.exp(-(tb - OUT) / 1.6),
    rb.uniform(-0.8, 0.8, n_),
    rb.uniform(4, 14, n_),
    rb.uniform(28, 60, n_),
)
S["drip"] = S["drip"] + wet(S["drip"], HALL) * 0.25
# the way: air, lake, wood, rock, clouds, sea
sp_ = L(tf, np.clip(gf(sp, 10) / 48, 0.4, 1.4))
S["wind"] = (
    lp(loop(norm(rd("sfx/wind.wav"))), 3000)
    * sp_**2
    * dry
    * L(
        [0, 1.8, 3.2, 7, 17, 21, 22.2, 23.7, 24.3, 27, 32, 36, 38, 42.4, 43],
        [0, 0.10, 0.22, 0.24, 0.24, 0.34, 0.12, 0.05, 0.55, 0.34, 0.40, 0.55, 0.32, 0.34, 0.5],
    )
)
S["lake"] = loop(norm(rd("sfx/lake.wav"))) * dry * L([1.6, 2.4, 6.4, 8.2], [0, 0.40, 0.40, 0])
S["trees"] = loop(norm(rd("sfx/trees.wav"))) * L([6.4, 8, 15, 18.5], [0, 0.20, 0.20, 0])
S["birds"] = hp(loop(norm(rd("sfx/birds.wav"), 0.1), 1.2), 900) * L([4.6, 7.4, 14.6, 17.6], [0, 0.70, 0.62, 0])
S["birds"] = S["birds"] * 0.8 + wet(S["birds"], VAL) * 0.3
S["raven"] = animal("raven", 7.7, 0.74, (-0.7, 0.5), 0.45)
S["wood"] = animal("wood", 9.55, 0.54, (0.75, 0.9), 0.4)
S["owl"] = animal("owl", 11.3, 0.84, (-0.8, -0.6), 0.5)
S["elk"] = animal("elk", 12.6, 0.92, (0.5, 0.15), 0.6)
S["wolf"] = animal("wolf", 16.3, 0.60, (-0.35, -0.1), 0.85, 2600.0)
S["cave"] = at(norm(rd("sfx/cave.wav")), 20.9, 0.55, 0.9, 2.4) * L([20.9, 22, 23.7, 24.1], [0, 1, 0.8, 0])
S["riser"] = at(norm(rd("sfx/riser.wav")), 16.6, 0.36, 2.0, 0.10)
S["burst"] = at(norm(rd("sfx/burst.wav"), 0.13), HIT - 0.03, 0.80, 0.01, 2.0)
S["flock"] = at(lead(rd("sfx/flock.wav")), 23.6, 1.5, 0.02, 0.8)
S["eagle"] = animal("eagle", 27.0, 0.95, (0.7, -0.5), 0.55)
S["cloud"] = at(norm(rd("sfx/cloud.wav")), 31.7, 0.60, 1.0, 2.0)
S["sea"] = loop(norm(rd("sfx/sea.wav"))) * dry * L([35.6, 37.4, 42.9, 45], [0, 0.55, 0.62, 0.62])
S["gull"] = at(hp(lead(hp(rd("sfx/gull.wav"), 500)), 500), 37.2, 0.22, 0.8, 2.0) * dry
# the voice
V = [
    ("a2", 0.12, 0.092, 0, None),
    ("b2", 2.85, 0.086, 0, 4.95),
    ("c3", 40.05, 0.128, 0, None),
    ("d3", 43.72, 0.128, 0, 1.1),
]
vo = np.zeros((N, 2))
act = np.zeros(N)
for f, t, g_, a, b in V:
    x = rd(f"vo/{f}.wav")[int(a * SR) : None if b is None else int(b * SR)]
    x = hp(x, 75)
    x = x + 0.25 * lp(x, 220)
    a_ = np.abs(x[:, 0])
    e = np.sqrt(gf(a_**2, 0.022 * SR))
    x = x * (np.maximum(e, 0.012)[:, None] / 0.1) ** -0.30
    x = lead(x, g_ * 1.25)
    vo += at(x, t, 1, 0.01, 0.08)
    q = np.nonzero(e > 0.02)[0]
    s0, s1 = t + q[0] / SR, t + q[-1] / SR
    print(f, "speaks", round(s0, 2), round(s1, 2))
    act = np.maximum(act, np.interp(T, [s0 - 0.3, s0, s1, s1 + 0.7], [0, 1, 1, 0]))
S["voice"] = vo + wet(vo, HALL) * 0.17
an = np.zeros(N)
for k in ("raven", "wood", "owl", "elk", "wolf", "eagle"):
    e = np.sqrt(uniform_filter1d((S[k] ** 2).mean(1), int(0.12 * SR)))
    an = np.maximum(an, np.clip(e / (e.max() * 0.5), 0, 1))
an = gf(maximum_filter1d(an, int(0.25 * SR)), 0.12 * SR)
S["music"] = S["music"] * (1 - 0.42 * an)[:, None]
duck = (1 - act * np.interp(T, [0, OUT, OUT + 0.2, 39, 40, 42.6, 43.4], [0.50, 0.50, 0.52, 0.52, 0.62, 0.62, 0.55]))[
    :, None
]
FIX = ("voice", "breach", "plunge", "fizz", "drip")
FG = L(
    [0, 1.8, 2.8, 20.5, 23.6, 23.9, 31, 36, 43.0, 43.25, 45],
    [1, 1, db(2.6), db(2.4), db(1), db(-1.0), db(0.6), db(-0.8), db(-0.6), 1, 1],
)
mix = sum((v if k in FIX else v * duck) for k, v in S.items())
mix = mix * FG
mix[:240] *= np.linspace(0.3, 1, 240)[:, None]
mix[-240:] *= np.linspace(1, 0.3, 240)[:, None]
rms = lambda x: 20 * np.log10(np.sqrt((x**2).mean()) + 1e-6)
print("by second", [round(rms(mix[i * SR : (i + 1) * SR])) for i in range(45)])
for f, t0, t1 in (
    ("voice", 0.4, 1.2),
    ("voice", 3.0, 7.3),
    ("voice", 40.1, 42.3),
    ("voice", 43.8, 44.4),
    ("raven", 8.2, 9.2),
    ("wood", 10.2, 11.4),
    ("owl", 11.3, 13.4),
    ("elk", 12.8, 16),
    ("wolf", 16.4, 19),
    ("flock", 24.4, 27),
    ("eagle", 27.3, 28.7),
):
    i, j = int(t0 * SR), int(t1 * SR)
    print(f, "over the rest", round(rms((S[f] * FG)[i:j]) - rms((mix - S[f] * FG)[i:j]), 1), "dB")
print(
    "levels",
    {
        k: round(rms(S[k][int(a * SR) : int(b * SR)]))
        for k, a, b in (
            ("drip", 2, 4),
            ("breach", 1.8, 2.8),
            ("fizz", 43.2, 44.2),
            ("plunge", 43.2, 44.2),
            ("under", 43.5, 44.5),
            ("voice", 43.8, 44.4),
        )
    },
)
x = mix * db(float(os.environ.get("GAIN", "-1.4")))
C = 0.84
need = np.minimum(1, C / np.maximum(maximum_filter1d(np.abs(x).max(1), int(0.008 * SR)), 1e-6))
g = np.minimum(uniform_filter1d(need, int(0.006 * SR)), need)
rel = -maximum_filter1d(-g, int(0.05 * SR))
g = np.minimum(uniform_filter1d(rel, int(0.05 * SR)), need)
print(
    "limiter at most",
    round(-20 * np.log10(g.min()), 1),
    "dB, over 1 dB for",
    round(float((g < 0.89).mean() * 45), 1),
    "s, at",
    [round(float(v), 1) for v in np.unique(np.round(T[g < 0.7], 0))],
)
x = x * g[:, None]
wavfile.write("mix.wav", SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
