# reel.py <folders joined by +> <first> <last>: the exposure of the whole flight, followed slowly like a camera does it; every picture developed; one film
# a picture is taken from the first folder that holds it
import sys, os, subprocess, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cam import *
from air import wisps, calm
from multiprocessing import Pool

OUT = os.environ.get("OUT", "out")
fo, a0, a1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
FPS = 24
N = a1 - a0 + 1
R_ = range(a0, a1 + 1)
T = os.path.join(tempfile.gettempdir(), "reel_" + fo.replace("+", "_"))
where = lambda f: [q for q in (f"{OUT}/{k}/f{f:04d}.npy" for k in fo.split("+")) if os.path.exists(q)]
load = lambda f: np.load(where(f)[0]).astype(np.float32)
ease = lambda x: (lambda q: q * q * (3 - 2 * q))(min(1.0, max(0.0, x)))
key = lambda f: (
    (0.19 + 0.09 * float(np.interp(f, [70, 130, 500, 560], [0, 1, 1, 0])))
    * float(np.interp(f, [0, 36, 52, 1029, 1044, 1079], [0.62, 0.62, 1, 1, 0.66, 0.62]))
)  # how bright a picture should be; darker under water


def meter(f):
    return float(np.log(expo(load(f), key(f))))


def mids(q):
    f, ex = q
    return middle(lens(load(f) * ex * balance(f), ex))


def develop(q):
    f, ex, md = q
    a = load(f)
    w = max(1 - ease((f - 22) / 12), ease((f - 1052) / 12)) if f < 200 or f > 900 else 0
    if w > 0.002:
        a = a * (1 - w) + calm(f, load, ex) * w
    elif 780 < f < 900:
        a = wisps(a, f, f"{OUT}/path.npz")
    H = int(os.environ.get("HH", "1350"))
    W = H * 4 // 5
    if a.shape[0] != H:
        a = wide(a, H, W)
    shoot(a, f, style="drone", noise=float(os.environ.get("GRAIN", ".18")), sharp=0.55, ex=ex, mid=md).save(
        f"{T}/{f - a0:05d}.png", compress_level=1
    )


def soft(e, k):
    """slowly over time, faster at the two water lines; the last picture leads into the first"""
    if len(e) != 1080:
        return nd.gaussian_filter1d(e, k, mode="nearest")
    a = nd.gaussian_filter1d(e, k, mode="wrap")
    b = nd.gaussian_filter1d(e, 3.2, mode="wrap")
    w = np.array([max(1 - ease((abs(f - 46) - 14) / 34), 1 - ease((abs(f - 1036) - 14) / 34)) for f in range(1080)])
    w = nd.gaussian_filter1d(w, 3, mode="wrap")
    return a * (1 - w) + b * w


if __name__ == "__main__":
    os.makedirs(T, exist_ok=True)
    miss = [f for f in R_ if not where(f)]
    assert not miss, f"missing pictures: {miss[:20]}"
    os.environ["OMP_NUM_THREADS"] = "1"
    with Pool(int(os.environ.get("NP", "30"))) as p:
        s = soft(np.array(p.map(meter, R_, chunksize=8)), 9)
        md = soft(np.array(p.map(mids, [(f, float(np.exp(x))) for f, x in zip(R_, s)], chunksize=4)), 14)
        p.map(develop, [(f, float(np.exp(x)), float(y)) for f, x, y in zip(R_, s, md)], chunksize=4)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            f"{T}/%05d.png",
            "-c:v",
            "libx264",
            "-crf",
            os.environ.get("CRF", "13"),
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv",
            "-movflags",
            "+faststart",
            f"{OUT}/{os.environ.get('NAME', 'film')}.mp4",
        ],
        check=True,
    )
    print("film", N, "pictures")
