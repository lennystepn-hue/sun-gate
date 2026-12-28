# join.py <picture.mp4> <out.mp4>: quiet words in the picture, exactly when they are spoken, and the sound
import subprocess, sys, os, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
FPS, W, H = 24, 1080, 1350
pic, out = sys.argv[1], sys.argv[2]
F = ImageFont.truetype(os.environ.get("FONT", "C:/Windows/Fonts/segoeuisl.ttf"), 45)
TR = 1.2
L = [
    (0, [[("what", 0.32), ("if...", 0.68)]], 1.55),
    (
        0,
        [
            [("we", 3.0), ("could", 3.10), ("generate", 3.41), ("anything", 3.93)],
            [("we", 6.0), ("ever", 6.31), ("dreamed", 6.65), ("of?", 7.13)],
        ],
        8.2,
    ),
    (0, [[("oh...", 40.16), ("wait.", 41.97)]], 42.95),
    (0, [[("we", 43.85), ("can.", 44.09)]], 45.0),
]
wd = lambda t: sum(F.getlength(c) + TR for c in t) - TR
SP = 14
CH = 260
Y0 = 985
pos = []
for t0, rows, end in L:
    for ri, r in enumerate(rows):
        x = W / 2 - (sum(wd(w) for w, _ in r) + SP * (len(r) - 1)) / 2
        y = 90 + ri * 62 - (len(rows) - 1) * 31
        for w, t in r:
            pos.append((w, x, y, t0 + t, t0 + end))
            x += wd(w) + SP


def frame(i):
    t = i / FPS
    im = Image.new("L", (W, CH), 0)
    d = ImageDraw.Draw(im)
    any_ = False
    for w, x, y, a, b in pos:
        k = min(1, max(0, (t - a + 0.04) / 0.22)) * min(1, max(0, (b - t) / 0.32))
        if k <= 0:
            continue
        any_ = True
        q = x
        for c in w:
            d.text((q, y), c, font=F, fill=int(255 * k))
            q += F.getlength(c) + TR
    if not any_:
        return bytes(W * CH * 4)
    s = np.asarray(im.filter(ImageFilter.GaussianBlur(9)), np.float32) / 255
    a = np.asarray(im, np.float32) / 255
    sh = np.clip(s * 1.6, 0, 1) * 0.62
    al = a * 0.96 + sh * (1 - a * 0.96)
    rgb = np.where(al > 0, a * 0.96 / np.maximum(al, 1e-4) * 252, 0)
    return np.dstack([rgb] * 3 + [al * 255]).astype(np.uint8).tobytes()


p = subprocess.Popen(
    [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        pic,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{W}x{CH}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        os.path.join(HERE, "mix.wav"),
        "-filter_complex",
        f"[0:v][1:v]overlay=0:{Y0}:format=auto,format=yuv420p[v]",
        "-map",
        "[v]",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        sys.argv[3] if len(sys.argv) > 3 else "15",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        "-t",
        "45",
        out,
    ],
    stdin=subprocess.PIPE,
)
for i in range(1080):
    p.stdin.write(frame(i))
p.stdin.close()
p.wait()
print("joined", out, os.path.getsize(out) // 1000000, "MB")
