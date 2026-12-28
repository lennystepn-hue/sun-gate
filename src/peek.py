# peek.py <folder> <pictures, comma or a-b> <name> [width] [columns]: developed small, side by side
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cam import *

OUT = os.environ.get("OUT", "out")
from PIL import Image, ImageDraw
from multiprocessing import Pool

fo, FR, name = sys.argv[1:4]
w = int(sys.argv[4]) if len(sys.argv) > 4 else 480
n = int(sys.argv[5]) if len(sys.argv) > 5 else 4
FR = [
    i for p in FR.split(",") for i in (range(int(p.split("-")[0]), int(p.split("-")[1]) + 1) if "-" in p else [int(p)])
]


def one(f):
    a = np.load(f"{OUT}/{fo}/f{f:04d}.npy").astype(np.float32)
    ex = expo(a, 0.15) * float(os.environ.get("EX", "1"))
    return shoot(a, f, style="drone", noise=0, sharp=0.55, ex=ex).resize((w, w * 5 // 4), Image.LANCZOS)


if __name__ == "__main__":
    with Pool(16) as p:
        I = p.map(one, FR)
    S = Image.new("RGB", (n * w, -(-len(I) // n) * w * 5 // 4))
    for k, (i, f) in enumerate(zip(I, FR)):
        ImageDraw.Draw(i).text((8, 6), str(f), fill=(255, 60, 60))
        S.paste(i, (k % n * w, k // n * w * 5 // 4))
    S.save(f"{OUT}/{name}.jpg", quality=92)
    print("ok", len(I))
