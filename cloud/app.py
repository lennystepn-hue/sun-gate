# the whole film on rented graphics cards (modal.com). this costs money: about 10 dollars for everything at full quality
#   python -m modal run cloud/app.py::world          the mountain, the sky, the flight (a few minutes)
#   python -m modal run cloud/app.py::film           all pictures, then film.mp4 in the volume "sun-gate"
#   python -m modal run cloud/app.py::sh --cmd "python /s/peek.py above 60,300,528 look"
import os, subprocess, time, modal

app = modal.App("sun-gate")
vol = modal.Volume.from_name("sun-gate", create_if_missing=True)
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
apt = (
    "curl",
    "xz-utils",
    "ffmpeg",
    "libx11-6",
    "libxi6",
    "libxxf86vm1",
    "libxfixes3",
    "libxrender1",
    "libgl1",
    "libegl1",
    "libsm6",
    "libice6",
    "libxkbcommon0",
    "libgomp1",
)
cpu = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(*apt)
    .pip_install("numpy", "scipy", "pillow", "numba", "scikit-image")
)
gpu = cpu.pip_install("torch", extra_index_url="https://download.pytorch.org/whl/cu128").run_commands(
    "mkdir -p /opt/blender && curl -sL https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz | tar xJ -C /opt/blender --strip-components=1",
    "/opt/blender/blender --version",
)
if modal.is_local():
    cpu, gpu = [i.add_local_dir(SRC, "/s", ignore=["__pycache__"]) for i in (cpu, gpu)]
BL = "timeout 1500 /opt/blender/blender -b --factory-startup -P"


def go(cmd):
    vol.reload()
    t = time.time()
    p = subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "OUT": "/v", "PY": "/usr/local/bin/python"},
        cwd="/v",
    )
    L = []
    for l in p.stdout:
        if "HIPEW" in l or "OptiX init" in l or "Saved:" in l:
            continue
        L.append(l.rstrip()[:300])
        print(L[-1], flush=True)
    p.wait()
    vol.commit()
    return p.returncode, round(time.time() - t, 1), L[-5:]


@app.function(image=cpu, cpu=32, memory=98304, volumes={"/v": vol}, timeout=3600)
def c(cmd):
    return go(cmd)


@app.function(
    image=gpu,
    gpu=os.environ.get("GPU", "L40S").split(","),
    cpu=8,
    memory=32768,
    volumes={"/v": vol},
    timeout=5400,
    retries=1,
    max_containers=10,
)
def g(cmd):
    return go(cmd)


@app.local_entrypoint()
def sh(cmd: str, on: str = "c"):
    print((g if on == "g" else c).remote(cmd))


@app.local_entrypoint()
def world():
    for n in ("main1", "main2", "path", "rock", "far", "ends"):
        print(n, *c.remote(f"python /s/{n}.py")[:2], flush=True)
    print("sky", *g.remote(f"{BL} /s/sky.py")[:2])


@app.local_entrypoint()
def film(spp: int = 64, size: int = 36):
    A = [
        f"{BL} /s/scene.py -- {a}-{min(1042, a + size - 1)} {spp} 100 above 2>&1 | grep -aE 'rror|fog died|RENDER .*[05]0 '"
        for a in range(41, 1043, size)
    ]  # everything above the water
    for r in g.starmap([(x,) for x in A], order_outputs=False):
        print(*r[:2], flush=True)
    for r in g.starmap(
        [
            (f"NSUB=10 KS=32 python /s/cross.py {p} glass above",)
            for p in (
                "1028-1040",
                "1041-1053",
                "1054-1066",
                "1067-1079,0-3",
                "4-16",
                "17-29",
                "30-41",
                "42-52",
                "53-125",
            )
        ],
        order_outputs=False,
    ):
        print(*r[:2], flush=True)  # everything through wet glass
    print(c.remote("python /s/reel.py glass+above 0 1079"))
