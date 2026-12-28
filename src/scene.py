# scene.py -- <pictures: a,b,c or a-b> <samples> <percent> <folder>: the whole world, lit by the sun and the sky; air and clouds come from fog.py
import bpy, bmesh, sys, os, math, time, subprocess, tempfile, numpy as np
from mathutils import Vector, Matrix
from numpy.random import default_rng

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mat import M
import near as skin
import atexit

A = sys.argv[sys.argv.index("--") + 1 :]
FR = [
    i
    for p in A[0].split(",")
    for i in (range(int(p.split("-")[0]), int(p.split("-")[1]) + 1) if "-" in p else [int(p)])
]
SPP, PCT, FOLD = int(A[1]), int(A[2]), A[3]
OUT = os.environ.get("OUT", "out")
D = f"{OUT}/{FOLD}"
os.makedirs(D, exist_ok=True)
FR = [f for f in FR if not os.path.exists(f"{D}/f{f:04d}.npy")]
t0 = time.time()
say = lambda *a: print("note", *a, round(time.time() - t0, 1), "s", flush=True)
if not FR:
    say("nothing to do")
    sys.exit()
SHM = f"/dev/shm/fog{os.getpid()}"
os.makedirs(SHM, exist_ok=True)
env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
FOG = subprocess.Popen(
    [
        os.environ.get("PY", "python3"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "fog.py"),
        ",".join(map(str, FR)),
        SHM,
    ],
    env=env,
)
atexit.register(FOG.kill)
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
C = S.collection
SUN_EL = math.radians(12.0)
PJ = dict(np.load(f"{OUT}/{os.environ.get('PTH', 'path3')}.npz"))
SK = np.load(f"{OUT}/sky.npz")
NS, NX, FW, FH, D0, DM = (
    48,
    8,
    int(os.environ.get("FW", "1080")),
    int(os.environ.get("FW", "1080")) * 5 // 4,
    3.0,
    30000.0,
)

# ---------------------------------------------------------------- the air, as a group every material ends in
IMF = bpy.data.images.new("fog", 8, 8, float_buffer=True, alpha=True)
CAMN = {"eye": []}


def fog_group():
    g = bpy.data.node_groups.new("air", "ShaderNodeTree")
    I, O_, lk = g.interface.new_socket, g.nodes.new, g.links.new
    for n, t, io in (
        ("Rel", "Vector", "INPUT"),
        ("Pz", "Float", "INPUT"),
        ("Sky", "Float", "INPUT"),
        ("T", "Float", "OUTPUT"),
        ("L", "Color", "OUTPUT"),
    ):
        I(n, in_out=io, socket_type="NodeSocket" + t)
    gi, go = O_("NodeGroupInput"), O_("NodeGroupOutput")

    def m(op, a, b=0.0, c=0.0):
        n = O_("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b, c)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                lk(v, n.inputs[i])
        return n.outputs[0]

    def vm(op, a, b=None, out=0):
        n = O_("ShaderNodeVectorMath")
        n.operation = op
        lk(a, n.inputs[0])
        if b is not None:
            lk(b, n.inputs[1])
        return n.outputs[out]

    def scale(a, s):
        n = O_("ShaderNodeVectorMath")
        n.operation = "SCALE"
        lk(a, n.inputs[0])
        lk(s, n.inputs[3])
        return n.outputs[0]

    def val(k):
        n = O_("ShaderNodeValue")
        CAMN[k] = n.outputs[0]
        return n.outputs[0]

    def vec(k):
        n = O_("ShaderNodeCombineXYZ")
        CAMN[k] = n
        return n.outputs[0]

    cl = lambda a, b, x: m("MINIMUM", m("MAXIMUM", x, a), b)
    lp = O_("ShaderNodeLightPath")
    cam = lp.outputs["Is Camera Ray"]
    gl = m(
        "MULTIPLY", m("MAXIMUM", lp.outputs["Is Glossy Ray"], lp.outputs["Is Singular Ray"]), m("SUBTRACT", 1.0, cam)
    )
    sx = O_("ShaderNodeSeparateXYZ")
    lk(gi.outputs["Rel"], sx.inputs[0])
    cz = val("cz")
    sky = gi.outputs["Sky"]
    # seen in the water, a thing stands on its head: its mirror image is looked at instead
    zm = m("SUBTRACT", m("MULTIPLY", gi.outputs["Pz"], -1.0), m("MULTIPLY", cz, m("SUBTRACT", 1.0, sky)))
    zz = m("ADD", m("MULTIPLY", sx.outputs[2], cam), m("MULTIPLY", zm, m("SUBTRACT", 1.0, cam)))
    cb = O_("ShaderNodeCombineXYZ")
    lk(sx.outputs[0], cb.inputs[0])
    lk(sx.outputs[1], cb.inputs[1])
    lk(zz, cb.inputs[2])
    v = cb.outputs[0]
    d = vm("LENGTH", v, out=1)
    c = m("MAXIMUM", vm("DOT_PRODUCT", v, vec("f"), 1), m("MULTIPLY", d, 0.02))
    u = m("DIVIDE", m("DIVIDE", vm("DOT_PRODUCT", v, vec("r"), 1), c), val("tx"))
    w = m("DIVIDE", m("DIVIDE", vm("DOT_PRODUCT", v, vec("u"), 1), c), val("ty"))
    fu = cl(0.75 / FW, 1 - 0.75 / FW, m("MULTIPLY_ADD", u, 0.5, 0.5))
    fv = cl(0.75 / FH, 1 - 0.75 / FH, m("MULTIPLY_ADD", w, 0.5, 0.5))
    NY = NS // NX

    def look(dist):
        s = cl(
            0.0,
            NS - 1.001,
            m(
                "MULTIPLY",
                m("LOGARITHM", m("ADD", 1.0, m("DIVIDE", dist, D0)), math.e),
                (NS - 1) / math.log(1 + DM / D0),
            ),
        )
        k = m("FLOOR", s)
        fr = m("SUBTRACT", s, k)
        R = []
        for q in (0.0, 1.0):
            kk = m("ADD", k, q)
            row = m("FLOOR", m("DIVIDE", m("ADD", kk, 0.01), NX))
            colm = m("SUBTRACT", kk, m("MULTIPLY", row, NX))
            e = O_("ShaderNodeCombineXYZ")
            lk(m("DIVIDE", m("ADD", colm, fu), NX), e.inputs[0])
            lk(m("SUBTRACT", 1.0, m("DIVIDE", m("ADD", row, m("SUBTRACT", 1.0, fv)), NY)), e.inputs[1])
            t = O_("ShaderNodeTexImage")
            t.image = IMF
            t.interpolation = "Linear"
            t.extension = "EXTEND"
            lk(e.outputs[0], t.inputs[0])
            R.append((t.outputs[0], t.outputs[1]))
        mx = O_("ShaderNodeMix")
        mx.data_type = "RGBA"
        lk(fr, mx.inputs[0])
        lk(R[0][0], mx.inputs[6])
        lk(R[1][0], mx.inputs[7])
        return mx.outputs[2], m("ADD", m("MULTIPLY", R[0][1], m("SUBTRACT", 1.0, fr)), m("MULTIPLY", R[1][1], fr))

    far = m("ADD", m("MULTIPLY", d, m("SUBTRACT", 1.0, sky)), m("MULTIPLY", sky, DM * 0.999))
    L, T = look(far)
    dn = m("MAXIMUM", m("DIVIDE", m("MULTIPLY", zz, -1.0), m("MAXIMUM", d, 1e-6)), 1e-4)
    L1, T1 = look(m("MINIMUM", m("DIVIDE", cz, dn), far))
    T1 = m("MAXIMUM", T1, 0.02)
    L2 = scale(vm("SUBTRACT", L, L1), m("DIVIDE", 1.0, T1))
    T2 = cl(0.0, 1.0, m("DIVIDE", T, T1))
    rest = m("SUBTRACT", 1.0, m("ADD", cam, gl))
    lk(m("ADD", m("ADD", m("MULTIPLY", T, cam), m("MULTIPLY", T2, gl)), rest), go.inputs["T"])
    lk(vm("ADD", scale(L, cam), scale(L2, gl)), go.inputs["L"])
    return g


AIR = fog_group()


def wrap(mt):
    """the light of a surface, dimmed by the air in front of it, plus the light of that air"""
    t = mt.node_tree
    N, lk = t.nodes.new, t.links.new
    o = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL")
    s = o.inputs["Surface"].links[0].from_socket
    ge = N("ShaderNodeNewGeometry")
    cp = N("ShaderNodeCombineXYZ")
    CAMN["eye"].append(cp)
    sb = N("ShaderNodeVectorMath")
    sb.operation = "SUBTRACT"
    lk(ge.outputs[0], sb.inputs[0])
    lk(cp.outputs[0], sb.inputs[1])
    sp = N("ShaderNodeSeparateXYZ")
    lk(ge.outputs[0], sp.inputs[0])
    a = N("ShaderNodeGroup")
    a.node_tree = AIR
    lk(sb.outputs[0], a.inputs["Rel"])
    lk(sp.outputs[2], a.inputs["Pz"])
    k = N("ShaderNodeEmission")
    k.inputs[1].default_value = 0
    mx = N("ShaderNodeMixShader")
    lk(a.outputs["T"], mx.inputs[0])
    lk(k.outputs[0], mx.inputs[1])
    lk(s, mx.inputs[2])
    e = N("ShaderNodeEmission")
    lk(a.outputs["L"], e.inputs[0])
    ad = N("ShaderNodeAddShader")
    lk(mx.outputs[0], ad.inputs[0])
    lk(e.outputs[0], ad.inputs[1])
    lk(ad.outputs[0], o.inputs["Surface"])
    mt.cycles.emission_sampling = "NONE"
    return mt


# ---------------------------------------------------------------- sky and sun
w = bpy.data.worlds.new("w")
S.world = w
w.use_nodes = True
t = w.node_tree
t.nodes.clear()
N, lk = t.nodes.new, t.links.new
k = N("ShaderNodeTexSky")
k.sky_type = "MULTIPLE_SCATTERING"
k.sun_elevation = SUN_EL
k.sun_rotation = 0
k.altitude = 200
k.sun_disc = False
for p, v in (("air_density", 1.0), ("aerosol_density", 0.55), ("ozone_density", 1.6)):
    if hasattr(k, p):
        setattr(k, p, v)
tc = N("ShaderNodeTexCoord")
sp = N("ShaderNodeSeparateXYZ")
lk(tc.outputs["Generated"], sp.inputs[0])
a = N("ShaderNodeGroup")
a.node_tree = AIR
a.inputs["Sky"].default_value = 1
lk(tc.outputs["Generated"], a.inputs["Rel"])
lk(sp.outputs[2], a.inputs["Pz"])
dt = N("ShaderNodeVectorMath")
dt.operation = "DISTANCE"
dt.inputs[1].default_value = (0, math.cos(SUN_EL), math.sin(SUN_EL))
lk(tc.outputs["Generated"], dt.inputs[0])
lt = N("ShaderNodeMath")
lt.operation = "LESS_THAN"
lt.inputs[1].default_value = 0.00465
lk(dt.outputs[1], lt.inputs[0])
lp = N("ShaderNodeLightPath")
ml = N("ShaderNodeMath")
ml.operation = "MULTIPLY"
lk(lt.outputs[0], ml.inputs[0])
lk(lp.outputs["Is Camera Ray"], ml.inputs[1])
E_ = SK["sun"]
e0 = N("ShaderNodeVectorMath")
e0.operation = "SCALE"
e0.inputs[0].default_value = tuple(float(x) * 540 for x in E_)
mt_ = N("ShaderNodeMath")
mt_.operation = "MULTIPLY"
lk(ml.outputs[0], mt_.inputs[0])
lk(a.outputs["T"], mt_.inputs[1])
lk(mt_.outputs[0], e0.inputs[3])
ad = N("ShaderNodeVectorMath")
ad.operation = "ADD"
lk(k.outputs[0], ad.inputs[0])
lk(e0.outputs[0], ad.inputs[1])
sc = N("ShaderNodeVectorMath")
sc.operation = "SCALE"
lk(ad.outputs[0], sc.inputs[0])
lk(a.outputs["T"], sc.inputs[3])
a2 = N("ShaderNodeVectorMath")
a2.operation = "ADD"
lk(sc.outputs[0], a2.inputs[0])
lk(a.outputs["L"], a2.inputs[1])
b = N("ShaderNodeBackground")
lk(a2.outputs[0], b.inputs[0])
o = N("ShaderNodeOutputWorld")
lk(b.outputs[0], o.inputs[0])
w.cycles.sampling_method = "MANUAL"
w.cycles.sample_map_resolution = 512
l = bpy.data.lights.new("sun", "SUN")
l.angle = 0.0093
l.energy = float(E_.max())
l.color = tuple(float(x) for x in E_ / E_.max())
so = bpy.data.objects.new("sun", l)
C.objects.link(so)
so.rotation_euler = Vector((0, -math.cos(SUN_EL), -math.sin(SUN_EL))).to_track_quat("-Z", "Y").to_euler()


# ---------------------------------------------------------------- what things are made of
def base(m):
    P = (m.N("NewGeometry"), "Position")
    return (
        P,
        (m.N("SeparateXYZ", {"Vector": (m.N("NewGeometry"), "Normal")}), "Z"),
        (m.N("SeparateXYZ", {"Vector": P}), "Z"),
    )


def ground():
    m = M("ground")
    P, nz, pz = base(m)
    sp = m.N("SeparateXYZ", {"Vector": (m.N("Attribute", attribute_name="m"), "Vector")})
    snow, soil, wet = (sp, "X"), (sp, "Y"), (sp, "Z")
    mu, ad, sb = (
        (lambda a, b: m.math("MULTIPLY", a, b)),
        (lambda a, b: m.math("ADD", a, b)),
        (lambda a, b: m.math("SUBTRACT", a, b)),
    )
    big, mid, fin, tiny = (
        m.noise(0.035, 5, 0.6, P),
        m.noise(0.32, 7, 0.68, P),
        m.noise(2.6, 6, 0.7, P),
        m.noise(16, 4, 0.7, P),
    )
    lay = m.noise(1.0, 4, 0.7, (m.N("CombineXYZ", {"X": mu(ad(pz, mu(big, 34.0)), 0.21), "Y": mu(mid, 0.8)}), 0))
    rock = m.ramp(
        lay,
        [
            (0.18, (0.050, 0.047, 0.045)),
            (0.36, (0.115, 0.106, 0.098)),
            (0.50, (0.078, 0.073, 0.070)),
            (0.62, (0.165, 0.148, 0.128)),
            (0.78, (0.095, 0.086, 0.078)),
            (0.92, (0.205, 0.186, 0.165)),
        ],
    )
    rock = m.mix(
        m.g(m.noise(5.5, 7, 0.78, P, 0.3), (0.36, 0.70)),
        m.mix(0.55, rock, (0.030, 0.028, 0.027, 1)),
        m.mix(0.30, rock, (0.30, 0.27, 0.235, 1)),
    )
    rock = m.mix(m.g(fin, (0.46, 0.66)), rock, (0.045, 0.042, 0.040, 1))
    rock = m.mix(
        mu(m.g(m.noise(0.9, 6, 0.75, P, 0.4), (0.56, 0.70)), m.g(nz, (0.25, 0.8))),
        rock,
        m.mix(m.g(tiny, (0.4, 0.6)), (0.13, 0.125, 0.075, 1), (0.19, 0.16, 0.07, 1)),
    )
    ck = lambda sc, w_: m.g(
        (
            m.N(
                "TexVoronoi",
                {
                    "Vector": m.mix(
                        0.10, P, (m.N("TexNoise", {"Vector": P, "Scale": sc * 0.8, "Detail": 3.0}), "Color"), "ADD"
                    ),
                    "Scale": sc,
                },
                feature="DISTANCE_TO_EDGE",
            ),
            "Distance",
        ),
        (w_, 0.0),
    )
    crk = m.math("MAXIMUM", mu(ck(0.42, 0.035), 0.8), mu(ck(1.5, 0.045), 0.55))
    rock = m.mix(mu(crk, 0.75), rock, (0.018, 0.017, 0.016, 1))
    strk = m.g(m.noise(1.0, 6, 0.7, (m.N("Mapping", {"Vector": P, "Scale": (0.42, 0.42, 0.028)}), 0)), (0.50, 0.66))
    rock = m.mix(mu(strk, m.mix(m.g(nz, (0.62, 0.25)), 0.0, 0.80)), rock, (0.024, 0.023, 0.022, 1))
    rock = m.mix(mu(m.g(m.noise(0.07, 5, 0.65, P), (0.50, 0.68)), 0.55), rock, (0.155, 0.098, 0.058, 1))
    rock = m.mix(
        mu(
            m.g(m.noise(1.0, 3, 0.6, (m.N("CombineXYZ", {"X": mu(ad(pz, mu(big, 30.0)), 0.052)}), 0)), (0.54, 0.60)),
            0.5,
        ),
        rock,
        (0.255, 0.235, 0.205, 1),
    )
    rock = m.mix(mu(wet, 0.45), rock, (0.028, 0.027, 0.027, 1))
    turf = m.ramp(
        m.noise(1.1, 7, 0.72, P),
        [
            (0.25, (0.030, 0.032, 0.012)),
            (0.42, (0.070, 0.058, 0.022)),
            (0.55, (0.115, 0.078, 0.028)),
            (0.68, (0.060, 0.060, 0.020)),
            (0.85, (0.135, 0.100, 0.045)),
        ],
    )
    turf = m.mix(m.g(m.noise(0.10, 5, 0.6, P), (0.45, 0.68)), turf, (0.105, 0.044, 0.020, 1))
    turf = m.mix(m.g(fin, (0.30, 0.62)), m.mix(0.65, turf, (0.010, 0.010, 0.006, 1)), turf)
    gr = m.g(ad(soil, ad(mu(sb(mid, 0.5), 1.3), mu(sb(nz, 0.74), 1.6))), (0.36, 0.62))
    c = m.mix(gr, rock, turf)
    sn = m.g(ad(mu(snow, 1.15), ad(mu(sb(m.noise(0.30, 4, 0.5, P), 0.5), 1.1), mu(sb(nz, 0.72), 1.35))), (0.50, 0.62))
    dust = mu(m.g(ad(mu(pz, 0.0045), mu(sb(fin, 0.5), 1.5)), (0.62, 1.25)), m.g(nz, (0.62, 0.92)))
    sn = m.math("MAXIMUM", sn, mu(dust, 0.60))
    shore = m.g(pz, (1.4, 0.1))
    c = m.mix(mu(shore, 0.7), c, (0.018, 0.017, 0.015, 1))
    c = m.mix(sn, c, (0.80, 0.83, 0.88, 1))
    nr = m.bump(ad(mu(fin, 0.75), mu(tiny, 0.22)), m.mix(sn, 0.22, 0.05), 0.9)
    return wrap(
        m.surf(
            m.bsdf(
                Base_Color=c,
                Roughness=m.mix(sn, m.mix(m.math("MAXIMUM", wet, shore), 0.82, 0.45), 0.60),
                Specular_IOR_Level=0.0,
                Normal=nr,
            )
        )
    )


def leaf(name, lo, hi, snow, tr=0.35):
    m = M(name)
    P, nz, pz = base(m)
    rn = (m.N("ObjectInfo"), "Random")
    c = m.mix(rn, lo, hi)
    c = m.mix(m.g(m.noise(1.7, 3, 0.6, P), (0.35, 0.7)), c, m.mix(0.55, c, (0.05, 0.045, 0.015, 1)))
    f = m.math(
        "MULTIPLY",
        m.g(m.math("ADD", m.math("ABSOLUTE", nz), m.math("MULTIPLY", m.noise(1.3, 4, 0.6, P), 0.7)), (0.75, 1.25)),
        m.g(m.math("ADD", pz, m.math("MULTIPLY", rn, 50.0)), snow),
    )
    c = m.mix(m.math("MULTIPLY", f, 0.55), c, (0.60, 0.64, 0.70, 1))
    a, b = (
        m.bsdf(Base_Color=c, Roughness=0.6, Specular_IOR_Level=0.0),
        m.N("BsdfTranslucent", {"Color": m.mix(0.3, c, (0.30, 0.26, 0.05, 1))}),
    )
    return wrap(m.surf(m.N("MixShader", {0: tr, 1: a, 2: b})))


def bark():
    m = M("bark")
    P = m.obj()
    c = m.mix(m.g(m.noise(9, 5, 0.7, P), (0.35, 0.65)), (0.030, 0.023, 0.018, 1), (0.095, 0.080, 0.066, 1))
    return wrap(
        m.surf(
            m.bsdf(
                Base_Color=c, Roughness=0.9, Specular_IOR_Level=0.0, Normal=m.bump(m.noise(22, 4, 0.7, P), 0.02, 1.0)
            )
        )
    )


def stone():
    m = M("stone")
    P, nz, pz = base(m)
    c = m.mix((m.N("ObjectInfo"), "Random"), (0.030, 0.028, 0.026, 1), (0.082, 0.074, 0.066, 1))
    c = m.mix(m.g(m.noise(3, 6, 0.7, P), (0.42, 0.62)), c, (0.045, 0.042, 0.04, 1))
    c = m.mix(
        m.math("MULTIPLY", m.g(m.noise(1.6, 5, 0.7, P), (0.5, 0.66)), m.g(nz, (0.1, 0.8))), c, (0.085, 0.085, 0.035, 1)
    )
    c = m.mix(
        m.math("MULTIPLY", m.g(m.math("ADD", nz, m.noise(2.2, 4, 0.6, P)), (1.05, 1.35)), m.g(pz, (70, 170))),
        c,
        (0.80, 0.83, 0.88, 1),
    )
    return wrap(
        m.surf(
            m.bsdf(
                Base_Color=c, Roughness=0.78, Specular_IOR_Level=0.0, Normal=m.bump(m.noise(9, 6, 0.7, P), 0.06, 0.9)
            )
        )
    )


def water(name, calm):
    m = M(name)
    P = (m.N("NewGeometry"), "Position")
    cd = (m.N("CameraData"), "View Distance")
    mu = lambda a, b: m.math("MULTIPLY", a, b)
    if calm:
        V = (m.N("Mapping", {"Vector": P, "Scale": (1, 0.55, 1)}), 0)
        gust = m.g(m.noise(0.012, 4, 0.6, P), (0.46, 0.62))
        h1 = mu(m.noise(9.0, 4, 0.6, P), mu(m.math("MULTIPLY_ADD", gust, 1.5, 0.5), 0.0022))
        nr = m.bump(h1, 1.0, m.g(cd, (120, 6)))
        ro = m.mix(gust, m.mix(m.g(cd, (30, 700)), 0.012, 0.075), m.mix(m.g(cd, (30, 700)), 0.022, 0.15))
        return wrap(
            m.surf(
                m.bsdf(Base_Color=(0.004, 0.010, 0.013, 1), Roughness=ro, IOR=1.333, Specular_IOR_Level=0.5, Normal=nr)
            )
        )
    h1 = mu(m.noise(9.0, 4, 0.6, P), 0.0038)
    nr = m.bump(h1, 1.0, m.g(cd, (120, 6)))
    fo = (m.N("Attribute", attribute_name="foam"), "Fac")
    fm = mu(m.g(m.math("ADD", fo, mu(m.math("SUBTRACT", m.noise(3.2, 6, 0.75, P), 0.5), 0.9)), (0.62, 0.92)), 0.8)
    a = m.bsdf(
        Base_Color=m.mix(0.5, (0.004, 0.014, 0.020, 1), (0.006, 0.024, 0.028, 1)),
        Roughness=m.mix(m.g(cd, (5, 900)), 0.045, 0.24),
        IOR=1.333,
        Normal=nr,
    )
    b = m.N("BsdfDiffuse", {"Color": (0.72, 0.76, 0.78, 1)})
    return wrap(m.surf(m.N("MixShader", {0: fm, 1: a, 2: b})))


def mesh(name, v, f, mat, attr=None, smooth=False, link=True, mats=None, mi=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", f.astype(np.int32).ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, f.shape[1], dtype=np.int32))
    me.update(calc_edges=False)
    if attr is not None:
        a = me.attributes.new("m", "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", attr.astype(np.float32).ravel())
    for x in mats or [mat]:
        me.materials.append(x)
    if mi is not None:
        me.polygons.foreach_set("material_index", mi.astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.full(len(f), smooth))
    o = bpy.data.objects.new(name, me)
    if link:
        C.objects.link(o)
    return o


G = ground()
Wd = np.load(f"{OUT}/world.npz")
for n in ("mid", "near", "gate", "left", "right", "far"):
    mesh(n, Wd[n + "_v"], Wd[n + "_f"], G, Wd[n + "_a"], smooth=True)
Q = np.load(f"{OUT}/far.npz")
mesh("isles", Q["v"], Q["f"], G, Q["a"], smooth=True)
say("rock")


# ---------------------------------------------------------------- trees, stones
def scatter(pts, rot, scl, ix, protos, name):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", np.asarray(pts, np.float32).ravel())
    for n, t_, k, v in (
        ("rot", "FLOAT_VECTOR", "vector", rot),
        ("scl", "FLOAT_VECTOR", "vector", scl if np.ndim(scl) == 2 else np.repeat(np.asarray(scl)[:, None], 3, 1)),
        ("ix", "INT", "value", ix),
    ):
        a = me.attributes.new(n, t_, "POINT")
        a.data.foreach_set(k, np.asarray(v, np.int32 if t_ == "INT" else np.float32).ravel())
    me.update()
    o = bpy.data.objects.new(name, me)
    C.objects.link(o)
    pc = bpy.data.collections.new("p_" + name)
    for i, p in enumerate(protos):
        p.name = f"{name}_{i:02d}"
        pc.objects.link(p)
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nn, lk = g.nodes.new, g.links.new
    gi, go, ip, ci = (
        nn("NodeGroupInput"),
        nn("NodeGroupOutput"),
        nn("GeometryNodeInstanceOnPoints"),
        nn("GeometryNodeCollectionInfo"),
    )
    ci.inputs["Collection"].default_value = pc
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True

    def at(n, t_):
        q = nn("GeometryNodeInputNamedAttribute")
        q.data_type = t_
        q.inputs["Name"].default_value = n
        return q.outputs["Attribute"]

    e = nn("FunctionNodeEulerToRotation")
    lk(at("rot", "FLOAT_VECTOR"), e.inputs[0])
    lk(gi.outputs[0], ip.inputs["Points"])
    lk(ci.outputs[0], ip.inputs["Instance"])
    ip.inputs["Pick Instance"].default_value = True
    lk(at("ix", "INT"), ip.inputs["Instance Index"])
    lk(e.outputs[0], ip.inputs["Rotation"])
    lk(at("scl", "FLOAT_VECTOR"), ip.inputs["Scale"])
    lk(ip.outputs[0], go.inputs[0])
    o.modifiers.new("g", "NODES").node_group = g
    return o


def tree(seed, H, wide, dense, droop, mats, gap=0.0):
    """a conifer: whorls of branches, twigs along each, needles as small pointed sprays"""
    r = default_rng(seed)
    V, Fc, Mi = [], [], []
    ns, nr = 9, 24
    lean = r.normal(0, 0.010, 2)
    zz = np.linspace(0, 1, nr)
    cen = np.stack([lean[0] * H * zz**2 + 0.05 * np.sin(zz * 5 + seed), lean[1] * H * zz**2, zz * H], 1)
    rad = H * 0.0145 * (1 - zz) ** 0.8 + 0.012
    th = np.arange(ns) / ns * 2 * np.pi
    V.append((cen[:, None] + rad[:, None, None] * np.stack([np.cos(th), np.sin(th), 0 * th], -1)[None]).reshape(-1, 3))
    tf = [
        [i * ns + j, i * ns + (j + 1) % ns, (i + 1) * ns + (j + 1) % ns] for i in range(nr - 1) for j in range(ns)
    ] + [[i * ns + j, (i + 1) * ns + (j + 1) % ns, (i + 1) * ns + j] for i in range(nr - 1) for j in range(ns)]
    Fc.append(np.array(tf))
    Mi.append(np.zeros(len(tf), int))
    nv = len(V[0])
    z = H * r.uniform(0.05, 0.12)
    gr = np.arange(0, 1.01, 0.05)
    prof = 1 + 0.16 * r.standard_normal(21)
    az0 = r.uniform(0, 6.28)
    up = np.array([0, 0, 1.0])
    while z < H * 0.985:
        u = z / H
        n = int(r.integers(4, 7))
        az0 += 2.4
        for b in range(n):
            if r.random() < gap:
                continue
            Lb = (
                H
                * wide
                * ((1 - u) ** 0.82 * (0.35 + 0.65 * min(1, (u + 0.06) / 0.20)) + 0.012)
                * r.uniform(0.70, 1.18)
                * np.interp(u, gr, prof)
            )
            a = az0 + b * 2 * np.pi / n + r.normal(0, 0.22)
            e0 = np.interp(u, [0, 0.35, 0.8, 1], [-0.35, -0.12, 0.35, 0.9]) + r.normal(0, 0.08)
            ts = np.arange(0.06, 1.0, 0.20 / max(Lb, 0.3) / dense)
            s = ts * Lb
            dirh = np.array([math.cos(a), math.sin(a), 0])
            foot = np.array([np.interp(u, zz, cen[:, 0]), np.interp(u, zz, cen[:, 1]), z])
            curve = lambda q: (
                foot
                + dirh * (q * Lb * math.cos(e0))[:, None]
                + up
                * (
                    q * Lb * math.sin(e0)
                    - droop * (q * Lb) ** 2 / max(Lb, 0.5) * 0.5
                    + droop * 0.55 * np.clip(q - 0.6, 0, 1) ** 2 * Lb
                )[:, None]
            )
            p = curve(ts)
            tip = curve(np.array([0.5, 1.0]))
            sd = np.cross(dirh, up)
            w0 = 0.010 + Lb * 0.006
            q = np.array(
                [
                    foot + sd * w0,
                    foot - sd * w0,
                    foot + up * w0,
                    tip[0] + sd * w0 * 0.6,
                    tip[0] - sd * w0 * 0.6,
                    tip[0] + up * w0 * 0.6,
                    tip[1],
                ]
            )
            V.append(q)
            Fc.append(
                np.array(
                    [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5], [3, 4, 6], [4, 5, 6], [5, 3, 6]]
                )
                + nv
            )
            Mi.append(np.zeros(9, int))
            nv += 7
            for side in (-1, 1):
                k = len(p)
                l_ = (
                    (0.10 + 0.46 * (1 - ts) ** 0.7 * min(1, Lb / 1.4) * (ts > 0.1))
                    * r.uniform(0.65, 1.25, k)
                    * (1 if Lb > 0.5 else 0.7)
                )
                an = r.normal(0.95, 0.18, k)
                dr_ = r.normal(-0.22 - droop * 0.35, 0.16, k)
                td = dirh * np.cos(an)[:, None] + sd * (side * np.sin(an))[:, None] + up * dr_[:, None]
                td /= np.linalg.norm(td, axis=1)[:, None]
                nm = 5
                j = (np.arange(nm) + 0.5) / nm
                for ss in (-1, 1):
                    o = p[:, None] + td[:, None] * (l_[:, None] * j[None])[..., None]
                    ac = np.cross(td, up)
                    ac /= np.linalg.norm(ac, axis=1)[:, None] + 1e-9
                    ac = ac + up * r.normal(0, 0.35, k)[:, None]
                    wd = (0.055 + 0.05 * (1 - j))[None, :, None]
                    tt = (
                        o
                        + ac[:, None] * ss * wd * r.uniform(0.8, 1.3, (k, nm, 1))
                        + td[:, None] * (0.055 + 0.03 * r.random((k, nm, 1)))
                        - up * 0.012
                    )
                    a_ = o - td[:, None] * (l_[:, None, None] / nm * 0.55)
                    b_ = o + td[:, None] * (l_[:, None, None] / nm * 0.60)
                    q = np.stack([a_, b_, tt], 2).reshape(-1, 3)
                    V.append(q)
                    Fc.append(np.arange(len(q)).reshape(-1, 3) + nv)
                    Mi.append(np.ones(len(q) // 3, int))
                    nv += len(q)
        z += H * 0.0225 * (1 - 0.45 * u) * r.uniform(0.8, 1.25) / dense**0.4 + 0.05
    return mesh(
        f"tree{seed}", np.concatenate(V), np.concatenate(Fc), None, link=False, mats=mats, mi=np.concatenate(Mi)
    )


def stones(k, mat):
    o = []
    for i in range(k):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1)
        bm.verts.index_update()
        v = np.array([x.co[:] for x in bm.verts])
        f = np.array([[y.index for y in x.verts] for x in bm.faces])
        bm.free()
        r = default_rng(50 + i)
        for _ in range(11):
            n = r.normal(size=3)
            n /= np.linalg.norm(n)
            d_ = r.uniform(0.50, 0.85)
            v -= n * np.maximum(v @ n - d_, 0)[:, None] * 0.97
        for a, s in ((0.05, 3), (0.025, 8)):
            c = r.normal(size=(6, 3)) * s
            v *= (1 + a * np.sin(v @ c.T + r.uniform(0, 6, 6)).mean(1) * 2)[:, None]
        o.append(mesh(f"st{i}", v * r.uniform(0.6, 1.2, 3), f, mat, link=False))
    return o


Z = np.load(f"{OUT}/m2.npz")
h, xs, ys = Z["h"], Z["xs"], Z["ys"]
PT = PJ["p"]


def bil(a, x, y):
    i, j = (y - ys[0]) / 2, (x - xs[0]) / 2
    i0, j0 = np.clip(i.astype(int), 0, a.shape[0] - 2), np.clip(j.astype(int), 0, a.shape[1] - 2)
    u, v = i - i0, j - j0
    return (
        a[i0, j0] * (1 - u) * (1 - v)
        + a[i0 + 1, j0] * u * (1 - v)
        + a[i0, j0 + 1] * (1 - u) * v
        + a[i0 + 1, j0 + 1] * u * v
    )


gy, gx = np.gradient(h, 2.0)
sl = np.hypot(gx, gy)
crest = ys[600:860][h[600:860].argmax(0)]
BARK, SPR, LAR, HEA, STO = (
    bark(),
    leaf("spruce", (0.014, 0.026, 0.012, 1), (0.030, 0.046, 0.018, 1), (95, 215)),
    leaf("larch", (0.30, 0.135, 0.018, 1), (0.42, 0.23, 0.030, 1), (150, 260), 0.5),
    leaf("heath", (0.050, 0.030, 0.012, 1), (0.075, 0.060, 0.018, 1), (120, 240)),
    stone(),
)


def clear(x, y, z, H_, rad):
    """nothing may stand in the way of the drone"""
    ok = np.ones(len(x), bool)
    pp = PT[1:560:2]
    for a in range(0, len(x), 20000):
        s_ = slice(a, a + 20000)
        d2 = (x[s_, None] - pp[None, :, 0]) ** 2 + (y[s_, None] - pp[None, :, 1]) ** 2
        ok[s_] = ~((d2 < rad[s_, None] ** 2) & (z[s_, None] + H_[s_, None] + 1.5 > pp[None, :, 2])).any(1)
    return ok


r = default_rng(21)
n = 620000
x, y = r.uniform(-1590, 1590, n), r.uniform(-1490, 420, n)
z, s_ = bil(h, x, y), bil(sl, x, y)
gr = np.sin(x * 0.021 + 3 * np.sin(y * 0.013)) * np.sin(y * 0.024 + 2 * np.sin(x * 0.017))
lakeside = y < crest[np.clip(((x - xs[0]) / 2).astype(int), 0, len(crest) - 1)]
lim = np.where(lakeside, 168 + 26 * gr, 95 + 20 * gr)
p_ = (
    np.clip((lim - z) / 45, 0, 1)
    * np.clip((1.22 - s_) / 0.35, 0, 1)
    * (0.30 + 0.70 * np.clip(gr * 1.1 + 0.6, 0, 1))
    * np.where(lakeside, 1, 0.30)
)
near = np.min(np.abs(y[:, None] - PT[1:560:40, 1][None]) + np.abs(x[:, None] - PT[1:560:40, 0][None]), 1) < 200
keep = (z > 0.9) & (r.random(n) < p_ * np.where(near, 1.0, 0.72))
x, y, z = x[keep], y[keep], z[keep]
Ht = np.where(
    r.random(len(x)) < 0.34, r.uniform(2.2, 9, len(x)), np.clip(r.normal(14.5, 4.4, len(x)), 5, 27)
) * np.clip(1.12 - z / 330, 0.45, 1)
ok = clear(x, y, z, Ht, 3.6 + 0.13 * Ht)
x, y, z, Ht = x[ok], y[ok], z[ok], Ht[ok]
larch = r.random(len(x)) < 0.12 + 0.38 * (np.sin(x * 0.03) * np.sin(y * 0.027) > 0.35)
sp_ = [
    (0.150, 0.06, 0.50),
    (0.185, 0.03, 0.30),
    (0.225, 0.03, 0.42),
    (0.270, 0.05, 0.25),
    (0.165, 0.24, 0.36),
    (0.200, 0.12, 0.20),
    (0.245, 0.02, 0.55),
    (0.130, 0.34, 0.30),
    (0.300, 0.08, 0.35),
    (0.190, 0.06, 0.15),
]
prot = (
    [tree(i, 14, w_, 1.0 + 0.3 * (i % 3) / 2, dr_, [BARK, SPR], g_) for i, (w_, g_, dr_) in enumerate(sp_)]
    + [tree(20 + i, 14, 0.190 + 0.045 * i, 0.80, 0.12, [BARK, LAR], 0.16) for i in range(3)]
    + [tree(30, 14, 0.09, 0.5, 0.1, [BARK, BARK], 0.55)]
)
ix = np.where(larch, r.integers(10, 13, len(x)), r.integers(0, 10, len(x)))
ix = np.where(r.random(len(x)) < 0.035, 13, ix)
scatter(
    np.stack([x, y, z - 0.15], 1),
    np.stack([r.normal(0, 0.06, len(x)), r.normal(0, 0.06, len(x)), r.uniform(0, 6.28, len(x))], 1),
    (Ht / 14)[:, None]
    * np.stack([r.uniform(0.72, 1.38, len(x))] * 2 + [np.ones(len(x))], 1)
    * r.uniform(0.93, 1.07, (len(x), 3)),
    ix,
    prot,
    "wood",
)
say("trees", len(x), "faces each", len(prot[0].data.polygons))
# undergrowth and rubble close to the way
pp = PT[1:560]
k = r.integers(0, len(pp), 210000)
x, y = pp[k, 0] + r.normal(0, 24, len(k)), pp[k, 1] + r.normal(0, 24, len(k))
ok = (np.abs(x) < 1500) & (y < -156) & (y > -760)
x, y = x[ok], y[ok]
z, s_, so_ = bil(h, x, y), bil(sl, x, y), bil(Z["soil"], x, y)
q = r.random(len(x))
n = len(x)
bu = (so_ > 0.35) & (z > 0.8) & (z < 185) & (q < 0.42)
hb = r.lognormal(math.log(0.8), 0.4, n).clip(0.25, 2.4)
scatter(
    np.stack([x, y, z - 0.12], 1)[bu],
    np.stack([0 * x, 0 * x, r.uniform(0, 6.28, n)], 1)[bu],
    (hb / 3.2)[bu],
    r.integers(0, 3, n)[bu],
    [tree(40 + i, 3.2, 0.34, 1.0, 0.05, [BARK, HEA if i else SPR], 0.05) for i in range(3)],
    "heath",
)
st = (~bu) & (z > -0.6) & (s_ < 1.5) & (q > 0.55)
ss = r.lognormal(math.log(0.20), 0.62, n).clip(0.05, 2.2) * np.where(s_ > 0.55, 1.35, 1)
scatter(
    np.stack([x, y, z - ss * 0.42], 1)[st],
    r.uniform(0, 6.28, (n, 3))[st],
    ss[st],
    r.integers(0, 7, n)[st],
    stones(7, STO),
    "rubble",
)
say("bushes", int(bu.sum()), "stones", int(st.sum()))
n = 26000
x, y = r.uniform(-900, 900, n), r.uniform(-900, 300, n)
z, s_ = bil(h, x, y), bil(sl, x, y)
ss = r.lognormal(math.log(1.0), 0.55, n).clip(0.4, 5.5)
ok = (z > -1.2) & (s_ > 0.25) & (s_ < 1.0) & ~((np.abs(x + 40) < 610) & (y > -155)) & clear(x, y, z, ss * 1.2, ss + 3.2)
scatter(
    np.stack([x, y, z - ss * 0.3], 1)[ok],
    r.uniform(0, 6.28, (n, 3))[ok],
    ss[ok],
    r.integers(0, 7, n)[ok],
    stones(7, STO),
    "boulders",
)

# ---------------------------------------------------------------- water
LAKEM = water("lakewater", True)
SEAM = water("seawater", False)


def swell(N, Lm, wind, sd, amp):
    r_ = default_rng(sd)
    k = np.fft.fftfreq(N, Lm / N) * 2 * np.pi
    kx, ky = np.meshgrid(k, k)
    q = np.hypot(kx, ky)
    q[0, 0] = 1e-6
    Lw = wind**2 / 9.81
    al = (kx * 0.45 - ky * 0.89) / q
    ph = np.exp(-1 / (q * Lw) ** 2) / q**4 * al**2 * np.exp(-((q * Lm / N * 0.55) ** 2)) * np.where(al < 0, 0.25, 1)
    a = (r_.standard_normal((N, N)) + 1j * r_.standard_normal((N, N))) * np.sqrt(ph)
    a[0, 0] = 0
    return dict(a=a, om=np.sqrt(9.81 * q), kx=kx, ky=ky, q=q, L=Lm, N=N, s=amp / np.fft.ifft2(a).real.std())


SW = [swell(512, 211.0, 7.5, 1, 0.22), swell(512, 57.0, 4.4, 2, 0.055), swell(512, 13.0, 2.4, 3, 0.011)]
LW = [swell(512, 61.0, 2.6, 5, 0.016), swell(512, 13.0, 1.7, 6, 0.0065)]
rr = np.concatenate([[0.0], np.linspace(0.05, 0.79, 75), np.geomspace(0.8, 9000, 620)])
th = np.linspace(-1.15, 1.15, 760) + math.pi / 2
SEA = None
nr_, nt = len(rr), len(th)
i, j = np.meshgrid(np.arange(nr_ - 1), np.arange(nt - 1), indexing="ij")
a = (i * nt + j).ravel()
SF = np.stack([a, a + nt, a + nt + 1, a + 1], 1)


def sea(f, calm=False):
    global SEA
    c, fw = PJ["p"][f + 1], PJ["f"][f + 1]
    yaw = math.atan2(-fw[0], fw[1])
    T_ = f / 24 + 40
    R_, Th = np.meshgrid(rr, th + yaw, indexing="ij")
    X, Y = c[0] + R_ * np.cos(Th), c[1] + R_ * np.sin(Th)
    z, dx, dy, fo = 0 * X, 0 * X, 0 * X, 0 * X
    for s, far in zip(LW if calm else SW, (420.0, 60.0) if calm else (1100.0, 320.0, 60.0)):
        A_ = s["a"] * np.exp(1j * s["om"] * T_)
        g = lambda b: np.fft.ifft2(b).real * s["s"]
        H_ = g(A_)
        Dx, Dy = g(-1j * s["kx"] / s["q"] * A_), g(-1j * s["ky"] / s["q"] * A_)
        Jx = np.gradient(Dx, s["L"] / s["N"], axis=1) + np.gradient(Dy, s["L"] / s["N"], axis=0)
        u, v = (X / s["L"] % 1) * s["N"], (Y / s["L"] % 1) * s["N"]
        i0, j0 = v.astype(int) % s["N"], u.astype(int) % s["N"]
        i1, j1 = (i0 + 1) % s["N"], (j0 + 1) % s["N"]
        a_, b_ = v % 1, u % 1
        bl = lambda q: (
            q[i0, j0] * (1 - a_) * (1 - b_)
            + q[i0, j1] * (1 - a_) * b_
            + q[i1, j0] * a_ * (1 - b_)
            + q[i1, j1] * a_ * b_
        )
        w_ = np.exp(-((np.hypot(R_, c[2]) / far) ** 2))
        z += bl(H_) * w_
        dx += bl(Dx) * w_ * 0.72
        dy += bl(Dy) * w_ * 0.72
        fo += -bl(Jx) * w_
    z = z + skin.add(PJ, X + dx, Y + dy, f)
    v = np.stack([X + dx, Y + dy, z - R_**2 / (2 * 7.3e6)], -1).reshape(-1, 3)
    fo = np.clip((fo.ravel() - 0.42) * 1.6, 0, 1)
    if SEA is None:
        SEA = mesh("sea", v, SF, SEAM, smooth=True)
        SEA.data.attributes.new("foam", "FLOAT", "POINT")
    else:
        SEA.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
    SEA.data.attributes["foam"].data.foreach_set("value", fo.astype(np.float32))
    SEA.data.update()


# three veils that only the light of the sun meets: the shadow of the clouds
IMS = bpy.data.images.new("shade", 8, 8, float_buffer=True, alpha=True)
for n, zz in enumerate((12.0, 60.0, 110.0)):
    m = bpy.data.materials.new(f"veil{n}")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    N, lk = t.nodes.new, t.links.new
    ge = N("ShaderNodeNewGeometry")
    mp = N("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (0.5, 100 / 3200, 0)
    mp.inputs["Scale"].default_value = (1 / 3200, 1 / 3200, 0)
    lk(ge.outputs[0], mp.inputs[0])
    im = N("ShaderNodeTexImage")
    im.image = IMS
    im.extension = "EXTEND"
    lk(mp.outputs[0], im.inputs[0])
    se = N("ShaderNodeSeparateColor")
    lk(im.outputs[0], se.inputs[0])
    tr = N("ShaderNodeBsdfTransparent")
    lk(se.outputs[n], tr.inputs[0])
    o = N("ShaderNodeOutputMaterial")
    lk(tr.outputs[0], o.inputs[0])
    v = mesh(
        f"veil{n}",
        np.array([[-1600, 10, zz], [1600, 10, zz], [1600, 3100, zz], [-1600, 3100, zz]]),
        np.array([[0, 1, 2], [0, 2, 3]]),
        m,
    )
    v.visible_camera = v.visible_diffuse = v.visible_glossy = v.visible_transmission = False

# ---------------------------------------------------------------- birds that leave the cliff as the camera comes out of the mountain
BR = default_rng(31)
NB = 84
B0 = np.stack([BR.normal(3, 17, NB), BR.uniform(86, 150, NB), BR.uniform(216, 262, NB)], 1)
BV = np.stack([BR.normal(-3.0, 2.8, NB), BR.normal(15.5, 1.8, NB), BR.normal(2.2, 1.1, NB)], 1)
BP, BF, BS = BR.uniform(0, 6.28, NB), BR.uniform(2.7, 3.7, NB), BR.uniform(0.85, 1.2, NB)
FLOCK = None
BC, BW, BQ = BR.uniform(4, 10, NB), BR.choice([-1, 1], NB) * BR.uniform(0.55, 0.85, NB), BR.uniform(0, 6.28, NB)


def where(i, t):
    """before the camera comes they circle in front of the arch; then they are off"""
    s = min(1.0, max(0.0, (t + 0.55) / 1.1))
    s = s * s * (3 - 2 * s)
    a = BW[i] * t + BQ[i]
    go = 0.35 * math.log(1 + math.exp((t + 0.1) / 0.35))
    w = np.array(
        [1.6 * math.sin(0.9 * t + BP[i]), 1.1 * math.cos(0.7 * t + BP[i] * 2), 0.9 * math.sin(1.1 * t + BP[i] * 3)]
    )
    return (
        B0[i]
        + np.array([math.cos(a) * BC[i], math.sin(a) * BC[i], 1.5 * math.sin(a * 0.7)]) * (1 - 0.8 * s)
        + BV[i] * go
        + w * s
    )


def bird(ph, sw, gl):
    """one dark bird: a slim body, a fan of a tail, and two wings that bend at the wrist"""
    V, Fc = [], []
    xs_ = np.array([-0.30, -0.20, -0.05, 0.10, 0.22, 0.30])
    rs = np.array([0.012, 0.045, 0.062, 0.055, 0.035, 0.006])
    a = np.arange(6) / 6 * 2 * np.pi
    for x_, r_ in zip(xs_, rs):
        V += [(r_ * math.cos(q), x_, r_ * 0.85 * math.sin(q)) for q in a]
    Fc += [
        (i * 6 + j, i * 6 + (j + 1) % 6, (i + 1) * 6 + (j + 1) % 6, (i + 1) * 6 + j) for i in range(5) for j in range(6)
    ]
    n = len(V)
    V += [(0, -0.24, 0), (-0.075, -0.46, 0), (0.075, -0.46, 0), (0, -0.24, 0.004)]
    Fc += [(n, n + 1, n + 2, n + 3)]
    for s in (-1, 1):
        A1 = (0.62 * math.sin(ph) + 0.10) * (1 - gl) + 0.13 * gl
        A2 = (0.80 * math.sin(ph - 0.95)) * (1 - gl) + 0.05 * gl
        n = len(V)
        p = np.array([0, 0.04, 0.02])
        pts = []
        for L_, an, sweep, ch in (
            (0, 0, 0, 0.19),
            (0.20, A1, 0.04, 0.19),
            (0.16, A1, 0.02, 0.175),
            (0.20, A1 + A2, -0.10, 0.13),
            (0.16, A1 + A2, -0.13, 0.065),
            (0.07, A1 + A2, -0.08, 0.012),
        ):
            p = p + np.array([s * L_ * math.cos(an), sweep, L_ * math.sin(an)])
            pts.append((p, ch))
        for p, ch in pts:
            V += [(p[0], p[1] + ch * 0.4, p[2]), (p[0], p[1] - ch * 0.6, p[2] - 0.004)]
        Fc += [(n + 2 * i, n + 2 * i + 1, n + 2 * i + 3, n + 2 * i + 2) for i in range(5)]
    return np.array(V), np.array(Fc)


def flock(f):
    global FLOCK
    if not 470 <= f <= 800:
        if FLOCK:
            FLOCK.hide_render = True
        return
    t_ = f / 24 - 24.0
    V, Fc, n = [], [], 0
    c = PJ["p"][1:1081]
    for i in range(NB):
        p = where(i, t_)
        hd = where(i, t_ + 0.04) - where(i, t_ - 0.04)
        tr = np.array([where(i, g / 24 - 24) for g in range(540, 760, 4)])
        near = np.linalg.norm(tr - c[540:760:4], axis=1).min()
        if near < 7.5:
            p = p + np.array([math.copysign(9.0, B0[i][0] - 1), 0, -3.0])
        gl = np.clip(math.sin(1.1 * t_ + BP[i] * 5) * 3 - (1.4 if t_ > 0 else -0.4), 0, 1)
        v, q = bird(2 * np.pi * BF[i] * t_ + BP[i], 0, gl)
        yaw = math.atan2(-hd[0], hd[1])
        ro = 0.25 * math.sin(0.8 * t_ + BP[i])
        v = v * BS[i] * 1.45
        v = v @ np.array([[math.cos(ro), 0, -math.sin(ro)], [0, 1, 0], [math.sin(ro), 0, math.cos(ro)]])
        v = v @ np.array([[math.cos(yaw), math.sin(yaw), 0], [-math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        V.append(v + p)
        Fc.append(q + n)
        n += len(v)
    V, Fc = np.concatenate(V), np.concatenate(Fc)
    if FLOCK is None:
        m = M("bird")
        FLOCK = mesh(
            "flock",
            V,
            Fc,
            wrap(m.surf(m.bsdf(Base_Color=(0.022, 0.021, 0.022, 1), Roughness=0.7, Specular_IOR_Level=0.0))),
        )
    else:
        FLOCK.data.vertices.foreach_set("co", V.astype(np.float32).ravel())
        FLOCK.data.update()
    FLOCK.hide_render = False


# ---------------------------------------------------------------- the camera
cam = bpy.data.cameras.new("c")
cam.sensor_fit = "VERTICAL"
cam.clip_start = 0.05
cam.clip_end = 60000
co = bpy.data.objects.new("c", cam)
C.objects.link(co)
S.camera = co
co.rotation_mode = "QUATERNION"
pq = None
for f in sorted({g_ for f in FR for g_ in (f - 1, f, f + 1)}):
    r_ = min(max(f + 1, 0), len(PJ["p"]) - 1)
    q = Matrix(np.stack([PJ["r"][r_], PJ["u"][r_], -PJ["f"][r_]], 1).tolist()).to_quaternion()
    if pq and pq.dot(q) < 0:
        q.negate()
    pq = q
    co.location = PJ["p"][r_].tolist()
    co.rotation_quaternion = q
    co.keyframe_insert("location", frame=f)
    co.keyframe_insert("rotation_quaternion", frame=f)
for l_ in co.animation_data.action.layers:
    for st_ in l_.strips:
        for cb in st_.channelbags:
            for fc in cb.fcurves:
                for k_ in fc.keyframe_points:
                    k_.interpolation = "LINEAR"
S.render.engine = "CYCLES"
cy = S.cycles
cy.samples = SPP
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.015
cy.use_denoising = os.environ.get("RAW") != "1"
cy.max_bounces = 5
cy.diffuse_bounces = 3
cy.glossy_bounces = 3
cy.transmission_bounces = 2
cy.transparent_max_bounces = 8
cy.volume_bounces = 0
cy.sample_clamp_indirect = 30
cy.sample_clamp_direct = 4000
cy.caustics_reflective = cy.caustics_refractive = False
cy.use_light_tree = False
S.render.use_persistent_data = True
S.render.fps = 24
S.frame_start = 0
S.frame_end = 1200
S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = 1080, 1350, PCT
S.view_settings.view_transform = "Raw"
st_ = S.render.image_settings
st_.file_format = "OPEN_EXR"
st_.color_depth = "16"
st_.color_mode = "RGB"
S.render.use_motion_blur = True
S.render.motion_blur_shutter = 0.24
TMP = f"/tmp/r{os.getpid()}.exr"
pr_ = bpy.context.preferences.addons["cycles"].preferences
for ty_ in ("OPTIX", "CUDA"):
    try:
        pr_.compute_device_type = ty_
        pr_.get_devices()
    except Exception as e:
        continue
    if any(d_.type == ty_ for d_ in pr_.devices):
        for d_ in pr_.devices:
            d_.use = d_.type == ty_
        cy.device = "GPU"
        cy.denoiser = "OPENIMAGEDENOISE"
        cy.denoising_use_gpu = True
        say("device", ty_)
        break
assert cy.device == "GPU"
say("world ready, objects", len(S.objects))
for f in FR:
    t1 = time.time()
    r_ = f + 1
    a, b = f"{SHM}/fog_{f:04d}.exr", f"{SHM}/shade_{f:04d}.exr"
    while not os.path.exists(a):
        if FOG.poll() not in (None, 0):
            raise SystemExit("fog died")
        time.sleep(0.05)
    for im, p in ((IMF, a), (IMS, b)):
        im.source = "FILE"
        im.filepath = p
        im.colorspace_settings.name = "Non-Color"
        im.alpha_mode = "CHANNEL_PACKED"
        im.reload()
    c, fv = PJ["p"][r_], math.radians(float(PJ["fov"][r_]))
    cam.angle_y = fv
    CAMN["cz"].default_value = float(c[2])
    CAMN["ty"].default_value = math.tan(fv / 2)
    CAMN["tx"].default_value = math.tan(fv / 2) * 0.8
    for k_ in "fru":
        for i in range(3):
            CAMN[k_].inputs[i].default_value = float(PJ[k_][r_][i])
    for n in CAMN["eye"]:
        for i in range(3):
            n.inputs[i].default_value = float(c[i])
    cam.clip_start = skin.PORT if c[2] < 1.2 else 0.05
    sea(f, c[1] < -90)
    SEA.active_material = LAKEM if c[1] < -90 else SEAM
    flock(f)
    S.frame_set(f)
    cy.seed = f
    t2 = time.time()
    S.render.filepath = TMP
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(TMP)
    im.colorspace_settings.name = "Non-Color"
    q = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(q)
    q = q.reshape(im.size[1], im.size[0], 4)[::-1, :, :3]
    np.save(f"{D}/f{f:04d}.npy", np.clip(q, 0, 60000).astype(np.float16))
    bpy.data.images.remove(im)
    os.remove(a)
    os.remove(b)
    print(
        "RENDER",
        f,
        round(time.time() - t1, 1),
        "s, wait",
        round(t2 - t1, 1),
        "mean",
        round(float(q.mean()), 3),
        flush=True,
    )
FOG.wait()
say("done")
