# sky.py (inside Blender): the clear morning sky as light, for the fog and for the lamp. writes sky.npz
import bpy, numpy as np, math, os

OUT = os.environ.get("OUT", "out")
S = bpy.context.scene
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
w = bpy.data.worlds.new("w")
S.world = w
w.use_nodes = True
t = w.node_tree
t.nodes.clear()
k = t.nodes.new("ShaderNodeTexSky")
print("note sky types", [e.identifier for e in k.bl_rna.properties["sky_type"].enum_items])
print("note sky props", [p.identifier for p in k.bl_rna.properties if not p.is_readonly][:40])


def shot(disc, W, name):
    k.sun_disc = disc
    S.render.engine = "CYCLES"
    S.cycles.samples = 16
    S.cycles.use_denoising = False
    S.render.resolution_x, S.render.resolution_y = W, W // 2
    S.view_settings.view_transform = "Raw"
    S.render.image_settings.file_format = "OPEN_EXR"
    S.render.image_settings.color_depth = "32"
    S.render.filepath = "/tmp/" + name
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(f"/tmp/{name}.exr")
    im.colorspace_settings.name = "Non-Color"
    a = np.empty(W * W // 2 * 4, np.float32)
    im.pixels.foreach_get(a)
    return a.reshape(W // 2, W, 4)[:, :, :3]


for ty in ("MULTIPLE_SCATTERING", "NISHITA"):
    try:
        k.sky_type = ty
        break
    except Exception:
        pass
k.sun_elevation = math.radians(12)
k.sun_rotation = 0.0
k.altitude = 200
for p, v in (("air_density", 1.0), ("aerosol_density", 0.55), ("dust_density", 0.55), ("ozone_density", 1.6)):
    if hasattr(k, p):
        setattr(k, p, v)
b = t.nodes.new("ShaderNodeBackground")
o = t.nodes.new("ShaderNodeOutputWorld")
t.links.new(k.outputs[0], b.inputs[0])
t.links.new(b.outputs[0], o.inputs[0])
c = bpy.data.cameras.new("c")
c.type = "PANO"
try:
    c.panorama_type = "EQUIRECTANGULAR"
except Exception:
    c.cycles.panorama_type = "EQUIRECTANGULAR"
co = bpy.data.objects.new("c", c)
S.collection.objects.link(co)
S.camera = co
co.rotation_euler = (math.pi / 2, 0, 0)  # looks along +y, z up; row 0 is the lowest direction
a = shot(False, 1024, "a")
d = shot(True, 8192, "d")
H, W = d.shape[:2]
el = (np.arange(H) + 0.5) / H * math.pi - math.pi / 2
i = np.abs(el - math.radians(12)) < 0.012
x = (np.arange(W) + 0.5) / W * 2 * math.pi - math.pi
j = np.abs(x) < 0.014
sub = d[np.ix_(i, j)]
bg = np.median(sub.reshape(-1, 3), 0)
E = ((sub - bg) * np.cos(el[i])[:, None, None]).sum((0, 1)) * (math.pi / H) ** 2
print(
    "note sun at",
    el[np.unravel_index(d.sum(-1).argmax(), (H, W))[0]] * 57.3,
    x[np.unravel_index(d.sum(-1).argmax(), (H, W))[1]] * 57.3,
    "irradiance",
    E,
    "horizon",
    a[260, 512],
    "zenith",
    a[-1, 0],
    "away",
    a[262, 0],
    a[300, 0],
)
np.savez(f"{OUT}/sky.npz", sky=a, sun=E)
