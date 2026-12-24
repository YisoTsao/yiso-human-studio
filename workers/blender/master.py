"""由帶貼圖的 GLB 建立 Blender 母檔（.blend，貼圖內嵌）並算圖。

blender -b --factory-startup -P workers/blender/master.py -- 模型.glb 輸出.blend [算圖.png] [結果.json]
皮膚加上次表面散射，頭髮與睫毛用原始透明度混合；這些是 Blender 專用設定，GLB 維持通用 PBR。
"""
import json
import math
import sys

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args[0])
sc = bpy.context.scene
obs = [o for o in sc.objects if o.type == "MESH"]


def setin(node, name, value):
    if name in node.inputs:
        node.inputs[name].default_value = value


for m in bpy.data.materials:
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not b:
        continue
    if m.name == "skin":
        setin(b, "Subsurface Weight", 0.12)
        setin(b, "Subsurface Radius", (1.0, 0.35, 0.2))
        setin(b, "Subsurface Scale", 0.004)
        setin(b, "Roughness", 0.48)
    elif m.name in ("hair", "hair_front", "hair_cap"):
        photo = m.name == "hair_front"  # 照片裡已經有反光，不再疊一層
        setin(b, "Roughness", 0.8 if photo else 0.6)
        setin(b, "Specular IOR Level", 0.08 if photo else 0.25)
    elif m.name == "cornea":  # 透明鏡面，只留反光
        setin(b, "Alpha", 1.0)
        setin(b, "Transmission Weight", 1.0)
        setin(b, "IOR", 1.05)
        setin(b, "Roughness", 0.0)
        setin(b, "Coat Weight", 0.4)
        for l in list(b.inputs["Alpha"].links):
            m.node_tree.links.remove(l)

# 頭髮放在自己的集合，可一鍵隱藏或單獨匯出
hair = [o for o in obs if o.name.startswith("Hair_")]
if hair:
    col = bpy.data.collections.new("Hair")
    sc.collection.children.link(col)
    for o in hair:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)

pts = [o.matrix_world @ Vector(c) for o in obs for c in o.bound_box]
lo, hi = (Vector([f(p[k] for p in pts) for k in range(3)]) for f in (min, max))
mid = (lo + hi) / 2
eyes = [o for o in obs if o.name in ("Eye_L", "Eye_R")]
focus = Vector((0, 0, mid.z))


def light(name, loc, size, power, color):
    l = bpy.data.lights.new(name, "AREA")
    l.size, l.energy, l.color = size, power, color
    o = bpy.data.objects.new(name, l)
    o.location = focus + Vector(loc)
    o.rotation_euler = (focus - o.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(o)


light("Key", (-0.8, -1.4, 0.7), 0.9, 17, (1, 0.96, 0.92))
light("Fill", (1.3, -1.0, 0.2), 1.2, 7, (0.92, 0.96, 1))
light("Rim", (0.4, 1.4, 0.9), 0.7, 14, (1, 1, 1))
w = bpy.data.worlds.new("Studio")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.32, 0.34, 0.37, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.7
sc.world = w
cams = []
for i, deg in enumerate((0, 40, 90, 180)):
    c = bpy.data.objects.new(f"Cam_{deg}", bpy.data.cameras.new(f"Cam_{deg}"))
    c.data.lens, c.data.clip_start = 85, 0.01
    a, d = math.radians(deg), (hi.z - lo.z) * 85 / 36 * 1.12
    c.location = focus + Vector((math.sin(a), -math.cos(a), 0)) * d
    c.rotation_euler = (focus - c.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(c)
    cams.append(c)
sc.camera = cams[0]
sc.view_settings.view_transform = "Standard"
sc.render.engine = "CYCLES"
gpu = False
try:
    p = bpy.context.preferences.addons["cycles"].preferences
    p.compute_device_type = "METAL"
    p.get_devices()
    for x in p.devices:
        x.use = x.type == "METAL"
    gpu = any(x.use for x in p.devices)
except Exception:  # 沒有 GPU 時退回 CPU
    pass
sc.cycles.device = "GPU" if gpu else "CPU"
sc.cycles.samples, sc.cycles.use_denoising = 40, True
sc.cycles.transparent_max_bounces = 24
sc.render.resolution_x = sc.render.resolution_y = 640

if len(args) > 2:
    import numpy as np

    tiles = []
    for c in cams:
        sc.camera = c
        sc.render.filepath = args[2] + f".{c.name}.png"
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(sc.render.filepath)
        px = np.empty(len(im.pixels), np.float32)
        im.pixels.foreach_get(px)
        tiles.append(px.reshape(640, 640, 4))
        bpy.data.images.remove(im)
    sheet = np.hstack(tiles)
    im = bpy.data.images.new("sheet", sheet.shape[1], sheet.shape[0])
    im.pixels.foreach_set(sheet.ravel())
    im.filepath_raw, im.file_format = args[2], "PNG"
    im.save()
    bpy.data.images.remove(im)
    import os

    for c in cams:
        os.remove(args[2] + f".{c.name}.png")
    sc.camera = cams[0]

bpy.ops.file.pack_all()
sc.render.filepath = "//render"
bpy.ops.wm.save_as_mainfile(filepath=args[1], compress=True)
if len(args) > 3:
    json.dump({"blender": bpy.app.version_string, "device": sc.cycles.device, "objects": sorted(o.name for o in obs),
               "triangles": sum(len(o.data.polygons) for o in obs), "materials": sorted(m.name for m in bpy.data.materials),
               "images": sorted([i.name, *i.size, bool(i.packed_file)] for i in bpy.data.images if i.users and i.size[0]),
               "missingUV": [o.name for o in obs if not o.data.uv_layers]}, open(args[3], "w"), indent=1)
