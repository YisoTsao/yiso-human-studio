"""Blender 無介面回讀：匯入 GLB，報告尺度、朝向、分件與材質，並從固定相機算圖。

blender -b --factory-startup -P workers/blender/readback.py -- 模型.glb 結果.json [算圖.png]
"""
import json
import math
import sys

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args[0])
obs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
# Blender 為 Z 向上：glTF (x, y, z) → (x, -z, y)
pts = {o.name: [o.matrix_world @ v.co for v in o.data.vertices] for o in obs}
allp = [p for v in pts.values() for p in v]
gl = [(p.x, p.z, -p.y) for p in allp]
lo, hi = [min(p[k] for p in gl) for k in range(3)], [max(p[k] for p in gl) for k in range(3)]
mean = lambda n: sum(pts[n], Vector()) / len(pts[n])
eyes = (mean("Eye_L") + mean("Eye_R")) / 2
r = {"blender": bpy.app.version_string, "objects": sorted(pts), "triangles": sum(len(o.data.polygons) for o in obs),
     "materials": sorted({m.name for o in obs for m in o.data.materials}), "bounds": {"min": lo, "max": hi},
     "eyeLeftIsPositiveX": mean("Eye_L").x > mean("Eye_R").x, "facesPlusZ": -eyes.y > (lo[2] + hi[2]) / 2,
     "hasUV": all(o.data.uv_layers for o in obs), "missingMaterial": any(not o.data.materials or None in list(o.data.materials) for o in obs)}
json.dump(r, open(args[1], "w"), indent=2)

if len(args) > 2:
    sc = bpy.context.scene
    c = Vector([(min(p[k] for p in allp) + max(p[k] for p in allp)) / 2 for k in range(3)])
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type, cam.data.ortho_scale = "ORTHO", 0.4
    a = math.radians(45)
    cam.location = c + Vector((math.sin(a), -math.cos(a), 0)) * 2
    cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.rotation_euler = 3, (math.radians(50), 0, math.radians(10))
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.25, 0.27, 0.3, 1)
    for o in (cam, sun):
        sc.collection.objects.link(o)
    sc.world, sc.camera = w, cam
    sc.render.engine = "BLENDER_WORKBENCH" if "--workbench" in args else "CYCLES"
    if sc.render.engine == "CYCLES":
        sc.cycles.samples, sc.cycles.device = 24, "CPU"
    sc.render.resolution_x = sc.render.resolution_y = 700
    sc.render.filepath = args[2]
    bpy.ops.render.render(write_still=True)
