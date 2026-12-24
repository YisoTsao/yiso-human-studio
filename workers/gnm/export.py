"""幾何轉換與匯出：GNM 四邊形母版 → 分件、分材質的 GLB，以及靜態 OBJ。

座標：公尺、Y 向上、臉朝 +Z、角色左側為 +X，與 GNM 模板及 glTF 相同，因此不需鏡像。
UV 接縫會拆點；每個輸出點都記錄來源頂點（_SOURCE_VERTEX），morph 與回讀都靠它對回母版。
"""
from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import struct

import numpy as np

from workers import common
from workers.gnm import model

# 名稱, 線性底色, 粗糙度。灰模用色，不是從照片取得的外觀。
MATERIALS = {
    "skin": ((0.55, 0.52, 0.50, 1), 0.62), "sclera": ((0.46, 0.43, 0.41, 1), 0.35),
    "iris": ((0.10, 0.07, 0.05, 1), 0.4), "pupil": ((0.005, 0.005, 0.005, 1), 0.3),
    "cornea": ((1, 1, 1, 0.08), 0.05), "teeth": ((0.70, 0.66, 0.58, 1), 0.35),
    "gums": ((0.42, 0.16, 0.15, 1), 0.45), "tongue": ((0.45, 0.17, 0.16, 1), 0.5),
}
COMPONENTS = {"skin": "Head_Skin", "left_eye": "Eye_L", "right_eye": "Eye_R",
              "upper_teeth_and_gums": "Teeth_Upper", "lower_teeth_and_gums": "Teeth_Lower", "tongue": "Tongue"}


# 有外觀時改用貼圖的材質；眼球三個材質共用一張左右並排的貼圖
TEXTURES = {"skin": "basecolor.png", "sclera": "eyes.png", "iris": "eyes.png", "pupil": "eyes.png"}
EXTRA = {"cap": ("Hair_Cap", "hair_cap", "hair.png", 0.8), "front": ("Hair_Front", "hair_front", "hair.png", 0.85), "cards": ("Hair_Cards", "hair", "hair.png", 0.65), "lash": ("Eyelashes", "eyelash", "lash.png", 0.6)}
CUTOFF = 0.35


@dataclasses.dataclass(frozen=True)
class Part:
    component: str
    material: str
    quads: np.ndarray    # 屬於此分件的面編號
    source: np.ndarray   # 輸出點 → 母版頂點
    uv: np.ndarray       # glTF 慣例，v 向下，0–1
    tris: np.ndarray


@functools.cache
def parts() -> tuple[Part, ...]:
    h = model.head()
    quads = np.asarray(h.quads, np.int64)
    tiles = np.asarray(h.quad_udim_tiles)
    uv = np.asarray(h.quad_uvs_udim, np.float64).copy()
    uv[..., 0] -= (tiles - 1001)[:, None]
    uv[..., 1] = 1 - uv[..., 1]
    q_in = lambda name: (np.asarray(h.vertex_group(name)) > 0)[quads].all(1)

    mat = np.full(len(quads), "skin", object)
    mat[(tiles == 1002) | (tiles == 1004)] = "sclera"
    mat[((tiles == 1002) | (tiles == 1004)) & q_in("irises")] = "iris"
    mat[((tiles == 1002) | (tiles == 1004)) & q_in("pupils")] = "pupil"
    mat[(tiles == 1003) | (tiles == 1005)] = "cornea"
    mat[tiles == 1006] = "gums"
    mat[(tiles == 1006) & q_in("teeth")] = "teeth"
    mat[tiles == 1007] = "tongue"
    comp = np.full(len(quads), "", object)
    for name in COMPONENTS:
        comp[q_in(name) & (comp == "")] = name
    if (comp == "").any():
        raise RuntimeError(f"{(comp == '').sum()} 個面沒有對應分件")

    out = []
    for c in COMPONENTS:
        for m in MATERIALS:
            idx = np.where((comp == c) & (mat == m))[0]
            if not len(idx):
                continue
            key = np.column_stack([quads[idx].ravel(), np.round(uv[idx].reshape(-1, 2) * 1e6)]).astype(np.int64)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            out.append(Part(c, m, idx, key[first, 0], uv[idx].reshape(-1, 2)[first].astype(np.float32),
                            model.triangulate(inv.reshape(-1, 4)).astype(np.uint32)))
    return tuple(out)


def look_uv(p: Part) -> np.ndarray:
    """眼球貼圖左右並排，U 對半縮放；其餘不變。"""
    if TEXTURES.get(p.material) != "eyes.png":
        return p.uv
    return ((p.uv + [0 if p.component == "left_eye" else 1, 0]) * [0.5, 1]).astype(np.float32)


def write_glb(path, vertices: np.ndarray, extras: dict | None = None, look: dict | None = None, variant: str = "neutral", only: str | None = None) -> None:
    """only：head 不含頭髮，hair 只有頭髮（原點相同，匯入後會自動對齊）。vertices：母版順序 (17821, 3)。look 為 build.load 的外觀；沒有時輸出灰模。先寫暫存再改名，不留半成品。"""
    v = np.asarray(vertices, np.float32)
    normals = model.vertex_normals(np.asarray(vertices, np.float64), model.triangulate(np.asarray(model.head().quads)))
    blob, views, accs = bytearray(), [], []

    def add(a: np.ndarray, kind: str, target: int, bounds=False) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": target})
        blob.extend(a.tobytes())
        acc = {"bufferView": len(views) - 1, "componentType": 5125 if a.dtype == np.uint32 else 5126,
               "count": a.size if kind == "SCALAR" else len(a), "type": kind}
        if bounds:
            acc["min"], acc["max"] = a.min(0).tolist(), a.max(0).tolist()
        accs.append(acc)
        return len(accs) - 1

    if only == "hair":
        keep = {k: m for k, m in look["meshes"][variant].items() if k != "lash"}
        look = {"images": {"hair.png": look["images"]["hair.png"]}, "meshes": {variant: keep}}
    elif only == "head" and look:
        look = {"images": {k: b for k, b in look["images"].items() if k != "hair.png"}, "meshes": {variant: {k: m for k, m in look["meshes"][variant].items() if k == "lash"}}}
    names = list(MATERIALS)
    meshes: dict[str, list] = {c: [] for c in COMPONENTS}
    for p in parts() if only != "hair" else ():
        meshes[p.component].append({
            "attributes": {"POSITION": add(v[p.source], "VEC3", 34962, True), "NORMAL": add(normals[p.source], "VEC3", 34962),
                           "TEXCOORD_0": add(look_uv(p) if look else p.uv, "VEC2", 34962),
                           "_SOURCE_VERTEX": add(p.source.astype(np.float32), "SCALAR", 34962)},
            "indices": add(p.tris.ravel(), "SCALAR", 34963), "material": names.index(p.material)})
    mats = []
    for n, (color, rough) in MATERIALS.items():
        m = {"name": n, "pbrMetallicRoughness": {"baseColorFactor": list(color), "metallicFactor": 0, "roughnessFactor": rough}}
        if color[3] < 1:
            m["alphaMode"] = "BLEND"
        mats.append(m)
    shown = [c for c in COMPONENTS if meshes[c]]
    nodes = [{"name": COMPONENTS[c], "mesh": i} for i, c in enumerate(shown)]
    out_meshes = [{"name": COMPONENTS[c], "primitives": meshes[c]} for c in shown]
    if only == "hair":
        mats = []
    tex = {}
    if look:
        tex = {n: i for i, n in enumerate(look["images"])}
        for m in mats:
            if m["name"] == "teeth":
                m["pbrMetallicRoughness"]["baseColorFactor"] = [0.50, 0.45, 0.38, 1]
            if m["name"] in TEXTURES:
                m["pbrMetallicRoughness"] |= {"baseColorFactor": [1, 1, 1, 1], "baseColorTexture": {"index": tex[TEXTURES[m["name"]]]}}
                if m["name"] == "skin":
                    m["pbrMetallicRoughness"]["roughnessFactor"] = 0.55
        for key, e in look["meshes"][variant].items():
            node, mat_name, image, rough = EXTRA[key]
            mats.append({"name": mat_name, "doubleSided": key != "cap", "alphaMode": "OPAQUE" if key == "cap" else "MASK", **({} if key == "cap" else {"alphaCutoff": CUTOFF}),
                         "pbrMetallicRoughness": {"baseColorTexture": {"index": tex[image]}, "metallicFactor": 0, "roughnessFactor": rough}})
            nodes.append({"name": node, "mesh": len(out_meshes)})
            out_meshes.append({"name": node, "primitives": [{
                "attributes": {"POSITION": add(e.v.astype(np.float32), "VEC3", 34962, True), "NORMAL": add(_unit32(e.n), "VEC3", 34962),
                               "TEXCOORD_0": add(e.uv.astype(np.float32), "VEC2", 34962)},
                "indices": add(e.tris.astype(np.uint32).ravel(), "SCALAR", 34963), "material": len(mats) - 1}]})
    images = []
    for n in tex:
        b = look["images"][n]
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(b)})
        blob.extend(b)
        images.append({"name": n.removesuffix(".png"), "mimeType": "image/png", "bufferView": len(views) - 1})
    more = {"images": images, "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
            "textures": [{"source": i, "sampler": 0} for i in range(len(images))]} if images else {}
    k = len(nodes)
    doc = {"asset": {"version": "2.0", "generator": "Yiso Human Studio", "extras": {
               "modelVersion": common.MODEL_VERSION, "topologyId": model.topology_id(), "scale": "estimated", **(extras or {})}},
           "scene": 0, "scenes": [{"nodes": [k]}],
           "nodes": nodes + [{"name": "Hair" if only == "hair" else "Head", "children": list(range(k))}],
           "meshes": out_meshes, **more,
           "materials": mats, "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    data = (struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob)) + struct.pack("<I4s", len(js), b"JSON") + js
            + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))
    _atomic(path, data)


def _unit32(n: np.ndarray) -> np.ndarray:
    n = np.asarray(n, np.float64)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 1e-9, n / np.maximum(ln, 1e-12), [0, 0, 1.0]).astype(np.float32)


def write_obj(path, vertices: np.ndarray, look: dict | None = None) -> None:
    """靜態交付：保留四邊形與母版頂點順序，不含骨架與形變。"""
    path = pathlib.Path(path)
    quads = np.asarray(model.head().quads)
    lines = ["# Yiso Human Studio - static mesh, no rig or morph targets", f"mtllib {path.stem}.mtl"]
    lines += [f"v {a:.7f} {b:.7f} {c:.7f}" for a, b, c in np.asarray(vertices, float).tolist()]
    base, faces = 1, []
    h = model.head()
    tiles, uv = np.asarray(h.quad_udim_tiles), np.asarray(h.quad_uvs_udim, float)
    last = None
    for p in parts():
        u = uv[p.quads].copy()
        u[..., 0] -= (tiles[p.quads] - 1001)[:, None]
        if look and TEXTURES.get(p.material) == "eyes.png":
            u[..., 0] = (u[..., 0] + (p.component != "left_eye")) / 2
        flat, inv = np.unique(np.round(u.reshape(-1, 2), 6), axis=0, return_inverse=True)
        lines += [f"vt {a:.6f} {b:.6f}" for a, b in flat.tolist()]
        if p.component != last:
            faces.append(f"o {COMPONENTS[p.component]}")
            last = p.component
        faces.append(f"usemtl {p.material}")
        t = inv.reshape(-1, 4) + base
        faces += ["f " + " ".join(f"{a + 1}/{b}" for a, b in zip(q, tt)) for q, tt in zip(quads[p.quads].tolist(), t.tolist())]
        base += len(flat)
    has = lambda n: look and n in TEXTURES
    mtl = [f"newmtl {n}\n" + ("Kd 1 1 1\nmap_Kd textures/" + TEXTURES[n] if has(n) else f"Kd {c[0]} {c[1]} {c[2]}") + f"\nd {c[3]}\nNs {round((1 - r) * 200)}\n" for n, (c, r) in MATERIALS.items()]
    _atomic(path.with_suffix(".mtl"), "\n".join(mtl).encode())
    _atomic(path, "\n".join(lines + faces + [""]).encode())


def write_hair_obj(path, look: dict, variant: str, keys=None) -> None:
    """頭髮與睫毛另存一檔（keys 限定部件），頭部 OBJ 才能維持母版的頂點順序與四邊面。"""
    path = pathlib.Path(path)
    lines, mtl, base = [f"mtllib {path.stem}.mtl"], [], 1
    for key, m in look["meshes"][variant].items():
        if keys and key not in keys:
            continue
        node, name, image, rough = EXTRA[key]
        lines += [f"o {node}", f"usemtl {name}"]
        lines += [f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in m.v.tolist()] + [f"vt {a:.6f} {1 - b:.6f}" for a, b in m.uv.tolist()]
        lines += [f"vn {a:.4f} {b:.4f} {c:.4f}" for a, b, c in m.n.tolist()]
        lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in (m.tris.astype(np.int64) + base).tolist()]
        base += len(m.v)
        mtl.append(f"newmtl {name}\nKd 1 1 1\nmap_Kd textures/{image}\n" + ("" if key == "cap" else f"map_d textures/{image}\n") + f"Ns {round((1 - rough) * 200)}\n")
    _atomic(path.with_suffix(".mtl"), "\n".join(mtl).encode())
    _atomic(path, "\n".join(lines + [""]).encode())


def _atomic(path, data: bytes) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(p)
