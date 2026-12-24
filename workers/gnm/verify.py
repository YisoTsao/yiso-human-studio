"""獨立回讀：以 trimesh 重開 GLB（不經過本專案寫檔程式），與 params.npz 內的母版逐點比對。"""
from __future__ import annotations

import pathlib

import numpy as np

TOL = 1e-6  # 公尺；float32 在此尺度的捨入約 3e-8


def _load(path):
    import trimesh

    sc = trimesh.load(path, process=False, maintain_order=True)
    geo = []
    for name in sc.graph.nodes_geometry:
        T, g = sc.graph[name]
        m = sc.geometry[g]
        if "_SOURCE_VERTEX" not in m.vertex_attributes:  # 頭髮與睫毛不屬於母版，另行檢查
            continue
        geo.append((g, trimesh.transform_points(m.vertices, T), np.asarray(m.faces),
                    np.asarray(m.vertex_attributes["_SOURCE_VERTEX"]).ravel().round().astype(int), np.asarray(m.visual.uv)))
    return geo


def check_look(path, hair_only: bool = False) -> dict | None:
    """頭髮、睫毛與貼圖：有限座標、UV 範圍、繞序與法線同向、貼圖確實內嵌。灰模回傳 None。"""
    import trimesh

    sc = trimesh.load(path, process=False, maintain_order=True)
    parts, textured = {}, {}
    for g, m in sc.geometry.items():
        tex = getattr(m.visual.material, "baseColorTexture", None) if hasattr(m.visual, "material") else None
        textured[g] = None if tex is None else list(tex.size)
        if "_SOURCE_VERTEX" in m.vertex_attributes:
            continue
        v, n, f, uv = np.asarray(m.vertices), np.asarray(m.vertex_normals), np.asarray(m.faces), np.asarray(m.visual.uv)
        c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        parts[g] = {"triangles": int(len(f)), "finite": bool(np.isfinite(v).all() and np.isfinite(n).all()), "uvInRange": bool(uv.min() >= -1e-6 and uv.max() <= 1 + 1e-6),
                    "windingOk": bool(((c * n[f].sum(1)).sum(1) >= -1e-12).mean() > 0.98), "texture": textured[g]}
    if not parts and not any(textured.values()):
        return None
    ok = (bool(parts) if hair_only else bool(textured.get("Head_Skin"))) and all(p["finite"] and p["uvInRange"] and p["windingOk"] and p["texture"] for p in parts.values())
    return {"parts": parts, "skinTexture": textured.get("Head_Skin"), "passed": bool(ok)}


def check_glb(path, expected: np.ndarray, quads: np.ndarray) -> dict:
    geo = _load(path)
    src = np.concatenate([g[3] for g in geo])
    pos = np.concatenate([g[1] for g in geo])
    err = np.abs(pos - expected[src]).max(1)
    back = np.concatenate([g[3][g[2]] for g in geo])
    want = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    # 頂點循環順序也要一致，才能抓到翻面
    canon = lambda t: np.unique(np.stack([np.roll(r, -int(np.argmin(r))) for r in t]), axis=0)
    eye = lambda n: np.concatenate([g[1] for g in geo if n in g[0]]).mean(0)
    p = expected[back]
    r = {"triangles": int(len(back)), "expectedTriangles": int(len(want)),
         "facesMatch": bool(len(back) == len(want) and np.array_equal(canon(back), canon(want))),
         "sourceVerticesCovered": bool(len(np.unique(src)) == len(expected)),
         "maxErrorM": float(err.max()), "boundsErrorM": float(max(np.abs(pos.min(0) - expected.min(0)).max(), np.abs(pos.max(0) - expected.max(0)).max())),
         "uvInRange": bool(all(g[4].min() >= 0 and g[4].max() <= 1 for g in geo)),
         "outputVertices": int(len(pos)), "parts": len(geo),
         "notMirrored": bool(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() > 0 and eye("Eye_L")[0] > eye("Eye_R")[0])}
    r["passed"] = bool(r["facesMatch"] and r["sourceVerticesCovered"] and r["uvInRange"] and r["notMirrored"]
                       and r["maxErrorM"] < TOL and r["boundsErrorM"] < TOL)
    look = check_look(path)
    if look:
        r["look"], r["passed"] = look, bool(r["passed"] and look["passed"])
    return r


def check_obj(path, expected: np.ndarray, quads: np.ndarray) -> dict:
    """自行解析文字檔：頂點順序、四邊面與材質引用。"""
    path = pathlib.Path(path)
    v, vt, f, used, lib = [], 0, [], set(), ""
    for line in path.read_text("utf-8").splitlines():
        k, _, rest = line.partition(" ")
        if k == "v":
            v.append([float(x) for x in rest.split()])
        elif k == "vt":
            vt += 1
        elif k == "f":
            f.append([[int(x) - 1 for x in c.split("/")] for c in rest.split()])
        elif k == "usemtl":
            used.add(rest)
        elif k == "mtllib":
            lib = rest
    mtl = path.parent / lib
    defined = {l.split()[1] for l in mtl.read_text().splitlines() if l.startswith("newmtl")} if lib and mtl.is_file() else set()
    f = np.array(f)
    canon = lambda q: q[np.lexsort(q.T)]
    r = {"vertices": len(v), "quads": len(f), "maxErrorM": float(np.abs(np.array(v) - expected).max()) if len(v) == len(expected) else None,
         "facesMatch": bool(f.shape[:2] == quads.shape and np.array_equal(canon(f[..., 0]), canon(np.asarray(quads)))),
         "uvIndicesValid": bool(f[..., 1].min() >= 0 and f[..., 1].max() < vt), "materialsFound": bool(used and used <= defined), "static": True}
    r["passed"] = bool(r["maxErrorM"] is not None and r["maxErrorM"] < TOL and r["facesMatch"] and r["uvIndicesValid"] and r["materialsFound"])
    return r


def verify(folder) -> dict:
    d = pathlib.Path(folder)
    p = np.load(d / "params.npz")
    out = {n: check_glb(d / f"{n}.glb", p[f"{n}_vertices"], p["quads"]) for n in ("neutral", "observed")}
    out["passed"] = all(v["passed"] for v in out.values())
    return out
