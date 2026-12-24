"""載入 GNM Head／OpenXR／Body，並建立 Head→Body 的逐點對應。"""
from __future__ import annotations

import functools
import hashlib

import numpy as np

from workers import common
from gnm.shape import gnm_numpy as g

V4 = g.GNMMajorVersion.V4


@functools.cache
def head():
    return g.GNM.from_remote(version=V4, variant=g.GNMVariant.HEAD)


@functools.cache
def openxr():
    return g.GNM.from_remote(version=V4, variant=g.GNMVariant.OPENXR_HEAD)


@functools.cache
def body():
    return g.GNM.from_remote(version=V4, variant=g.GNMVariant.BODY)


@functools.cache
def topology_id() -> str:
    """拓樸指紋：面索引＋頂點數。切換模型版本時先比對。"""
    h = head()
    return "head-" + hashlib.sha256(np.asarray(h.quads, np.int32).tobytes()).hexdigest()[:16]


def _edge_map(quads: np.ndarray) -> dict:
    out = {}
    for fi, q in enumerate(quads.tolist()):
        for k in range(4):
            out[(q[k], q[(k + 1) % 4])] = (fi, k)
    return out


@functools.cache
def head_to_body() -> np.ndarray:
    """每個 Head 頂點在 Body 網格中的索引。

    兩者拓樸相同但頂點順序不同。先以共用的 383 維表情基底當指紋找出會動的點，
    再沿著有向邊逐面擴散到頭皮等不動的區域。結果逐面驗證後快取。
    """
    cache = common.MODELS / "head_to_body.npy"
    h, b = head(), body()
    if cache.exists():
        m = np.load(cache)
        if len(m) == h.num_vertices:
            return m
    from scipy.spatial import cKDTree

    idx = np.where(b.vertex_group("head") > 0)[0]
    R = np.random.default_rng(0).standard_normal((h.expression_dim * 3, 12))
    fh = np.asarray(h.expression_basis).transpose(1, 0, 2).reshape(h.num_vertices, -1) @ R
    fb = np.asarray(b.expression_basis).transpose(1, 0, 2).reshape(b.num_vertices, -1)[idx] @ R
    d, i = cKDTree(fb).query(fh, k=2)
    m = np.full(h.num_vertices, -1)
    ok = (np.abs(fh).sum(1) > 1e-5) & (d[:, 0] < 1e-9) & (d[:, 1] > 1e-8)
    m[ok] = idx[i[ok, 0]]

    # 眼球、牙齒與舌頭共用 1002–1007 的 UDIM UV，直接以 UV 對點。
    hu, bu = np.asarray(h.quad_uvs_udim), np.asarray(b.quad_uvs_udim)
    ht, bt = np.asarray(h.quad_udim_tiles), np.asarray(b.quad_udim_tiles)
    for tile in range(1002, 1008):
        hs, bs = ht == tile, bt == tile
        dist, near = cKDTree(bu[bs].mean(1)).query(hu[hs].mean(1))
        if dist.max() > 1e-5:
            raise RuntimeError(f"UDIM {tile} 對應失敗")
        for a, au, c, cu in zip(h.quads[hs], hu[hs], b.quads[bs][near], bu[bs][near]):
            for k in range(4):
                m[a[k]] = c[np.argmin(((cu - au[k]) ** 2).sum(1))]

    be = _edge_map(b.quads)
    hq, bq = h.quads.tolist(), b.quads.tolist()
    done = np.zeros(len(hq), bool)
    changed = True
    while changed:
        changed = False
        for fi, q in enumerate(hq):
            if done[fi]:
                continue
            for k in range(4):
                a, c = m[q[k]], m[q[(k + 1) % 4]]
                if a >= 0 and c >= 0 and (a, c) in be:
                    bf, bk = be[(a, c)]
                    for j in range(4):
                        m[q[(k + j) % 4]] = bq[bf][(bk + j) % 4]
                    done[fi] = changed = True
                    break
    if (m < 0).any():
        raise RuntimeError(f"頭身對應未完成，剩 {(m < 0).sum()} 點")
    bset = {tuple(sorted(q)) for q in bq}
    bad = sum(tuple(sorted(m[q].tolist())) not in bset for q in np.asarray(hq))
    if bad or len(np.unique(m)) != len(m):
        raise RuntimeError(f"頭身對應驗證失敗：{bad} 面不符")
    np.save(cache, m)
    return m


def triangulate(quads: np.ndarray) -> np.ndarray:
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def vertex_normals(v: np.ndarray, tris: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v, dtype=np.float64)
    f = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    for k in range(3):
        for ax in range(3):
            n[:, ax] += np.bincount(tris[:, k], f[:, ax], minlength=len(v))
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(ln, 1e-20)).astype(np.float32)
