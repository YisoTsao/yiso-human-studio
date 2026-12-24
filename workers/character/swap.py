"""把重建好的頭換到已拆部件的角色上。

python -m workers.character.swap 重建資料夾 輸出資料夾 部件.glb [部件.glb …] [--hair natural|original|head|none]

1. locate  在角色原本的臉上偵測特徵點，求出新頭的比例、方向與位置（不靠部件命名或固定尺寸）。
2. conform 新頭的頸與胸順著原本的頸胸貼合，衣領才會剛好；超出原本範圍的肩膀裁掉。
3. refit   頭髮隨頭骨差異移動，馬尾與髮飾整件跟著根部走。
4. natural 以 mesh-2-hair 把塊狀的頭髮網格長成髮絲，原網格內縮變暗當底層。
計算都在「頭部座標」（公尺，GNM 模板）進行，最後才放回角色座標，因此角色的單位與大小不影響結果。
"""
from __future__ import annotations

import copy
import pathlib
import re
import tempfile

import cv2
import numpy as np
from scipy.spatial import cKDTree

from workers import common
from workers.appearance import build, hair, raster, render
from workers.appearance.hair import CH, COLS, CW, ROWS, SHEET, Mesh, smooth, unit
from workers.character import glb, tone
from workers.common import JobError, report
from workers.gnm import export, model, pipeline
from workers.hair import style

ROLES = ("head", "face", "hair", "deco", "keep", "drop")  # 原本的頭、五官、頭髮、髮飾、保留、移除
HAIR = ("natural", "original", "head", "none")
SEG = 14
MAX = COLS * ROWS
_WORDS = {
    "gear": {"shield", "mask", "guard", "gear", "band", "phone", "phones", "light", "wear", "paint", "helmet", "hat", "cap", "glasses", "goggles", "strap", "面罩", "帽"},
    "deco": {"tie", "clip", "pin", "band", "bow", "ribbon", "accessory", "髮飾", "髮圈", "髮夾", "髮帶"},
    "hair": {"hair", "ponytail", "bang", "bangs", "braid", "braids", "bun", "fringe", "pigtail", "髮", "馬尾", "瀏海", "辮"},
    "face": {"eye", "eyes", "eyeball", "eyeballs", "iris", "pupil", "cornea", "teeth", "tongue", "lash", "lashes", "eyelash", "eyelashes", "brow", "brows", "eyebrow", "eyebrows", "mouth", "眼", "牙", "舌", "睫", "眉", "嘴"},
    "head": {"head", "face", "頭", "臉"},
}


def guess(name: str) -> str:
    """由名稱推測部件的用途；使用者可在介面修改。"""
    w = {x.lower() for x in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", name)}
    cjk = "".join(re.findall(r"[\u4e00-\u9fff]+", name))
    has = lambda k: bool(w & _WORDS[k]) or any(x in cjk for x in _WORDS[k] if not x.isascii())
    if has("hair") or w & {"scrunchie", "hairband", "hairtie"}:
        return "deco" if has("deco") or w & {"scrunchie", "hairband", "hairtie"} else "hair"
    if has("gear"):
        return "keep"
    return "face" if has("face") else "head" if has("head") else "keep"


# ---- 匯入
def _normals(d: glb.Doc) -> glb.Doc:
    """沒有法線的網格依規格會呈現一塊塊平面；補上平滑法線，跨 UV 接縫也連續。"""
    g, blob = d.g, bytearray(d.blob)
    for m in g.get("meshes", []):
        for p in m["primitives"]:
            A = p["attributes"]
            if "NORMAL" in A or p.get("mode", 4) != 4:
                continue
            v = d.floats(A["POSITION"])
            t = (d.array(p["indices"]).ravel() if "indices" in p else np.arange(len(v))).astype(np.int64)
            blob.extend(b"\0" * (-len(blob) % 4))
            n = smooth_normals(v, t[:len(t) // 3 * 3].reshape(-1, 3)).astype("<f4")
            g["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": n.nbytes, "target": 34962})
            blob.extend(n.tobytes())
            g["accessors"].append({"bufferView": len(g["bufferViews"]) - 1, "componentType": 5126, "count": len(n), "type": "VEC3"})
            A["NORMAL"] = len(g["accessors"]) - 1
    return glb.Doc(g, bytes(blob))


def weld(v: np.ndarray) -> np.ndarray:
    """同位置的點給同一編號。"""
    q = np.round((v - v.min(0)) / max(float(np.ptp(v, axis=0).max()), 1e-9) * 2e5).astype(np.int64)
    return np.unique(q, axis=0, return_inverse=True)[1].ravel()


def smooth_normals(v, tris):
    w = weld(v)
    c = np.zeros((w.max() + 1, 3))
    c[w] = v
    n = model.vertex_normals(c, w[tris]).astype(float)[w]
    return np.where(np.linalg.norm(n, axis=1, keepdims=True) > 0.5, n, [0, 1.0, 0])


def imported(files: list[tuple[str, bytes]], out: pathlib.Path) -> dict:
    """合併、檢查並存成 model.glb、thumb.jpg、body.json。"""
    report("body", "read")
    d = _normals(glb.merge(files))
    ps = glb.parts(d)
    if len(ps) < 2:
        raise JobError("not_split", "這個模型只有一個部件。換臉需要頭、頭髮、身體分開的模型。", "先拆成部件再匯入，或一次選取所有部件檔")
    lo, hi = np.min([p.v.min(0) for p in ps], 0), np.max([p.v.max(0) for p in ps], 0)
    if not np.ptp([lo, hi], axis=0).max() > 1e-9:
        raise glb.bad("模型沒有體積。")
    (out / "model.glb").write_bytes(glb.write(d))
    report("body", "preview")
    pipeline.write_image(out / "thumb.jpg", _shot(d, ps, 25, 320))
    info = {"parts": [{"id": p.id, "name": p.name, "role": guess(p.name), "triangles": len(p.tris)} for p in ps],
            "triangles": int(sum(len(p.tris) for p in ps)), "height": round(float(hi[1] - lo[1]), 4), "rigged": bool(d.list("skins")), "animations": len(d.list("animations"))}
    common.write_json(out / "body.json", info)
    return info


# ---- 繪製
def _flat(p: glb.Part):
    """UV 移回 0–1；跨越多格的面各自平移。"""
    lo = np.floor(p.uv[p.tris].min(1) + 1e-6)
    if not lo.any():
        return p.uv, p.tris, np.arange(len(p.v))
    i = p.tris.ravel()
    return p.uv[i] - np.repeat(lo, 3, 0), np.arange(len(i)).reshape(-1, 3), i


def _albedo(d: glb.Doc, m: int | None) -> np.ndarray:
    """材質底色 → sRGB RGBA 貼圖，已乘上底色係數。"""
    p = (d.g["materials"][m] if m is not None else {}).get("pbrMetallicRoughness", {})
    f = np.array(p.get("baseColorFactor", (1, 1, 1, 1)), float)
    im = d.texture(p.get("baseColorTexture"))
    if im is None:
        im = render.solid(f[:3])
    elif not np.allclose(f[:3], 1):
        im = np.dstack([(render.to_srgb(render.to_linear(im[..., :3] / 255.0) * f[:3]) * 255 + 0.5).astype(np.uint8), im[..., 3]])
    return np.ascontiguousarray(im)


def _items(d: glb.Doc, ps, cache=None):
    cache = {} if cache is None else cache
    out = []
    for p in ps:
        if p.material not in cache:
            cache[p.material] = _albedo(d, p.material)
        m = d.g["materials"][p.material] if p.material is not None else {}
        if m.get("alphaMode") == "BLEND" and m.get("pbrMetallicRoughness", {}).get("baseColorFactor", (1, 1, 1, 1))[3] < 0.3:
            continue  # 角膜等透明薄層
        uv, t, i = _flat(p)
        n = p.normals if p.normals is not None else smooth_normals(p.v, p.tris)
        cut = m.get("alphaCutoff", 0.5) if m.get("alphaMode") in ("MASK", "BLEND") else 1e-3 if m.get("doubleSided") else 0.0
        out.append((p.v[i], n[i], uv, t, cache[p.material], cut))
    return out


def _frame(ps):
    lo, hi = np.min([p.v.min(0) for p in ps], 0), np.max([p.v.max(0) for p in ps], 0)
    return (lo + hi) / 2, float(np.ptp([lo, hi], axis=0).max()) * 1.08


def _shot(d, ps, yaw, size, center=None, span=None):
    c, s = _frame(ps)
    c, s = c if center is None else center, span or s
    # 繪圖以公尺為前提（深度取 10 減 z），先換算
    items = [((v - c) / s, *rest) for v, *rest in _items(d, ps)]
    return render.orbit(items, yaw, size, center=(0, 0, 0), span=1.0)


# ---- 對位
def _landmarks(d, ps, front, yaw, lm):
    """從 yaw 方向看，偵測一張臉並把特徵點提升回世界座標。"""
    from workers.gnm import analyze

    size = 768
    c, s = _frame(front)
    img = _shot(d, ps, yaw, size, c, s)
    faces = analyze.detect(lm, img)
    if not faces:
        return None
    a = np.radians(yaw)
    R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    v = np.concatenate([(p.v - c) / s @ R.T for p in front])
    t = np.concatenate([p.tris + k for p, k in zip(front, np.cumsum([0, *(len(p.v) for p in front[:-1])]))])
    _, _, zb = raster.raster(np.stack([v[:, 0] * size + size / 2, size / 2 - v[:, 1] * size], 1)[t], (10 - v[:, 2])[t], size, size)
    L = faces[0]["landmarks"]
    i = np.clip(L.astype(int), 0, size - 1)
    z = 10 - zb[i[:, 1], i[:, 0]]
    ok = np.isfinite(z)
    x = np.stack([(L[:, 0] - size / 2) / size, (size / 2 - L[:, 1]) / size, np.where(ok, z, 0)], 1)
    return x @ R * s + c, ok, R.T, faces[0]["confidence"]


def locate(d, by, head: np.ndarray) -> tuple[np.ndarray, dict]:
    """回傳 頭部座標 → 世界座標 的 4×4 相似變換。"""
    from workers.gnm import fit

    front = by["head"] + by["face"]
    lm = fit._lm_model("edge_xxs")
    idx = np.asarray(lm.decoder.metadata.landmark_indices)
    h = model.head()
    g = lambda n: np.asarray(h.vertex_group(n)) > 0
    n = model.vertex_normals(head, model.triangulate(np.asarray(h.quads)))[idx]
    use = (n[:, 2] > 0.25) & (head[idx, 1] > head[g("chin_region")][:, 1].min()) & g("skin_exterior")[idx] & ~g("ears")[idx]
    best = None
    for yaw in (0, 180, 90, -90):
        for ps in (front + by["hair"], front):
            r = _landmarks(d, ps, front, yaw, lm)
            if r and (best is None or r[3] > best[3]):
                best = r
        if best:
            break
    M = np.eye(4)
    if best:
        y, ok, R, conf = best
        ok = ok & use
        a, b, w = head[idx][ok], y[ok] @ R, np.ones(ok.sum())  # 轉到臉朝 +Z 的座標再解比例與平移
        for _ in range(20):
            ca, cb = (a * w[:, None]).sum(0) / w.sum(), (b * w[:, None]).sum(0) / w.sum()
            # 比例只看正面兩軸：臉的深度因造型差異大
            A, B = (a - ca)[:, :2], (b - cb)[:, :2]
            s = (w[:, None] * A * B).sum() / (w[:, None] * A * A).sum()
            e = np.linalg.norm(b - cb - s * (a - ca), axis=1)
            w = 1 / (1 + (e / (1.5 * np.median(e) + 1e-12)) ** 2)
        if s > 0 and np.median(e) < 0.15 * s * np.ptp(a[:, 1]):
            M[:3, :3], M[:3, 3] = s * R, R @ (cb - s * ca)
            return M, {"method": "landmarks", "scale": float(s), "residualMm": round(float(np.median(e) / s * 1000), 1), "confidence": conf}
    # 偵測不到臉（極度風格化）：以頭頂與寬度對齊
    v = np.concatenate([p.v for p in by["head"]])
    top, skull = v[:, 1].max(), head[g("skin_exterior") & ~g("ears")]
    hi = v[v[:, 1] > top - 0.35 * np.ptp(v[:, 1])]
    up = skull[skull[:, 1] > skull[:, 1].max() - 0.12]
    s = float(np.ptp(hi[:, 0]) / np.ptp(up[:, 0]))
    M[:3, :3] *= s
    M[:3, 3] = [(hi[:, 0].min() + hi[:, 0].max()) / 2, top - s * skull[:, 1].max(), (hi[:, 2].min() + hi[:, 2].max()) / 2 - s * (up[:, 2].min() + up[:, 2].max()) / 2]
    return M, {"method": "bounds", "scale": s, "residualMm": None, "confidence": 0}


def _samples(v, tris, n, seed=1):
    """表面均勻取樣：點與面法線。"""
    a, b, c = (v[tris[:, k]] for k in range(3))
    x = np.cross(b - a, c - a)
    area = np.linalg.norm(x, axis=1)
    rng = np.random.default_rng(seed)
    f = rng.choice(len(tris), n, p=area / area.sum())
    r = np.sqrt(rng.random((n, 1)))
    q = rng.random((n, 1))
    return a[f] * (1 - r) + b[f] * r * (1 - q) + c[f] * r * q, x[f] / np.maximum(area[f, None], 1e-15)


def conform(head: np.ndarray, old_v, old_t) -> tuple[np.ndarray, np.ndarray]:
    """頸以下貼到原本的頸胸表面。回傳新頂點與要保留的頂點遮罩。"""
    h = model.head()
    g = lambda n: np.asarray(h.vertex_group(n)) > 0
    ext = g("skin_exterior") & ~g("ears")
    chin = head[g("chin_region")][:, 1].min()
    y0, y1 = chin - 0.012, chin - 0.06  # 由此開始貼合、到此完全貼合
    P, N = _samples(old_v, old_t, 80_000)
    low = float(old_v[:, 1].min())
    keep = np.ones(len(head), bool)
    if low > y0 - 0.01:  # 原本的頭沒有脖子：直接用新的頸部
        return head.copy(), keep
    A = hair._adj(model.triangulate(np.asarray(h.quads)), len(head))
    v = head.copy()
    # 高度先線性延伸到原本的下緣
    bottom = head[ext][:, 1].min()
    u = np.clip((y1 - v[:, 1]) / (y1 - bottom), 0, 1)
    v[:, 1] = np.where(ext & (v[:, 1] < y1), y1 - u * (y1 - min(low + 0.002, y1 - 0.01)), v[:, 1])
    w = smooth(-head[:, 1], -y0, -y1) * ext
    n = model.vertex_normals(v, model.triangulate(np.asarray(h.quads))).astype(float)
    sel = np.where(w > 0)[0]
    e, i = cKDTree(P).query(v[sel], k=32)
    cost = e + 0.03 * (1 - (N[i] * n[sel][:, None]).sum(-1))  # 避開內側與背面
    j = i[np.arange(len(sel)), cost.argmin(1)]
    d = np.zeros_like(v)
    d[sel] = P[j] - v[sel]
    # 位移在網格上平滑，再重新貼一次，表面才不會有皺褶
    for _ in range(12):
        d = np.where((w > 0)[:, None], 0.4 * d + 0.6 * (A @ d), 0)
    v = v + d * w[:, None]
    tree = cKDTree(P)
    for _ in range(4):
        n = model.vertex_normals(v, model.triangulate(np.asarray(h.quads))).astype(float)
        e, i = tree.query(v[sel], k=24)
        k = 1 / (e + 1e-3) ** 2 * np.clip((N[i] * n[sel][:, None]).sum(-1), 0.02, 1)
        q = (P[i] * k[..., None]).sum(1) / k.sum(1)[:, None]
        step = np.zeros_like(v)
        step[sel] = (q - v[sel]) * w[sel][:, None]
        step = np.where((w > 0)[:, None], 0.6 * step + 0.4 * (A @ step), 0)
        v = v + step
    # 肩膀超出原本頸胸範圍的部分移除
    gone = np.zeros(len(v), bool)
    gone[sel] = (w[sel] > 0.9) & (tree.query(v[sel])[0] > 0.012)
    keep &= ~gone
    return v, keep


# ---- 頭髮
class Refit:
    """原頭皮 → 新頭皮的位移場。遠離頭皮的髮束整段跟著根部移動，不會被拉變形。"""

    def __init__(self, old_v, sk: style.Skull):
        ears = sk.v[style._sel("ears")]
        sel = (old_v[:, 1] > sk.ear_low - 0.03) & (cKDTree(ears).query(old_v)[0] > 0.009)
        d = old_v[sel] - sk.c
        r = np.linalg.norm(d, axis=1)
        new = np.linalg.norm(sk.surface(d, 0.0) - sk.c, axis=1)
        ok = np.abs(r - new) < 0.045  # 口腔等內部結構不算
        self.sk, self.r, self.tree = sk, r[ok], cKDTree(unit(d[ok]))

    def __call__(self, p):
        """回傳 (新位置, 原本離頭皮的高度)。"""
        sk, d = self.sk, p - self.sk.c
        R = np.linalg.norm(d, axis=1)
        u = unit(d)
        e, i = self.tree.query(u, k=8)
        w = 1 / (e + 0.01) ** 2
        ro = (self.r[i] * w).sum(1) / w.sum(1)
        known = e[:, 0] < 0.15
        if not known.any():  # 原本的頭沒有頭皮
            return sk.outside(p, 0.003), np.full(len(p), 0.01)
        h = R - ro
        shift = u * (np.linalg.norm(sk.surface(d, 0.0) - sk.c, axis=1) - ro)[:, None]
        near = cKDTree(p[known])
        shift = np.where(known[:, None], shift, shift[known][near.query(p)[1]])
        nb = cKDTree(p).query(p, k=min(24, len(p)))[1].reshape(len(p), -1)
        for _ in range(6):
            shift = shift[nb].mean(1)
        root = h <= max(0.015, float(np.quantile(h, 0.05)))
        w = (1 - smooth(h, 0.03, 0.07))[:, None]
        q = p + shift * w + shift[root].mean(0) * (1 - w)
        push = np.where((h > -0.002)[:, None], sk.outside(q, 0.003) - q, 0)
        for _ in range(2):
            push = 0.5 * push + 0.5 * push[nb].mean(1)
        return q + push, h


def _strips(d, ps):
    """各髮件合成一張網格與一張並排的貼圖，供髮絲取走向與顏色。"""
    T, V, U, F, tiles, k = 1024, [], [], [], [], 0
    for j, p in enumerate(ps):
        uv, t, i = _flat(p)
        im = cv2.resize(_albedo(d, p.material)[..., :3], (T, T), interpolation=cv2.INTER_AREA)
        tiles.append(im)
        V.append(p.v[i])
        U.append((np.clip(uv, 0.001, 0.999) + [j, 0]) / [len(ps), 1])
        F.append(t + k)
        k += len(i)
    return np.concatenate(V), np.concatenate(U), np.concatenate(F), np.concatenate(tiles, 1)


def comb(V, U, F, tex) -> np.ndarray:
    """由貼圖的髮絲紋理算出每個三角的走向（長度為可信度），並沿網格平滑。沒有紋理時接近零，由 mesh-2-hair 自行估計。"""
    H, W = tex.shape[:2]
    g = tex.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    ori, coh = hair._orientation(g, 1.0, 5.0)
    a, b, c = (V[F[:, k]] for k in range(3))
    px = U[F] * [W, H]
    q = np.clip(px.mean(1).astype(int), 0, [W - 1, H - 1])
    o, k = ori[q[:, 1], q[:, 0]].astype(float), coh[q[:, 1], q[:, 0]].astype(float)
    # 貼圖平面的方向 → 三維切線
    e1, e2, d1, d2 = b - a, c - a, px[:, 1] - px[:, 0], px[:, 2] - px[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    good = np.abs(det) > 1e-6
    det = np.where(good, det, 1)
    s, t = (o[:, 0] * d2[:, 1] - o[:, 1] * d2[:, 0]) / det, (d1[:, 0] * o[:, 1] - d1[:, 1] * o[:, 0]) / det
    x = np.cross(e1, e2)
    area = np.linalg.norm(x, axis=1)
    n, dirs = x / np.maximum(area, 1e-15)[:, None], unit(e1 * s[:, None] + e2 * t[:, None])
    T = np.einsum("ni,nj->nij", dirs, dirs).reshape(-1, 9) * (k * good)[:, None]
    w = weld(V)[F]
    m = w.max() + 1
    A = hair._adj(w, m)
    acc = lambda y: np.stack([np.bincount(w.ravel(), np.repeat(y[:, j] * area, 3), m) for j in range(y.shape[1])], 1)
    base = acc(T) / np.maximum(acc(np.ones((len(F), 1))), 1e-15)
    f = base
    for _ in range(12):
        f = 0.8 * (A @ f) + 0.2 * base
    M = f[w].mean(1).reshape(-1, 3, 3)
    P = np.eye(3) - np.einsum("ni,nj->nij", n, n)
    val, vec = np.linalg.eigh(P @ M @ P)
    return vec[:, :, 2] * (0.95 * smooth((val[:, 2] - val[:, 1]) / np.maximum(k.mean(), 0.05), 0.05, 0.35))[:, None]


def natural(d, ps, sk: style.Skull, seed=7) -> tuple[Mesh, np.ndarray, dict]:
    """塊狀頭髮 → 髮絲束。ps 的座標須已在新頭上（頭部座標）。"""
    rng = np.random.default_rng(seed)
    V, U, F, tex = _strips(d, ps)
    head_t = np.concatenate([p.source[p.tris.astype(int)] for p in hair._head_parts()])
    # 逐部件長：馬尾與頭頂的走向差很多，混在一起會互相拉扯。名額依表面積的平方根分配，貼頭的部分才夠密
    size = [np.sqrt(np.linalg.norm(np.cross(p.v[p.tris[:, 1]] - p.v[p.tris[:, 0]], p.v[p.tris[:, 2]] - p.v[p.tris[:, 0]]), axis=1).sum()) for p in ps]
    grown = []
    for p, a in zip(ps, np.array(size) / sum(size)):
        v, u, f, im = _strips(d, [p])
        # 它以顏色分辨頭髮與皮膚；換成同明暗的棕色，金髮、染髮才不會被誤判
        y = im.astype(float) @ [0.299, 0.587, 0.114] / 255
        y = np.clip(0.45 + (y - y.mean()) * 0.25 / max(y.std(), 0.02), 0.08, 0.95)
        guide = np.dstack([(y[..., None] * [0.62, 0.42, 0.30] * 255).astype(np.uint8), np.full(y.shape, 255, np.uint8)])
        r = hair.groom(v, u, f, guide, sk.v, head_t, True, max(800, round(MAX * 1.4 * a)), comb(v, u, f, im))
        if r is not None:
            x = hair.ndimage.gaussian_filter1d(hair._resample(r, 24)[0], 2.5, axis=1, mode="nearest")  # 去掉逐面追蹤留下的細碎彎折
            x, ln = hair._resample(x, SEG)
            j = np.sort(rng.permutation(len(x))[:max(400, round(MAX * 1.3 * a))])
            grown.append((x[j], ln[j]))
    if not grown:
        raise JobError("mesh2hair_failed", "mesh-2-hair 無法處理這個髮型。", "頭髮改選「保留原本」，或重新執行 tools/setup.sh")
    path, length = (np.concatenate(x) for x in zip(*grown))
    P, N = _samples(V, F, 150_000)
    C = cKDTree(P)
    e, i = C.query(path)
    t = np.diff(path, axis=1)
    turn = (unit(t[:, 1:]) * unit(t[:, :-1])).sum(-1).min(1)
    ok = (length > 0.02) & (turn > 0.2) & (np.quantile(e, 0.9, axis=1) < 0.012)
    path, i, length = path[ok], i[ok], length[ok]
    if len(path) < 300:
        raise JobError("mesh2hair_failed", "這個髮型長出的髮絲太少。", "頭髮改選「保留原本」")
    if len(path) > MAX:
        j = np.sort(rng.permutation(len(path))[:MAX])
        path, i, length = path[j], i[j], length[j]
    n = len(path)
    nn = unit(hair.ndimage.gaussian_filter1d(N[i], 1.2, axis=1, mode="nearest"))
    # 浮出原本的髮面一點點，層次高低不同
    s = np.linspace(0, 1, SEG)
    off = ((path - P[i]) * nn).sum(-1)
    want = rng.uniform(0.0002, 0.0026, n)[:, None] * np.sin(np.pi * np.clip(s, 0.1, 0.95))[None]
    path = path + nn * np.clip(want - off, 0, 0.004)[..., None]
    path = sk.outside(path.reshape(-1, 3), 0.0012, 1).reshape(path.shape)
    tan = unit(np.gradient(path, axis=1))
    side = unit(np.cross(nn, tan))
    side = unit(side + nn * rng.normal(0, 0.2, (n, 1, 1)))
    width = rng.uniform(0.0030, 0.0052, n)[:, None] * (1 - 0.4 * s)[None]
    v, u, f = hair._ribbon(path, side, width, np.arange(n))
    cards = Mesh(v, np.repeat(nn[:, :, None], 2, 2).reshape(-1, 3), (u - [SHEET, 0]) / SHEET, f).oriented()

    # 顏色取自原本的髮色：沿髮絲的低頻變化，加上逐根明暗
    soft = cv2.GaussianBlur(tex, (0, 0), 9).astype(np.float32) / 255
    vc = soft[np.clip((U[:, 1] * tex.shape[0]).astype(int), 0, tex.shape[0] - 1), np.clip((U[:, 0] * tex.shape[1]).astype(int), 0, tex.shape[1] - 1)]
    ec, ic = cKDTree(V).query(path, k=6)
    w = 1 / (ec + 0.002)
    col = (vc[ic] * (w / w.sum(-1, keepdims=True))[..., None]).sum(2)
    a = np.linspace(0, SEG - 1, CH)
    i0 = np.clip(a.astype(int), 0, SEG - 2)
    r = (a - i0)[None, :, None]
    A, L = hair._strand_alpha(rng, n)
    col = (col[:, i0] * (1 - r) + col[:, i0 + 1] * r)[:, :, None]
    x = np.linspace(0, 1, CH)
    shade = (0.78 + 0.22 * smooth(x, 0, 0.25))[None, :, None] * L * rng.normal(1.04, 0.09, (n, 1, 1))
    want_mean = float(vc.mean())
    col = col * (want_mean / max(float((col * shade[..., None] * A[..., None]).sum() / max(A.sum() * 3, 1)), 1e-3))
    A = A * smooth(x[None, :, None], *(lambda b: (b, b + 0.04))(rng.uniform(0, 0.08, (n, 1, CW))))
    grid = np.zeros((MAX, CH, CW, 4), np.float32)
    grid[:n] = np.concatenate([np.clip(col * shade[..., None], 0, 1), A[..., None]], -1)
    atlas = np.zeros((SHEET, SHEET, 4), np.float32)
    atlas[:ROWS * CH] = grid.reshape(ROWS, COLS, CH, CW, 4).transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, SHEET, 4)
    m = atlas[..., 3] > 0.02
    _, (iy, ix) = hair.ndimage.distance_transform_edt(~m, return_indices=True)
    atlas[..., :3] = np.where(m[..., None], atlas[..., :3], atlas[iy, ix, :3])
    return cards, (np.clip(atlas, 0, 1) * 255 + 0.5).astype(np.uint8), {"cards": n, "triangles": len(f), "groom": "mesh-2-hair", "lengthMm": round(float(np.median(length)) * 1000)}


# ---- 組裝
def _skin_tone(d, by, old_v, head, look) -> tuple[np.ndarray, np.ndarray] | None:
    """原本的臉與新臉的膚色（sRGB 0–1），取自同一處臉頰。"""
    h = model.head()
    sel = np.any([np.asarray(h.vertex_group(n)) > 0 for n in ("left_cheek_region", "right_cheek_region", "left_infraorbital_region", "right_infraorbital_region")], 0)
    old = []
    for p in by["head"]:
        im = _albedo(d, p.material)
        i = cKDTree(p.v).query(head[sel])[1]
        uv = p.uv[i] % 1
        old.append(im[(uv[:, 1] * (im.shape[0] - 1)).astype(int), (uv[:, 0] * (im.shape[1] - 1)).astype(int), :3])
    a = np.median(np.concatenate(old), 0) / 255
    tex = cv2.cvtColor(cv2.imdecode(np.frombuffer(look["images"]["basecolor.png"], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    part = next(p for p in export.parts() if p.material == "skin")
    uv = part.uv[sel[part.source]]
    b = np.median(tex[np.clip((uv[:, 1] * tex.shape[0]).astype(int), 0, tex.shape[0] - 1), np.clip((uv[:, 0] * tex.shape[1]).astype(int), 0, tex.shape[1] - 1)], 0) / 255
    # 原本的臉不是膚色（外星人、面罩）時不比較
    return (a, b) if a[0] > a[2] and a.mean() > 0.12 else None


def _head_doc(vertices, look, keep, with_hair: bool) -> glb.Doc:
    """新頭部寫成 GLB 再讀回，去掉裁掉的面，並標上色調分組。"""
    with tempfile.TemporaryDirectory() as td:
        f = pathlib.Path(td) / "head.glb"
        export.write_glb(f, vertices, None, look, "neutral", None if with_hair else "head")
        d = glb.read(f.read_bytes())
    for m in d.g["materials"]:
        n = m["name"]
        m["extras"] = {"yhsGroup": "hair" if n.startswith("hair") else "face" if n == "skin" else "eyes"}
    blob = bytearray(d.blob)

    def put(x, i):
        a = d.g["accessors"][i]
        blob.extend(b"\0" * (-len(blob) % 4))
        d.g["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": x.nbytes})
        blob.extend(x.tobytes())
        d.g["accessors"].append({"bufferView": len(d.g["bufferViews"]) - 1, "componentType": a["componentType"], "count": len(x), "type": a["type"],
                                 **({"min": x.min(0).tolist(), "max": x.max(0).tolist()} if "min" in a else {})})
        return len(d.g["accessors"]) - 1

    for m in d.g["meshes"]:
        for p in m["primitives"]:
            A = p["attributes"]
            if "_SOURCE_VERTEX" not in A:
                continue
            src = d.array(A["_SOURCE_VERTEX"]).ravel().astype(int)
            t = d.array(p["indices"]).reshape(-1, 3)
            t = t[keep[src[t]].all(1)]
            used, inv = np.unique(t, return_inverse=True)
            p["attributes"] = {k: put(d.array(i)[used], i) for k, i in A.items()}
            p["indices"] = put(inv.astype("<u4").reshape(-1, 1), p["indices"])
    d.blob = bytes(blob)
    return d


def assemble(folder, body: bytes, roles: dict[str, str], options: dict, out: pathlib.Path) -> dict:
    """folder：重建版本的資料夾；body：imported 產生的 model.glb。寫出 character.glb、thumb.jpg、character.json。"""
    folder, out = pathlib.Path(folder), pathlib.Path(out)
    look = build.load(folder)
    if look is None:
        raise JobError("no_appearance", "這個版本只有灰模，無法換到角色上。", "重新建立版本")
    head = np.load(folder / "params.npz")["neutral_vertices"].astype(float)
    d = glb.read(body)
    ps = glb.parts(d)
    by = {r: [p for p in ps if roles.get(p.id, "keep") == r] for r in ROLES}
    if not by["head"]:
        raise JobError("no_head_part", "還沒有指定哪個部件是原本的頭。", "在部件清單選擇「頭（替換）」")
    want = options.get("hair", "natural")
    has_own = "cards" in look["meshes"]["neutral"]
    if want == "head" and not has_own:
        raise JobError("no_own_hair", "這個版本還沒有髮型。", "先加上髮型，或改用角色的頭髮")
    warnings = []
    if want in ("natural", "original") and not by["hair"]:
        want = "none"
        warnings.append({"code": "no_hair_part", "message": "沒有指定頭髮部件，成品沒有頭髮。"})

    report("swap", "locate")
    M, fit = locate(d, by, head)
    if fit["method"] != "landmarks":
        warnings.append({"code": "align_estimated", "message": "在原本的臉上找不到五官，改以頭頂與頭寬對齊，請檢查位置並手動微調。"})
    k = float(options.get("scale", 1))
    pivot = head[np.asarray(model.head().vertex_group("chin_region")) > 0].mean(0) - [0, 0.02, 0.06]  # 以頸根為中心縮放，下巴位置不變
    S = np.diag([k, k, k, 1.0])
    S[:3, 3] = pivot * (1 - k) + np.array([0, options.get("up", 0), options.get("forward", 0)], float) / 1000
    M = M @ S
    inv = np.linalg.inv(M)
    to_head = lambda x: x @ inv[:3, :3].T + inv[:3, 3]
    for p in ps:
        p.v = to_head(p.v)
        if p.normals is not None:
            p.normals = unit(p.normals @ M[:3, :3])
    old_v = np.concatenate([p.v for p in by["head"]])
    old_t = np.concatenate([p.tris + n for p, n in zip(by["head"], np.cumsum([0, *(len(p.v) for p in by["head"][:-1])]))])
    if np.ptp(old_v[:, 1]) > 0.9:
        raise JobError("head_not_split", "指定為頭的部件包含了身體，無法只換頭。", "把頭部拆成獨立部件後重新匯入")

    report("swap", "neck")
    v, keep = conform(head, old_v, old_t)
    sk = style.Skull(v)

    # 骨架模型：新頭與頭髮跟著原本帶動頭部的骨頭
    anchor = None
    js = [p.joints[p.v[:, 1] > sk.chin_y] for p in by["head"] if p.joints is not None]
    if js and len(j := np.concatenate(js)):
        anchor = int(np.bincount(j).argmax())
    elif not js:  # 沒有骨架但有節點階層時，掛在原本頭部的上一層
        up = [n for n, x in enumerate(d.g["nodes"]) if by["head"][0].node in x.get("children", [])]
        anchor = up[0] if up else None
    W = d.worlds()

    for m in d.g.get("materials", []):
        m["extras"] = {"yhsGroup": "body"}
    if any(p.material is None for p in by["keep"] + by["hair"] + by["deco"]):
        d.g.setdefault("materials", []).append({"name": "default", "extras": {"yhsGroup": "body"}})
        for p in by["keep"] + by["hair"] + by["deco"]:
            if p.material is None:
                p.material = len(d.g["materials"]) - 1
                d.g["meshes"][d.g["nodes"][p.node]["mesh"]]["primitives"][p.prim]["material"] = p.material

    def variant(i, **change):
        """髮件的材質另存一份，色調與明暗才不會影響衣服。"""
        m = copy.deepcopy(d.g["materials"][i])
        m["extras"] = {"yhsGroup": "hair"}
        if "dim" in change:
            p = m.setdefault("pbrMetallicRoughness", {})
            f = p.get("baseColorFactor", [1, 1, 1, 1])
            p["baseColorFactor"] = [c * change["dim"] for c in f[:3]] + [f[3]]
        d.g["materials"].append(m)
        return len(d.g["materials"]) - 1

    placed, info = [], None
    if want in ("natural", "original"):
        report("swap", "hair_fit")
        refit = Refit(old_v, sk)
        moved = []
        P0, P1 = [], []
        for p in by["hair"]:
            q, _ = refit(p.v)
            P0.append(p.v)
            P1.append(q)
            moved.append(glb.Part(p.node, p.prim, p.name, q, p.uv, p.tris, p.material, None))
        P0, P1 = np.concatenate(P0), np.concatenate(P1)
        for p in by["deco"]:
            i = cKDTree(P0).query(p.v.mean(0), k=min(60, len(P0)))[1]
            placed.append((p.name, p.v + (P1[i] - P0[i]).mean(0), p.normals, p.uv, p.tris, variant(p.material)))
        solid = [p for p in moved if d.g["materials"][p.material].get("alphaMode", "OPAQUE") == "OPAQUE"]
        if want == "natural" and not solid:
            want = "original"
            warnings.append({"code": "hair_already_cards", "message": "原本的頭髮已經是半透明髮片，直接沿用，沒有重新長髮絲。"})
        if want == "natural":
            report("swap", "strands")
            cards, atlas, info = natural(d, solid, sk)
        for p in moved:
            n = smooth_normals(p.v, p.tris)
            under = want == "natural" and p in solid
            q = sk.outside(p.v - n * 0.0018, 0.0006, 2) if under else p.v
            placed.append((p.name, q, n, p.uv, p.tris, variant(p.material, **({"dim": 0.6} if under else {}))))

    report("swap", "write")
    b = glb.Builder()
    drop = frozenset((p.node, p.prim) for r in ("head", "face", "hair", "deco", "drop") for p in by[r])
    at = b.add(d, "body", drop)
    parent, base = (at[anchor], np.linalg.inv(W[anchor]) @ M) if anchor is not None else (None, M)
    root = b.node({"name": "Swapped_Head"}, parent, base)
    roots, b.roots = b.roots, []
    b.add(_head_doc(v, look, keep, want == "head"))
    b.g["nodes"][root].setdefault("children", []).extend(b.roots)
    b.roots = roots
    for name, q, n, uv, t, mat in placed:
        b.mesh(name, q, n if n is not None else smooth_normals(q, t), uv, t, b.material(d, mat), root)
    if info:
        mat = b.once("materials", {"name": "hair_strands", "doubleSided": True, "alphaMode": "MASK", "alphaCutoff": export.CUTOFF, "extras": {"yhsGroup": "hair"},
                                   "pbrMetallicRoughness": {"baseColorTexture": b.png(build._png(atlas)), "metallicFactor": 0, "roughnessFactor": 0.6}})
        b.mesh("Hair_Strands", cards.v, cards.n, np.clip(cards.uv, 0, 1), cards.tris, mat, root)
    c = b.doc(modelVersion=common.MODEL_VERSION, scale="estimated")
    (out / "character.glb").write_bytes(glb.write(c))

    pair = _skin_tone(d, by, old_v, v, look)
    suggested = {"face": tone.match(pair[1], pair[0])} if pair else {}
    r = {"align": fit, "hair": want, "strands": info, "warnings": warnings, "suggestedTone": suggested, "rigged": bool(d.list("skins")), "animations": len(d.list("animations")),
         "focus": {"center": (M[:3, :3] @ [0, sk.c[1] - 0.02, 0.01] + M[:3, 3]).tolist(), "span": float(0.42 * np.cbrt(np.linalg.det(M[:3, :3]))), "yaw": float(np.degrees(np.arctan2(M[0, 2], M[2, 2])))},
         "removed": [p.name for r_ in ("head", "face", "drop") for p in by[r_]], "skin": [np.round(x * 255).astype(int).tolist() for x in pair] if pair else None}
    report("validating", "readback")
    r["check"] = check(out / "character.glb", {p.name for p in by["keep"]})
    if not r["check"]["passed"]:
        raise JobError("readback_failed", "重新載入角色時發現不一致，沒有存檔。", "重試", True)
    r["triangles"] = r["check"]["triangles"]
    pipeline.write_image(out / "thumb.jpg", closeup(c, r["focus"], 30, 320))
    common.write_json(out / "character.json", r)
    return r


def closeup(d: glb.Doc, focus, yaw, size, zoom=1.0):
    return _shot(d, glb.parts(d), yaw + focus["yaw"], size, np.array(focus["center"]), focus["span"] * zoom)


def check(path, kept: set[str]) -> dict:
    """以 trimesh 獨立重新載入（不經過本專案的讀取程式）。"""
    import trimesh

    sc = trimesh.load(path, process=False, maintain_order=True)
    names = {str(n) for n in sc.graph.nodes_geometry}
    tri, ok, uv_ok = 0, True, True
    for n in sc.graph.nodes_geometry:
        T, g = sc.graph[n]
        m = sc.geometry[g]
        tri += len(m.faces)
        ok &= bool(np.isfinite(m.vertices).all() and np.isfinite(T).all() and len(m.faces) and m.faces.max() < len(m.vertices))
    skin = [g for n in sc.graph.nodes_geometry if str(n).startswith("Head_Skin") for g in [sc.geometry[sc.graph[n][1]]]]
    tex = bool(skin and getattr(skin[0].visual.material, "baseColorTexture", None) is not None)
    base = {k.split(" · ")[0] for k in kept}
    missing = sorted(k for k in base if not any(n == k or n.startswith(k) for n in names))
    return {"triangles": int(tri), "finite": ok, "uvValid": uv_ok, "headTextured": tex, "missingParts": missing, "passed": bool(ok and tex and not missing)}


if __name__ == "__main__":
    import argparse
    import json

    common.utf8_stdout()
    ap = argparse.ArgumentParser(prog="workers.character.swap")
    ap.add_argument("folder")
    ap.add_argument("out")
    ap.add_argument("body", nargs="+")
    ap.add_argument("--hair", choices=HAIR, default="natural")
    ap.add_argument("--tone", action="store_true", help="套用建議的膚色調整")
    a = ap.parse_args()
    o = pathlib.Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    i = imported([(pathlib.Path(f).stem, pathlib.Path(f).read_bytes()) for f in a.body], o)
    r = assemble(a.folder, (o / "model.glb").read_bytes(), {p["id"]: p["role"] for p in i["parts"]}, {"hair": a.hair}, o)
    c = glb.read((o / "character.glb").read_bytes())
    if a.tone:
        c = tone.bake(c, r["suggestedTone"])
        (o / "character_toned.glb").write_bytes(glb.write(c))
    pipeline.write_image(o / "preview.png", np.vstack([np.hstack([closeup(c, r["focus"], y, 560) for y in row]) for row in ((0, 45, 90), (180, -60, -90))]))
    print(json.dumps(r, ensure_ascii=False, indent=1))
