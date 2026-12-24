"""照片投影到皮膚 UV：深度測試、可信度加權、去光、模板補色與來源遮罩。

python -m workers.appearance.bake 重建資料夾   → basecolor.png、source_mask.png、textured.glb、relight.png、appearance.json
"""
from __future__ import annotations

import functools
import json
import pathlib
import sys

import cv2
import numpy as np

from workers import common
from workers.appearance import raster
from workers.gnm import export, model, pipeline

SIZE = 2048
PHOTO, TEMPLATE = 1, 3  # 規格的來源分類：1 照片、2 鏡射、3 模板、4 手繪
MASK_COLORS = {0: (0, 0, 0), PHOTO: (117, 214, 203), TEMPLATE: (244, 188, 102)}

to_linear = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
to_srgb = lambda x: np.where(x <= 0.0031308, x * 12.92, 1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)
smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
LUMA = np.array([0.2126, 0.7152, 0.0722])


def sample(img: np.ndarray, xy: np.ndarray, mode: int) -> np.ndarray:
    """remap 單邊上限 32767，折成多列處理。"""
    n, w = len(xy), 4096
    g = np.zeros((-(-n // w) * w, 2), np.float32)
    g[:n] = xy
    g = g.reshape(-1, w, 2)
    return cv2.remap(img, g[..., 0], g[..., 1], mode, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:n]


def group(name: str) -> np.ndarray:
    return np.asarray(model.head().vertex_group(name)) > 0


@functools.cache
def uv_map():
    """皮膚分件在 UV 上的三角索引與重心座標；與人無關，可重用。"""
    p = next(x for x in export.parts() if x.component == "skin" and x.material == "skin")
    tid, bary, _ = raster.raster_uv(p.uv[p.tris.astype(np.int64)], SIZE)
    return p.source[p.tris.astype(np.int64)], tid, bary


@functools.cache
def adjacency():
    from scipy import sparse

    q, n = np.asarray(model.head().quads), model.head().num_vertices
    i = np.concatenate([q[:, k] for k in range(4)] + [q[:, (k + 1) % 4] for k in range(4)])
    j = np.concatenate([q[:, (k + 1) % 4] for k in range(4)] + [q[:, k] for k in range(4)])
    return sparse.csr_matrix((np.ones(len(i)), (i, j)), (n, n)).sign()


def geodesic_feather(inside: np.ndarray, steps: int) -> np.ndarray:
    """頂點遮罩往內收邊：0 在邊界外，steps 圈後到 1。"""
    A, d, front = adjacency(), np.where(inside, steps, 0).astype(float), ~inside
    for k in range(1, steps):
        front = front | (A @ front.astype(float) > 0)
        d[front & (d == steps)] = k
    return d / steps


# 眉毛中線與半寬（2048 貼圖像素，角色左側）；由多張樣本量得，GNM 的 UV 固定，不同人位置相近
BROW = np.array([[1078, 702, 9], [1110, 688, 14], [1150, 667, 14], [1190, 654, 12], [1225, 656, 8], [1258, 670, 3]], float)
EYE = (1170, 757, 52, 38)


def mirrored(a: np.ndarray) -> np.ndarray:
    return np.maximum(a, a[:, ::-1])


@functools.cache
def lids() -> np.ndarray:
    """眼瞼範圍：頭髮陰影的外擴不可以吃掉眼線與睫毛。"""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    r = np.hypot((x - EYE[0]) / EYE[2], (y - EYE[1]) / EYE[3])
    return mirrored(smooth(-r, -1.5, -1.15)).astype(np.float32)


@functools.cache
def cavity() -> np.ndarray:
    """鼻孔內側的遮蔽程度 0–1（每頂點）；只看模板形狀。"""
    h = model.head()
    x = np.asarray(h.template_vertex_positions, float)
    t = model.triangulate(np.asarray(h.quads))
    n = model.vertex_normals(x, t).astype(float)
    nose = x[group("nose_region")]
    lo, hi = nose.min(0) - 0.01, nose.max(0) + 0.01
    # 鼻孔內壁不在 nose_region，也不屬於外表皮膚
    lining = group("skin") & ~group("skin_exterior") & ~group("mouth_sock") & ~group("eye_sockets") & ((x > nose.min(0) - 0.002) & (x < nose.max(0) + 0.002)).all(1)
    sel = np.where(group("nose_region") | lining)[0]
    p = x[t[((x[t] > lo) & (x[t] < hi)).all((1, 2))]]
    d = np.random.default_rng(1).normal(size=(64, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    out = np.zeros(len(x))
    for i in sel:
        r = d * np.where(d @ n[i] < 0, -1, 1)[:, None]
        s = x[i] + n[i] * 2e-4 - p[:, 0]
        q = np.cross(s, e1)
        c = np.cross(r[:, None], e2[None])
        det = (c * e1).sum(-1)
        det = np.where(np.abs(det) < 1e-14, 1e-14, det)
        u, v = (c * s).sum(-1) / det, (r @ q.T) / det
        k = (e2 * q).sum(-1) / det
        out[i] = 1.0 if lining[i] else ((u >= 0) & (v >= 0) & (u + v <= 1) & (k > 0) & (k < 0.02)).any(1).mean()
    return out


def brows(w: np.ndarray, L: np.ndarray, m: np.ndarray):
    """被瀏海蓋住的眉毛：依看得到的部分校正高度，沿標準眉形逐根畫。回傳 (透明度, 取色遮罩)。"""
    W, D = np.zeros((SIZE, SIZE), np.float32), np.zeros((SIZE, SIZE), np.float32)
    W[m], D[m] = w, np.log(np.clip(L, 1e-4, 1))
    dark = np.clip((cv2.GaussianBlur(D, (0, 0), 45) - cv2.GaussianBlur(D, (0, 0), 3)) / 0.6, 0, 1)
    xs = np.arange(1084, 1250, 4)
    cy, half = np.interp(xs, BROW[:, 0], BROW[:, 1]), np.interp(xs, BROW[:, 0], BROW[:, 2])
    shift, core = [], np.zeros((SIZE, SIZE), bool)
    for flip in (False, True):
        a, b = (dark[:, ::-1], W[:, ::-1]) if flip else (dark, W)
        got = []
        for x, y in zip(xs, cy):
            r = np.arange(int(y) - 30, int(y) + 31)
            k = np.where(a[r, x] > 0.3, a[r, x], 0) * (b[r, x] > 0.6)
            if (b[r, x] > 0.6).mean() > 0.9 and k.sum() > 3:
                got.append((k * r).sum() / k.sum() - y)
        shift.append(float(np.clip(np.median(got), -14, 14)) if len(got) > 5 else None)
    known = [v for v in shift if v is not None]
    rng = np.random.default_rng(4)
    alpha = np.zeros((SIZE, SIZE), np.float32)
    for flip, dy in zip((False, True), shift):
        dy = dy if dy is not None else known[0] if known else 0.0
        big = np.zeros((480, 960), np.uint8)  # 4 倍畫布，左上角對應 (1050, 600)
        for t in np.sort(rng.uniform(0, 1, 420)):
            x = 1076 + 182 * t
            y, r = np.interp(x, BROW[:, 0], BROW[:, 1]) + dy, np.interp(x, BROW[:, 0], BROW[:, 2])
            o = np.clip(rng.normal(0, 0.45), -1, 1)
            a = np.radians(np.interp(t, [0, 0.2, 0.55, 1], [72, 42, 16, -14]) - o * 14 + rng.normal(0, 7))  # 眉頭往上長，眉尾往外下
            ln = rng.uniform(13, 22) * np.interp(t, [0, 0.15, 0.8, 1], [0.8, 1, 0.9, 0.6])
            p = np.array([x, y + o * r]) - np.array([np.cos(a), -np.sin(a)]) * ln / 2
            mid, tip = p + np.array([np.cos(a), -np.sin(a)]) * ln * 0.55, p + np.array([np.cos(a - 0.22), -np.sin(a - 0.22)]) * ln
            pts = ((np.stack([p, mid, tip]) - [1050, 600]) * 4).astype(np.int32)
            layer = np.zeros_like(big)
            cv2.polylines(layer, [pts], False, int(rng.uniform(90, 165)), int(rng.integers(3, 6)), cv2.LINE_AA)
            big = 255 - ((255 - big.astype(np.int32)) * (255 - layer.astype(np.int32)) // 255).astype(np.uint8)
        s = cv2.GaussianBlur(cv2.resize(big, (240, 120), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), 0.8)
        full = np.zeros((SIZE, SIZE), np.float32)
        full[600:720, 1050:1290] = s
        alpha = np.maximum(alpha, full[:, ::-1] if flip else full)
        band = np.zeros((SIZE, SIZE), bool)
        for x, y, r in zip(xs, cy, half):
            band[int(y + dy - r):int(y + dy + r) + 1, x:x + 4] = True
        core |= band[:, ::-1] if flip else band
    return 0.85 * alpha[m], (core & (dark > 0.45))[m] & (w > 0.7)


def sh_basis(n):
    x, y, z = n.T
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], 1)


def project(photo: np.ndarray, cam: dict, observed: np.ndarray, hair: np.ndarray | None = None, skin_p: np.ndarray | None = None) -> dict:
    """一張照片 → 去光後的線性膚色 flat、可信度 w（皆為 UV 有效像素順序）。

    hair、skin_p：分割得到的頭髮透明度與皮膚機率。有給時排除髮絲，並把投影範圍擴大到頸部與耳朵。"""
    H, W = photo.shape[:2]
    K, T = np.array(cam["K"]), np.array(cam["observedToCamera"])
    K = np.diag([W / cam["width"], H / cam["height"], 1]) @ K
    v = observed @ T[:3, :3].T + T[:3, 3]
    q = np.asarray(model.head().quads)
    alltris = model.triangulate(q)
    normals = model.vertex_normals(v, alltris).astype(np.float64)
    # 深度圖用兩倍解析度，避免鼻翼與眼瞼邊緣漏光
    ss = 2 if max(W, H) < 1400 else 1
    proj = lambda x: (x @ K.T)[:, :2] / x[:, 2:3]
    _, _, zb = raster.raster(proj(v)[alltris] * ss, v[alltris][..., 2], W * ss, H * ss)

    tris, tid, bary = uv_map()
    P, m = raster.interp(v, tris, tid, bary)
    N, _ = raster.interp(normals, tris, tid, bary)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    xy = proj(P)
    view = -P / np.linalg.norm(P, axis=1, keepdims=True)
    facing = (N * view).sum(1)
    xi, yi = np.clip((xy * ss).astype(int), 0, [W * ss - 1, H * ss - 1]).T
    inside = (xy[:, 0] > 2) & (xy[:, 0] < W - 2) & (xy[:, 1] > 2) & (xy[:, 1] < H - 2)
    visible = P[:, 2] < zb[yi, xi] + 0.0015 + 0.002 * (1 - np.clip(facing, 0, 1))

    # 只信任臉部；頭髮、背景、衣服與口腔排除
    region = group("hockey_mask") & ~group("mouth_sock")
    fv = geodesic_feather(region, 5)
    feather = raster.interp(fv[:, None], tris, tid, bary)[0][:, 0]
    soft = smooth(feather, 0, 0.8)
    clean = np.ones(len(w0 := smooth(facing, 0.2, 0.5) * (inside & visible)))
    if hair is not None:
        cm = K[0, 0] / v[:, 2].mean() * 0.01
        # 只排除看得出來的髮絲，外擴 1 mm 蓋掉髮絲陰影
        r = max(1, round(0.1 * cm))
        hm = cv2.GaussianBlur(cv2.dilate(hair, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))), (0, 0), 0.06 * cm)
        clean = 1 - smooth(sample(np.dstack([hm] * 3), xy - 0.5, cv2.INTER_LINEAR)[:, 0], 0.1, 0.4)
        # 髮絲旁 4 mm 內帶有陰影，也不用；眼瞼與眉毛例外
        r2 = max(1, round(0.4 * cm))
        wide = cv2.GaussianBlur(cv2.dilate((hair > 0.3).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1))), (0, 0), 0.15 * cm)
        shadow = smooth(sample(np.dstack([wide] * 3), xy - 0.5, cv2.INTER_LINEAR)[:, 0], 0.1, 0.6)
        brow = raster.interp((group("left_brow_region") | group("right_brow_region"))[:, None].astype(float), tris, tid, bary)[0][:, 0]
        clean = clean * (1 - shadow * (1 - np.maximum(lids()[m], 0.75 * brow)))
        # 額頭上分割模型漏掉的單根髮絲
        gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
        rr = max(1, round(0.12 * cm))
        line = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))).astype(np.float32)
        line = cv2.GaussianBlur(cv2.dilate(np.clip((line - 7) / 10, 0, 1), np.ones((3, 3), np.uint8)), (0, 0), 0.04 * cm)
        top = raster.interp((group("forehead_region") | group("middle_brow_region"))[:, None].astype(float), tris, tid, bary)[0][:, 0]
        near = cv2.GaussianBlur(cv2.dilate((hair > 0.3).astype(np.float32), np.ones((3, 3), np.uint8), iterations=max(1, round(1.2 * cm))), (0, 0), 0.3 * cm)
        clean = clean * (1 - smooth(sample(np.dstack([line * near] * 3), xy - 0.5, cv2.INTER_LINEAR)[:, 0], 0.15, 0.5) * top)
        sk = cv2.erode(skin_p, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        sk = sample(np.dstack([cv2.GaussianBlur(sk, (0, 0), 0.15 * cm)] * 3), xy - 0.5, cv2.INTER_LINEAR)[:, 0]
        ext = geodesic_feather(group("skin_exterior") & ~group("mouth_sock"), 3)
        ext = raster.interp(ext[:, None], tris, tid, bary)[0][:, 0]
        soft = np.maximum(soft, smooth(sk, 0.5, 0.8) * smooth(ext, 0.3, 1) * smooth(facing, 0.3, 0.6))
    w = w0 * soft * clean
    inter0 = lambda sel: raster.interp(sel[:, None].astype(float), tris, tid, bary)[0][:, 0]
    hollow = raster.interp(cavity()[:, None], tris, tid, bary)[0][:, 0]
    w = w * (1 - smooth(hollow, 0.8, 0.95))
    if hair is not None:  # 邊界在貼圖上再收約 3 mm 的漸層，和補色區銜接
        plane = np.zeros((SIZE, SIZE), np.float32)
        plane[m] = w
        near = smooth(cv2.GaussianBlur(plane, (0, 0), 6)[m], 0.35, 0.95)
        far = smooth(cv2.GaussianBlur(plane, (0, 0), 14)[m], 0.35, 0.9)
        central = inter0(group("nose_region") | group("upper_lip_region") | group("lower_lip_region"))
        w = np.minimum(w, np.where(central > 0.5, near, np.minimum(near, np.maximum(far, 0.8 * lids()[m] * near))))

    lin = to_linear(photo.astype(np.float32) / 255)
    rgb = sample(lin.astype(np.float32), xy - 0.5, cv2.INTER_CUBIC)
    rgb = np.clip(rgb.astype(np.float64), 1e-4, 1)

    # 可靠膚色樣本：整個臉部扣掉眉、眼、唇與鼻孔，才能讓光線估計涵蓋左右兩側
    inter = lambda sel: raster.interp(sel[:, None].astype(float), tris, tid, bary)[0][:, 0]
    not_skin = np.any([group(g) for g in ("left_orbital_region", "right_orbital_region", "left_brow_region", "right_brow_region", "upper_lip_region", "lower_lip_region")], 0)
    s0 = (inter(region & ~not_skin) > 0.99) & (w > 0.35)

    if s0.sum() < 2000:
        raise common.JobError("no_visible_skin", "照片中可用的臉部皮膚太少，無法投影貼圖。", "改用較大、較正面的照片")

    def robust(c, sel):
        """與膚色中位數的穩健距離。"""
        lab = cv2.cvtColor(np.sqrt(np.clip(c, 0, 1)).astype(np.float32)[:, None], cv2.COLOR_RGB2Lab)[:, 0]
        med = np.median(lab[sel], 0)
        mad = np.median(np.abs(lab[sel] - med), 0) * 1.48 + [4, 2, 2]
        return np.sqrt((((lab - med) / mad) ** 2).sum(1)), (lab[:, 0] - med[0]) / mad[0]

    # 去光：假設膚色大致均勻，各色版以二階球諧擬合低頻明暗。臉上的平均色不變，
    # 因此只消除左右冷暖與明暗差，不更動整體膚色
    Y = np.log(rgb)
    B = sh_basis(N)
    s = s0 & (robust(rgb, s0)[0] < 4)
    for _ in range(2):
        idx = np.where(s)[0]
        idx = idx[:: max(1, len(idx) // 60000)]
        shade = np.zeros_like(rgb)
        for c in range(3):
            ww = np.ones(len(idx))
            for _ in range(8):  # 重加權，讓痣、鬍渣與反光不影響光線估計
                A = B[idx] * ww[:, None]
                coef = np.linalg.solve(A.T @ B[idx] + np.diag([0] + [0.003 * ww.sum()] * 8), A.T @ Y[idx, c])
                ww = 1 / np.maximum(np.abs(Y[idx, c] - B[idx] @ coef), 0.05)
            sh = B @ coef
            shade[:, c] = np.clip(sh, *np.percentile(sh[idx], [1, 99])) - np.median(sh[idx])  # 不外插到樣本以外
        if hair is not None:  # 明暗照實去除，冷暖只修一部分；二階球諧在鼻側會把色差放大成色斑
            mean = shade @ LUMA
            shade = mean[:, None] + np.clip(0.7 * (shade - mean[:, None]), -0.16, 0.16)
        flat = rgb * np.exp(-np.clip(shade, -1.2, 1.2))
        dist, dark = robust(flat, s)
        s = s0 & (dist < 2.5)

    # 髮絲與背景：只在臉的外緣剔除，並往外擴一圈，保留臉中央的痣與鬍鬚
    edge = np.any([group(g) for g in ("forehead_region", "left_temple_region", "right_temple_region", "left_parotid_region", "right_parotid_region",
                                      "left_zygomatic_region", "right_zygomatic_region")], 0) & ~not_skin
    e = smooth(inter(edge), 0.3, 0.9)
    rej = np.zeros((SIZE, SIZE), np.float32)
    rej[m] = e * np.maximum(smooth(dist, 2.6, 4.0), smooth(-dark, 1.8, 2.8)) * (w > 0.05)
    rej = cv2.GaussianBlur(cv2.dilate(cv2.morphologyEx(rej, cv2.MORPH_OPEN, np.ones((5, 5))), np.ones((25, 25))), (0, 0), 9)
    if hair is None:  # 有分割時已精確排除，不必再用顏色猜
        w = w * (1 - np.clip(rej[m], 0, 1))
    s &= w > 0.35

    # 殘餘高光：比周圍亮且偏白的部分壓回
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    wt = np.zeros((SIZE, SIZE), np.float32)
    img[m], wt[m] = flat, w
    k = lambda a: cv2.GaussianBlur(a, (0, 0), 28)
    low = k(img * wt[..., None]) / (k(wt)[..., None] + 1e-4)
    L, Ll = img @ LUMA, low @ LUMA
    over = np.clip(L / np.maximum(Ll, 1e-4) - 1.12, 0, None)
    img *= ((1.12 + over * 0.35) / (1.12 + over))[..., None].astype(np.float32)
    if hair is not None:  # 額頭、頸、胸與臉的光線不同：大範圍色調拉回臉部膚色，細節保留
        pull = 0.85 * (1 - smooth(feather, 0, 1))
        pull = np.maximum(pull, 0.6 * inter(group("forehead_region") | group("middle_brow_region") | group("left_temple_region") | group("right_temple_region")))
        base = np.median(flat[s], 0)
        tone = low[m] / np.maximum(base, 1e-4)
        img[m] = img[m] * np.clip(tone, 0.25, 4) ** -pull[:, None]
    flat = img[m].astype(np.float64)

    # 虹膜色：照片中虹膜範圍的中位數，去掉瞳孔與反光
    iris = group("irises") & ~group("pupils") & (normals[:, 2] < -0.3)
    ip = proj(v[iris])
    zi = np.clip((ip * ss).astype(int), 0, [W * ss - 1, H * ss - 1])
    vis = (v[iris][:, 2] < zb[zi[:, 1], zi[:, 0]] + 0.004) & (ip > 1).all(1) & (ip < [W - 2, H - 2]).all(1)
    iris_rgb = None
    if vis.sum() > 20:
        c = lin[ip[vis][:, 1].astype(int), ip[vis][:, 0].astype(int)]
        o = np.argsort(c @ LUMA)
        iris_rgb = np.median(c[o[len(o) // 5: len(o) * 7 // 10]], 0)
    hf = (L / np.maximum(Ll, 1e-4))[m]
    return {"flat": flat, "w": w, "sure": s, "facing": np.clip(facing, 0, 1), "iris": iris_rgb, "detail": float(np.clip(np.std(hf[s]), 0, 0.06)),
            "lightRatio": round(float(np.exp(np.ptp(np.percentile(shade[s] @ LUMA, [5, 95])))), 2)}


def _wide(a: np.ndarray, sigma: float) -> np.ndarray:
    """大範圍模糊：縮到 1/4 再做，結果相近而快得多。"""
    s = cv2.resize(a, (SIZE // 4, SIZE // 4), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(s, (0, 0), sigma / 4), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def fuse(views: list[dict]) -> dict:
    """多張照片合成一張：以第一張為色彩基準，逐色版校色；每處用拍得最正的那張。

    低頻（膚色）寬幅過渡、高頻（毛孔、痣）窄幅過渡，接縫不明顯也不會因疊合而變糊。
    """
    if len(views) == 1:
        return views[0]
    tris, tid, bary = uv_map()
    m = tid >= 0
    a = views[0]
    face = raster.interp((group("left_orbital_region") | group("right_orbital_region") | group("left_brow_region") | group("right_brow_region") | group("upper_lip_region")
                          | group("lower_lip_region") | group("nose_region") | group("mouth_sock"))[:, None].astype(float), tris, tid, bary)[0][:, 0]
    flats, scores = [], []
    for k, x in enumerate(views):
        both = a["sure"] & x["sure"]
        if k and both.sum() > 3000:
            gain = np.exp(np.median(np.log(np.clip(a["flat"][both], 1e-4, 1)) - np.log(np.clip(x["flat"][both], 1e-4, 1)), 0))
        else:
            gain = np.median(a["flat"][a["sure"]], 0) / np.median(x["flat"][x["sure"]], 0) if k else np.ones(3)
        x["gain"] = np.clip(gain, 0.4, 2.5)
        flats.append(np.clip(x["flat"] * x["gain"], 1e-4, 1))
        # 五官以主照片為準，不同照片的表情與視線才不會混在一起
        scores.append(x["w"] * x["facing"] ** 2 * (1 + 5 * face if k == 0 else 1))
    grid = np.zeros((SIZE, SIZE, 3), np.float32)
    plane = np.zeros((SIZE, SIZE), np.float32)
    top = np.max(scores, 0)
    low_sum, high_sum, wl, wh = 0, 0, 0, 0
    for f, sc, x in zip(flats, scores, views):
        plane[:] = 0
        plane[m] = x["w"]
        grid[:] = 0
        grid[m] = np.log(f) * x["w"][:, None]
        d = _wide(plane, 24)
        low = (_wide(grid, 24) / np.maximum(d, 1e-4)[..., None])[m].astype(np.float64)
        plane[:] = 0
        plane[m] = (sc >= top * 0.999) & (x["w"] > 0.02)  # 這張在此處最好
        valid = smooth(x["w"], 0.02, 0.3)
        near = cv2.GaussianBlur(plane, (0, 0), 5)[m] * valid + 1e-9 * x["w"]
        far = _wide(plane, 40)[m] * valid + 1e-9 * x["w"]
        low_sum, wl = low_sum + low * far[:, None], wl + far
        high_sum, wh = high_sum + (np.log(f) - low) * near[:, None], wh + near
    low = low_sum / np.maximum(wl, 1e-12)[:, None]
    # 頸肩受光角度和臉不同，光線估計蓋不到；過亮處壓回接近膚色
    over = np.clip(low @ LUMA - np.log(np.median(a["flat"][a["sure"]] @ LUMA)) - 0.10, 0, None)
    low = low - 0.75 * over[:, None]
    flat = np.exp(low + high_sum / np.maximum(wh, 1e-12)[:, None])
    w = 1 - np.prod([1 - np.clip(x["w"], 0, 1) for x in views], 0)
    w[w < 1e-6] = 0
    return {**a, "flat": np.where(w[:, None] > 0, flat, a["flat"]), "w": w, "sure": np.any([x["sure"] for x in views], 0)}


def bake(photo, cam, observed, hair=None, skin_p=None) -> dict:
    """單張照片的完整流程。"""
    return finish(project(photo, cam, observed, hair, skin_p), observed, hair is not None)


def finish(r: dict, observed: np.ndarray, segmented: bool) -> dict:
    """看不到的皮膚補上模板色，輸出貼圖、來源遮罩與覆蓋率。"""
    flat, w, s = r["flat"], r["w"], r["sure"]
    tris, tid, bary = uv_map()
    m = tid >= 0
    not_skin = np.any([group(g) for g in ("left_orbital_region", "right_orbital_region", "left_brow_region", "right_brow_region", "upper_lip_region", "lower_lip_region")], 0)

    def robust(c, sel):
        lab = cv2.cvtColor(np.sqrt(np.clip(c, 0, 1)).astype(np.float32)[:, None], cv2.COLOR_RGB2Lab)[:, 0]
        med = np.median(lab[sel], 0)
        return np.sqrt((((lab - med) / (np.median(np.abs(lab[sel] - med), 0) * 1.48 + [4, 2, 2])) ** 2).sum(1))

    # 模板色：每頂點取可靠投影色，在網格上擴散，因此跨 UV 接縫仍連續
    skin = np.median(flat[s], 0)
    nv = len(observed)
    tv = tris[tid[m]]
    best = tv[np.arange(len(tv)), bary[m].argmax(1)]
    acc = np.stack([np.bincount(best, flat[:, c] * w, nv) for c in range(3)], 1)
    cnt = np.bincount(best, w, nv)
    good = cnt > 4
    vc = np.where(good[:, None], acc / np.maximum(cnt, 1e-6)[:, None], skin)
    good &= ~not_skin  # 眉、眼、唇的顏色不向外擴散
    good &= robust(vc, good) < 2.0  # 鬍鬚與髮際的深色也不擴散
    A = adjacency()
    deg = np.asarray(A.sum(1)).ravel()
    col = np.where(good[:, None], vc, skin)
    for _ in range(400):
        nb = (A @ col) / np.maximum(deg, 1)[:, None]
        col = np.where(good[:, None], 0.6 * vc + 0.4 * nb, 0.985 * nb + 0.015 * skin)
    lips = group("upper_lip") | group("lower_lip")
    inner = group("mouth_sock")
    for _ in range(4):  # 唇縫內側到口腔之間的窄帶
        inner = inner | (A @ inner.astype(float) > 0)
    lips = lips | (inner & group("skin_exterior") & (group("upper_lip_region") | group("lower_lip_region")) & (cnt <= 4))
    lit = lips & (cnt > 4)
    if segmented:
        col[lit] = vc[lit]  # 半透明的邊緣也要和唇色混合，不是膚色
    if segmented and lit.sum() > 10:  # 唇縫內側看不到，用可見的唇色，避免露出膚色白線
        col[lips & ~lit] = np.median(vc[lit], 0) * 0.85
    col[group("mouth_sock")] = skin * [0.45, 0.22, 0.2]
    base = raster.interp(col, tris, tid, bary)[0]
    base = base * (1 - np.array([0.72, 0.84, 0.86]) * smooth(raster.interp(cavity()[:, None], tris, tid, bary)[0], 0.6, 0.95))  # 鼻孔內側是暗紅色
    # 模板區加上極輕的亮度噪點，避免與照片區的質感斷層
    rng = np.random.default_rng(7)
    noise = np.zeros((SIZE, SIZE), np.float32)
    noise[:] = cv2.GaussianBlur(rng.standard_normal((SIZE, SIZE)).astype(np.float32), (0, 0), 1.6)
    noise *= r["detail"] * 0.6 / noise.std()
    base = base * (1 + noise[m][:, None])

    if segmented:
        ba, pick = brows(w, flat @ LUMA, m)
        tint = np.median(flat[pick], 0) if pick.sum() > 200 else skin * [0.22, 0.17, 0.15]
        base = base * (1 - ba[:, None]) + np.minimum(tint, skin * 0.5) * ba[:, None]

    out = np.zeros((SIZE, SIZE, 3))
    out[m] = flat * w[:, None] + base * (1 - w[:, None])
    tex = (np.clip(to_srgb(np.clip(out, 0, 1)), 0, 1) * 255 + 0.5).astype(np.uint8)
    tex = raster.dilate(tex, m, 16)
    src = np.zeros((SIZE, SIZE), np.uint8)
    src[m] = np.where(w >= 0.5, PHOTO, TEMPLATE)

    # 覆蓋率：以中性網格的實際表面積加權，排除口腔
    a3 = np.linalg.norm(np.cross(observed[tris[:, 1]] - observed[tris[:, 0]], observed[tris[:, 2]] - observed[tris[:, 0]]), axis=1) / 2
    px = np.bincount(tid[m], minlength=len(tris))
    area = (a3 / np.maximum(px, 1))[tid[m]]
    valid = ~group("mouth_sock")[tris].any(1)[tid[m]]
    cov = lambda sel: round(float((area * (w >= 0.5))[valid & sel].sum() / max(area[valid & sel].sum(), 1e-12)), 4)
    regions = {n: cov(raster.interp(group(g)[:, None].astype(float), tris, tid, bary)[0][:, 0] > 0.5)
               for n, g in {"臉部": "hockey_mask", "鼻": "nose_region", "額": "forehead_region", "左頰": "left_cheek_region", "右頰": "right_cheek_region", "下巴": "chin_region", "耳": "ears"}.items()}

    return {"texture": tex, "source": src, "coverage": cov(np.ones(len(w), bool)), "regions": regions, "skin": skin, "iris": r["iris"], "lightRatio": r["lightRatio"]}


def relight(v: np.ndarray, tex: np.ndarray, iris, yaw: float, light: str, size: int = 420) -> np.ndarray:
    """審查用簡化著色（Lambert＋GGX 近似），固定曝光與正交鏡頭；不含次表面散射。"""
    a = np.radians(yaw)
    R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    x = (v - [0, 0.27, 0.02]) @ R.T
    f = size / 0.30
    xy = np.stack([x[:, 0] * f + size / 2, -x[:, 1] * f + size / 2], 1)
    tris_all, uvs, mats = [], [], []
    for i, p in enumerate(export.parts()):
        if p.material == "cornea":
            continue
        t = p.tris.astype(np.int64)
        tris_all.append(p.source[t]); uvs.append(p.uv[t]); mats.append(np.full(len(t), i))
    t, uv, mt = np.concatenate(tris_all), np.concatenate(uvs), np.concatenate(mats)
    n = model.vertex_normals(x, model.triangulate(np.asarray(model.head().quads))).astype(float)
    tid, b, _ = raster.raster(xy[t], 10 - x[t][..., 2], size, size)
    m = tid >= 0
    N = np.einsum("ijk,ij->ik", n[t[tid[m]]], b[m]); N /= np.linalg.norm(N, axis=1, keepdims=True)
    U = np.einsum("ijk,ij->ik", uv[tid[m]], b[m]) * SIZE - 0.5
    alb = to_linear(sample(tex, U, cv2.INTER_LINEAR) / 255.0)
    for i, p in enumerate(export.parts()):
        if p.material != "skin":
            c = iris if p.material == "iris" and iris is not None else export.MATERIALS[p.material][0][:3]
            alb[mt[tid[m]] == i] = c
    rigs = {"studio": ([((-.5, .4, .8), 2.1), ((.8, .1, .6), .9)], .35), "overcast": ([((0, 1, .3), .7)], 1.0), "hard": ([((.95, .35, .25), 3.4)], .07)}
    lights, amb = rigs[light]
    col = alb * amb * (0.75 + 0.25 * N[:, 1:2])
    for d, s in lights:
        d = np.array(d) / np.linalg.norm(d)
        h = (d + [0, 0, 1]) / np.linalg.norm(d + [0, 0, 1])
        nl = np.clip(N @ d, 0, 1)
        col += (alb * s / 1.4 + 0.10 * s * np.clip(N @ h, 0, 1)[:, None] ** 22) * nl[:, None]
    out = np.full((size, size, 3), (34, 39, 46), np.uint8)
    out[m] = np.clip(to_srgb(np.clip(col, 0, 1)), 0, 1) * 255
    return out


def run(folder) -> dict:
    d = pathlib.Path(folder)
    p = np.load(d / "params.npz")
    photo = cv2.cvtColor(cv2.imread(str(d / "photo.jpg")), cv2.COLOR_BGR2RGB)
    r = bake(photo, common.read_json(d / "camera.json"), p["observed_vertices"])
    pipeline.write_image(d / "basecolor.png", r["texture"])
    lut = np.zeros((256, 3), np.uint8)
    for k, c in MASK_COLORS.items():
        lut[k] = c
    pipeline.write_image(d / "source_mask.png", lut[r["source"]])
    rows = [np.hstack([relight(p["neutral_vertices"], r["texture"], r["iris"], y, l) for y in (0, 45, 90)]) for l in ("studio", "overcast", "hard")]
    pipeline.write_image(d / "relight.png", np.vstack(rows))
    info = {"coverage": r["coverage"], "regions": r["regions"], "lightRatio": r["lightRatio"],
            "skinLinear": np.round(r["skin"], 4).tolist(), "irisLinear": None if r["iris"] is None else np.round(r["iris"], 4).tolist()}
    common.write_json(d / "appearance.json", info)
    return info


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), ensure_ascii=False, indent=1))
