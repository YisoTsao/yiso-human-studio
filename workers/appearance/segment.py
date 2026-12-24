"""本機分割：MediaPipe Selfie Multiclass（Apache-2.0）→ 頭髮、皮膚機率，再以局部前景／背景色解出髮絲透明度。"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from workers import common

MODEL = common.MODELS / "segmentation/selfie_multiclass_256x256.tflite"
BACKGROUND, HAIR, BODY, FACE, CLOTHES, OTHER = range(6)


def _infer(it, img: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    x = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    it.set_tensor(i["index"], x[None])
    it.invoke()
    y = it.get_tensor(o["index"])[0]
    e = np.exp(y - y.max(-1, keepdims=True))
    # 線性放大保留機率的漸層，讓後面的去背有可用的過渡帶
    return cv2.resize(e / e.sum(-1, keepdims=True), (W, H), interpolation=cv2.INTER_LINEAR)


def classes(photo: np.ndarray, center, radius: float) -> np.ndarray:
    """(H, W, 6) 機率。頭部另外裁切推論，全圖中臉較小時髮際才夠細。"""
    from ai_edge_litert.interpreter import Interpreter

    if not MODEL.is_file():
        raise common.JobError("weights_missing", "缺少頭髮分割模型。", "執行 .venv/bin/python -m tools.fetch_models")
    it = Interpreter(str(MODEL))
    it.allocate_tensors()
    H, W = photo.shape[:2]
    p = _infer(it, photo)
    x0, y0 = max(0, int(center[0] - radius)), max(0, int(center[1] - radius))
    x1, y1 = min(W, int(center[0] + radius)), min(H, int(center[1] + radius))
    if (x1 - x0) * (y1 - y0) < 0.8 * W * H and min(x1 - x0, y1 - y0) > 64:
        q = _infer(it, photo[y0:y1, x0:x1])
        # 裁切邊緣淡出，避免接縫
        yy, xx = np.mgrid[y0:y1, x0:x1]
        m = 0.08 * (x1 - x0)
        edge = np.full(q.shape[:2], np.inf)
        for on, d in ((x0 > 0, xx - x0), (y0 > 0, yy - y0), (x1 < W, x1 - 1 - xx), (y1 < H, y1 - 1 - yy)):
            if on:
                edge = np.minimum(edge, d)
        w = np.clip(edge / m, 0, 1)[..., None]
        p[y0:y1, x0:x1] = p[y0:y1, x0:x1] * (1 - w) + q * w
    return p


def _spread(rgb: np.ndarray, w: np.ndarray, s: float):
    """只用 w 內的像素做高斯平均；多尺度往外補，遠處也有值。"""
    num, den = np.zeros_like(rgb), np.zeros(w.shape, np.float32)
    for k, g in ((1.0, 1), (3.0, 1e-3), (9.0, 1e-6)):
        num += g * cv2.GaussianBlur(rgb * w[..., None], (0, 0), s * k)
        den += g * cv2.GaussianBlur(w, (0, 0), s * k)
    return num / np.maximum(den, 1e-12)[..., None], den


def mend(photo: np.ndarray, p: np.ndarray, head: np.ndarray, px: float) -> np.ndarray:
    """補回被判成背景或衣服的頭髮（暗髮的側面照常見）：須被頭髮、皮膚與頭部投影包圍，且顏色接近髮色而不是背景。"""
    lab = cv2.cvtColor(cv2.GaussianBlur(photo, (0, 0), max(0.6, 0.08 * px)), cv2.COLOR_RGB2Lab).astype(np.float32)
    hair, skin = p[..., HAIR] > 0.6, (p[..., FACE] + p[..., BODY]) > 0.5
    if hair.sum() < 50 * px:
        return p
    k = 0.15 * px  # 1.5 mm 工作圖
    small = lambda m: cv2.resize(m.astype(np.uint8), (max(8, int(m.shape[1] / k)), max(8, int(m.shape[0] / k))), interpolation=cv2.INTER_NEAREST)
    hull = cv2.morphologyEx(small(hair | skin | head), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    hull = cv2.resize(ndimage.binary_fill_holes(hull).astype(np.uint8), hair.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    out = (p[..., BACKGROUND] > 0.8) & ~hull
    near = lambda m: np.linalg.norm(lab - np.median(lab[m], 0), axis=-1)
    dh = near(hair)
    rows = np.nonzero(head.any(1))[0]
    above = np.arange(len(head))[:, None] < (rows[-1] if len(rows) else len(head)) + 6 * px
    above = above & ((p[..., CLOTHES] < 0.5) | (np.arange(len(head))[:, None] < (rows[-1] if len(rows) else len(head))))
    like = dh < max(18.0, float(np.percentile(dh[hair], 85)))
    if out.sum() > 100:
        like &= dh < 0.6 * near(out)
        # 輪廓邊上的缺角沒有被包圍：改用頭髮與頭部的凸包，限下巴以上，顏色條件更嚴
        ys, xs = np.nonzero(small(head))
        if len(ys):
            pts = np.stack(np.nonzero(small(hair | head)), 1)
            pts = pts[pts[:, 0] < np.percentile(ys, 60)]
            conv = np.zeros(small(head).shape, np.uint8)
            cv2.fillConvexPoly(conv, cv2.convexHull(pts[:, ::-1].astype(np.int32)), 1)
            conv = cv2.dilate(conv, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))  # 缺角在頭頂時凸包也會缺，外擴約 2 cm
            conv = cv2.resize(conv, hair.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            hull |= conv & (dh < 0.35 * near(out))
    add = cv2.GaussianBlur((hull & ~hair & ~skin & (p[..., OTHER] < 0.5) & like & above).astype(np.float32), (0, 0), max(0.6, 0.08 * px))
    q = p.copy()
    q[..., HAIR] = np.maximum(q[..., HAIR], 0.9 * smoothstep(add, 0.3, 0.7))
    return q


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def hair_matte(photo: np.ndarray, p: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (alpha, 髮色前景)。px：一公分約多少像素。

    過渡帶內每個像素視為「附近髮色」與「附近非髮色」的線性混合，直接解混合比例。
    """
    rgb = photo.astype(np.float32) / 255
    h = np.clip(p[..., HAIR] / 0.86, 0, 1)  # 此模型的最高機率約 0.9
    sure, never = (h > 0.9).astype(np.float32), (h < 0.05).astype(np.float32)
    F, _ = _spread(rgb, sure, 0.7 * px)
    B, _ = _spread(rgb, never, 0.35 * px)
    d = F - B
    n = (d * d).sum(-1)
    a = np.clip(((rgb - B) * d).sum(-1) / np.maximum(n, 1e-4), 0, 1)
    trust = np.clip((n - 0.01) / 0.05, 0, 1)  # 髮色與背景太接近時退回分割結果
    a = a * trust + h * (1 - trust)
    # 只在模型認為可能有頭髮的地方解；眉毛與睫毛不會被誤認
    a *= np.clip((cv2.GaussianBlur(h, (0, 0), 0.12 * px) - 0.05) / 0.15, 0, 1)
    # 髮束內部（離邊界 2–4 mm 以上）一律不透明，反光處才不會破洞
    depth = cv2.distanceTransform((h > 0.8).astype(np.uint8), cv2.DIST_L2, 5) / px
    a = np.maximum(a, np.clip((depth - 0.2) / 0.2, 0, 1))
    # 半透明像素扣掉背景色再用，亮背景才不會留下白邊
    clean = np.clip((rgb - (1 - a[..., None]) * B) / np.maximum(a, 0.35)[..., None], 0, 1)
    t = smoothstep(a, 0.5, 0.9)[..., None]
    fg = (clean * t + F * (1 - t)).astype(np.float32)
    return a.astype(np.float32), fg
