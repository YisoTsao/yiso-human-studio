"""圖片解碼、方向、裁切；所有變換都保存為矩陣，原圖唯讀。"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageCms

from workers.common import JobError

MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 40_000_000
FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

# EXIF 方向值 → 原始像素座標到正向座標的 2x3 矩陣（像素中心為 +0.5 的連續座標）
def _orientation_matrix(o: int, w: int, h: int) -> np.ndarray:
    return np.array({
        1: [[1, 0, 0], [0, 1, 0]], 2: [[-1, 0, w], [0, 1, 0]],
        3: [[-1, 0, w], [0, -1, h]], 4: [[1, 0, 0], [0, -1, h]],
        5: [[0, 1, 0], [1, 0, 0]], 6: [[0, -1, h], [1, 0, 0]],
        7: [[0, -1, h], [-1, 0, w]], 8: [[0, 1, 0], [-1, 0, w]],
    }.get(o, [[1, 0, 0], [0, 1, 0]]), float)


def compose(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """先 a 後 b。"""
    A, B = np.vstack([a, [0, 0, 1]]), np.vstack([b, [0, 0, 1]])
    return (B @ A)[:2]


def probe(data: bytes) -> dict:
    """解碼前檢查大小、格式與像素上限。"""
    if len(data) > MAX_BYTES:
        raise JobError("too_large", "圖片超過 25 MB，請縮小後再匯入。", "換照片")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt, (w, h) = im.format, im.size
            orient = im.getexif().get(274, 1)
            exif = im.getexif().get_ifd(0x8769)
            focal35 = exif.get(41989)
    except Image.DecompressionBombError:
        raise JobError("too_large", "圖片超過 4,000 萬像素，請縮小後再匯入。", "換照片")
    except Exception:
        raise JobError("bad_format", "檔案損壞或不是支援的圖片格式（JPEG、PNG、WebP）。", "換照片")
    if fmt not in FORMATS:
        raise JobError("bad_format", "只支援 JPEG、PNG、WebP。", "換照片")
    if w * h > MAX_PIXELS:
        raise JobError("too_large", "圖片超過 4,000 萬像素，請縮小後再匯入。", "換照片")
    try:
        focal35 = float(focal35) if focal35 else None
    except (TypeError, ValueError):
        focal35 = None
    return {"mime": FORMATS[fmt], "width": w, "height": h, "orientation": int(orient or 1), "focal35": focal35}


def load(data: bytes, rotate: int = 0, crop: list[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (RGB uint8, 原始像素→輸出像素的 2x3 矩陣)。

    crop 為套用方向與旋轉後的 0–1 比例 [x0, y0, x1, y1]。
    """
    info = probe(data)
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        raise JobError("bad_format", "檔案損壞，無法解碼。", "換照片")
    icc = im.info.get("icc_profile")
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    elif im.mode != "RGB":
        im = im.convert("RGB")
    elif icc:  # 廣色域照片轉 sRGB 工作色域
        try:
            im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                           ImageCms.createProfile("sRGB"), outputMode="RGB")
        except Exception:
            pass
    a = np.asarray(im)
    M = _orientation_matrix(info["orientation"], info["width"], info["height"])
    ops = {2: lambda x: x[:, ::-1], 3: lambda x: x[::-1, ::-1], 4: lambda x: x[::-1],
           5: lambda x: x.transpose(1, 0, 2), 6: lambda x: np.rot90(x, -1),
           7: lambda x: x[::-1, ::-1].transpose(1, 0, 2), 8: lambda x: np.rot90(x, 1)}
    if info["orientation"] in ops:
        a = ops[info["orientation"]](a)
    for _ in range((rotate // 90) % 4):  # 順時針 90°
        h = a.shape[0]
        a = np.rot90(a, -1)
        M = compose(np.array([[0, -1, h], [1, 0, 0.0]]), M)
    if crop:
        H, W = a.shape[:2]
        x0, y0 = max(0, int(crop[0] * W)), max(0, int(crop[1] * H))
        x1, y1 = min(W, int(round(crop[2] * W))), min(H, int(round(crop[3] * H)))
        if x1 - x0 < 32 or y1 - y0 < 32:
            raise JobError("bad_crop", "裁切範圍太小，請重新框選臉部。", "重新裁切")
        a = a[y0:y1, x0:x1]
        M = compose(np.array([[1, 0, -x0], [0, 1, -y0]]), M)
    return np.ascontiguousarray(a), M


def to_square(img: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """等比縮放後置中補邊；多照擬合需要一致的畫布。"""
    import cv2

    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 128, np.uint8)
    out[oy:oy + nh, ox:ox + nw] = r
    return out, np.array([[nw / w, 0, ox], [0, nh / h, oy]], float)
