"""小型 numba 光柵器：UV 烘焙、深度測試、疊圖與縮圖共用。不需 GPU 或 LLVM。"""
from __future__ import annotations

import numba as nb
import numpy as np


@nb.njit(cache=True, fastmath=True)
def _raster(xy, z, tris, W, H, tid, b0, b1, zb):
    """xy：每個三角角點的像素座標 (T,3,2)；z：(T,3)，越小越近；採 1/z 透視校正。"""
    for t in range(tris):
        x0, y0 = xy[t, 0, 0], xy[t, 0, 1]
        x1, y1 = xy[t, 1, 0], xy[t, 1, 1]
        x2, y2 = xy[t, 2, 0], xy[t, 2, 1]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12 or not np.isfinite(area):
            continue
        xa = max(0, int(np.floor(min(x0, x1, x2) - 0.5)))
        xb = min(W - 1, int(np.ceil(max(x0, x1, x2) - 0.5)))
        ya = max(0, int(np.floor(min(y0, y1, y2) - 0.5)))
        yb = min(H - 1, int(np.ceil(max(y0, y1, y2) - 0.5)))
        i0, i1, i2 = 1 / z[t, 0], 1 / z[t, 1], 1 / z[t, 2]
        for y in range(ya, yb + 1):
            py = y + 0.5
            for x in range(xa, xb + 1):
                px = x + 0.5
                w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area
                w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area
                w2 = 1 - w0 - w1
                if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6:
                    continue
                iz = w0 * i0 + w1 * i1 + w2 * i2
                if iz <= 0:
                    continue
                d = 1 / iz
                if d < zb[y, x]:
                    zb[y, x] = d
                    tid[y, x] = t
                    b0[y, x] = w0 * i0 * d
                    b1[y, x] = w1 * i1 * d


def raster(xy, z, W: int, H: int):
    """回傳 (三角索引 -1 為空, 重心座標 HxWx3, 深度)。"""
    xy = np.ascontiguousarray(xy, np.float64)
    z = np.ascontiguousarray(z, np.float64)
    tid = np.full((H, W), -1, np.int32)
    b0, b1 = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    zb = np.full((H, W), np.inf, np.float64)
    _raster(xy, z, len(xy), W, H, tid, b0, b1, zb)
    return tid, np.stack([b0, b1, 1 - b0 - b1], -1), zb


def raster_uv(uv, size: int):
    """uv：(T,3,2)，glTF 慣例（v 向下）。"""
    return raster(np.asarray(uv, np.float64) * size, np.ones(uv.shape[:2]), size, size)


def interp(attr, tris, tid, bary):
    """只回傳有效像素的插值 (N,C) 與遮罩。"""
    m = tid >= 0
    a = attr[tris[tid[m]]]
    b = bary[m]
    return np.einsum("ijk,ij->ik", a, b), m


def dilate(img: np.ndarray, mask: np.ndarray, px: int) -> np.ndarray:
    """貼圖留邊：以最近有效像素往外延伸，避免 mip 接縫。"""
    from scipy.ndimage import distance_transform_edt

    d, (iy, ix) = distance_transform_edt(~mask, return_indices=True)
    out = img.copy()
    grow = (~mask) & (d <= px)
    out[grow] = img[iy[grow], ix[grow]]
    return out
