"""小型貼圖光柵器：逐像素透明度測試＋簡化光照，用於縮圖、預覽與自動檢查。不需 GPU。"""
from __future__ import annotations

import cv2
import numba as nb
import numpy as np

to_linear = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
to_srgb = lambda x: np.where(x <= 0.0031308, x * 12.92, 1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)


@nb.njit(cache=True, fastmath=True)
def _draw(xy, z, uv, nr, tex, cut, W, H, zb, col, nor):
    th, tw = tex.shape[0], tex.shape[1]
    for t in range(len(xy)):
        x0, y0, x1, y1, x2, y2 = xy[t, 0, 0], xy[t, 0, 1], xy[t, 1, 0], xy[t, 1, 1], xy[t, 2, 0], xy[t, 2, 1]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        # 不透明件只畫正面，與 glTF 單面材質一致
        if abs(area) < 1e-9 or (cut == 0 and area > 0) or min(z[t, 0], z[t, 1], z[t, 2]) <= 0:
            continue
        i0, i1, i2 = 1 / z[t, 0], 1 / z[t, 1], 1 / z[t, 2]
        for y in range(max(0, int(min(y0, y1, y2) - 0.5)), min(H - 1, int(max(y0, y1, y2) + 0.5)) + 1):
            for x in range(max(0, int(min(x0, x1, x2) - 0.5)), min(W - 1, int(max(x0, x1, x2) + 0.5)) + 1):
                px, py = x + 0.5, y + 0.5
                a = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area
                b = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area
                c = 1 - a - b
                if a < 0 or b < 0 or c < 0:
                    continue
                d = 1 / (a * i0 + b * i1 + c * i2)
                if d >= zb[y, x]:
                    continue
                a, b, c = a * i0 * d, b * i1 * d, c * i2 * d
                u = min(max(int((a * uv[t, 0, 0] + b * uv[t, 1, 0] + c * uv[t, 2, 0]) * tw), 0), tw - 1)
                v = min(max(int((a * uv[t, 0, 1] + b * uv[t, 1, 1] + c * uv[t, 2, 1]) * th), 0), th - 1)
                if tex[v, u, 3] < cut:
                    continue
                zb[y, x] = d
                for k in range(3):
                    col[y, x, k] = tex[v, u, k]
                    nor[y, x, k] = a * nr[t, 0, k] + b * nr[t, 1, k] + c * nr[t, 2, k]


def solid(rgb) -> np.ndarray:
    return np.array([[[*[int(round(255 * float(to_srgb(np.array(c))))) for c in rgb[:3]], 255]]], np.uint8)


def render(items, project, W, H, bg=(27, 32, 39), ss=2, view=None, flat=False):
    """items：(頂點, 法線, uv, 三角, RGBA 貼圖, 透明門檻)。project(x) → (像素, 深度)。"""
    zb = np.full((H * ss, W * ss), np.inf)
    col, nor = np.zeros((H * ss, W * ss, 3), np.float32), np.zeros((H * ss, W * ss, 3), np.float32)
    for v, n, uv, t, tex, cut in items:
        xy, z = project(v)
        _draw((xy * ss)[t].astype(np.float64), z[t].astype(np.float64), uv[t].astype(np.float64), n[t].astype(np.float64), tex, int(cut * 255), W * ss, H * ss, zb, col, nor)
    m = np.isfinite(zb)
    out = np.zeros((*zb.shape, 4), np.float32)
    alb = to_linear(col[m] / 255)
    if flat:
        c = alb
    else:
        N = nor[m] / np.maximum(np.linalg.norm(nor[m], axis=1, keepdims=True), 1e-9)
        N = N if view is None else N @ view.T
        c = alb * (0.42 + 0.12 * N[:, 1:2])
        for d, s in (((-0.5, 0.55, 0.8), 0.62), ((0.8, 0.2, 0.6), 0.24)):
            d = np.array(d) / np.linalg.norm(d)
            hv = (d + [0, 0, 1]) / np.linalg.norm(d + [0, 0, 1])
            nl = np.clip(N @ d, 0, 1)[:, None]
            c = c + alb * nl * s + 0.03 * nl * np.clip(N @ hv, 0, 1)[:, None] ** 24
    out[m, :3], out[m, 3] = c, 1
    out = cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA)
    rgb = out[..., :3] + to_linear(np.array(bg) / 255) * (1 - out[..., 3:])
    return (np.clip(to_srgb(rgb), 0, 1) * 255 + 0.5).astype(np.uint8), out[..., 3]


def orbit(items, yaw, size, center=(0, 0.262, 0.0), span=0.44, pitch=0.0, **kw):
    a, b = np.radians(yaw), np.radians(pitch)
    R = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    f = size / span
    def project(v):
        x = (v - np.asarray(center)) @ R.T
        return np.stack([x[:, 0] * f + size / 2, size / 2 - x[:, 1] * f], 1), 10 - x[:, 2]
    return render(items, project, size, size, view=R, **kw)[0]
