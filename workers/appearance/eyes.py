"""眼球貼圖與睫毛。虹膜顏色取自照片，被眼瞼遮住的部分沿圓周補足。"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from workers.appearance.hair import Camera, Mesh, grab, smooth, unit
from workers.gnm import export, model

SIZE = 512
IRIS_UV = 0.185  # 虹膜在眼球 UV 上的半徑（由模型分件量得）


def texture(photo, cam, observed, zbuf_visible) -> np.ndarray:
    """左右眼共用拓樸，各佔一張 512 貼圖，左右並排成 1024×512。"""
    H, W = photo.shape[:2]
    C = Camera(cam, W, H)
    rgb = photo.astype(np.float32) / 255
    rng = np.random.default_rng(5)
    out = np.zeros((SIZE, 2 * SIZE, 3), np.float32)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    U = (np.stack([xx, yy], -1) + 0.5) / SIZE - 0.5
    rad, th = np.hypot(U[..., 0], U[..., 1]), np.arctan2(U[..., 1], U[..., 0])
    for e, comp in enumerate(("left_eye", "right_eye")):
        P, S = [], []
        for p in export.parts():
            if p.component == comp and p.material in ("sclera", "iris", "pupil"):
                t = p.tris.astype(int)
                b = rng.dirichlet([1, 1, 1], (len(t), 24))
                P.append(np.einsum("tkc,tsk->tsc", observed[p.source[t]], b).reshape(-1, 3))
                S.append(np.einsum("tkc,tsk->tsc", p.uv[t].astype(float), b).reshape(-1, 2))
        P, S = np.concatenate(P), np.concatenate(S) - 0.5
        q = C.px(P)
        ok = zbuf_visible(P) & (q > 1).all(1) & (q < [W - 2, H - 2]).all(1)
        c, r, a = grab(rgb, q), np.hypot(S[:, 0], S[:, 1]), np.arctan2(S[:, 1], S[:, 0])
        bins = np.linspace(0, 0.30, 31)
        prof = np.full((30, 3), np.nan)
        for i in range(30):
            m = ok & (r >= bins[i]) & (r < bins[i + 1])
            if m.sum() >= 12:
                x = c[m]
                o = np.argsort(x.sum(1))
                prof[i] = np.median(x[o[len(o) // 5: max(len(o) * 4 // 5, len(o) // 5 + 1)]], 0)  # 去反光與睫毛影
        have = np.isfinite(prof[:, 0])
        inner = have & (bins[1:] < IRIS_UV)
        if inner.sum() < 6:  # 閉眼或太小：用中性深棕
            iris, ring = np.array([0.28, 0.19, 0.14]), IRIS_UV
            base = np.where(rad[..., None] < IRIS_UV, iris, [0.80, 0.77, 0.75])
        else:
            for k in range(3):
                prof[:, k] = np.interp(np.arange(30), np.where(have)[0], prof[have, k])
            prof = ndimage.gaussian_filter1d(prof, 0.8, axis=0, mode="nearest")
            base = np.stack([np.interp(rad, (bins[1:] + bins[:-1]) / 2, prof[:, k]) for k in range(3)], -1)
            # 虹膜外緣：亮度上升最快處
            L = prof.sum(1)
            j = 12 + int(np.argmax(np.diff(L)[12:26]))
            ring = float(np.clip(bins[j + 1], 0.15, 0.24))
            iris = np.median(prof[4:max(6, j - 2)], 0)
        fib = cv2.GaussianBlur(rng.normal(0, 1, (720, 64)).astype(np.float32), (0, 0), sigmaX=9, sigmaY=1.3)
        fib = fib / fib.std()
        f = grab(np.concatenate([fib, fib[:8]]), np.stack([rad / 0.25 * 63, (th / (2 * np.pi) + 0.5) * 719], -1))
        in_iris = smooth(-rad, -ring, -ring + 0.012)[..., None]
        tint = base * (1 + 0.13 * f[..., None] * smooth(rad, 0.06, 0.1)[..., None])
        tint = tint * (1 - 0.45 * np.exp(-((rad - ring + 0.012) / 0.014) ** 2))[..., None]  # 角膜緣暗環
        pupil = smooth(-rad, -0.056, -0.042)[..., None]
        tint = tint * (1 - pupil) + np.array([0.02, 0.016, 0.015]) * pupil
        # 眼白：照片中有眼瞼陰影，取亮的部分並回到接近中性
        m = ok & (r > ring + 0.03) & (r < 0.36)
        white = np.percentile(c[m], 75, axis=0) if m.sum() > 30 else np.array([0.78, 0.75, 0.73])
        white = np.clip(0.5 * white + 0.5 * white.mean(), 0.55, 0.86)
        vein = smooth(rad, 0.24, 0.42)[..., None] * np.array([0.0, 0.10, 0.09])
        out[:, e * SIZE:(e + 1) * SIZE] = tint * in_iris + (white - vein) * (1 - in_iris)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def lash_texture(color) -> np.ndarray:
    """256×64 RGBA，u 沿眼瞼、v 由根部到尖端。"""
    rng = np.random.default_rng(3)
    big = np.zeros((256, 1024), np.uint8)
    for x in np.sort(rng.uniform(8, 1016, 74)):
        ln, bend, w = rng.uniform(0.55, 0.98) * 255, rng.normal(0, 22), rng.uniform(4.5, 7)
        t = np.linspace(0, 1, 24)
        px, py = x + bend * t ** 1.6, t * ln
        for i in range(23):
            cv2.line(big, (int(px[i]), int(py[i])), (int(px[i + 1]), int(py[i + 1])), 255, max(1, int(round(w * (1 - t[i]) ** 0.7))), cv2.LINE_AA)
    a = cv2.resize(big, (512, 128), interpolation=cv2.INTER_AREA)
    rgb = np.broadcast_to((np.clip(np.asarray(color) * 0.45, 0.02, 0.2) * 255).astype(np.uint8), (128, 512, 3))
    return np.dstack([rgb, a])


def _rim() -> list[np.ndarray]:
    """上眼瞼緣頂點鏈（左、右），由內眼角到外眼角；只用拓樸與模板決定。"""
    h = model.head()
    q = np.asarray(h.quads)
    x = np.asarray(h.template_vertex_positions, float)
    g = lambda n: np.asarray(h.vertex_group(n)) > 0
    sock, skin = g("eye_sockets"), g("skin_exterior")
    fs = sock[q].all(1)
    out = []
    for side in ("left_eye", "right_eye"):
        c = x[g(side)].mean(0)
        near = np.linalg.norm(x - c, axis=1) < 0.03
        # 眼窩面與外側皮膚面的共邊
        edges = {}
        for f in np.where((near[q]).all(1) & skin[q].any(1) | fs & near[q].all(1))[0]:
            for k in range(4):
                e = tuple(sorted((q[f, k], q[f, (k + 1) % 4])))
                edges.setdefault(e, []).append(fs[f])
        rim = np.unique([e for e, s in edges.items() if len(s) == 2 and s[0] != s[1]])
        if len(rim) < 12:
            raise RuntimeError("找不到眼瞼緣")
        p = x[rim]
        s = np.sign(c[0])
        a, b = p[(p[:, 0] * s).argmin()], p[(p[:, 0] * s).argmax()]
        u = (p[:, 0] - a[0]) / (b[0] - a[0])
        up = p[:, 1] > a[1] + (b[1] - a[1]) * u
        rim, u = rim[up], u[up]
        out.append(rim[np.argsort(u)])
    return out


def lashes(vertices) -> Mesh:
    v = np.asarray(vertices, float)
    h = model.head()
    V, N, UV, T = [], [], [], []
    base = 0
    for side, rim in zip(("left_eye", "right_eye"), _rim()):
        c = v[np.asarray(h.vertex_group(side)) > 0].mean(0)
        line = ndimage.gaussian_filter1d(v[rim], 1.0, axis=0, mode="nearest")
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        t = np.linspace(0.12, 1, 22)
        root = np.stack([np.interp(t * s[-1], s, line[:, i]) for i in range(3)], 1)
        out = unit((root - c) * [1.0, 0.55, 1.0])
        sideways = np.array([np.sign(c[0]), 0, 0])
        d = unit(out + 0.35 * sideways * (t[:, None] - 0.35))
        ln = (0.0045 + 0.0035 * t) * smooth(t, 0.05, 0.3)
        rows = []
        for k in np.linspace(0, 1, 5):  # 先向前再上翹
            rows.append(root + out * 0.0002 + (d * k + np.array([0, 0.75, 0]) * k ** 2) * ln[:, None] * 0.85)
        g = np.stack(rows, 1)
        n = np.repeat(out[:, None], 5, 1)
        V.append(g.reshape(-1, 3)); N.append(n.reshape(-1, 3))
        UV.append(np.stack(np.broadcast_arrays(t[:, None], np.linspace(0.004, 0.99, 5)[None]), -1).reshape(-1, 2))
        i = (np.arange(21)[:, None] * 5 + np.arange(4)).ravel()
        f = np.concatenate([np.stack([i, i + 5, i + 6], 1), np.stack([i, i + 6, i + 1], 1)])
        T.append(f + base)
        base += g.shape[0] * 5
    return Mesh(np.concatenate(V), np.concatenate(N), np.concatenate(UV), np.concatenate(T)).oriented()
