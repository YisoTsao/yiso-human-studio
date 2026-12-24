"""照片 → 髮型。三層共用一張貼圖：

Hair_Front  主照片中看得到的頭髮：貼著臉與髮面的曲面，直接用照片像素與去背透明度，髮絲粗細到照片解析度。
Hair_Cards  由髮根長到髮尾的髮絲束。髮絲由 mesh-2-hair 依頭髮體積長出；沒有安裝時改用本檔的描線。
Hair_Cap    深色底層，擋住髮絲間的頭皮。

照片沒拍到的面由輪廓厚度推估；有側面照時，以各張照片的輪廓把體積切成一致的形狀。
座標與主照片的 observed 網格相同（公尺，Y 向上，臉朝 +Z）。
"""
from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

from workers.appearance import raster
from workers import common
from workers.gnm import model

SHEET = 2048                 # 貼圖左半是照片髮層，右半是髮絲束與底層
CW, CH, COLS, ROWS = 16, 32, 128, 56  # 每束髮絲一格，位於右上
STRIP = SHEET - CH * ROWS    # 右上最底下一條給底層
AW = 2 * SHEET
VOX = 0.0025
SEG = 9                      # 每束沿長度的分段
STRANDS = 7000
smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
# 平滑聯集：接合處不留折線
blend = lambda a, b, k: np.maximum(a, b) + np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@dataclasses.dataclass
class Mesh:
    v: np.ndarray
    n: np.ndarray
    uv: np.ndarray
    tris: np.ndarray

    def shifted(self, M) -> "Mesh":
        return Mesh(self.v @ M[0].T + M[1], self.n @ M[0].T, self.uv, self.tris)

    def oriented(self) -> "Mesh":
        """讓每個三角的繞序與頂點法線同向；相反時引擎會剔除背面，Cycles 會算成全黑。"""
        a, b, c = (self.v[self.tris[:, i]] for i in range(3))
        flip = (np.cross(b - a, c - a) * self.n[self.tris].sum(1)).sum(1) < 0
        t = self.tris.copy()
        t[flip] = t[flip][:, ::-1]
        return Mesh(self.v, self.n, self.uv, t)


class Camera:
    def __init__(self, cam: dict, W: int, H: int):
        T = np.array(cam["observedToCamera"])
        self.R, self.t = T[:3, :3], T[:3, 3]
        self.K = np.diag([W / cam["width"], H / cam["height"], 1]) @ np.array(cam["K"])
        self.W, self.H, self.eye = W, H, -self.R.T @ self.t

    def moved(self, R, t) -> "Camera":
        """換到另一個座標系：新座標 x 先經 R x + t 回到原座標再投影。"""
        c = object.__new__(Camera)
        c.R, c.t, c.K, c.W, c.H = self.R @ R, self.R @ t + self.t, self.K, self.W, self.H
        c.eye = -c.R.T @ c.t
        return c

    @property
    def forward(self):
        """由頭部指向鏡頭的水平方向。"""
        d = -self.R[2] * [1, 0, 1]
        return d / np.linalg.norm(d)

    def depth(self, x):
        return (x @ self.R.T + self.t)[..., 2]

    def px(self, x):
        q = (x @ self.R.T + self.t) @ self.K.T
        return q[..., :2] / np.maximum(q[..., 2:], 1e-6)

    def lift(self, xy, z):
        """像素＋相機深度 → 模型座標。"""
        c = np.concatenate([xy, np.ones((*xy.shape[:-1], 1))], -1) @ np.linalg.inv(self.K).T * np.asarray(z)[..., None]
        return (c - self.t) @ self.R


@dataclasses.dataclass
class View:
    """一張照片與它在主照片座標系中的相機。"""
    photo: np.ndarray
    cam: Camera
    alpha: np.ndarray
    fg: np.ndarray
    extra: np.ndarray | None = None  # 髮飾等貼著頭髮的物件
    skin: np.ndarray | None = None   # 同一視角下模型的皮膚（已去光）；半透明髮絲以它為底


def grab(img, xy, border=cv2.BORDER_REPLICATE):
    """任意形狀的雙線性取樣。"""
    s = xy.shape[:-1]
    q = (xy.reshape(-1, 2) - 0.5).astype(np.float32)
    n, w = len(q), 4096
    g = np.zeros((-(-n // w) * w, 2), np.float32)
    g[:n] = q
    g = np.clip(g.reshape(-1, w, 2), -1e4, 1e5)
    r = cv2.remap(img, g[..., 0], g[..., 1], cv2.INTER_LINEAR, borderMode=border)
    return r.reshape(-1, *r.shape[2:])[:n].reshape(*s, *img.shape[2:])


def surface_nets(f: np.ndarray):
    """體素場 f>0 的等值面（naive surface nets）。回傳索引座標頂點與朝外的四邊形。"""
    s = f > 0
    c = np.stack([s[i:f.shape[0] - 1 + i, j:f.shape[1] - 1 + j, k:f.shape[2] - 1 + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    cell = np.argwhere(c.any(0) & ~c.all(0))
    ids = np.full(c.shape[1:], -1)
    ids[tuple(cell.T)] = np.arange(len(cell))
    corners = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    val = np.stack([f[tuple((cell + o).T)] for o in corners], 1)
    acc, cnt = np.zeros((len(cell), 3)), np.zeros(len(cell))
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(corners[a] - corners[b]).sum() != 1:
                continue
            x = (val[:, a] > 0) != (val[:, b] > 0)
            t = val[x, a] / (val[x, a] - val[x, b])
            acc[x] += corners[a] + t[:, None] * (corners[b] - corners[a])
            cnt[x] += 1
    v = cell + acc / cnt[:, None]
    quads = []
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        lo = [slice(1, -1)] * 3
        hi = list(lo)
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        a, b = s[tuple(lo)], s[tuple(hi)]
        for flip, m in ((False, a & ~b), (True, ~a & b)):
            e = np.argwhere(m) + 1
            e[:, ax] -= 1
            d = lambda du, dw: ids[tuple((e - np.eye(3, dtype=int)[u] * du - np.eye(3, dtype=int)[w] * dw).T)]
            q = np.stack([d(1, 1), d(0, 1), d(0, 0), d(1, 0)], 1)
            quads.append(q[:, ::-1] if flip else q)
    q = np.concatenate(quads)
    return v, q[(q >= 0).all(1)]


def _adj(tris, n):
    i, j = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).T
    a = sparse.csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (n, n)).sign()
    return sparse.diags(1 / np.maximum(np.asarray(a.sum(1)).ravel(), 1)) @ a


def _compact(v, tris):
    used, inv = np.unique(tris, return_inverse=True)
    return v[used], inv.reshape(-1, 3), used


def _scalp_template() -> np.ndarray:
    """照片看不到的地方是否長髮：耳上、耳後到後頸髮際線。以模板座標定義，與人無關。"""
    h = model.head()
    x = np.asarray(h.template_vertex_positions, float)
    g = lambda n: np.asarray(h.vertex_group(n)) > 0
    ear, fore = x[g("ears")], x[g("forehead_region")]
    top, bottom, zc = ear[:, 1].max(), ear[:, 1].min(), ear[:, 2].mean()
    behind = smooth(zc - 0.004 - x[:, 2], 0, 0.012) * smooth(x[:, 1], bottom - 0.026, bottom + 0.022)
    # 耳前到額角：髮際線由耳上緣斜升到額頭上緣
    f = np.clip((x[:, 2] - zc) / max(fore[:, 2].max() - zc, 1e-3), 0, 1)
    above = smooth(x[:, 1] - (top - 0.004 + (fore[:, 1].max() - top + 0.004) * f ** 0.7), -0.004, 0.006)
    return np.maximum(behind, above) * (g("skin_exterior") & ~g("ears"))


def _orientation(gray: np.ndarray, sigma: float, spread: float):
    """二維結構張量：回傳單位方向與一致性 0–1。"""
    g = cv2.GaussianBlur(gray, (0, 0), max(0.6, sigma))
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    b = lambda a: cv2.GaussianBlur(a, (0, 0), spread)
    xx, yy, xy = b(gx * gx), b(gy * gy), b(gx * gy)
    th = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    coh = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 1e-6)
    return np.stack([np.cos(th), np.sin(th)], -1).astype(np.float32), coh.astype(np.float32)


class _Shot:
    """每張照片的前處理：可見性、2 mm 工作圖、頭與頭髮的輪廓。"""

    def __init__(self, w: View, head, normals, tris):
        C = self.C = w.cam
        self.w = w
        self.ss = ss = 2 if max(C.W, C.H) < 1400 else 1
        _, _, self.zb = raster.raster(C.px(head)[tris] * ss, C.depth(head)[tris], C.W * ss, C.H * ss)
        self.px = C.K[0, 0] / C.depth(head).mean() * 0.01  # 一公分的像素數
        self.k = 0.2 * self.px
        self.full = np.isfinite(self.zb[::ss, ::ss][:C.H, :C.W])
        self.hm, self.am = self.small(self.full) > 0.5, self.small(w.alpha) > 0.5
        self.facing = (normals * unit(C.eye - head)).sum(1)
        q = C.px(head + normals * 0.004)
        inside = (q > 1).all(1) & (q < [C.W - 1, C.H - 1]).all(1)
        zi = np.clip((C.px(head) * ss).astype(int), 0, [self.zb.shape[1] - 1, self.zb.shape[0] - 1])
        self.seen = smooth(self.facing, 0.12, 0.35) * (inside & (C.depth(head) < self.zb[zi[:, 1], zi[:, 0]] + 0.004))
        self.inside = inside
        self.cover = smooth(grab(cv2.GaussianBlur(w.alpha, (0, 0), 0.15 * self.px), q), 0.45, 0.8)

    def small(self, m):
        return cv2.resize(m.astype(np.float32), (max(8, int(self.C.W / self.k)), max(8, int(self.C.H / self.k))), interpolation=cv2.INTER_AREA)

    def rim(self, head, upper):
        """輪廓厚度：由頭顱中心向外，逐角度比較頭與頭髮的邊界。回傳 (中位厚度, 每頂點厚度, 可信的角度數)。"""
        C, k, hm, am = self.C, self.k, self.hm, self.am
        c2 = C.px(head[upper].mean(0)) / k
        ang = np.radians(np.arange(-200, 21, 4))
        r = np.arange(0, 260)
        ri = (c2 + np.stack([np.cos(ang), np.sin(ang)], 1)[:, None] * r[None, :, None]).astype(int)
        ok = (ri >= 0).all(-1) & (ri[..., 0] < hm.shape[1]) & (ri[..., 1] < hm.shape[0])
        look = lambda m: np.where(ok, m[np.clip(ri[..., 1], 0, hm.shape[0] - 1), np.clip(ri[..., 0], 0, hm.shape[1] - 1)], False)
        far = lambda m: np.where(m.any(1), r[-1] - m[:, ::-1].argmax(1), 0)
        rh = far(look(hm))
        ra = far(look(am) & (r < rh[:, None] + 60))
        cut = ~ok[np.arange(len(ang)), np.minimum(ra + 2, r[-1])]  # 頭髮被照片邊界切斷，厚度不可信
        thick = np.clip((ra - rh) * 0.002, 0.002, 0.12)
        has = (ra > 0) & ~cut
        med = float(np.clip(np.median(thick[has]) if has.any() else 0.006, 0.004, 0.035))
        cap = np.where(has, np.minimum(thick, 1.4 * med + 0.004), med)
        cap = ndimage.gaussian_filter1d(cap, 1.5, mode="nearest")
        d2 = C.px(head) / k - c2
        th = np.arctan2(d2[:, 1], d2[:, 0])
        return med, np.interp(np.where(th > np.radians(30), th - 2 * np.pi, th), ang, cap), int(has.sum())

    def at(self, x):
        """體素 → 工作圖索引與是否在畫面內。"""
        p = self.C.px(x) / self.k
        s = self.hm.shape
        return np.clip(p.astype(int), 0, [s[1] - 1, s[0] - 1]), (p >= 0).all(1) & (p < [s[1], s[0]]).all(1)

    def slab(self, flat, on, head, skull, ear, hull=None):
        """輪廓外的髮束與髮髻：以距離轉換膨脹成有厚度的體積；細於 6 mm 的交給髮層。"""
        C, hm, am = self.C, self.hm, self.am
        pi, inimg = self.at(flat)
        cov = np.zeros(hm.shape, np.uint8)
        cov[pi[on & inimg, 1], pi[on & inimg, 0]] = 1
        cov = cv2.morphologyEx(cov, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        pad = np.pad(am | (cov > 0) | hm, ((40, 0), (0, 0)), mode="edge")  # 頂端被照片切掉時視為繼續延伸
        dt = cv2.distanceTransform(pad.astype(np.uint8), cv2.DIST_L2, 5)[40:] * 0.002
        body = cv2.morphologyEx(am.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        ex = (body > 0) & (cov == 0)
        lab, cnt = ndimage.label(ex)
        if cnt:
            size = ndimage.sum(ex, lab, np.arange(1, cnt + 1)) * 4e-6
            ex = np.isin(lab, np.where(size > 1.2e-4)[0] + 1)
        grow = cv2.dilate(ex.astype(np.uint8), np.ones((9, 9), np.uint8)) & body
        hz = cv2.GaussianBlur(np.where(grow > 0, np.minimum(1.2 * dt, 0.034), -0.004).astype(np.float32), (0, 0), 1.2)
        hv = np.where(inimg, hz[pi[:, 1], pi[:, 0]], -0.004)
        if hull is not None:  # 有另一個方向的輪廓時直接取交集，不必猜前後位置
            return np.where(hv > 0, np.minimum(hv, hull), -0.02)
        fw = C.forward
        along = lambda x: x @ fw
        sk = head[skull]
        top, y_top, y_ear = along(sk[sk[:, 1].argmax()]), float(sk[:, 1].max()), float(ear[:, 1].mean())
        zf = self.small(np.where(self.full, self.zb[::self.ss, ::self.ss][:C.H, :C.W], 9))
        u = np.clip((flat[:, 1] - y_ear) / (y_top - y_ear), 0, 1)
        zc = along(ear.mean(0)) * (1 - u) + top * u
        front = along(C.eye) - zf[pi[:, 1], pi[:, 0]]  # 頸部與下頷前方的頭髮要蓋在皮膚外
        over = zf[pi[:, 1], pi[:, 0]] < 5
        zc = np.where(over & (flat[:, 1] < y_ear), np.maximum(zc, front + 0.4 * hv), zc)
        return np.where(hv > 0, hv - np.abs(along(flat) - zc), -0.02)

    def silhouette(self, flat):
        """頭與頭髮合起來的輪廓：內正外負的距離（公尺）；畫面外視為不限制。"""
        m = np.pad(self.hm | self.am, 60, mode="edge").astype(np.uint8)
        sd = (cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)) * 0.002
        p = self.C.px(flat) / self.k + 60
        i = np.clip(p.astype(int), 0, [m.shape[1] - 1, m.shape[0] - 1])
        return sd[i[:, 1], i[:, 0]].astype(np.float32)

    def carve(self, flat):
        """照片看得到、卻不是頭髮的空間不能有體積：到頭髮邊界的距離，內正外負；被皮膚擋住或畫面外不限制。"""
        m = np.pad(self.am, 60, mode="edge").astype(np.uint8)
        sd = (cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)) * 0.002
        p = self.C.px(flat)
        i = np.clip((p / self.k + 60).astype(int), 0, [m.shape[1] - 1, m.shape[0] - 1])
        z = np.where(self.full, self.zb[::self.ss, ::self.ss][:self.C.H, :self.C.W], 9)
        j = np.clip(p.astype(int), 0, [self.C.W - 1, self.C.H - 1])
        front = smooth(z[j[:, 1], j[:, 0]] + 0.002 - self.C.depth(flat), 0.0, 0.003)
        return ((sd[i[:, 1], i[:, 0]] - 0.002) * front + 0.05 * (1 - front)).astype(np.float32)


def _volume(shots: list[_Shot], head, normals):
    """髮量體素場：貼著頭皮的髮層、輪廓外的髮髻與垂髮、垂髮時的後方髮幕，最後用其他照片的輪廓切齊。

    臉上不長體積；落在臉上的瀏海與鬢髮太薄，做成體積會變成硬塊，交給照片髮層。
    """
    h = model.head()
    g = lambda n: np.asarray(h.vertex_group(n)) > 0
    main, C = shots[0], shots[0].C
    skull = g("skin_exterior") & ~g("ears")
    ear = head[g("ears")]
    template = _scalp_template()
    A = _adj(model.triangulate(np.asarray(h.quads)), len(head))
    crown = (template > 0.9) & (main.seen > 0.5)
    amount = float(main.cover[crown].mean()) if crown.sum() > 20 else float((main.cover[(template > 0.9) & main.inside] > 0.3).mean())
    W = sum(s.seen for s in shots)
    known = np.clip(W, 0, 1)
    s = known * sum(x.seen * x.cover for x in shots) / np.maximum(W, 1e-6) + (1 - known) * template * smooth(amount, 0.1, 0.4)
    room = template.copy()
    for _ in range(4):
        room = np.maximum(room, 0.5 * room + 0.5 * (A @ room))
    s = s * smooth(room, 0.15, 0.6)
    for _ in range(3):
        s = 0.5 * s + 0.5 * (A @ s)

    upper = skull & (head[:, 1] > ear[:, 1].mean())
    back = smooth(-normals[:, 2], 0.0, 0.7)
    rims = [x.rim(head, upper) for x in shots]
    med = rims[0][0]
    t = med * (1 - 0.3 * back)
    num, den = np.zeros(len(head)), np.zeros(len(head))
    for x, (_, val, cnt) in zip(shots, rims):
        w = smooth(np.sqrt(np.clip(1 - x.facing ** 2, 0, 1)), 0.6, 0.95) * (cnt > 8)
        num, den = num + w * val, den + w
    k = np.clip(den, 0, 1)
    t = t * (1 - k) + num / np.maximum(den, 1e-6) * k
    t = t * smooth(s, 0.2, 0.8) - 0.004 * (s < 0.2)

    zmid = float(C.depth(ear).mean())
    lo, hi = head[skull].min(0) - 0.03, head[skull].max(0) + 0.03
    for x in shots:
        ys, xs = np.nonzero(x.am)
        if len(xs):
            e = x.C.lift(np.array([[xs.min(), ys.min()], [xs.max(), ys.max()]], float) * x.k, np.full(2, float(x.C.depth(ear).mean())))
            lo, hi = np.minimum(lo, e.min(0) - 0.02), np.maximum(hi, e.max(0) + 0.02)
    hi[1] += 0.07 * (main.am[1].any())
    lo, hi = np.maximum(lo, head.mean(0) - [0.24, 0.30, 0.24]), np.minimum(hi, head.mean(0) + [0.24, 0.28, 0.2])
    n3 = np.ceil((hi - lo) / VOX).astype(int)
    ax = [lo[i] + np.arange(n3[i]) * VOX for i in range(3)]
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).astype(np.float32)
    idx = np.where(skull)[0]
    flat = X.reshape(-1, 3)
    dist, ni = cKDTree(head[skull]).query(flat, k=4, distance_upper_bound=0.06, workers=-1)
    near = np.isfinite(dist[:, 0])
    ni = np.where(np.isfinite(dist), ni, ni[:, :1])
    ni[~near] = 0
    vi = idx[ni]
    w = 1 / np.maximum(np.where(np.isfinite(dist), dist, 1e3), 1e-4)
    w /= w.sum(1, keepdims=True)
    sd = np.where(near, dist[:, 0] * np.sign(((flat - head[vi[:, 0]]) * normals[vi[:, 0]]).sum(1) + 1e-9), 0.06)
    f = np.where(near, np.minimum((t[vi] * w).sum(1) - sd, sd + 0.005), -0.02).astype(np.float32)
    thin = np.where(near, np.minimum((np.minimum(t, 0.005 * smooth(s, 0.6, 0.9) - 0.002)[vi] * w).sum(1) - sd, sd + 0.005), -0.02).astype(np.float32)

    # 其他照片中頭髮完整入鏡、且角度差夠大的，才拿來切輪廓
    haired = [x for x in shots[1:] if x.am.sum() * 4e-6 > 0.004]
    across = [x for x in haired if abs(float(x.C.forward @ C.forward)) < 0.82]
    hulls = [x.silhouette(flat) for x in across]
    on = f > 0
    f = blend(f, main.slab(flat, on, head, skull, ear, np.min(hulls, 0) if hulls else None), 0.005)
    ms = main.silhouette(flat)
    for x in across:
        f = blend(f, x.slab(flat, on, head, skull, ear, ms), 0.005)

    y_top, y_ear, ear_z = float(head[skull][:, 1].max()), float(ear[:, 1].mean()), float(ear[:, 2].mean())
    k, am, shape = main.k, main.am, main.am.shape
    # 髮髻被照片上緣切掉：以切口寬度當直徑補成球狀；側面照有拍到時不必猜
    bun = 0.0
    run = np.nonzero(am[1])[0]
    if len(run) and y_top > 0 and not any(not x.am[1].any() for x in across):
        w_cut, w_head = (run.max() - run.min()) * 0.002, float(np.ptp(head[skull][:, 0][head[skull][:, 1] > y_ear]))
        if 0.035 < w_cut < 0.8 * w_head:
            bun = w_cut
            top_z = float(head[skull][head[skull][:, 1].argmax(), 2])
            c = C.lift(np.array([(run.min() + run.max() + 1) / 2 * k, 0.0]), C.eye[2] - (top_z - 0.012))
            rad = np.array([0.52, 0.46, 0.5]) * w_cut
            c[1] = max(c[1], y_top + 0.35 * rad[1])
            f = blend(f, ((1 - np.linalg.norm((flat - c) / rad, axis=1)) * rad.min()).astype(np.float32), 0.006)

    # 兩側都有寬度足夠的垂髮時，後方才補髮幕
    drop = 0.0
    neck_y = float(ear[:, 1].min())
    body = cv2.morphologyEx(am.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cols = {}
    plane_y = lambda row: float(C.lift(np.array([C.W / 2, (row + 0.5) * k]), zmid)[1])
    plane_x = lambda col: float(C.lift(np.array([(col + 0.5) * k, C.H / 2]), zmid)[0])
    mid = C.px(head[skull].mean(0))[0] / k
    for row in range(shape[0]):
        y = plane_y(row)
        if y > y_ear + 0.045:
            continue
        xs = np.nonzero(body[row])[0]
        if (xs < mid).sum() * 0.002 > 0.014 and (xs > mid).sum() * 0.002 > 0.014:
            cols[y] = (plane_x(xs.min()), plane_x(xs.max()))
    if len(cols) > 6 and neck_y - min(cols) > 0.02:
        yy = np.array(sorted(cols))
        ext = ndimage.gaussian_filter1d(np.array([cols[y] for y in yy]), 4, axis=0, mode="nearest")
        drop = float(neck_y - yy[0])
        x0, x1 = np.interp(flat[:, 1], yy, ext[:, 0]), np.interp(flat[:, 1], yy, ext[:, 1])
        persp = (C.eye[2] - flat[:, 2]) / zmid  # 越靠近鏡頭，同樣的輪廓對應越窄的實際寬度
        x0, x1 = C.eye[0] + (x0 - C.eye[0]) * persp, C.eye[0] + (x1 - C.eye[0]) * persp
        a, cx = (x1 - x0) / 2 - 0.014 * smooth(flat[:, 1], y_ear + 0.005, y_ear + 0.045), (x0 + x1) / 2
        back_z = float(head[skull & (head[:, 1] > neck_y)][:, 2].min())
        # 與頭皮髮層的外緣齊平；往下略為內收
        b = (ear_z - back_z + 0.7 * med - 0.011) / 0.88 * (0.82 + 0.18 * smooth(flat[:, 1], neck_y - 0.14, neck_y + 0.01))
        # 耳朵前方改為平行於臉側的直面，蓋住耳朵並接上兩側瀏海
        rho = np.sqrt(((flat[:, 0] - cx) / a) ** 2 + (np.minimum(flat[:, 2] - ear_z, 0) / b) ** 2)
        f3 = 0.011 - np.abs(rho - 0.88) * np.minimum(a, b)
        edge = ear_z + 0.042 - 0.10 * np.clip(neck_y - flat[:, 1], 0, 0.2) - flat[:, 2] + 0.002 * np.sin(flat[:, 1] * 60) + 0.0015 * np.sin(flat[:, 1] * 230 + 1)
        f3 = np.minimum(f3, np.minimum(edge, np.minimum(flat[:, 1] - yy[0], y_ear + 0.075 - flat[:, 1])))
        f = blend(f, f3.astype(np.float32), 0.016)
    f = ndimage.gaussian_filter(f.reshape(X.shape[:3]), 1.1)
    for x in haired:  # 補充照的對位有幾毫米誤差：放寬一點，而且頭皮上一定留薄薄一層，不會切出破洞
        f = np.minimum(f, x.carve(flat).reshape(f.shape) + 0.005)
    f = np.maximum(f, thin.reshape(f.shape))
    f = np.minimum(f, main.carve(flat).reshape(f.shape))
    f = ndimage.gaussian_filter(f, 0.7)
    f[[0, -1]] = f[:, [0, -1]] = f[:, :, [0, -1]] = -0.01
    return f, lo, {"thicknessMm": round(med * 1000, 1), "amount": round(amount, 2), "backCurtainMm": round(drop * 1000), "bunMm": round(bun * 1000), "views": 1 + len(haired)}


def _shell(f, lo, head, normals):
    v, q = surface_nets(f)
    v = lo + v * VOX
    tris = model.triangulate(q)
    n, lab = sparse.csgraph.connected_components(sparse.csr_matrix((np.ones(len(tris) * 2), (np.r_[tris[:, 0], tris[:, 1]], np.r_[tris[:, 1], tris[:, 2]])), (len(v), len(v))), directed=False)
    keep = np.bincount(lab, minlength=n) > 250
    v, tris, _ = _compact(v, tris[keep[lab[tris[:, 0]]]])
    if not len(tris):
        return None
    A = _adj(tris, len(v))
    for _ in range(6):  # Taubin：去階梯但不縮小
        v = v + 0.5 * (A @ v - v)
        v = v - 0.52 * (A @ v - v)
    skin = np.asarray(model.head().vertex_group("skin_exterior")) > 0
    d, i = cKDTree(head[skin]).query(v)
    sd = ((v - head[skin][i]) * normals[skin][i]).sum(1)
    hidden = (sd < 0.0002) & (d < 0.012)
    tris = tris[~hidden[tris].all(1)]
    v, tris, _ = _compact(v, tris)
    return v, model.vertex_normals(v, tris).astype(float), tris


def _flow(v, n, tris, obs, pole):
    """表面切向場：各張照片的髮流為約束，其餘由髮旋向外的經線補足，再於網格上擴散。obs：(相機, 方向, 一致性, 權重)。"""
    m = v - pole
    m[:, 1] -= 0.35 * np.linalg.norm(m, axis=1)  # 重力
    prior = unit(m - (m * n).sum(1, keepdims=True) * n)
    T = np.einsum("ni,nj->nij", prior, prior) * 0.12
    for C, ori, coh, w in obs:
        q = C.px(v)
        o, w = unit(grab(ori, q)), grab(coh, q) * w
        nc = n @ C.R.T  # 在相機座標解出落在切平面上的三維方向
        nz = np.where(np.abs(nc[:, 2]) < 0.2, -0.2, nc[:, 2])
        t = unit(np.stack([o[:, 0], o[:, 1], -(o[:, 0] * nc[:, 0] + o[:, 1] * nc[:, 1]) / nz], 1)) @ C.R
        w = w * smooth(-nc[:, 2], 0.25, 0.6)
        T = T + np.einsum("ni,nj->nij", t, t) * w[:, None, None] * 3
    A = _adj(tris, len(v))
    F = T.reshape(-1, 9)
    for _ in range(25):
        F = 0.75 * (A @ F) + 0.25 * T.reshape(-1, 9)
    F = F.reshape(-1, 3, 3)
    P = np.eye(3) - np.einsum("ni,nj->nij", n, n)
    d = np.linalg.eigh(P @ F @ P)[1][:, :, 2]
    return unit(d * np.where((d * prior).sum(1, keepdims=True) < 0, -1, 1))


def _trace(tree, v, n, flow, start, steps, step):
    p, d = v[start].copy(), flow[start].copy()
    out = [p.copy()]
    for _ in range(steps):
        x = p + d * step
        dist, i = tree.query(x, k=4)
        w = 1 / np.maximum(dist, 1e-5)
        w /= w.sum(1, keepdims=True)
        f = flow[i]
        f = f * np.where((f * d[:, None]).sum(-1, keepdims=True) < 0, -1, 1)
        nd = unit((f * w[..., None]).sum(1))
        nn, c = unit((n[i] * w[..., None]).sum(1)), (v[i] * w[..., None]).sum(1)
        off = ((x - c) * nn).sum(1, keepdims=True)
        on = dist[:, :1] < 0.006  # 走出髮面後保持方向，形成自然的髮尾
        x = np.where(on, x - off * nn, x)
        nd = np.where(on, unit(nd * 0.7 + d * 0.3), unit(d + [0, -0.12, 0]))
        p, d = x, nd
        out.append(p.copy())
    return np.stack(out, 1)


def _ribbon(path, side, width, cell):
    """path (N,S,3)、side (N,S,3)、width (N,S) → 頂點、UV、三角。"""
    N, S = path.shape[:2]
    a, b = path - side * width[..., None] / 2, path + side * width[..., None] / 2
    v = np.stack([a, b], 2).reshape(-1, 3)
    cx, cy = SHEET + (cell % COLS) * CW, (cell // COLS) * CH
    t = np.linspace(1.0, CH - 1.0, S)
    uv = np.zeros((N, S, 2, 2))
    uv[..., 0, 0], uv[..., 1, 0] = (cx + 0.5)[:, None], (cx + CW - 0.5)[:, None]
    uv[..., 1] = (cy[:, None] + t)[..., None]
    k = (np.arange(N)[:, None] * S + np.arange(S - 1)) * 2
    k = k.ravel()
    tris = np.concatenate([np.stack([k, k + 1, k + 3], 1), np.stack([k, k + 3, k + 2], 1)])
    return v, uv.reshape(-1, 2), tris


def _strand_alpha(rng, N):
    """每格 3–5 根髮絲的透明度與明暗 (N, CH, CW)；根部密、尾端散開。"""
    x, t = np.arange(CW) + 0.5, np.linspace(0, 1, CH)
    A, L = np.zeros((N, CH, CW), np.float32), np.ones((N, CH, CW), np.float32)
    m = 6
    c = (np.arange(m) + 0.5 + rng.uniform(-0.35, 0.35, (N, m))) / m * (CW - 3) + 1.5
    amp, ph = rng.normal(0, 0.7, (N, m)), rng.uniform(0, 6.28, (N, m))
    s1 = rng.uniform(0.7, 1.05, (N, m)) - 0.2 * np.abs(c / CW - 0.5) * 2
    tone = rng.normal(1, 0.13, (N, m))
    for j in range(m):
        pos = c[:, None, j] + amp[:, None, j] * np.sin(t[None] * 3.1 + ph[:, None, j])
        life = smooth(-t[None], -s1[:, None, j], -s1[:, None, j] + 0.25)
        g = np.clip(1.7 * (0.45 + 0.55 * life[..., None]) - np.abs(x - pos[..., None]), 0, 1) * (life > 0.03)[..., None]
        L = np.where(g > A, tone[:, j, None, None], L)
        A = np.maximum(A, g)
    return A, L


def groom(v, uv, tris, tex, head, head_tris, long: bool, count: int = STRANDS, flow=None) -> np.ndarray | None:
    """呼叫 mesh-2-hair 長髮絲，回傳 (N, 點數, 3)。沒有 bun、套件或執行失敗時回傳 None，由描線代替。"""
    exe = shutil.which("bun") or next((p for p in ("/opt/homebrew/bin/bun", str(pathlib.Path.home() / ".bun/bin/bun")) if os.path.isfile(p)), None)
    if not exe or os.environ.get("YHS_GROOM") == "off" or not (common.ROOT / "vendor/mesh-2-hair/node_modules/three/package.json").is_file():
        return None
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        for n, a, k in (("head_v.f32", head, "f4"), ("head_t.u32", head_tris, "u4"), ("hair_v.f32", v, "f4"), ("hair_uv.f32", uv, "f4"), ("hair_t.u32", tris, "u4"), ("tex.rgba", tex, "u1")):
            np.ascontiguousarray(a, k).tofile(d / n)
        if flow is not None:
            np.ascontiguousarray(flow, "f4").tofile(d / "flow.f32")
        (d / "tex.json").write_text(json.dumps({"width": tex.shape[1], "height": tex.shape[0]}))
        try:
            subprocess.run([exe, str(common.ROOT / "workers/hair/groom.ts"), td, str(count), "longFemale" if long else "shortMedium"], cwd=common.ROOT,
                           capture_output=True, timeout=180, check=True)
            j = common.read_json(d / "strands.json")
            p = np.fromfile(d / "strands.f32", "f4").reshape(j["count"], j["points"], 3).astype(float)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
    p = p[np.isfinite(p).all((1, 2))]
    return p if len(p) > 500 else None


def _resample(path, n):
    """依弧長重取 n 點。"""
    s = np.concatenate([np.zeros((len(path), 1)), np.cumsum(np.linalg.norm(np.diff(path, axis=1), axis=-1), 1)], 1)
    u = np.linspace(0, 1, n)[None] * s[:, -1:]
    i = np.clip((s[:, None] <= u[..., None]).sum(-1) - 1, 0, path.shape[1] - 2)
    r = np.arange(len(path))[:, None]
    w = ((u - s[r, i]) / np.maximum(s[r, i + 1] - s[r, i], 1e-9))[..., None]
    return path[r, i] * (1 - w) + path[r, i + 1] * w, s[:, -1]


def _sheet(x: _Shot, zh):
    """照片髮層：沿皮膚與髮面起伏的格狀曲面。回傳 (Mesh（UV 為像素）, SHEET 見方的 RGBA)。"""
    C, w, ss = x.C, x.w, x.ss
    a = w.alpha if w.extra is None else np.maximum(w.alpha, w.extra)
    rgb = w.photo.astype(np.float32) / 255
    # 後面是皮膚時，邊緣的半透明髮絲先和模型的膚色混好；落在背景上的用去背後的髮色
    on_skin = cv2.GaussianBlur(cv2.erode(x.full.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, round(0.1 * x.px))).astype(np.float32), (0, 0), 0.05 * x.px)
    if w.skin is not None:
        rgb = w.fg * w.alpha[..., None] + w.skin.astype(np.float32) / 255 * (1 - w.alpha[..., None])
    if w.extra is not None:
        deco = (w.extra > w.alpha)[..., None]
        rgb = np.where(deco, w.photo.astype(np.float32) / 255, rgb)
        on_skin = np.maximum(on_skin, deco[..., 0])
    a = np.maximum(a, smooth(a, 0.01, 0.22) * on_skin)
    col = rgb * on_skin[..., None] + w.fg * (1 - on_skin[..., None])
    ys, xs = np.nonzero(a > 0.05)
    if len(xs) < 200:
        return None
    pad = 0.3 * x.px
    x0, x1, y0, y1 = max(0, xs.min() - pad), min(C.W, xs.max() + pad), max(0, ys.min() - pad), min(C.H, ys.max() + pad)
    # 深度：皮膚前 1.8 mm、髮面前 3.2 mm，再平滑；輪廓外沿用最近的邊緣深度
    zb, zv = x.zb[::ss, ::ss][:C.H, :C.W], zh[::ss, ::ss][:C.H, :C.W]
    base = np.minimum(zb - 0.0018, zv - 0.0032)
    fin = np.isfinite(base)
    core = cv2.erode(fin.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, round(0.25 * x.px)))
    _, (ky, kx) = ndimage.distance_transform_edt(core == 0, return_indices=True)
    ear = float(C.depth(x.ear).min())
    z = np.where(core > 0, base, np.minimum(base[ky, kx], max(ear, float(np.min(base)))))
    z = np.where(fin, np.minimum(z, base), z).astype(np.float32)
    s = cv2.GaussianBlur(z, (0, 0), 0.35 * x.px)
    z = np.minimum(s, np.where(fin, base, 9)).astype(np.float32)
    z = cv2.GaussianBlur(z, (0, 0), 0.08 * x.px)
    step = 0.28 * x.px
    nx, ny = int(np.ceil((x1 - x0) / step)) + 1, int(np.ceil((y1 - y0) / step)) + 1
    g = np.stack(np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)), -1)
    P = C.lift(g, grab(z, g))
    # 曲面轉到側面時，照片像素會被拉長；交給髮絲束接手
    N = unit(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
    N = N * np.sign((N * (C.eye - P)).sum(-1, keepdims=True) + 1e-12)
    face = (N * unit(C.eye - P)).sum(-1).astype(np.float32)
    scale = (SHEET - 8) / max(x1 - x0, y1 - y0)
    tw, th = int((x1 - x0) * scale), int((y1 - y0) * scale)
    tx = np.stack(np.meshgrid(x0 + (np.arange(tw) + 0.5) / scale, y0 + (np.arange(th) + 0.5) / scale), -1)
    al = grab(a, tx)
    over_hair = grab((np.isfinite(zv) & (zv < zb)).astype(np.float32), tx)
    f = cv2.resize(cv2.GaussianBlur(face, (0, 0), 1), (tw, th), interpolation=cv2.INTER_LINEAR)
    rng = np.random.default_rng(3)
    jag = cv2.GaussianBlur(rng.normal(0, 1, (th, tw)).astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=14)
    fade = smooth(f + 0.05 * jag / jag.std(), 0.05, 0.2)
    al = al * (1 - over_hair * (1 - fade))
    steep = smooth(-f, -0.4, -0.15)  # 陡的地方像素會被橫向拉長，先把邊緣弄順才不會變鋸齒
    al = al * (1 - steep) + cv2.GaussianBlur(al, (0, 0), sigmaX=0.6, sigmaY=0.2 * x.px * scale) * steep
    im = np.zeros((SHEET, SHEET, 4), np.float32)
    im[4:4 + th, 4:4 + tw] = np.concatenate([grab(col, tx), al[..., None]], -1)
    uv = (g - [x0, y0]) * scale + 4
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)).ravel()
    q = np.stack([i, i + 1, i + nx + 1, i + nx], 1)
    big = cv2.dilate(al, np.ones((3, 3)))
    cell = cv2.resize(cv2.dilate(big, np.ones((int(step * scale) + 1,) * 2)), (nx - 1, ny - 1), interpolation=cv2.INTER_AREA).ravel() > 0.02
    zz = grab(z, g).ravel()[q]
    q = q[cell & (np.ptp(zz, axis=1) < 0.06)]
    pv, t, used = _compact(P.reshape(-1, 3), model.triangulate(q))
    return Mesh(pv, unit(N.reshape(-1, 3)[used] + 0.6 * unit(C.eye - pv)), uv.reshape(-1, 2)[used], t).oriented(), im


def build(views: list[View], observed, seed=11):
    """views[0] 是主照片。回傳 {cap, front, cards, atlas(RGBA), info}；主照片幾乎沒有頭髮時回傳 None。"""
    rng = np.random.default_rng(seed)
    head = np.asarray(observed, float)
    h = model.head()
    ht = model.triangulate(np.asarray(h.quads))
    hn = model.vertex_normals(head, ht).astype(float)
    shots = [_Shot(w, head, hn, ht) for w in views]
    for x in shots:
        x.ear = head[np.asarray(h.vertex_group("ears")) > 0]
    # 沒有頭髮的補充照（例如光頭照）只提供皮膚，不能把主照片的頭髮判成沒有
    shots = [shots[0]] + [x for x in shots[1:] if x.am.sum() * 4e-6 > 0.004]
    f, lo, info = _volume(shots, head, hn)
    if info["amount"] < 0.12:
        return None
    sh = _shell(f, lo, head, hn)
    if sh is None:
        return None
    v, n, tris = sh

    zhs = []
    for x in shots:
        C, ss = x.C, x.ss
        zhs.append(raster.raster(C.px(v)[tris] * ss, C.depth(v)[tris], C.W * ss, C.H * ss)[2])
    def visible(k, p, tol):
        x = shots[k]
        q = x.C.px(p) * x.ss
        z = np.minimum(x.zb, zhs[k])
        i = np.clip(q.astype(int), 0, [z.shape[1] - 1, z.shape[0] - 1])
        return (q >= 0).all(-1) & (q < [z.shape[1], z.shape[0]]).all(-1) & (x.C.depth(p) < z[i[..., 1], i[..., 0]] + tol)

    # 每張照片：髮流、髮色。看不到的區域用整體髮色，只留三成局部明暗，邊緣反光不會染到後腦
    luma = np.array([0.299, 0.587, 0.114], np.float32)
    obs, rgbs, lows, seen = [], [], [], []
    main = None
    for k, x in enumerate(shots):
        rgb = x.w.photo.astype(np.float32) / 255
        fill = cv2.GaussianBlur(x.w.fg, (0, 0), 0.5 * x.px) @ luma
        ori, coh = _orientation((rgb @ luma) * x.w.alpha + fill * (1 - x.w.alpha), 0.03 * x.px, 0.25 * x.px)
        see = visible(k, v, 0.004) * smooth((n * unit(x.C.eye - v)).sum(1), 0.1, 0.4)
        seen.append(see)
        obs.append((x.C, ori, coh, grab(x.w.alpha, x.C.px(v)) * see))
        solid = x.w.alpha > 0.85
        _, (iy, ix) = ndimage.distance_transform_edt(~solid, return_indices=True)
        med = np.median(rgb[solid], 0) if solid.any() else np.array([0.2, 0.15, 0.12])
        main = med if main is None else main
        low = cv2.GaussianBlur(rgb[iy, ix], (0, 0), 0.6 * x.px)
        lum = np.clip((low @ luma) / max(float(med @ luma), 1e-3), 0.6, 1.6)
        rgbs.append(np.clip(rgb * (main / np.maximum(med, 0.02)), 0, 1).astype(np.float32) if k else rgb)
        lows.append((main * (0.7 + 0.3 * lum)[..., None]).astype(np.float32))
    skull = np.asarray(h.vertex_group("skin_exterior")) > 0
    top = head[skull][head[skull][:, 1].argmax()]
    flow = _flow(v, n, tris, obs, np.array([top[0], top[1] - 0.004, top[2] - 0.012]))

    p3 = v[tris]
    area = np.linalg.norm(np.cross(p3[:, 1] - p3[:, 0], p3[:, 2] - p3[:, 0]), axis=1) / 2
    total, med = float(area.sum()), info["thicknessMm"] / 1000
    tree = cKDTree(v)

    # ---- 髮絲束
    # 給 mesh-2-hair 的貼圖：正面照片、背面合成，各一塊平面投影
    T = 1024
    C0 = shots[0].C
    pv = C0.px(v)
    a0, a1 = pv.min(0) - 2, pv.max(0) + 2
    g = np.stack(np.meshgrid(np.linspace(a0[0], a1[0], T), np.linspace(a0[1], a1[1], T)), -1)
    ga = smooth(grab(shots[0].w.alpha, g), 0.4, 0.9)[..., None]
    lowp = grab(lows[0], g)
    tex = np.concatenate([grab(rgbs[0], g) * ga + lowp * (1 - ga), lowp], 1)
    on = (seen[0] > 0.3)[tris].all(1)
    fu = (pv - a0) / (a1 - a0) * (T - 1) + 0.5
    vv = np.concatenate([v, v])
    uv = np.concatenate([fu, fu + [T, 0]]) / [2 * T, T]
    tt = np.where(on[:, None], tris, tris + len(v))
    uu, tt, used = _compact(vv, tt)
    strands = groom(uu, uv[used], tt, np.dstack([(np.clip(tex, 0, 1) * 255).astype(np.uint8), np.full((T, 2 * T), 255, np.uint8)]), head,
                    np.concatenate([p.source[p.tris.astype(int)] for p in _head_parts()]), info["backCurtainMm"] > 20)
    info["groom"] = "mesh-2-hair" if strands is not None else "surface"
    if strands is None:
        N = int(np.clip(total / 0.00003, 1500, STRANDS))
        face = rng.choice(len(tris), N, p=area / area.sum())
        start = tris[face, rng.integers(0, 3, N)]
        half, step = int(np.ceil((1.6 * med + 0.025) / 0.004)), 0.004
        strands = np.concatenate([_trace(tree, v, n, -flow, start, half, step)[:, :0:-1], _trace(tree, v, n, flow, start, half, step)], 1)
    path, length = _resample(strands, SEG)
    # 埋在底層裡的看不到，優先留外側的；太短或離髮面太遠的不用
    dd, ii = tree.query(path, k=3)
    depth = -((path - v[ii[..., 0]]) * n[ii[..., 0]]).sum(-1)
    ok = (length > 0.012) & (depth[:, 2:].min(1) < 0.006) & (dd[..., 0].max(1) < 0.05)
    path, length, dd, ii = path[ok], length[ok], dd[ok], ii[ok]
    cap_n = min(STRANDS, COLS * ROWS)
    if len(path) > cap_n:
        pick = rng.permutation(len(path))[:cap_n]
        path, length, dd, ii = path[pick], length[pick], dd[pick], ii[pick]
    N = len(path)
    if not N:
        return None
    ww = 1 / np.maximum(dd, 1e-4)
    nn = unit((n[ii] * ww[..., None]).sum(2))
    nn = unit(ndimage.gaussian_filter1d(nn, 1.0, axis=1, mode="nearest"))
    s = np.linspace(0, 1, SEG)
    # 浮出底層：每束高低不同，表面才有層次
    off = ((path - v[ii[..., 0]]) * nn).sum(-1)
    want = rng.uniform(-0.0004, 0.0024, N)[:, None] * np.sin(np.pi * np.clip(s, 0.08, 0.95))[None]
    near = dd[..., 0] < 0.008
    path = path + nn * (np.where(near, np.maximum(want - off, 0), 0))[..., None]
    tan = unit(np.gradient(path, axis=1))
    side = unit(np.cross(nn, tan))
    side = unit(side + nn * rng.normal(0, 0.18, (N, 1, 1)))
    width = rng.uniform(0.0032, 0.0058, N)[:, None] * (1 - 0.35 * s)[None]
    cells = np.arange(N)
    V, U, F = _ribbon(path, side, width, cells)
    NN = np.repeat(nn[:, :, None], 2, 2).reshape(-1, 3)
    cards = Mesh(V, NN, U, F).oriented()

    atlas = np.zeros((SHEET, AW, 4), np.float32)
    front = _sheet(shots[0], zhs[0])
    if front:
        front, atlas[:, :SHEET] = front

    a = np.linspace(0, SEG - 1, CH)
    i0 = np.clip(a.astype(int), 0, SEG - 2)
    r = (a - i0)[None, :, None]
    ip = lambda x: x[:, i0] * (1 - r) + x[:, i0 + 1] * r
    lat = (np.arange(CW) + 0.5) / CW - 0.5
    X = ip(path)[:, :, None] + ip(side)[:, :, None] * (ip(width[..., None])[:, :, None] * lat[None, None, :, None])
    A, L = _strand_alpha(rng, N)
    # 髮根較暗、髮身有光澤帶；照片看得到的地方直接取照片色
    shade = (0.72 + 0.28 * smooth(np.linspace(0, 1, CH), 0.0, 0.3))[None, :, None] * L * rng.normal(1, 0.06, (N, 1, 1))
    q = C0.px(X)
    col = grab(lows[0], q) * shade[..., None]
    done = np.zeros(X.shape[:3], np.float32)
    ban = np.zeros(X.shape[:3], np.float32)
    nx = ip(nn)
    for k, x in enumerate(shots):
        q = x.C.px(X)
        fw = smooth((nx * unit(x.C.eye - ip(path))).sum(-1), 0.15, 0.45)[..., None]
        al = grab(x.w.alpha, q)
        vis = visible(k, X, 0.006) * fw
        w = vis * smooth(al, 0.35, 0.8) * (1 - done)
        col = col * (1 - w[..., None]) + grab(rgbs[k], q) * (0.55 + 0.45 * L[..., None]) * w[..., None]
        done = done + w
        ban = np.maximum(ban, vis * smooth(-al, -0.45, -0.12))  # 照片明確沒有頭髮的地方不長
    im = np.concatenate([np.clip(col, 0, 1), (A * (1 - ban))[..., None]], -1)
    grid = np.zeros((ROWS * COLS, CH, CW, 4), np.float32)
    grid[:N] = im
    atlas[:ROWS * CH, SHEET:] = grid.reshape(ROWS, COLS, CH, CW, 4).transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 4)

    # ---- 底層：往內縮，只負責擋住頭皮
    y0 = CH * ROWS
    streak = cv2.GaussianBlur(rng.normal(0, 1, (STRIP, SHEET)).astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=20)
    atlas[y0:SHEET, SHEET:, :3] = np.clip(main * 0.62 * (1 + 0.16 * streak / streak.std())[..., None], 0, 1)
    atlas[y0:SHEET, SHEET:, 3] = 1
    ang = np.arctan2(v[:, 0] - top[0], v[:, 2] - top[2] + 0.02)
    cu = np.stack([(np.abs(ang) / np.pi) * (SHEET - 16) + SHEET + 8, (v[:, 1].max() - v[:, 1]) / max(np.ptp(v[:, 1]), 1e-3) * (STRIP - 16) + y0 + 8], 1)
    cap = Mesh(v - n * np.minimum(0.0025, 0.35 * med), n, cu, tris)

    # 透明處填相近髮色，mip 與雙線性取樣才不會出現黑邊
    m = atlas[..., 3] > 0.02
    _, (iy, ix) = ndimage.distance_transform_edt(~m, return_indices=True)
    atlas[..., :3] = np.where(m[..., None], atlas[..., :3], atlas[iy, ix, :3])
    parts = {k: x for k, x in (("cap", cap), ("front", front), ("cards", cards)) if x is not None}
    for x in parts.values():
        x.uv = x.uv / [AW, SHEET]
    any_seen = np.max(seen, 0)
    info |= {"areaCm2": round(total * 1e4), "cards": N, "triangles": int(sum(len(x.tris) for x in parts.values())),
             "photoCoverage": round(float((area * (any_seen > 0.5)[tris].all(1)).sum() / total), 3), "color": (main * 255).round().astype(int).tolist()}
    return {**parts, "atlas": (np.clip(atlas, 0, 1) * 255 + 0.5).astype(np.uint8), "info": info}


def _head_parts():
    from workers.gnm import export

    return [p for p in export.parts() if p.material == "skin"]


def rigid(src: np.ndarray, dst: np.ndarray):
    """頭顱的剛體對齊（observed → neutral），頭髮跟著頭骨走。"""
    a, b = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - a).T @ (dst - b))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, b - R @ a


def to_neutral(m: Mesh, observed, neutral) -> Mesh:
    """頭髮跟著頭骨走；貼近臉與頸的髮絲再補上皮膚本身的位移，避免表情還原後穿進皮膚。"""
    sel = _scalp_template() > 0.9
    a, b = np.asarray(observed, float), np.asarray(neutral, float)
    R, t = rigid(a[sel], b[sel])
    skin = np.asarray(model.head().vertex_group("skin_exterior")) > 0
    move = b[skin] - (a[skin] @ R.T + t)
    d, i = cKDTree(a[skin]).query(m.v, k=8)
    w = 1 / np.maximum(d, 1e-3)
    w /= w.sum(1, keepdims=True)
    near = smooth(-d[:, 0], -0.05, -0.008)[:, None]
    return Mesh(m.v @ R.T + t + (move[i] * w[..., None]).sum(1) * near, m.n @ R.T, m.uv, m.tris)
