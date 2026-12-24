"""立體髮型：不從照片猜形狀，而是在頭上依設計好的走向排出一束束頭髮。

每束（Lock）是一條由髮根到髮尾的中心線，加上外側法線、半寬與半厚。髮絲由 mesh-2-hair 依髮束展開。
目前提供 updo：後梳髮髻、中分長瀏海、空氣瀏海、兩側細髮。所有尺寸以頭部地標換算，換一顆頭也能貼合。
"""
from __future__ import annotations

import dataclasses
import functools

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from workers.gnm import model

STATIONS = 25
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


@dataclasses.dataclass
class Locks:
    path: np.ndarray    # (N, STATIONS, 3)
    normal: np.ndarray  # (N, STATIONS, 3) 朝外
    half: np.ndarray    # (N, STATIONS) 半寬
    thick: np.ndarray   # (N, STATIONS) 半厚
    kind: np.ndarray    # (N,) 索引 KINDS


KINDS = ("sweep", "bun", "curtain", "fringe", "side")


@functools.cache
def _sel(name):
    return np.asarray(model.head().vertex_group(name)) > 0


class Skull:
    """頭部的查詢：某方向的頭皮半徑、把點推到皮膚之外。"""

    def __init__(self, head: np.ndarray):
        self.v = np.asarray(head, float)
        tris = model.triangulate(np.asarray(model.head().quads))
        self.n = model.vertex_normals(self.v, tris).astype(float)
        ext, ears = _sel("skin_exterior"), _sel("ears")
        ear, brow, chin = self.v[ears], self.v[_sel("left_brow_region") | _sel("right_brow_region")], self.v[_sel("chin_region")]
        cap = ext & ~ears & (self.v[:, 1] > ear[:, 1].min() - 0.03)
        self.top = self.v[cap][self.v[cap][:, 1].argmax()]
        self.ear_top, self.ear_low, self.ear_z = ear[:, 1].max(), ear[:, 1].min(), ear[:, 2].mean()
        self.brow_y, self.chin_y = brow[:, 1].mean(), chin[:, 1].min()
        self.c = np.array([0, self.ear_top + 0.012, (self.v[cap][:, 2].min() + self.v[cap][:, 2].max()) / 2])
        self.k = (self.top[1] - self.chin_y) / 0.215  # 相對於參考頭的大小
        d = self.v[cap] - self.c
        self._r, self._dirs = np.linalg.norm(d, axis=1), cKDTree(unit(d))
        self._skin = cKDTree(self.v[ext])
        self._sv, self._sn = self.v[ext], self.n[ext]

    def surface(self, d, off):
        """c 往方向 d 射到頭皮外 off 公尺。"""
        d = unit(d)
        e, i = self._dirs.query(d, k=8)
        w = 1 / (e + 0.01) ** 2
        r = (self._r[i] * w).sum(-1) / w.sum(-1)
        return self.c + d * (r + off)[..., None]

    def outside(self, p, gap, rounds=3):
        for _ in range(rounds):
            e, i = self._skin.query(p, k=6)
            w = 1 / (e + 1e-3) ** 2
            w = (w / w.sum(-1, keepdims=True))[..., None]
            n, q = unit((self._sn[i] * w).sum(-2)), (self._sv[i] * w).sum(-2)
            s = ((p - q) * n).sum(-1)
            p = p + n * (np.clip(gap - s, 0, 0.02) * (e[..., 0] < 0.03))[..., None]
        return p


def _curve(ctrl):
    """控制點 (N, K, 3) → 依弧長等分的平滑曲線。"""
    ctrl = np.asarray(ctrl, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ctrl.mean(0), axis=0), axis=-1))])
    fine = CubicSpline(s / s[-1], ctrl, axis=1)(np.linspace(0, 1, 97))
    return resample(fine, STATIONS)[0]


def resample(path, n):
    s = np.concatenate([np.zeros((len(path), 1)), np.cumsum(np.linalg.norm(np.diff(path, axis=1), axis=-1), 1)], 1)
    u = np.linspace(0, 1, n)[None] * s[:, -1:]
    i = np.clip((s[:, None] <= u[..., None]).sum(-1) - 1, 0, path.shape[1] - 2)
    r = np.arange(len(path))[:, None]
    w = ((u - s[r, i]) / np.maximum(s[r, i + 1] - s[r, i], 1e-9))[..., None]
    return path[r, i] * (1 - w) + path[r, i + 1] * w, s[:, -1]


def _normals(path, away):
    t = unit(np.gradient(path, axis=1))
    n = path - away
    return unit(n - (n * t).sum(-1, keepdims=True) * t)


def bun_frame(sk: Skull):
    """髮髻的中心、軸與半徑：頭頂略後方。"""
    k = sk.k
    axis = unit(np.array([0.0, 0.90, -0.44]))
    base = sk.surface(unit(np.array([0, 0.86, -0.5]))[None], np.array([0.006]))[0]
    return base + axis * 0.034 * k, axis, np.array([0.058, 0.046, 0.054]) * k  # 橫、軸向、前後


def updo(sk: Skull, seed=5) -> Locks:
    rng = np.random.default_rng(seed)
    k, out = sk.k, []
    u = np.linspace(0, 1, STATIONS)

    def add(kind, path, normal, half, thick):
        n = len(path)
        out.append((path, normal, np.broadcast_to(half, (n, STATIONS)), np.broadcast_to(thick, (n, STATIONS)), np.full(n, KINDS.index(kind))))

    bc, axis, br = bun_frame(sk)
    bx = np.array([1.0, 0, 0])
    bz = np.cross(bx, axis)

    # ---- 後梳：從髮際線一路收到髮髻底部。方位角 0 為正後方，±π 為正前方
    def hairline(a):
        """髮際線方向（以 c 為原點的單位向量）；a 為方位角絕對值／π。"""
        knots = [0, 0.18, 0.36, 0.46, 0.54, 0.64, 0.76, 0.88, 1.0]
        ys = np.array([sk.ear_low - 0.012 * k, sk.ear_low - 0.006 * k, sk.ear_low + 0.022 * k, sk.ear_top + 0.004 * k, sk.ear_top + 0.001 * k,
                       sk.ear_top + 0.016 * k, sk.brow_y + 0.042 * k, sk.brow_y + 0.056 * k, sk.brow_y + 0.058 * k])
        return np.interp(a, knots, ys)

    tie = unit(bc - axis * br[1] * 0.75 - sk.c)
    for layer, (count, start, lift) in enumerate(((190, 0.0, 0.0), (150, 0.16, 0.002), (110, 0.36, 0.0035), (70, 0.56, 0.005))):
        a = (np.arange(count) + rng.uniform(0.2, 0.8, count)) / count * 2 - 1  # −1…1
        y = hairline(np.abs(a)) + rng.normal(0, 0.0015, count) + (rng.exponential(0.004, count) if layer == 0 else 0)
        flat = np.stack([np.sin(a * np.pi), np.zeros(count), -np.cos(a * np.pi)], 1)
        # 找到該方位、該高度的頭皮方向
        lo, hi = np.full(count, -1.3), np.full(count, 1.45)
        for _ in range(24):
            mid = (lo + hi) / 2
            p = sk.surface(flat * np.cos(mid)[:, None] + np.array([0, 1, 0]) * np.sin(mid)[:, None], np.zeros(count))
            up = p[:, 1] > y
            hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
        d0 = flat * np.cos(mid)[:, None] + np.array([0, 1, 0]) * np.sin(mid)[:, None]
        ring = unit(unit(d0 - tie * (d0 @ tie)[:, None]) * 0.20 + tie)
        s0 = np.clip(start + rng.uniform(-0.09, 0.09, (count, 1)), 0, 1) if layer else np.zeros((count, 1))
        s = s0 + (1 - s0) * u
        th = np.arccos(np.clip((d0 * ring).sum(1), -1, 1))[:, None]
        d = (np.sin((1 - s) * th)[..., None] * d0[:, None] + np.sin(s * th)[..., None] * ring[:, None]) / np.sin(th)[..., None]
        # 蓬度：髮際貼平，中段鬆，靠近髮髻收緊；前方與兩側較蓬
        front = np.clip((np.abs(a) - 0.3) / 0.4, 0, 1)
        puff = (0.007 + 0.009 * front)[:, None] * k * np.sin(np.pi * np.clip(s * 0.86 + 0.07, 0, 1)) ** 0.7
        path = sk.surface(d.reshape(-1, 3), (0.0022 + puff + lift + rng.normal(0, 0.0009, (count, 1)) * np.sin(np.pi * s)).ravel()).reshape(count, STATIONS, 3)
        taper = np.interp(s, [0, 0.12, 0.6, 1], [0.7, 1, 0.9, 0.42]) * np.interp(u, [0, 0.12], [0.5, 1])
        add("sweep", path, _normals(path, sk.c), rng.uniform(0.0052, 0.0078, (count, 1)) * k * taper, 0.0022 * taper)

    # ---- 髮髻：髮束繞著軸盤捲，高低與傾斜各不相同
    n = 150
    lat0 = rng.uniform(-0.75, 1.15, n)
    lat1 = np.clip(lat0 + rng.normal(0.25, 0.35, n), -0.8, 1.35)
    a0 = rng.uniform(0, 2 * np.pi, n)
    sweep = rng.uniform(1.5, 3.3, n) * np.where(rng.random(n) < 0.86, 1, -1)
    lat = lat0[:, None] * (1 - u) + lat1[:, None] * u + 0.10 * np.sin(u * np.pi * 2 + a0[:, None])
    az = a0[:, None] + sweep[:, None] * u
    r = 1 + rng.uniform(-0.03, 0.07, (n, 1)) * np.sin(np.pi * u) - 0.10 * (1 - np.sin(np.pi * np.clip(u, 0.06, 0.94)))
    e = np.stack([np.cos(az) * np.cos(lat) * br[0], np.sin(lat) * br[1], np.sin(az) * np.cos(lat) * br[2]], -1) * r[..., None]
    path = bc + e[..., :1] * bx + e[..., 1:2] * axis + e[..., 2:] * bz
    taper = np.sin(np.pi * np.clip(u * 0.9 + 0.05, 0, 1)) ** 0.5
    add("bun", path, _normals(path, bc), rng.uniform(0.006, 0.0095, (n, 1)) * k * taper, 0.0032 * taper)

    # ---- 中分點：額頭正上方
    part = lambda back: sk.surface(np.stack([np.zeros_like(back), np.cos(back), np.sin(back)], -1), np.full(np.shape(back), 0.003))

    # ---- 長瀏海：由中分往兩側，經額角與太陽穴，收到耳前
    for side in (-1, 1):
        n = 64
        q = np.sort(rng.uniform(0, 1, n))  # 0 內側（靠臉）… 1 外側（靠耳）
        root = part(np.interp(q, [0, 1], [0.80, 0.42]) + rng.normal(0, 0.03, n)) + np.stack([side * (0.002 + 0.004 * rng.random(n)), np.zeros(n), np.zeros(n)], 1)
        fa = np.interp(q, [0, 1], [0.80, 1.30])  # 往側邊的方位（0 正前，π/2 正側）
        def at(az, y, off):
            f = np.stack([side * np.sin(az), np.zeros(n), np.cos(az)], 1)
            lo, hi = np.full(n, -1.3), np.full(n, 1.45)
            for _ in range(22):
                mid = (lo + hi) / 2
                p = sk.surface(f * np.cos(mid)[:, None] + np.array([0, 1, 0]) * np.sin(mid)[:, None], off)
                up = p[:, 1] > y
                hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
            return p
        j = lambda s: rng.normal(0, s, n)
        c1 = at(fa * 0.42, np.interp(q, [0, 1], [sk.brow_y + 0.058 * k, sk.brow_y + 0.078 * k]) + j(0.002), 0.012 * k + j(0.001))
        c2 = at(fa * 0.78, np.interp(q, [0, 1], [sk.brow_y + 0.028 * k, sk.brow_y + 0.052 * k]) + j(0.002), 0.014 * k + j(0.0012))
        c3 = at(fa * 1.04, np.interp(q, [0, 1], [sk.brow_y - 0.004 * k, sk.brow_y + 0.018 * k]) + j(0.003), 0.012 * k + j(0.0012))
        c4 = at(fa * 1.20, np.interp(q, [0, 1], [sk.brow_y - 0.044 * k, sk.brow_y - 0.012 * k]) + j(0.007), 0.009 * k + j(0.0012))
        path = sk.outside(_curve(np.stack([root, c1, c2, c3, c4], 1)), 0.0035)
        taper = np.interp(u, [0, 0.15, 0.7, 1], [0.55, 1, 0.85, 0.25])
        add("curtain", path, _normals(path, sk.c), rng.uniform(0.0036, 0.0060, (n, 1)) * k * taper, 0.0018 * taper)

    # ---- 空氣瀏海：稀疏細束垂到眉間
    n = 15
    x = np.linspace(-1, 1, n) + rng.normal(0, 0.09, n)
    x_end = np.round(x * 2.2) / 2.2 * 0.75 + x * 0.25 + rng.normal(0, 0.05, n)  # 髮尾聚成幾撮
    front = lambda y, off, spread, x=x: _front(sk, x * spread * k, y, off)
    end = sk.brow_y + (0.004 - 0.020 * (1 - x ** 2) * rng.uniform(0.5, 1, n)) * k
    root = part(rng.uniform(0.74, 0.90, n)) + np.stack([x * 0.004, 0 * x, 0 * x], 1)
    ctrl = [root, front(np.full(n, sk.brow_y + 0.062 * k), 0.012 * k, 0.010), front(np.full(n, sk.brow_y + 0.036 * k), 0.011 * k, 0.015), front(end + 0.012 * k, 0.007 * k, 0.018, x_end), front(end, 0.005 * k, 0.0205, x_end)]
    path = sk.outside(_curve(np.stack(ctrl, 1)), 0.003)
    taper = np.interp(u, [0, 0.2, 0.7, 1], [0.6, 1, 0.8, 0.2])
    add("fringe", path, _normals(path, sk.c), rng.uniform(0.0011, 0.0022, (n, 1)) * k * taper, 0.0007 * taper)

    # ---- 兩側細髮：耳前垂到頸側，帶一點波浪
    for side in (-1, 1):
        n = 11
        z = sk.ear_z + rng.uniform(0.026, 0.050, n) * k
        length = rng.uniform(0.35, 1.0, n)
        y0, y1 = sk.brow_y + rng.uniform(0.006, 0.028, n) * k, sk.brow_y - (0.055 + 0.125 * length) * k
        s = np.linspace(0, 1, 9)
        ph, amp = rng.uniform(0, 6.28, n)[:, None], rng.uniform(0.002, 0.0055, n)[:, None] * k
        w = np.sin(s * 7.5 + ph) * amp * s
        half_w = np.interp(z, [0, 0.03, 0.07, 0.1], [0.080, 0.078, 0.070, 0.055]) * k
        xx = side * (half_w[:, None] + 0.011 * k * np.sin(np.pi * np.clip(s * 1.4, 0, 1)) - 0.012 * k * s ** 2 + w)
        path = np.stack([xx, y0[:, None] * (1 - s) + y1[:, None] * s, z[:, None] + (np.cos(s * 6 + ph) * amp + 0.010 * s * k)], -1)
        path = sk.outside(_curve(path), 0.0035, 5)
        taper = np.interp(u, [0, 0.1, 0.6, 1], [0.6, 1, 0.75, 0.15])
        add("side", path, _normals(path, np.array([0, sk.ear_low, sk.ear_z])), rng.uniform(0.0011, 0.0026, (n, 1)) * k * taper, 0.0009 * taper)

    return Locks(*(np.concatenate(x) for x in zip(*out)))


def _front(sk, x, y, off):
    """臉前方 (x, y) 處、離皮膚 off 的點。"""
    ok = sk._sn[:, 2] > 0.15
    t = cKDTree(sk._sv[ok][:, :2])
    e, i = t.query(np.stack([x, y], 1), k=6)
    w = 1 / (e + 1e-3) ** 2
    w /= w.sum(1, keepdims=True)
    p, n = (sk._sv[ok][i] * w[..., None]).sum(1), unit((sk._sn[ok][i] * w[..., None]).sum(1))
    return p + n * off


STYLES = {"updo": updo}
