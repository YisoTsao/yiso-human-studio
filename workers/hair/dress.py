"""替做好的頭部加上立體髮型。頭髮是獨立部件：可單獨開關、單獨匯出，換髮型不影響臉。

python -m workers.hair.dress 重建資料夾 [--color 有頭髮的照片]

髮型由 style.py 設計走向，髮絲由 mesh-2-hair 展開，顏色取自照片中的頭髮。
寫入 hair.png、appearance.npz、appearance.json、qa.json，並改寫 GLB 與預覽圖；皮膚與臉型不變。
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from workers import common
from workers.appearance import hair
from workers.appearance.hair import CH, COLS, CW, ROWS, SHEET, STRIP, Mesh, smooth, unit
from workers.gnm import model
from workers.hair import style

SEG = 12
DEFAULT = np.array([[38, 27, 24], [66, 46, 40], [98, 70, 59], [140, 104, 88]], float) / 255  # 沒有參考照片時的深棕
QUOTA = 3.6   # mesh-2-hair 對沒有頭皮權重的髮束約只用 1/4 名額
MAX = COLS * ROWS


def palette(photo: np.ndarray, box=None) -> tuple[np.ndarray, float]:
    """照片中頭髮的顏色：由暗到亮四階（sRGB 0–1），以及頭髮相對於臉的面積。box 為臉框（像素）。"""
    from workers.appearance import segment

    H, W = photo.shape[:2]
    x0, y0, x1, y1 = box if box is not None else (W * 0.3, H * 0.25, W * 0.7, H * 0.75)
    center, size = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), max(x1 - x0, y1 - y0)
    p = segment.classes(photo, center, size * 2.2)[..., segment.HAIR]
    r = max(1, round(size * 0.012))
    m = cv2.erode((p > 0.8).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    if m.sum() < (size * 0.12) ** 2:
        raise common.JobError("no_hair_color", "這張照片裡找不到足夠的頭髮，無法取色。", "改選有頭髮的照片")
    c = photo[m].astype(float) / 255
    o = np.argsort(c @ [0.299, 0.587, 0.114])
    return np.stack([np.median(c[o[int(len(o) * a):max(int(len(o) * b), int(len(o) * a) + 1)]], 0) for a, b in ((0.04, 0.16), (0.3, 0.45), (0.6, 0.75), (0.88, 0.97))]), float(m.sum() / size ** 2)


def _bun() -> str | None:
    return shutil.which("bun") or next((p for p in ("/opt/homebrew/bin/bun", str(pathlib.Path.home() / ".bun/bin/bun")) if os.path.isfile(p)), None)


def expand(sk: style.Skull, L: style.Locks, count: int) -> np.ndarray:
    """髮束 → 髮絲 (N, 點數, 3)，由 mesh-2-hair 執行。"""
    exe = _bun()
    if not exe or not (common.ROOT / "vendor/mesh-2-hair/node_modules/three/package.json").is_file():
        raise common.JobError("mesh2hair_missing", "找不到 mesh-2-hair 或 Bun，無法產生髮絲。", "重新執行 tools/setup.sh")
    # 它需要一份髮面網格來判斷範圍；髮束以扁菱形管表示即可
    P, n = L.path[:, ::3], L.normal[:, ::3]
    N, M = P.shape[:2]
    w = np.cross(n, unit(np.gradient(P, axis=1))) * L.half[:, ::3, None]
    h = n * np.maximum(L.thick[:, ::3], 6e-4)[..., None]
    V = np.stack([P + w, P + h, P - w, P - h], 2)
    i = np.arange(N * M * 4).reshape(N, M, 4)
    a, b = i[:, :-1], i[:, 1:]
    a2, b2 = np.roll(a, -1, -1), np.roll(b, -1, -1)
    T = np.concatenate([np.stack([a, a2, b2], -1).reshape(N, -1, 3), np.stack([a, b2, b], -1).reshape(N, -1, 3)], 1)
    ears = np.asarray(model.head().vertex_group("ears")) > 0
    head = np.concatenate([p.source[p.tris.astype(int)] for p in hair._head_parts()])
    head = head[~ears[head].any(1)]  # 它閃避耳朵時會讓髮絲打結；設計時已讓開耳朵
    used, inv = np.unique(head, return_inverse=True)
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        for name, x, k in (("head_v.f32", sk.v[used], "f4"), ("head_t.u32", inv.reshape(-1, 3), "u4"), ("tube_v.f32", V.reshape(-1, 3), "f4"), ("tube_t.u32", T.reshape(-1, 3), "u4"),
                           ("tube_lock.u32", np.repeat(np.arange(N), T.shape[1]), "u4"), ("path.f32", L.path, "f4"), ("normal.f32", L.normal, "f4"), ("half.f32", L.half, "f4"), ("thick.f32", L.thick, "f4")):
            np.ascontiguousarray(x, k).tofile(d / name)
        (d / "locks.json").write_text(json.dumps({"count": N, "stations": L.path.shape[1]}))
        try:
            subprocess.run([exe, str(common.ROOT / "workers/hair/locks.ts"), td, str(count)], cwd=common.ROOT, capture_output=True, timeout=300, check=True)
            j = common.read_json(d / "strands.json")
            p = np.fromfile(d / "strands.f32", "f4").reshape(j["count"], j["points"], 3).astype(float)
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            raise common.JobError("mesh2hair_failed", "mesh-2-hair 產生髮絲時發生錯誤，原版本已保留。", "重試", True) from e
    p = p[np.isfinite(p).all((1, 2))]
    if len(p) < 300:
        raise common.JobError("mesh2hair_failed", "mesh-2-hair 沒有產生足夠的髮絲，原版本已保留。", "重試", True)
    return p


def _cap(sk, L):
    """深色底層：貼在髮絲下方的頭皮罩，加上髮髻內芯。"""
    v, n = sk.v, sk.n
    tris = model.triangulate(np.asarray(model.head().quads))
    sweep = L.path[L.kind == 0]
    e, i = cKDTree(sweep[:, 2:].reshape(-1, 3)).query(v)
    q = sweep[:, 2:].reshape(-1, 3)[i]
    skin = style._sel("skin_exterior") & ~style._sel("ears")
    inside = skin & (e < 0.018) & (hair._scalp_template() > 0.5)
    inside |= skin & (np.linalg.norm(v - style.bun_frame(sk)[0], axis=1) < 0.07 * sk.k)
    # 往內縮約 5 mm，髮際線只由髮絲構成，不露出底層的邊
    inside &= cKDTree(v[~inside & (v[:, 1] > sk.ear_low - 0.05)]).query(v)[0] > 0.005
    t = tris[inside[tris].all(1)]
    # 只留最大的一塊，邊緣貼著頭皮
    vv, tt, used = hair._compact(v, t)
    A = hair._adj(tt, len(vv))
    lift = np.clip(((q - v) * n).sum(1)[used] - 0.0032, 0.0004, 0.02)
    cnt = np.zeros(len(vv))
    ed = np.sort(np.concatenate([tt[:, [0, 1]], tt[:, [1, 2]], tt[:, [2, 0]]]), 1)
    u, c = np.unique(ed, axis=0, return_counts=True)
    cnt[u[c == 1].ravel()] = 1
    for _ in range(12):
        lift = np.where(cnt > 0, 0.0004, 0.5 * lift + 0.5 * (A @ lift))
    vv = vv + n[used] * lift[:, None]
    bc, axis, br = style.bun_frame(sk)
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 41), np.linspace(-np.pi / 2, np.pi / 2, 21))
    e3 = np.stack([np.cos(a) * np.cos(b), np.sin(b), np.sin(a) * np.cos(b)], -1).reshape(-1, 3)
    B = np.stack([[1.0, 0, 0], axis, np.cross([1.0, 0, 0], axis)])
    bv, bn = bc + (e3 * br * 0.90) @ B, unit((e3 / br) @ B)
    k = (np.arange(20)[:, None] * 41 + np.arange(40)).ravel()
    bt = np.concatenate([np.stack([k, k + 1, k + 42], 1), np.stack([k, k + 42, k + 41], 1)])
    V, Nn = np.concatenate([vv, bv]), np.concatenate([n[used], bn])
    T = np.concatenate([tt, bt + len(vv)])
    ang = np.arctan2(V[:, 0], V[:, 2] - sk.c[2])
    uv = np.stack([np.abs(ang) / np.pi * (SHEET - 16) + 8, (V[:, 1].max() - V[:, 1]) / np.ptp(V[:, 1]) * (STRIP - 16) + CH * ROWS + 8], 1) / SHEET
    return Mesh(V, Nn, uv, T).oriented()


def make(neutral: np.ndarray, colors: np.ndarray | None = None, name: str = "updo", seed: int = 5):
    """回傳 {cap, cards, atlas, info}，座標與 neutral 網格相同。"""
    rng = np.random.default_rng(seed)
    colors = DEFAULT if colors is None else np.asarray(colors, float)
    sk = style.Skull(neutral)
    L = style.STYLES[name](sk, seed)
    raw = expand(sk, L, round(MAX * QUOTA))
    tree = cKDTree(L.path.reshape(-1, 3))
    M = L.path.shape[1]

    # 打結或離開髮束的髮絲不用
    t = np.diff(raw, axis=1)
    seg = np.linalg.norm(t, axis=-1)
    turn = (unit(t[:, 1:]) * unit(t[:, :-1])).sum(-1).min(1)
    e, i = tree.query(raw)
    own = np.apply_along_axis(lambda r: np.bincount(r).argmax(), 1, i // M)
    kind = L.kind[own]
    ok = (turn > np.where(kind == 1, 0.2, 0.55)) & (seg.sum(1) > 0.02) & (np.quantile(e, 0.9, axis=1) < 0.009)
    ears = cKDTree(sk.v[style._sel("ears")])
    ok &= ~((kind == 0) & (ears.query(raw[:, :6])[0].min(1) < 0.0035))  # 耳朵上不長頭髮
    raw, kind, own = raw[ok], kind[ok], own[ok]
    if len(raw) > MAX:
        j = np.sort(rng.permutation(len(raw))[:MAX])
        raw, kind, own = raw[j], kind[j], own[j]
    path, length = hair._resample(raw, SEG)
    N = len(path)
    path = sk.outside(path.reshape(-1, 3), 0.0012, 1).reshape(path.shape)

    s = np.linspace(0, 1, SEG)
    _, i = tree.query(path, k=4)
    nn = unit(L.normal.reshape(-1, 3)[i].sum(2))
    tan = unit(np.gradient(path, axis=1))
    nn = unit(nn - (nn * tan).sum(-1, keepdims=True) * tan)
    side = np.cross(nn, tan)
    side = unit(side + nn * rng.normal(0, 0.22, (N, 1, 1)))
    lo, hi = np.array([[0.0030, 0.0046], [0.0032, 0.0050], [0.0024, 0.0038], [0.0008, 0.0014], [0.0012, 0.0022]]).T
    width = (lo[kind] + (hi - lo)[kind] * rng.random(N))[:, None] * sk.k * (1 - 0.3 * s)[None]
    V, U, F = hair._ribbon(path, side, width, np.arange(N))
    U = (U - [SHEET, 0]) / SHEET
    cards = Mesh(V, np.repeat(nn[:, :, None], 2, 2).reshape(-1, 3), U, F).oriented()

    # ---- 顏色：每束、每根落在照片髮色的不同明暗；髮根、髮髻根部與內層較暗
    A, tone = hair._strand_alpha(rng, N)
    x = np.linspace(0, 1, CH)
    level = np.array([1.35, 1.45, 1.75, 1.5, 1.6])[kind] + rng.normal(0, 0.5, len(L.kind))[own] + rng.normal(0, 0.35, N)
    root = np.where(np.isin(kind, (0, 2, 3))[:, None], 0.75 * (1 - smooth(x, 0.0, 0.28))[None], 0)
    tuck = np.where((kind == 0)[:, None], 1.1 * smooth(x, 0.80, 1.0)[None], 0) + np.where((kind == 1)[:, None], 0.5 * (1 - np.sin(np.pi * x))[None] ** 2, 0)
    # 被蓋住的內層較暗：比髮束外緣低越多越暗
    mid = path[:, SEG // 2]
    e, i = tree.query(mid, k=24)
    depth = ((L.path.reshape(-1, 3)[i] - mid[:, None]) * nn[:, SEG // 2][:, None]).sum(-1).max(1)
    level = level - np.clip(depth - 0.001, 0, 0.005) / 0.005 * 0.9
    q = np.clip(level[:, None] - root - tuck, 0, 3)[:, :, None] + (tone - 1) * 2.4
    q = np.clip(q, 0, 2.999)
    k = q.astype(int)
    f = (q - k)[..., None]
    col = colors[k] * (1 - f) + colors[k + 1] * f
    atlas = np.zeros((SHEET, SHEET, 4), np.float32)
    grid = np.zeros((MAX, CH, CW, 4), np.float32)
    # 髮際線的髮根逐根錯開，不是一刀切齊
    born = rng.uniform(0, 0.10, (N, 1, CW)) * np.isin(kind, (0,))[:, None, None]
    A = A * smooth(x[None, :, None], born, born + 0.03)
    grid[:N] = np.concatenate([np.clip(col, 0, 1), A[..., None]], -1)
    atlas[:ROWS * CH] = grid.reshape(ROWS, COLS, CH, CW, 4).transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, SHEET, 4)
    streak = cv2.GaussianBlur(rng.normal(0, 1, (STRIP, SHEET)).astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=20)
    atlas[CH * ROWS:, :, :3] = np.clip((0.75 * colors[0] + 0.25 * colors[1]) * 0.85 * (1 + 0.18 * streak / streak.std())[..., None], 0, 1)
    atlas[CH * ROWS:, :, 3] = 1
    m = atlas[..., 3] > 0.02
    _, (iy, ix) = ndimage.distance_transform_edt(~m, return_indices=True)
    atlas[..., :3] = np.where(m[..., None], atlas[..., :3], atlas[iy, ix, :3])
    cap = _cap(sk, L)
    info = {"style": name, "groom": "mesh-2-hair", "locks": len(L.path), "cards": N, "triangles": int(len(cap.tris) + len(cards.tris)), "photoCoverage": 0.0, "bunMm": 0,
            "color": (colors[1] * 255).round().astype(int).tolist(), "palette": (colors * 255).round().astype(int).tolist()}
    return {"cap": cap, "cards": cards, "atlas": (np.clip(atlas, 0, 1) * 255 + 0.5).astype(np.uint8), "info": info}


def run(folder, photos=(), strict: bool = False) -> dict:
    """photos：[(RGB, 臉框)]，取頭髮最多的一張的髮色。strict：指定了照片，取不到就報錯而不用預設色。"""
    from workers.appearance import build

    d = pathlib.Path(folder)
    if not (d / "appearance.npz").is_file():
        raise common.JobError("no_appearance", "這個版本只有灰模，無法加上髮型。", "重新建立版本")
    common.report("hair", "color")
    best, colors = 0.0, None
    for img, box in photos:
        try:
            c, amount = palette(img, box)
        except common.JobError:
            if strict:
                raise
            continue
        if amount > best:
            best, colors = amount, c
    p = np.load(d / "params.npz")
    neu, obs = p["neutral_vertices"].astype(float), p["observed_vertices"].astype(float)
    common.report("hair", "strands")
    r = make(neu, colors)
    r["info"]["colorFromPhoto"] = colors is not None
    z = np.load(d / "appearance.npz")
    arr = {k: z[k] for k in z.files if not any(k.startswith(f"{a}{n}_") for n in build.HAIR for a in ("", "neutral_", "observed_"))}
    for n in ("cap", "cards"):
        m = r[n]
        for var, x in (("neutral", m), ("observed", hair.to_neutral(m, neu, obs))):
            arr |= {f"{var}_{n}_v": x.v.astype(np.float32), f"{var}_{n}_n": x.n.astype(np.float32)}
        arr |= {f"{n}_uv": m.uv.astype(np.float32), f"{n}_tris": m.tris.astype(np.uint32)}
    np.savez_compressed(d / "appearance.npz", **arr)
    (d / "hair.png").write_bytes(build._png(r["atlas"]))
    info = common.read_json(d / "appearance.json") | {"hair": r["info"]}
    common.write_json(d / "appearance.json", info)
    if (d / "qa.json").is_file():
        qa = common.read_json(d / "qa.json")
        warn = [w for w in qa["warnings"] if w["code"] not in ("hair_template", "hair_color", "no_hair", "hair_cropped")]
        warn.append({"code": "hair_template", "message": "髮型是設計好的立體範本，不是照片中的真實髮型。"})
        if colors is None:
            warn.append({"code": "hair_color", "message": "專案裡沒有看得到頭髮的照片，髮色使用預設深棕色。"})
        common.write_json(d / "qa.json", qa | {"appearance": {**(qa.get("appearance") or {}), "hair": r["info"]}, "warnings": warn})
    common.report("hair", "write")
    build.publish(d)
    return r["info"]


if __name__ == "__main__":
    import argparse

    from workers.gnm import analyze, imageio

    common.utf8_stdout()
    ap = argparse.ArgumentParser(prog="workers.hair.dress")
    ap.add_argument("folder")
    ap.add_argument("--color", help="有頭髮的照片，只用來取髮色")
    a = ap.parse_args()
    ph = []
    if a.color:
        im, _ = imageio.load(pathlib.Path(a.color).read_bytes(), 0, None)
        q = analyze.analyze(im, None)
        if not q["faces"]:
            sys.exit("照片裡找不到人臉。")
        k = im.shape[1] / q["width"]
        ph = [(im, [v * k for v in q["faces"][q["selected"] or 0]["box"]])]
    print(json.dumps(run(a.folder, ph, bool(ph)), ensure_ascii=False, indent=1))
