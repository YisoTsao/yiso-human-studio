"""照片的完整外觀：皮膚、眼睛、睫毛、頭髮。有多張照片時（views.json），第一張為主。fit 工作的最後一步，也可單獨重跑。

python -m workers.appearance.build 重建資料夾
輸出 basecolor.png、eyes.png、lash.png、hair.png、appearance.npz、appearance.json，並改寫 neutral.glb、observed.glb、preview.png、thumb.jpg。
"""
from __future__ import annotations

import json
import pathlib
import sys

import cv2
import numpy as np

from workers import common
from workers.appearance import bake, eyes, hair, raster, render, segment
from workers.gnm import export, model, pipeline

FILES = ("basecolor.png", "eyes.png", "lash.png", "hair.png")
HAIR = ("cap", "front", "cards")
VERSION = 2


def _png(img: np.ndarray) -> bytes:
    code = cv2.COLOR_RGBA2BGRA if img.shape[2] == 4 else cv2.COLOR_RGB2BGR
    ok, b = cv2.imencode(".png", cv2.cvtColor(img, code), [cv2.IMWRITE_PNG_COMPRESSION, 7])
    if not ok:
        raise common.JobError("write_failed", "貼圖寫入失敗。", "檢查磁碟空間", True)
    return b.tobytes()


def load(folder) -> dict | None:
    """讀回外觀；沒有外觀的舊版本回傳 None。"""
    d = pathlib.Path(folder)
    if not (d / "appearance.npz").is_file():
        return None
    z = np.load(d / "appearance.npz")
    look = {"images": {n: (d / n).read_bytes() for n in FILES if (d / n).is_file()}, "meshes": {}}
    for var in ("neutral", "observed"):
        look["meshes"][var] = {n: hair.Mesh(*(z[f"{var}_{n}_{k}"] if k in "vn" else z[f"{n}_{k}"] for k in ("v", "n", "uv", "tris")))
                               for n in HAIR + ("lash",) if f"{n}_uv" in z}
    return look


def items(vertices, look, var):
    """給 render 用的繪製清單。"""
    def dec(b):
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
        return cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA if im.shape[2] == 4 else cv2.COLOR_BGR2RGBA)

    tex = {n: dec(b) for n, b in look["images"].items()}
    n = model.vertex_normals(np.asarray(vertices, float), model.triangulate(np.asarray(model.head().quads))).astype(float)
    out = []
    for p in export.parts():
        if p.material == "cornea":
            continue
        uv = export.look_uv(p)
        t = tex[export.TEXTURES[p.material]] if p.material in export.TEXTURES else render.solid(export.MATERIALS[p.material][0])
        out.append((vertices[p.source], n[p.source], uv, p.tris.astype(int), t, 0.0))
    for k, m in look["meshes"][var].items():
        out.append((m.v, m.n, m.uv, m.tris.astype(int), tex["lash.png" if k == "lash" else "hair.png"], export.CUTOFF))
    return out


def _read(path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def look_at(photo, cam, obs) -> dict:
    """單張照片的分割：頭髮透明度、髮色、皮膚機率、髮飾。"""
    H, W = photo.shape[:2]
    C = hair.Camera(cam, W, H)
    q = C.px(obs)
    cm = C.K[0, 0] / C.depth(obs).mean() * 0.01
    prob = segment.classes(photo, (q.min(0) + q.max(0)) / 2, cm * 24)
    tris = model.triangulate(np.asarray(model.head().quads))
    skull = tris[(obs[tris][..., 1] > obs[bake.group("chin_region")][:, 1].min()).all(1)]  # 只看下巴以上，肩頸的深色衣服才不會被當成頭髮
    prob = segment.mend(photo, prob, raster.raster(q[skull], C.depth(obs)[skull], W, H)[0] >= 0, cm)
    alpha, fg = segment.hair_matte(photo, prob, cm)

    # 下巴以下、不相連的小碎塊多半是衣領或背景
    y_chin = q[bake.group("chin_region")][:, 1].max()
    cnt, lab, st, _ = cv2.connectedComponentsWithStats((alpha > 0.1).astype(np.uint8), connectivity=8)
    drop = (st[:, cv2.CC_STAT_AREA] < 0.6 * cm * cm) & (st[:, cv2.CC_STAT_TOP] > y_chin)
    drop[0] = False
    alpha[drop[lab]] = 0
    skin_p = np.clip((prob[..., segment.FACE] + prob[..., segment.BODY]) / 0.86, 0, 1)
    # 落在頸部與鎖骨的單根髮絲，分割模型看不到；以黑帽運算找出細暗線，只在身體皮膚上排除
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    r = max(1, round(0.12 * cm))
    line = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(np.float32)
    stray = np.clip((line - 7) / 10, 0, 1) * np.clip(prob[..., segment.BODY] / 0.86, 0, 1)
    # 髮飾：模型標為「其他」且貼著頭髮的部分，跟著髮層一起投影
    acc = np.clip(prob[..., segment.OTHER] / 0.8, 0, 1) * (cv2.dilate((alpha > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, round(cm))) > 0)
    return {"camera": C, "alpha": alpha, "fg": fg, "skin_p": skin_p, "block": np.maximum(alpha, stray.astype(np.float32)), "extra": acc.astype(np.float32)}


def run(folder, with_hair: bool = False) -> dict:
    """預設只做臉與皮膚，頭髮留給獨立的步驟；with_hair=True 才由照片推估髮型（實驗中）。"""
    d = pathlib.Path(folder)
    p = np.load(d / "params.npz")
    cam, photo = common.read_json(d / "camera.json"), _read(d / "photo.jpg")
    obs, neu = p["observed_vertices"].astype(float), p["neutral_vertices"].astype(float)
    H, W = photo.shape[:2]
    more = common.read_json(d / "views.json") if (d / "views.json").is_file() else []

    common.report("appearance", "segment")
    a = look_at(photo, cam, obs)
    C, q = a["camera"], a["camera"].px(obs)
    skins, sights = [bake.project(photo, cam, obs, a["block"], a["skin_p"])], [hair.View(photo, C, a["alpha"], a["fg"], a["extra"])]
    skull = hair._scalp_template() > 0.9
    used = 1
    for k, x in enumerate(more):
        f = d / x["photo"]
        if not f.is_file():
            continue
        im, ob = _read(f), p["view_vertices"][k].astype(float)
        try:
            y = look_at(im, x, ob)
            skins.append(bake.project(im, x, ob, y["block"], y["skin_p"]))
        except common.JobError:  # 這張看不到足夠皮膚
            continue
        # 換到主照片的座標：頭骨對齊頭骨，表情與轉頭的差異不影響頭髮
        R, t = hair.rigid(obs[skull], ob[skull])
        sights.append(hair.View(im, y["camera"].moved(R, t), y["alpha"], y["fg"], y["extra"]))
        used += 1

    common.report("appearance", "skin")
    b = bake.finish(bake.fuse(skins), obs, True)
    tris = model.triangulate(np.asarray(model.head().quads))
    _, _, zb = raster.raster(q[tris] * 2, C.depth(obs)[tris], W * 2, H * 2)
    def seen(x):
        i = np.clip((C.px(x) * 2).astype(int), 0, [W * 2 - 1, H * 2 - 1])
        return C.depth(x) < zb[i[:, 1], i[:, 0]] + 0.0035  # 角膜在前方約 2–3 mm
    part = next(x for x in export.parts() if x.material == "skin")
    t = part.source[part.tris.astype(int)]
    tid, bary, _ = raster.raster(q[t], C.depth(obs)[t], W, H)
    uv, on = raster.interp(part.uv.astype(float), part.tris.astype(int), tid, bary)
    under = photo.copy()
    under[on] = bake.sample(b["texture"], uv * bake.SIZE - 0.5, cv2.INTER_LINEAR)
    sights[0].skin = under  # 主照片視角下，模型貼好圖的皮膚
    imgs = {"basecolor.png": b["texture"], "eyes.png": eyes.texture(photo, cam, obs, seen)}

    hr = None
    if with_hair:
        common.report("appearance", "hair")
        hr = hair.build(sights, obs)
    main = np.array(hr["info"]["color"]) / 255 if hr else np.array([0.12, 0.09, 0.08])
    imgs["lash.png"] = eyes.lash_texture(main)
    arr, meshes = {}, {"neutral": {"lash": eyes.lashes(neu)}, "observed": {"lash": eyes.lashes(obs)}}
    if hr:
        imgs["hair.png"] = hr["atlas"]
        for n in HAIR:
            if n not in hr:
                continue
            meshes["observed"][n] = hr[n]
            meshes["neutral"][n] = hair.to_neutral(hr[n], obs, neu)
    for var, ms in meshes.items():
        for n, m in ms.items():
            arr |= {f"{var}_{n}_v": m.v.astype(np.float32), f"{var}_{n}_n": m.n.astype(np.float32), f"{n}_uv": m.uv.astype(np.float32), f"{n}_tris": m.tris.astype(np.uint32)}
    if not hr:
        (d / "hair.png").unlink(missing_ok=True)
    for n, im in imgs.items():
        export._atomic(d / n, _png(im))
    np.savez_compressed(d / "appearance.npz", **arr)
    info = {"version": VERSION, "photos": used, "coverage": b["coverage"], "regions": b["regions"], "lightRatio": b["lightRatio"], "hair": hr and hr["info"], "hairRequested": with_hair,
            "segmenter": "mediapipe selfie_multiclass_256x256"}
    common.write_json(d / "appearance.json", info)

    publish(d)
    return info


def publish(d: pathlib.Path) -> None:
    """依資料夾裡的外觀檔重寫 GLB 與預覽圖。照片副本已刪除時不做比對圖。"""
    p = np.load(d / "params.npz")
    obs, neu = p["observed_vertices"].astype(float), p["neutral_vertices"].astype(float)
    look = load(d)
    for var, v in (("neutral", neu), ("observed", obs)):
        export.write_glb(d / f"{var}.glb", v, {"variant": var, "appearance": VERSION}, look, var)
    it = items(neu, look, "neutral")
    top = max(float(neu[:, 1].max()), *(float(m.v[:, 1].max()) for m in look["meshes"]["neutral"].values()))
    lo = float(neu[:, 1].min())
    kw = {"center": (0, (top + lo) / 2, 0.0), "span": max(0.38, (top - lo) * 1.06)}
    pipeline.write_image(d / "preview.png", np.vstack([np.hstack([render.orbit(it, y, 480, **kw) for y in r]) for r in ((0, 45, 90), (-45, -90, 180))]))
    pipeline.write_image(d / "thumb.jpg", render.orbit(it, 30, 240, **kw))
    if not (d / "photo.jpg").is_file():
        return
    photo = _read(d / "photo.jpg")
    H, W = photo.shape[:2]
    C = hair.Camera(common.read_json(d / "camera.json"), W, H)
    k = min(1.0, 900 / max(W, H))
    w, h = round(W * k), round(H * k)
    r, m = render.render(items(obs, look, "observed"), lambda v: (C.px(v) * k, C.depth(v)), w, h, flat=True)
    pipeline.write_image(d / "match.png", np.hstack([cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA), r]))


if __name__ == "__main__":
    common.utf8_stdout()
    print(json.dumps(run(sys.argv[1], "--hair" in sys.argv), ensure_ascii=False, indent=1))
