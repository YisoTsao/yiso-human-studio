"""重建：一張主照片，加上同一人的其他角度。照片 → 擬合 → neutral.glb、observed.glb、overlay.png、preview.png、params.npz、camera.json、qa.json，以及 workers.appearance.build 的貼圖與頭髮。"""
from __future__ import annotations

import hashlib
import pathlib
import time

import cv2
import numpy as np

from workers import common
from workers.appearance import raster
from workers.common import JobError, report
from workers.gnm import analyze, export, fit, imageio, model

CANVAS = 1024
MAX_PHOTOS = 5      # 正面、左右 45°、左右側面
VIEW_LIMIT = 7.0    # 補充照的對位誤差（%）超過此值就不採用
CV_TO_GL = np.diag([1.0, -1.0, -1.0])  # 旋轉 180°，行列式 +1，不是鏡像


def split(res: dict, i: int = 0) -> dict:
    """同一組外型係數輸出兩版：零表情標準姿態，以及照片當下的表情與姿態。"""
    neutral = np.asarray(model.head()(identity=res["identity"]), np.float64)
    world = np.asarray(fit.posed_vertices(res, i), np.float64)
    w2c = np.asarray(res["world_to_camera"][i], np.float64)
    cam = world @ w2c[:3, :3].T + w2c[:3, 3]
    gl = cam @ CV_TO_GL.T
    t = neutral.mean(0) - gl.mean(0)  # 只移到原點附近方便檢視，朝向不動
    to_cam = np.eye(4)
    to_cam[:3, :3] = CV_TO_GL
    to_cam[:3, 3] = -CV_TO_GL @ t
    # 只留表情、去掉姿態，用來衡量表情本身造成的位移
    expr = np.asarray(model.head()(identity=res["identity"], expression=res["expression"][i]), np.float64)
    return {"neutral": neutral, "observed": gl + t, "observed_to_camera": to_cam, "expression_only": expr}


def shade(xyz: np.ndarray, K: np.ndarray, W: int, H: int):
    """xyz 為 OpenCV 相機座標。回傳 (灰模 RGB, 遮罩)。"""
    tris = model.triangulate(np.asarray(model.head().quads))
    hidden = np.isin(np.arange(len(xyz)), np.where(np.asarray(model.head().vertex_group("eye_exteriors")) > 0)[0])
    tris = tris[~hidden[tris].all(1)]  # 角膜透明，不擋虹膜
    n = model.vertex_normals(xyz, model.triangulate(np.asarray(model.head().quads)))
    p = xyz @ K.T
    xy = p[:, :2] / p[:, 2:3]
    tid, bary, _ = raster.raster(xy[tris], xyz[tris][..., 2], W, H)
    nn, m = raster.interp(n, tris, tid, bary)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
    light = np.array([-0.35, -0.5, -0.8]) / np.linalg.norm([-0.35, -0.5, -0.8])
    s = 0.22 + 0.68 * np.clip(nn @ light, 0, 1) + 0.12 * np.clip(-nn[:, 2], 0, 1)
    out = np.zeros((H, W, 3), np.uint8)
    out[m] = (np.clip(s, 0, 1) ** (1 / 1.4) * 235)[:, None]
    return out, m


def photo_intrinsics(K: np.ndarray, S: np.ndarray) -> np.ndarray:
    """畫布內參換回照片像素。"""
    inv = np.linalg.inv(np.vstack([S, [0, 0, 1]]))
    return inv @ K


def turntable(v: np.ndarray, size: int = 480) -> np.ndarray:
    """正面、左右 45°、左右側面、背面的正交灰模。"""
    c = (v.min(0) + v.max(0)) / 2
    views = []
    for deg in (0, 45, 90, -45, -90, 180):
        a = np.radians(deg)
        R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        x = (v - c) @ R.T @ CV_TO_GL.T
        D = 100.0  # 極遠相機近似正交
        f = size / 0.38 * D
        img, m = shade(x + [0, 0, D], np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]]), size, size)
        img[~m] = (27, 32, 39)
        views.append(img)
    return np.vstack([np.hstack(views[:3]), np.hstack(views[3:])])


def write_image(path, rgb: np.ndarray) -> None:
    ok, buf = cv2.imencode(pathlib.Path(path).suffix, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise JobError("write_failed", "圖片寫入失敗。", "檢查磁碟空間", True)
    export._atomic(path, buf.tobytes())


def mesh_checks(v: np.ndarray) -> dict:
    tris = model.triangulate(np.asarray(model.head().quads))
    p = v[tris]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    skin = np.unique(tris)
    n = model.vertex_normals(v, tris)
    return {"finite": bool(np.isfinite(v).all()), "indicesValid": bool(tris.min() >= 0 and tris.max() < len(v)),
            "unusedVertices": int(len(v) - len(skin)), "zeroAreaTriangles": int((area < 1e-14).sum()),
            "normalsUnit": bool(np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-3)),
            "signedVolumePositive": bool(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() > 0),
            "bounds": {"min": v.min(0).round(5).tolist(), "max": v.max(0).round(5).tolist()}}


def pick_face(img: np.ndarray, face: int | None) -> tuple[list[float], dict]:
    a = analyze.analyze(img, face)
    if not a["faceCount"]:
        raise JobError("no_face", "沒有找到清楚的人臉，請放大臉部或改用正面照。", "重新裁切、換照片")
    if a["selected"] is None:
        raise JobError("multiple_faces", f"偵測到 {a['faceCount']} 張臉，請先選擇要重建的主體。", "選擇人臉")
    return a["faces"][a["selected"]]["box"], a


def _prepare(data: bytes, face=None, rotate: int = 0, crop=None) -> dict:
    """解碼、找臉、放進正方形畫布。"""
    info = imageio.probe(data)
    img, M = imageio.load(data, rotate, crop)
    H, W = img.shape[:2]
    box, quality = pick_face(img, face)
    sq, S = imageio.to_square(img, CANVAS)
    cbox = np.array(box).reshape(2, 2) * [S[0, 0], S[1, 1]] + S[:, 2]
    focal_scale = 1.0
    if info["focal35"] and 10 <= info["focal35"] <= 300:  # 35 mm 等效以長邊 36 mm 換算
        focal_scale = info["focal35"] / 36 * max(info["width"], info["height"]) / max(W, H)
    return {"data": data, "info": info, "img": img, "M": M, "W": W, "H": H, "quality": quality, "sq": sq, "S": S, "box": cbox.ravel().tolist(), "focal": focal_scale}


def _small(img: np.ndarray, K: np.ndarray):
    """照片縮到長邊 1600，內參一起換算。"""
    H, W = img.shape[:2]
    s = min(1.0, 1600 / max(W, H))
    pw, ph = round(W * s), round(H * s)
    return (cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA) if s < 1 else img), np.diag([pw / W, ph / H, 1]) @ K


def reconstruct(data: bytes, out, *, mode: str = "refined", face: int | None = None,
                rotate: int = 0, crop: list[float] | None = None, extra: list[dict] = (), with_hair: bool = False) -> dict:
    """extra：同一人的其他照片，每筆含 data，選填 face、rotate、crop。臉型由所有照片共同決定，表情與姿態各自計算。"""
    out = pathlib.Path(out)
    report("quality", "analyze")
    shots, skipped = [_prepare(data, face, rotate, crop)], []
    for k, e in enumerate(list(extra)[:MAX_PHOTOS - 1]):
        try:
            shots.append({**_prepare(**e), "n": k + 2})
        except JobError as err:
            skipped.append((k + 2, err.message))
    run = lambda: fit.fit([x["sq"] for x in shots], mode=mode, face_boxes=[x["box"] for x in shots], focal_scale=[x["focal"] for x in shots])
    res = run()
    bad = [i for i in range(1, len(shots)) if fit.reprojection(res, i)["medianPct"] > VIEW_LIMIT]
    if bad:  # 對不上的照片（不同人、遮擋太多）會拖累臉型，去掉後重算
        skipped += [(shots[i]["n"], "臉型與主照片對不上") for i in bad]
        shots = [x for i, x in enumerate(shots) if i not in bad]
        res = run()
    a = shots[0]
    info, img, M, W, H, quality, S, focal_scale = (a[k] for k in ("info", "img", "M", "W", "H", "quality", "S", "focal"))

    report("export", "write_mesh")
    g = split(res)
    K = photo_intrinsics(res["K"][0], S)
    prov = {"sourceDigest": hashlib.sha256(data).hexdigest(), "mode": mode}
    export.write_glb(out / "neutral.glb", g["neutral"], {"variant": "neutral", **prov})
    export.write_glb(out / "observed.glb", g["observed"], {"variant": "observed", **prov})
    h = model.head()
    others, view_v, views = [], [], [{"photo": 1, **fit.reprojection(res, 0)}]
    for i, x in enumerate(shots[1:], 1):
        gi = split(res, i)
        im, Ki = _small(x["img"], photo_intrinsics(res["K"][i], x["S"]))
        write_image(out / f"photo_{i + 1}.jpg", im)
        others.append({"photo": f"photo_{i + 1}.jpg", "width": im.shape[1], "height": im.shape[0], "K": Ki.tolist(), "observedToCamera": gi["observed_to_camera"].tolist()})
        view_v.append(gi["observed"])
        views.append({"photo": x["n"], **fit.reprojection(res, i)})
    if others:
        common.write_json(out / "views.json", others)
    arrays = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(out / "params.npz", **arrays, neutral_vertices=g["neutral"], observed_vertices=g["observed"],
                        view_vertices=np.array(view_v).reshape(-1, h.num_vertices, 3),
                        observed_to_camera=g["observed_to_camera"], quads=np.asarray(h.quads, np.int32),
                        quad_uvs_udim=np.asarray(h.quad_uvs_udim), quad_udim_tiles=np.asarray(h.quad_udim_tiles),
                        source_to_photo=M, photo_to_canvas=S, source_size=[info["width"], info["height"]],
                        photo_size=[W, H], topology_id=model.topology_id(), model_version=common.MODEL_VERSION,
                        gnm_commit=common.GNM_COMMIT, schema_version=common.SCHEMA_VERSION)
    common.write_json(out / "camera.json", {"width": W, "height": H, "K": K.tolist(),
                                            "observedToCamera": g["observed_to_camera"].tolist(), "convention": "opencv"})
    inv = np.linalg.inv(np.vstack([S, [0, 0, 1]]))[:2]
    pred = fit.project(fit.posed_vertices(res, 0), res["K"][0], res["world_to_camera"][0])[res["landmark_index"], :2]
    to_photo = lambda q: (q @ inv[:, :2].T + inv[:, 2]).round(2).tolist()
    common.write_json(out / "landmarks.json", {"detected": to_photo(res["landmarks"][0]), "model": to_photo(pred),
                                               "weights": res["landmark_weights"][0].round(4).tolist()})
    cam = g["observed"] @ g["observed_to_camera"][:3, :3].T + g["observed_to_camera"][:3, 3]
    photo, Ks = _small(img, K)
    ph, pw = photo.shape[:2]
    clay, m = shade(cam, Ks, pw, ph)
    blend = photo.copy()
    blend[m] = (photo[m] * 0.35 + clay[m] * 0.65).astype(np.uint8)
    solid = photo.copy()
    solid[m] = clay[m]
    write_image(out / "photo.jpg", photo)
    write_image(out / "overlay.png", np.hstack([photo, blend, solid]))
    write_image(out / "preview.png", turntable(g["neutral"]))
    write_image(out / "thumb.jpg", turntable(g["neutral"], 240)[:240, 240:480])

    rp = fit.reprojection(res, 0)
    move = np.linalg.norm(g["expression_only"] - g["neutral"], axis=1) * 1000
    checks = {"neutral": mesh_checks(g["neutral"]), "observed": mesh_checks(g["observed"])}
    warnings = []
    if rp["medianPct"] > 5:
        warnings.append({"code": "reprojection_high", "message": "五官與照片對不上，請檢查疊圖或重新裁切。"})
    elif rp["medianPct"] > 3:
        warnings.append({"code": "reprojection_review", "message": "對位誤差略高，建議檢查疊圖。"})
    if focal_scale == 1.0:
        warnings.append({"code": "focal_assumed", "message": "照片沒有焦距資訊，使用預設視角，臉部前後深度可能有偏差。"})
    for n, why in skipped:
        warnings.append({"code": "photo_skipped", "message": f"第 {n} 張照片沒有採用：{why.rstrip('。')}。"})
    warnings.append({"code": "scale_estimated", "message": "照片沒有公制比例，尺寸為估算值。"})
    warnings.append({"code": "template_regions", "message": "後腦、耳後、口腔與眼球由模板補足；材質為灰模。"})
    ok = all(c["finite"] and c["indicesValid"] and c["normalsUnit"] and c["signedVolumePositive"] for c in checks.values())
    qa = {"schemaVersion": common.SCHEMA_VERSION, "status": "passed" if ok and rp["medianPct"] <= 5 else "review",
          "modelVersion": common.MODEL_VERSION, "gnmCommit": common.GNM_COMMIT, "topologyId": model.topology_id(), **prov,
          "vertices": h.num_vertices, "quads": len(h.quads), "triangles": 2 * len(h.quads), "scale": "estimated",
          "focalScale": round(focal_scale, 4), "reprojection": rp, "views": views,
          "expressionDisplacementMm": {"median": round(float(np.median(move)), 3), "max": round(float(move.max()), 3)},
          "photo": {k: quality[k] for k in ("faceCount", "angle", "pose", "checks", "metrics")},
          "geometry": checks, "warnings": warnings, "timings": res["timings"]}
    from workers.appearance import build

    t0 = time.time()
    try:
        qa["appearance"] = build.run(out, with_hair)
        turned = [v["yawDeg"] for v in views if abs(v["yawDeg"]) > 30]
        both = any(y > 0 for y in turned) and any(y < 0 for y in turned)
        warnings[-1]["message"] = ("口腔與後腦照片看不到，由模板推估。" if both else "後腦、耳後、口腔與沒拍到的那一側，由模板推估。" if turned
                                   else "後腦、耳後與口腔照片看不到，由模板推估；被頭髮蓋住的額頭、眉毛與鬢角以膚色和標準眉形補齊。加入左右側面照可以改善。")
        if not with_hair:
            pass
        elif not qa["appearance"]["hair"]:
            warnings.append({"code": "no_hair", "message": "照片中沒有找到足夠的頭髮，只輸出頭部與皮膚。"})
        elif qa["appearance"]["hair"]["bunMm"]:
            warnings.append({"code": "hair_cropped", "message": "頭髮被照片上緣切掉，髮髻的上半部是推估的形狀。改用頭頂完整的照片會更準。"})
    except JobError as e:  # 臉型已完成；外觀失敗時保留灰模並說明原因
        qa["appearance"] = None
        warnings.append({"code": "appearance_failed", "message": f"皮膚未完成，這個版本只有灰模。{e.message}"})
    qa["timings"]["appearance"] = round(time.time() - t0, 2)
    common.write_json(out / "qa.json", qa)
    return qa
