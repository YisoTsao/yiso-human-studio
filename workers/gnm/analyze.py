"""照片品質檢查：人臉數、清晰度、曝光、遮擋、尺寸與角度。使用本機輕量 GLR。"""
from __future__ import annotations

import cv2
import numpy as np

from workers.gnm import fit, model

FACE_CONF = 0.985  # 實測：真臉約 0.99 以上，雜訊與空白圖低於 0.81


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def detect(lm, img: np.ndarray) -> list[dict]:
    from gnm.prediction.predictors.detectors import detector, sliding_window_detector

    s = min(1.0, 640 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    cands = sliding_window_detector.SlidingWindowDetector(
        model=lm, top_k=10, roi_size_ratios=(0.4, 0.65, 1.0), overlap=0.45, nms_threshold=0.5, min_confidence=0.9).predict_from_image(small)
    faces: list[dict] = []
    for b in cands:
        p = None
        for _ in range(3):
            p = lm.predict_from_rois([small], [lm.roi_from_box(b)], refinement_steps=0)
            c = p.image_coordinates[0]
            lo, hi = c.min(0), c.max(0)
            if (hi - lo).min() < 12:
                break
            b = detector.BoundingBox(top_left=tuple(map(float, lo)), size=tuple(map(float, hi - lo)), confidence=1.0)
        conf = float(1 / (1 + p.normalized_sigmas[0].mean()))
        box = [float(v) / s for v in (*b.top_left, b.top_left[0] + b.size[0], b.top_left[1] + b.size[1])]
        if conf < FACE_CONF or any(_iou(box, f["box"]) > 0.3 for f in faces):
            continue
        faces.append({"box": box, "confidence": round(conf, 4),
                      "landmarks": p.image_coordinates[0] / s, "sigmas": p.normalized_sigmas[0].mean(-1)})
    return sorted(faces, key=lambda f: -(f["box"][2] - f["box"][0]))


def pose(lmk: np.ndarray, index: np.ndarray, wh) -> dict:
    t = np.asarray(model.head().template_vertex_positions, np.float64)[index]
    f = float(max(wh))
    K = np.array([[f, 0, wh[0] / 2], [0, f, wh[1] / 2], [0, 0, 1]])
    ok, r, _ = cv2.solvePnP(t, lmk.astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    fwd = cv2.Rodrigues(r)[0] @ np.array([0, 0, 1.0])
    up = cv2.Rodrigues(r)[0] @ np.array([0, 1.0, 0])
    return {"yaw": round(float(np.degrees(np.arctan2(fwd[0], -fwd[2]))), 1),
            "pitch": round(float(np.degrees(np.arcsin(np.clip(-fwd[1], -1, 1)))), 1),
            "roll": round(float(np.degrees(np.arctan2(up[0], -up[1]))), 1)}


def angle_label(yaw: float) -> str:
    a = abs(yaw)
    if a < 22:
        return "front"
    side = "left" if yaw > 0 else "right"  # 角色左臉轉向鏡頭右側
    side = "right" if side == "left" else "left"  # 臉朝畫面右側時，鏡頭看到的是角色的右臉
    return f"{side}{'45' if a < 65 else '90'}"


def analyze(img: np.ndarray, face_index: int | None = None, lm=None) -> dict:
    lm = lm or fit._lm_model("edge_xxs")
    H, W = img.shape[:2]
    faces = detect(lm, img)
    out: dict = {"width": W, "height": H, "faceCount": len(faces),
                 "faces": [{"box": [round(v, 1) for v in f["box"]], "confidence": f["confidence"]} for f in faces],
                 "selected": None, "checks": [], "angle": None, "landmarks": []}

    def check(cid, status, title, detail, box=None):
        out["checks"].append({"id": cid, "status": status, "title": title, "detail": detail, "box": box})

    if not faces:
        check("face", "error", "找不到人臉", "沒有找到清楚的人臉，請放大臉部或改用正面照。")
        return out
    if face_index is None and len(faces) > 1:
        check("face", "error", "有多張人臉", f"偵測到 {len(faces)} 張臉，請先點選要重建的主體。")
        return out
    i = face_index or 0
    if not 0 <= i < len(faces):
        i = 0
    f = faces[i]
    out["selected"] = i
    idx = np.asarray(lm.decoder.metadata.landmark_indices)
    L = f["landmarks"]
    x0, y0, x1, y1 = f["box"]
    cx0, cy0, cx1, cy1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    crop = img[cy0:cy1, cx0:cx1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    k = 256 / max(gray.shape)
    g256 = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    sharp = float(cv2.Laplacian(g256, cv2.CV_64F).var())
    out["metrics"] = m = {"sharpness": round(sharp, 1), "faceHeightPx": round(y1 - y0), "faceHeightRatio": round((y1 - y0) / H, 3)}
    if sharp < 25:
        check("sharpness", "warn", "清晰度不足", "臉部偏模糊，毛孔與眼瞼細節會不足。", f["box"])
    else:
        check("sharpness", "ok", "清晰度", "影像清晰，細節充足。")

    hull = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull((L - [cx0, cy0]).astype(np.int32)), 1)
    lum = gray[hull > 0].astype(float)
    m["meanLuma"], m["clipHigh"], m["clipLow"] = round(lum.mean(), 1), round(float((lum > 250).mean()), 4), round(float((lum < 12).mean()), 4)
    side = np.asarray(model.head().template_vertex_positions)[idx][:, 0]
    xs = np.clip(L[:, 0].astype(int) - cx0, 0, gray.shape[1] - 1)
    ys = np.clip(L[:, 1].astype(int) - cy0, 0, gray.shape[0] - 1)
    blur = cv2.GaussianBlur(gray, (0, 0), max(1, gray.shape[1] / 40))[ys, xs].astype(float)
    ratio = blur[side > 0.02].mean() / max(1, blur[side < -0.02].mean())
    m["sideLightRatio"] = round(float(ratio), 2)
    if lum.mean() < 55:
        check("exposure", "warn", "曝光不足", "臉部偏暗，建議增加正面柔光。", f["box"])
    elif lum.mean() > 215 or m["clipHigh"] > 0.05:
        check("exposure", "warn", "曝光過度", "臉部有過曝區，膚色細節會遺失。", f["box"])
    elif not 0.55 < ratio < 1.8:
        check("exposure", "warn", "左右光線不均", "臉部兩側明暗差距大，去光後可能殘留陰影。", f["box"])
    else:
        check("exposure", "ok", "曝光", "曝光適中，無明顯過暗或過曝。")

    # 特徵點含頸部；是否出框只看下巴以上
    T = np.asarray(model.head().template_vertex_positions)
    chin = T[np.asarray(model.head().vertex_group("chin_region")) > 0][:, 1].min()
    face = L[T[idx][:, 1] >= chin]
    pad = min(face[:, 0].min(), face[:, 1].min(), W - face[:, 0].max(), H - face[:, 1].max())
    if y1 - y0 < 220:
        check("size", "warn", "臉部太小", f"臉部高度只有 {round(y1 - y0)} px，建議至少 220 px。", f["box"])
    elif pad < -0.04 * (y1 - y0):
        check("size", "warn", "臉部超出畫面", "臉部有一部分被裁掉，超出範圍會改用模板。", f["box"])
    else:
        check("size", "ok", "臉部位置", "臉部位置與比例合適。")

    ps = pose(L, idx, (W, H))
    out["pose"], out["angle"] = ps, angle_label(ps["yaw"])
    # 遮擋：只看應該朝向鏡頭的點；不確定度明顯偏高的區塊視為遮擋
    regions = {"眉眼": ("left_orbital_region", "right_orbital_region", "left_brow_region", "right_brow_region"),
               "鼻部": ("nose_region",), "嘴部": ("upper_lip_region", "lower_lip_region"), "下巴": ("chin_region",)}
    sig, h = f["sigmas"], model.head()
    med = np.median(sig)
    hidden = []
    for name, gs in regions.items():
        sel = np.any([np.asarray(h.vertex_group(v))[idx] > 0 for v in gs], 0)
        if abs(ps["yaw"]) > 25:
            sel &= (side > 0) == (ps["yaw"] < 0)
        if sel.sum() > 3 and np.median(sig[sel]) > max(2.2 * med, 0.012):
            hidden.append(name)
    if hidden:
        check("occlusion", "warn", "可能有遮擋", "、".join(hidden) + "的特徵點不確定，請確認沒有被頭髮、手或眼鏡擋住。", f["box"])
    else:
        check("occlusion", "ok", "遮擋", "五官未見明顯遮擋。")
    if abs(ps["pitch"]) > 25:
        check("pitch", "warn", "俯仰角過大", "建議鏡頭與眼睛等高。", f["box"])
    out["landmarks"] = [[round(float(a), 1), round(float(b), 1)] for a, b in L]
    return out
