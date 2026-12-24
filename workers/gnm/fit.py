"""GNM v4 真實擬合：GLR 特徵點 → GMR 初值 → JAX Fitter 細化。

依官方 fit_gnm_to_image.py 的處理順序，但逐模型載入再釋放（降低記憶體尖峰），
並輸出參數、相機與網格，而不只是疊圖。
"""
from __future__ import annotations

import dataclasses
import gc
import time

import numpy as np

from workers import common
from workers.common import JobError, report
from workers.gnm import imageio, model


def _threads():
    """LiteRT 預設只用單執行緒；用滿效能核心，結果不變。"""
    import os

    from gnm.prediction.predictors.backends import tflite

    return tflite.TFLiteOptions(num_threads=int(os.environ.get("YHS_THREADS", max(1, (os.cpu_count() or 2) // 2))))


def _lm_model(preset: str):
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import landmarks
    from gnm.shape import gnm_numpy as g

    return landmarks.LandmarkModel.from_remote(
        version=g.GNMMajorVersion.V4, variant=g.GNMVariant.HEAD, preset=catalog.LandmarkModelPreset(preset),
        backend_options=_threads())


class _Boxes:
    """以使用者選定的主體範圍做初始框，再由特徵點迭代收緊。"""

    def __init__(self, lm, face_boxes):
        from gnm.prediction.predictors.detectors import iterative_detector

        self.det = iterative_detector.IterativeDetector(model=lm)
        self.lm, self.face_boxes = lm, face_boxes

    def predict_from_images(self, images):
        from gnm.prediction.predictors.detectors import detector

        out = []
        for img, fb in zip(images, self.face_boxes):
            if fb is None:
                out.append(self.det.predict_from_image(img))
                continue
            x0, y0, x1, y1 = fb
            box = detector.BoundingBox(top_left=(float(x0), float(y0)), size=(float(x1 - x0), float(y1 - y0)), confidence=1.0)
            for _ in range(3):
                p = self.lm.predict_from_rois([img], [self.lm.roi_from_box(box)], refinement_steps=0)
                c = p.image_coordinates[0]
                lo, hi = c.min(0), c.max(0)
                box = detector.BoundingBox(top_left=tuple(map(float, lo)), size=tuple(map(float, hi - lo)), confidence=1.0)
            out.append([box])
        return out


def fit(images: list[np.ndarray], *, mode: str = "refined", landmark_preset: str = "vit_large",
        face_boxes: list | None = None, holdout: int | None = None, focal_scale: float | list[float] = 1.0) -> dict:
    """images：同尺寸正方形 RGB。回傳純 numpy 結果。"""
    import jax.numpy as jnp
    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter import collection as cm, first_order_fitter, forward, parameters as pm
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import box, gmr as gmrp, image_io, intrinsics, landmark_weights, landmarks as lmp, pnp_initializer
    from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
    from gnm.prediction.fitter import loggers
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr
    from gnm.shape import gnm_jax, gnm_numpy as g

    timings: dict[str, float] = {}
    n = len(images)
    single = n == 1
    scen = scenario.Scenario.SINGLE_PERSON_IMAGE if single else scenario.Scenario.SINGLE_PERSON_IMAGES
    gnm_np = gnm_loader.load_gnm_from_remote(g.GNM, version=g.GNMMajorVersion.V4, variant=g.GNMVariant.HEAD)
    gnm_j = gnm_jax.GNM.from_gnm(gnm_np)
    ip = image_io.ImageProcessor.from_image(images[0]) if single else image_io.ImageProcessor.from_images(images)
    builder = collection_builder.CollectionBuilder.from_scenario(scen, gnm_np=gnm_np, image_processor=ip)

    t = time.time()
    report("landmarks", "load_glr")
    lm = _lm_model(landmark_preset)
    c, p = builder.processors[0].process(cm.Collection(), pm.FittingParameters())
    report("landmarks", "detect_face")
    boxes_proc = box.IndependentImageBoxProcessor(detector=_Boxes(lm, face_boxes or [None] * n))
    c, p = boxes_proc.process(c, p)
    if not bool(np.asarray(c.boxes.mask).all()):
        raise JobError("no_face", "沒有找到清楚的人臉，請放大臉部或改用正面照。", "重新裁切、換照片")
    c, p = lmp.DenseLandmarksProcessor(model=lm, refinement_steps=0).process(c, p)
    lm_index = np.asarray(lm.decoder.metadata.landmark_indices, np.int32)
    del lm, boxes_proc
    gc.collect()
    timings["landmarks"] = time.time() - t

    for proc in builder.processors[1:]:
        c, p = proc.process(c, p)
    c, p = landmark_weights.OutOfFrameWeightsProcessor().process(c, p)
    scales = np.broadcast_to(np.asarray(focal_scale, np.float32), (n,))
    c, p = intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=float(scales[0])).process(c, p)
    if np.ptp(scales) > 1e-6:  # 每張照片的鏡頭不同：第一張設定的焦距依比例換成各自的
        fl = p.camera.focal_length
        axes = [k for k, m in enumerate(fl.value.shape[:-1]) if m == n]
        if len(axes) != 1:
            raise RuntimeError(f"焦距參數形狀不符：{fl.value.shape}")
        ratio = (scales / scales[0]).reshape([n if k == axes[0] else 1 for k in range(fl.value.ndim)])
        p = dataclasses.replace(p, camera=dataclasses.replace(p.camera, focal_length=fl.update(fl.value * jnp.asarray(ratio))))

    t = time.time()
    report("initial_mesh", "load_gmr")
    gm = gmr.GMRModel.from_remote(version=g.GNMMajorVersion.V4, variant=g.GNMVariant.HEAD,
                                  preset=catalog.GMRModelPreset.VIT_LARGE, signature="inference_with_camera_to_image",
                                  backend_options=_threads())
    c, p = gmrp.GMRProcessor(model=gm, gnm_np=gnm_np).process(c, p)
    del gm
    gc.collect()
    c, p = pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np).process(c, p)
    timings["gmr"] = time.time() - t

    class Progress(loggers.Logger):
        total, offset, last = 1, 0, 0.0

        def on_step_end(self, stage_index, step_index, params, loss, loss_dict, metrics=None):
            now = time.time()
            if now - self.last > 0.5:
                self.last = now
                report("refine", "optimizing", min(1.0, step_index / self.total))

    def run(c, p, steps, **over):
        stage = presets.presets_for_scenario(scen)[0]
        stage = dataclasses.replace(stage, num_steps=steps, learning_rate=presets.warmup_cosine_schedule(steps),
                                    overrides={**stage.overrides, **over})
        log = Progress()
        log.total = steps
        f = first_order_fitter.FirstOrderFitter(
            stages=(stage,), losses=face_losses.build_face_loss(gnm_np=gnm_np), logger=log,
            forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(
                gnm_jnp=gnm_j, parameters=parameters, collection=collection))
        return f.process(c, p)

    t = time.time()
    steps = 2000 if mode == "refined" else 300
    report("refine", "optimizing", 0.0)
    if holdout is not None and n > 1:
        w = np.array(c.landmarks.weights)
        w[:, holdout] = 0  # 驗證照不參與外型擬合
        c_fit = c.replace(landmarks=c.landmarks.replace(weights=jnp.asarray(w)))
        _, p = run(c_fit, p, steps)
        report("refine", "holdout_pose")
        _, p = run(c, p, 400, **{"gnm.identity.optimize": False, "gnm.expression.optimize": False})
    else:
        _, p = run(c, p, steps)
    timings["fitter"] = time.time() - t

    P = p.gnm.broadcast_to((1, n, 1))
    cam = p.camera.broadcast_to((1, n, 1))
    res = {
        "identity": np.asarray(P.identity.value)[0, 0, 0],
        "expression": np.asarray(P.expression.value)[0, :, 0],
        "rotations": np.asarray(P.rotations.value)[0, :, 0],
        "translation": np.asarray(P.translation.value)[0, :, 0],
        "K": np.asarray(cam.intrinsic_matrix)[0, :, 0],
        "world_to_camera": np.asarray(cam.world_to_camera_matrix)[0, :, 0],
        "landmarks": np.asarray(c.landmarks.points)[0, :, 0],
        "landmark_weights": np.asarray(c.landmarks.weights)[0, :, 0],
        "landmark_index": lm_index,
        "boxes": np.asarray(c.boxes.xyxy)[0, :, 0],
    }
    res["timings"] = {k: round(v, 2) for k, v in timings.items()}
    return res


def posed_vertices(res: dict, i: int) -> np.ndarray:
    return np.asarray(model.head()(identity=res["identity"], expression=res["expression"][i],
                                   rotations=res["rotations"][i], translation=res["translation"][i]))


def project(v: np.ndarray, K: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    """OpenCV 相機；回傳 (x, y, 深度)。"""
    c = v @ w2c[:3, :3].T + w2c[:3, 3]
    z = c[:, 2]
    uv = c @ K.T
    return np.stack([uv[:, 0] / z, uv[:, 1] / z, z], 1)


def reprojection(res: dict, i: int) -> dict:
    """正面以眼間距正規化；側面改用臉框高度，兩者分開報告。"""
    xy = project(posed_vertices(res, i), res["K"][i], res["world_to_camera"][i])
    pred = xy[res["landmark_index"], :2]
    w = res["landmark_weights"][i]
    vis = w > np.percentile(w, 40)  # 模型自評較確定的一半以上作為穩定點
    err = np.linalg.norm(pred - res["landmarks"][i], axis=1)[vis]
    h = model.head()
    ecenter = [xy[np.asarray(h.vertex_group(s)) > 0, :2].mean(0) for s in ("left_eye", "right_eye")]
    iod = float(np.linalg.norm(ecenter[0] - ecenter[1]))
    box_h = float(np.ptp(res["landmarks"][i][:, 1]))
    yaw = yaw_deg(res, i)
    frontal = abs(yaw) < 30
    norm = iod if frontal else box_h
    return {"yawDeg": round(yaw, 1), "metric": "interocular" if frontal else "faceBoxHeight",
            "medianPx": round(float(np.median(err)), 3), "medianPct": round(100 * float(np.median(err)) / norm, 3),
            "p95Pct": round(100 * float(np.percentile(err, 95)) / norm, 3), "points": int(vis.sum())}


def head_rotation(res: dict, i: int) -> np.ndarray:
    import cv2

    R = np.eye(3)
    for j in (0, 1):  # 頸、頭
        R = R @ cv2.Rodrigues(np.asarray(res["rotations"][i][j], np.float64))[0]
    return res["world_to_camera"][i][:3, :3] @ R


def yaw_deg(res: dict, i: int) -> float:
    """正值＝臉朝向角色自己的左側（畫面右側）。"""
    f = head_rotation(res, i) @ np.array([0, 0, 1.0])
    return float(np.degrees(np.arctan2(f[0], -f[2])))
