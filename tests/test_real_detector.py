"""真實輕量 GLR 偵測（非替身）。樣本為 Google GNM 附的合成人像。"""
import io

import numpy as np
import pytest
from PIL import Image

from workers import common
from workers.common import JobError
from workers.gnm import imageio

SAMPLES = [common.ROOT / f"vendor/GNM/gnm/prediction/fitter/sample_data/single_image/image_0{i}.jpg" for i in range(1, 5)]
pytestmark = pytest.mark.skipif(not ((common.MODELS / "prediction/v4_0/landmarks/head/edge_xxs/model.tflite").exists() and SAMPLES[0].exists()), reason="缺權重或樣本")


@pytest.fixture(scope="module")
def lm():
    from workers.gnm import fit

    return fit._lm_model("edge_xxs")


def run(lm, a, face=None):
    from workers.gnm import analyze

    return analyze.analyze(np.ascontiguousarray(a), face, lm)


@pytest.mark.parametrize("i", range(4))
def test_single_face(lm, i):
    r = run(lm, imageio.load(SAMPLES[i].read_bytes())[0])
    assert r["faceCount"] == 1 and r["selected"] == 0 and r["angle"] == "front"
    assert next(c for c in r["checks"] if c["id"] == "size")["status"] == "ok"  # 臉完整在畫面內


def test_no_face(lm):
    r = np.random.default_rng(0)
    for a in (np.full((500, 400, 3), 128, np.uint8), r.integers(0, 255, (500, 400, 3), np.uint8)):
        assert run(lm, a)["faceCount"] == 0
    from workers.gnm import pipeline

    with pytest.raises(JobError) as e:
        pipeline.pick_face(np.full((500, 400, 3), 128, np.uint8), None)
    assert e.value.code == "no_face"


def test_two_faces_need_choice(lm):
    a = np.hstack([np.asarray(Image.open(SAMPLES[i]).convert("RGB")) for i in (0, 1)])
    r = run(lm, a)
    assert r["faceCount"] == 2 and r["selected"] is None
    for i in (0, 1):
        assert run(lm, a, i)["selected"] == i


def test_exif_rotated_landmarks_match_original(lm):
    """T04：手機直拍（EXIF 6）裁切後，特徵點經反矩陣回到原始像素，與未旋轉照片一致。"""
    im = Image.open(SAMPLES[0]).convert("RGB")
    ex, b = Image.Exif(), io.BytesIO()
    ex[274] = 6
    im.rotate(90, expand=True).save(b, "JPEG", exif=ex, quality=97)  # 儲存像素逆時針轉 90°
    a, M = imageio.load(b.getvalue(), 0, [0.02, 0.02, 0.98, 1.0])
    got = np.array(run(lm, a)["landmarks"])
    raw = (got - M[:, 2]) @ np.linalg.inv(M[:, :2]).T
    want = np.array(run(lm, np.asarray(im))["landmarks"])
    stored = np.stack([want[:, 1], im.width - want[:, 0]], 1)
    assert np.median(np.linalg.norm(raw - stored, axis=1)) < 1.5
