"""矩陣、頂點、UV 與回讀。只需 gnm_head.npz；參數為隨機合成，不計入模型驗收。"""
import io

import numpy as np
import pytest
from PIL import Image

from workers import common
from workers.common import JobError
from workers.gnm import imageio

needs_model = pytest.mark.skipif(not (common.MODELS / "v4_0/gnm_head.npz").exists(), reason="缺 gnm_head.npz")


def _jpeg(a, orientation=1, fmt="JPEG"):
    im, b = Image.fromarray(a), io.BytesIO()
    ex = Image.Exif()
    ex[274] = orientation
    im.save(b, fmt, exif=ex, **({"quality": 100, "subsampling": 0} if fmt == "JPEG" else {}))
    return b.getvalue()


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_orientation_crop_matrix_tracks_pixels(orientation, rotate):
    """T04：EXIF 旋轉、手動旋轉與裁切後，矩陣仍指向原始像素。"""
    a = np.zeros((120, 200, 3), np.uint8)
    a[50:58, 90:98] = 255
    out, M = imageio.load(_jpeg(a, orientation), rotate, [0.1, 0.1, 0.9, 0.9])
    ys, xs = np.where(out[..., 0] > 128)
    assert np.allclose(M @ [94, 54, 1], [xs.mean() + 0.5, ys.mean() + 0.5], atol=0.6)


def test_to_square_matrix():
    a = np.zeros((300, 200, 3), np.uint8)
    a[100:120, 50:70] = 255
    sq, S = imageio.to_square(a, 600)
    ys, xs = np.where(sq[..., 0] == 255)
    assert np.allclose(S @ [60, 110, 1], [xs.mean() + 0.5, ys.mean() + 0.5], atol=1)


@pytest.mark.parametrize("data,code", [(b"nope", "bad_format"), (b"\xff\xd8\xff\xe0" + b"0" * 99, "bad_format"),
                                       (b"0" * (imageio.MAX_BYTES + 1), "too_large")])
def test_bad_input(data, code):
    with pytest.raises(JobError) as e:
        imageio.load(data)
    assert e.value.code == code


def test_truncated_and_gif_rejected():
    a = np.random.default_rng(0).integers(0, 255, (100, 100, 3), np.uint8)
    for d in (_jpeg(a)[:2000], _jpeg(a, fmt="GIF")):
        with pytest.raises(JobError) as e:
            imageio.load(d)
        assert e.value.code == "bad_format"


@pytest.fixture(scope="session")
def result():
    from workers.gnm import model

    r, h = np.random.default_rng(1), model.head()
    rot = np.zeros((1, 4, 3), np.float32)
    rot[0, 0] = [np.pi, 0, 0]  # OpenCV 相機前的正臉
    rot[0, 1] = [0.1, 0.4, 0.05]
    return {"identity": r.normal(0, 0.7, h.identity_dim).astype(np.float32),
            "expression": r.normal(0, 0.5, (1, h.expression_dim)).astype(np.float32), "rotations": rot,
            "translation": np.array([[0.02, 0.3, 0.6]], np.float32), "world_to_camera": np.eye(4)[None]}


@needs_model
def test_neutral_and_observed_share_identity(result):
    """T02：同一臉型；去掉表情後就是中性版。"""
    from workers.gnm import model, pipeline

    g = pipeline.split(result)
    zero = np.zeros_like(result["expression"][0])
    assert np.allclose(model.head()(identity=result["identity"], expression=zero), g["neutral"], atol=1e-6)
    assert np.linalg.norm(g["expression_only"] - g["neutral"], axis=1).max() > 1e-3
    T = g["observed_to_camera"]
    assert np.isclose(np.linalg.det(T[:3, :3]), 1)  # 旋轉，沒有鏡像
    from workers.gnm import fit

    assert np.allclose(g["observed"] @ T[:3, :3].T + T[:3, 3], fit.posed_vertices(result, 0), atol=1e-6)


@needs_model
def test_glb_roundtrip(result, tmp_path):
    from workers.gnm import export, model, pipeline, verify

    g, q = pipeline.split(result), np.asarray(model.head().quads)
    for n in ("neutral", "observed"):
        export.write_glb(tmp_path / f"{n}.glb", g[n])
        r = verify.check_glb(tmp_path / f"{n}.glb", g[n], q)
        assert r["passed"], r
    assert not list(tmp_path.glob("*.tmp"))


@needs_model
def test_verify_catches_mirror_and_offset(result, tmp_path):
    from workers.gnm import export, model, pipeline, verify

    v, q = pipeline.split(result)["neutral"], np.asarray(model.head().quads)
    export.write_glb(tmp_path / "m.glb", v * [-1, 1, 1])
    assert not verify.check_glb(tmp_path / "m.glb", v, q)["passed"]
    assert not verify.check_glb(tmp_path / "m.glb", v * [-1, 1, 1], q)["notMirrored"]
    bad = v.copy()
    bad[123] += 1e-4
    export.write_glb(tmp_path / "b.glb", bad)
    assert not verify.check_glb(tmp_path / "b.glb", v, q)["passed"]


@needs_model
def test_obj_keeps_quads_and_vertex_order(result, tmp_path):
    from workers.gnm import export, model, pipeline

    v = pipeline.split(result)["neutral"]
    export.write_obj(tmp_path / "h.obj", v)
    L = (tmp_path / "h.obj").read_text().splitlines()
    got = np.array([l.split()[1:] for l in L if l.startswith("v ")], float)
    faces = [[int(c.split("/")[0]) - 1 for c in l.split()[1:]] for l in L if l.startswith("f ")]
    assert np.allclose(got, v, atol=1e-6)
    assert {tuple(f) for f in faces} == {tuple(f) for f in np.asarray(model.head().quads).tolist()}
    assert L[1] == "mtllib h.mtl" and (tmp_path / "h.mtl").exists()


@needs_model
def test_photo_projection_matches_canvas(result):
    """照片座標的內參與擬合畫布一致。"""
    from workers.gnm import fit, pipeline

    _, S = imageio.to_square(np.zeros((480, 384, 3), np.uint8), 1024)
    K = np.array([[1024, 0, 512], [0, 1024, 512], [0, 0, 1.0]])
    v = fit.posed_vertices(result, 0)
    a = fit.project(v, K, np.eye(4))[:, :2]
    b = fit.project(v, pipeline.photo_intrinsics(K, S), np.eye(4))[:, :2] @ S[:, :2].T + S[:, 2]
    assert np.allclose(a, b, atol=1e-3)
