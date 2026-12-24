"""頭髮、眼睛與帶貼圖輸出的不變條件。用合成照片與合成遮罩，不評估像不像。"""
import numpy as np
import pytest

from tests.test_geometry import needs_model, result  # noqa: F401


def test_surface_nets_closed_and_outward():
    from workers.appearance import hair

    g = np.stack(np.meshgrid(*[np.arange(24)] * 3, indexing="ij"), -1) - 11.5
    v, q = hair.surface_nets(8 - np.linalg.norm(g, axis=-1))
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    p = v[t] - 11.5
    vol = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6
    assert abs(vol / (4 / 3 * np.pi * 512) - 1) < 0.05  # 正值＝朝外
    e = np.sort(np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
    assert (np.unique(e, axis=0, return_counts=True)[1] == 2).all()


@pytest.fixture(scope="module")
def look(result):  # noqa: F811
    import os

    from workers.appearance import build, eyes, hair
    from workers.gnm import pipeline

    g = pipeline.split(result)
    cam = {"width": 800, "height": 800, "K": [[900, 0, 340], [0, 900, 0], [0, 0, 1]], "observedToCamera": g["observed_to_camera"]}
    C = hair.Camera(cam, 800, 800)
    q = C.px(g["observed"])
    cam["K"][0][2] += 400 - (q[:, 0].min() + q[:, 0].max()) / 2
    cam["K"][1][2] += 420 - (q[:, 1].min() + q[:, 1].max()) / 2
    C = hair.Camera(cam, 800, 800)
    q = C.px(g["observed"])
    top, w = q[:, 1].min(), 0.5 * np.ptp(q[:, 0])
    yy, xx = np.mgrid[0:800, 0:800]
    alpha = (np.hypot((xx - 400) / w, (yy - top - 0.5 * w) / (0.62 * w)) < 1) & (yy < top + 0.45 * w)
    photo = np.full((800, 800, 3), (180, 140, 120), np.uint8)
    photo[alpha] = (70, 45, 30)
    alpha = alpha.astype(np.float32)
    os.environ["YHS_GROOM"] = "off"  # 不依賴 bun，結果固定；mesh-2-hair 另有測試
    try:
        hr = hair.build([hair.View(photo, C, alpha, photo.astype(np.float32) / 255)], g["observed"])
    finally:
        del os.environ["YHS_GROOM"]
    assert hr is not None
    imgs = {"basecolor.png": np.full((64, 64, 3), 150, np.uint8), "eyes.png": np.full((32, 64, 3), 99, np.uint8), "lash.png": eyes.lash_texture([0.2, 0.1, 0.1]), "hair.png": hr["atlas"]}
    meshes = {"observed": {**{k: hr[k] for k in ("cap", "front", "cards")}, "lash": eyes.lashes(g["observed"])}}
    meshes["neutral"] = {**{k: hair.to_neutral(hr[k], g["observed"], g["neutral"]) for k in ("cap", "front", "cards")}, "lash": eyes.lashes(g["neutral"])}
    return g, hr, {"images": {k: build._png(v) for k, v in imgs.items()}, "meshes": meshes}


@needs_model
def test_hair_sits_on_scalp_with_photo_color(look):
    from scipy.spatial import cKDTree

    g, hr, lk = look
    for var in ("neutral", "observed"):
        cap = lk["meshes"][var]["cap"]
        d = cKDTree(g[var]).query(cap.v)[0]
        assert d.max() < 0.06 and np.median(d) < 0.03
        assert cap.v[:, 1].max() > g[var][:, 1].max()  # 蓋過頭頂
        assert cap.v[:, 2].min() < g[var][:, 2].min() + 0.02  # 後腦也有
    assert np.abs(np.array(hr["info"]["color"]) - [70, 45, 30]).max() <= 2
    a = hr["atlas"]
    assert set(np.unique(a[..., 3] > 90)) == {False, True}


@needs_model
def test_textured_glb_verified_and_head_unchanged(look, tmp_path):
    from workers.gnm import export, model, verify

    g, _, lk = look
    quads = np.asarray(model.head().quads)
    for var in ("neutral", "observed"):
        export.write_glb(tmp_path / "a.glb", g[var], None, lk, var)
        r = verify.check_glb(tmp_path / "a.glb", g[var], quads)
        assert r["passed"] and set(r["look"]["parts"]) == {"Hair_Cap", "Hair_Front", "Hair_Cards", "Eyelashes"}
    # 繞序相反（Cycles 全黑、引擎剔除背面）必須被擋下
    bad = {**lk, "meshes": {"neutral": {**lk["meshes"]["neutral"]}}}
    m = bad["meshes"]["neutral"]["cards"]
    bad["meshes"]["neutral"]["cards"] = type(m)(m.v, m.n, m.uv, m.tris[:, ::-1])
    export.write_glb(tmp_path / "b.glb", g["neutral"], None, bad, "neutral")
    assert not verify.check_glb(tmp_path / "b.glb", g["neutral"], quads)["passed"]
    export.write_obj(tmp_path / "a.obj", g["neutral"], lk)
    assert verify.check_obj(tmp_path / "a.obj", g["neutral"], quads)["passed"]
    assert "map_Kd textures/basecolor.png" in (tmp_path / "a.mtl").read_text()


@needs_model
def test_no_hair_returns_none(look):
    from workers.appearance import hair

    g = look[0]
    cam = {"width": 400, "height": 400, "K": [[450, 0, 200], [0, 450, 200], [0, 0, 1]], "observedToCamera": g["observed_to_camera"]}
    assert hair.build([hair.View(np.full((400, 400, 3), 128, np.uint8), hair.Camera(cam, 400, 400), np.zeros((400, 400), np.float32), np.zeros((400, 400, 3), np.float32))], g["observed"]) is None


@needs_model
def test_face_stays_clear_of_hair_volume(look):
    """臉上不能長出厚塊：照片中明確是皮膚的地方，底層與髮絲都不得擋在前面。"""
    from workers.gnm import model

    g, hr, _ = look
    h = model.head()
    nose = g["observed"][np.asarray(h.vertex_group("nose_region")) > 0]
    lo, hi = nose.min(0), nose.max(0)
    for k in ("cap", "cards"):
        v = hr[k].v
        assert not ((v[:, 0] > lo[0]) & (v[:, 0] < hi[0]) & (v[:, 1] > lo[1]) & (v[:, 1] < hi[1]) & (v[:, 2] > lo[2])).any()


def test_moved_camera_projects_same_pixels():
    from workers.appearance import hair

    cam = {"width": 400, "height": 300, "K": [[500, 0, 210], [0, 500, 140], [0, 0, 1]], "observedToCamera": [[1, 0, 0, 0.01], [0, -1, 0, 0.2], [0, 0, -1, 1.1], [0, 0, 0, 1]]}
    a = 0.6
    R, t = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]), np.array([0.02, -0.01, 0.03])
    x = np.random.default_rng(0).uniform(-0.1, 0.1, (50, 3))
    C = hair.Camera(cam, 400, 300)
    M = C.moved(R, t)
    assert np.allclose(M.px(x), C.px(x @ R.T + t)) and np.allclose(M.depth(x), C.depth(x @ R.T + t))
    assert np.allclose(M.lift(M.px(x), M.depth(x)), x)


def test_mend_fills_enclosed_hair_but_not_background():
    from workers.appearance import segment

    photo = np.full((400, 400, 3), 210, np.uint8)
    photo[60:260, 80:320] = (40, 30, 25)  # 頭髮
    photo[140:180, 180:220] = 210         # 髮間透出的背景
    p = np.zeros((400, 400, 6), np.float32)
    p[..., segment.BACKGROUND] = 1
    p[60:260, 80:320] = 0
    p[60:260, 80:320, segment.HAIR] = 0.9
    for y, x in ((90, 120), (140, 180)):  # 第一塊是漏判的暗髮，第二塊真的是背景
        p[y:y + 40, x:x + 40] = 0
        p[y:y + 40, x:x + 40, segment.BACKGROUND] = 1
    head = np.zeros((400, 400), bool)
    head[100:300, 120:280] = True
    q = segment.mend(photo, p, head, 20)[..., segment.HAIR]
    assert q[110, 140] > 0.8 and q[160, 200] < 0.1 and q[20, 20] < 0.1


@needs_model
def test_groom_strands_follow_volume(look):
    """mesh-2-hair 串接：髮絲座標必須回到原本的公尺座標系。"""
    import shutil

    from scipy.spatial import cKDTree
    from workers import common
    from workers.appearance import hair
    from workers.gnm import model

    if not shutil.which("bun") or not (common.ROOT / "vendor/mesh-2-hair/node_modules/three/package.json").is_file():
        pytest.skip("未安裝 bun 或 mesh-2-hair")
    g, hr, _ = look
    cap = hr["cap"]
    tex = np.full((256, 512, 4), (70, 45, 30, 255), np.uint8)
    s = hair.groom(cap.v, np.clip(cap.uv, 0, 1), cap.tris, tex, g["observed"], model.triangulate(np.asarray(model.head().quads)), False)
    assert s is not None and len(s) > 2000
    d = cKDTree(cap.v).query(s.reshape(-1, 3))[0]
    assert np.median(d) < 0.01 and np.percentile(d, 99) < 0.04
