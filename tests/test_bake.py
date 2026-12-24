"""貼圖投影的不變條件。以合成參數與灰色照片測試，不評估寫實程度。"""
import numpy as np
import pytest

from workers.common import JobError
from tests.test_geometry import needs_model, result  # noqa: F401


@needs_model
def test_back_of_head_is_never_photo(result):  # noqa: F811
    """T07 的前提：看不到的區域必須標為模板，不能拉伸正面影像。"""
    from workers.appearance import bake
    from workers.gnm import pipeline, model

    g = pipeline.split(result)
    cam = {"width": 800, "height": 800, "K": [[900, 0, 340], [0, 900, -180], [0, 0, 1]], "observedToCamera": g["observed_to_camera"]}
    photo = np.full((800, 800, 3), (170, 130, 110), np.uint8)
    r = bake.bake(photo, cam, g["observed"])
    with pytest.raises(JobError):  # 臉不在畫面內要明確失敗
        bake.bake(photo, {**cam, "K": [[900, 0, 9000], [0, 900, 400], [0, 0, 1]]}, g["observed"])
    assert 0 < r["coverage"] < 0.5 and r["regions"]["耳"] == 0
    tris, tid, _ = bake.uv_map()
    back = (np.asarray(model.head().template_vertex_positions)[:, 2] < 0)[tris].all(1)
    m = tid >= 0
    assert (r["source"][m][back[tid[m]]] == bake.TEMPLATE).all()
    assert set(np.unique(r["source"])) == {0, bake.PHOTO, bake.TEMPLATE}
    # 均勻照片投影後仍是均勻底色，沒有憑空產生色差
    px = r["texture"][r["source"] == bake.PHOTO].astype(int)
    assert np.abs(px - [170, 130, 110]).max() <= 3


@needs_model
def test_fuse_matches_colour_and_adds_coverage(result):  # noqa: F811
    """第二張照片偏亮且偏黃：融合後色調仍以主照片為準，覆蓋範圍不得變小。"""
    from workers.appearance import bake
    from workers.gnm import pipeline

    g = pipeline.split(result)
    a = np.radians(50)
    c = g["observed"].mean(0)
    R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    side = g["observed_to_camera"].copy()
    side[:3, :3] = g["observed_to_camera"][:3, :3] @ R
    side[:3, 3] = g["observed_to_camera"][:3, :3] @ (c - R @ c) + g["observed_to_camera"][:3, 3]
    K = [[900, 0, 340], [0, 900, -180], [0, 0, 1]]
    one = bake.project(np.full((800, 800, 3), (170, 130, 110), np.uint8), {"width": 800, "height": 800, "K": K, "observedToCamera": g["observed_to_camera"]}, g["observed"])
    two = bake.project(np.full((800, 800, 3), (200, 160, 120), np.uint8), {"width": 800, "height": 800, "K": K, "observedToCamera": side}, g["observed"])
    r1, r2 = bake.finish(one, g["observed"], False), bake.finish(bake.fuse([one, two]), g["observed"], False)
    assert r2["coverage"] > r1["coverage"] + 0.02
    px = r2["texture"][r2["source"] == bake.PHOTO].astype(int)
    assert np.abs(np.median(px, 0) - [170, 130, 110]).max() <= 3 and np.percentile(np.abs(px - [170, 130, 110]), 99) <= 8
