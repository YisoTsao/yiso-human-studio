"""預設只輸出頭部：補畫的眉毛、鼻孔與唇縫，以及不含頭髮的匯出。"""
import numpy as np


def test_brow_fill_covers_both_sides_and_stays_on_brow():
    from workers.appearance import bake

    m = np.ones((bake.SIZE, bake.SIZE), bool)
    a, pick = bake.brows(np.zeros(m.sum(), np.float32), np.full(m.sum(), 0.5), m)
    a = a.reshape(m.shape)
    left, right = a[:, bake.SIZE // 2:].sum(), a[:, :bake.SIZE // 2].sum()
    assert min(left, right) > 500 and abs(left / right - 1) < 0.15
    y, x = np.nonzero(a > 0.2)
    assert y.min() > 620 and y.max() < 730 and x.max() < 1290 and x.min() > bake.SIZE - 1290
    assert not pick.any()


def test_nostril_lining_is_dark_and_face_is_not():
    from workers.appearance import bake

    c = bake.cavity()
    assert (c > 0.95).sum() > 50
    assert c[bake.group("forehead_region")].max() == 0 and c[bake.group("chin_region")].max() == 0


def test_head_only_export_has_no_hair(tmp_path):
    from workers.appearance import eyes
    from workers.gnm import export, model, verify

    v = np.asarray(model.head().template_vertex_positions, float)
    img = np.full((64, 64, 3), 150, np.uint8)
    import cv2

    png = lambda a: cv2.imencode(".png", a)[1].tobytes()
    look = {"meshes": {"neutral": {"lash": eyes.lashes(v)}},
            "images": {"basecolor.png": png(img), "eyes.png": png(img), "lash.png": png(eyes.lash_texture([0.2, 0.1, 0.1]))}}
    f = tmp_path / "neutral.glb"
    export.write_glb(f, v, {"variant": "neutral"}, look, "neutral")
    r = verify.check_glb(f, v, np.asarray(model.head().quads))
    assert r["passed"] and set(r["look"]["parts"]) == {"Eyelashes"}
