"""獨立髮型：設計的髮束要貼合頭部、避開臉與耳朵；加上頭髮不可改動頭部。"""
import shutil

import numpy as np
import pytest

from tests.test_geometry import needs_model
from workers import common

pytestmark = needs_model


@pytest.fixture(scope="module")
def skull():
    from workers.gnm import model
    from workers.hair import style

    return style.Skull(np.asarray(model.head().template_vertex_positions, float))


def test_locks_stay_outside_skin_and_off_the_face(skull):
    from scipy.spatial import cKDTree

    from workers.hair import style

    L = style.updo(skull)
    assert np.isfinite(L.path).all() and set(L.kind) == set(range(5))
    d, i = cKDTree(skull._sv).query(L.path.reshape(-1, 3))
    depth = ((L.path.reshape(-1, 3) - skull._sv[i]) * skull._sn[i]).sum(1)
    assert (depth[d < 0.02] < -0.003).mean() < 0.01
    nose = skull.v[style._sel("nose_region")]  # 上半部是眉間，空氣瀏海會垂到那裡
    mouth = np.concatenate([skull.v[style._sel("upper_lip_region")], nose[nose[:, 1] < nose[:, 1].mean()]])
    assert cKDTree(L.path.reshape(-1, 3)).query(mouth)[0].min() > 0.01


def test_style_scales_with_head(skull):
    from workers.hair import style

    big = style.Skull(skull.v * 1.1)
    a, b = style.updo(skull).path, style.updo(big).path
    assert np.abs(np.ptp(b.reshape(-1, 3), 0) / np.ptp(a.reshape(-1, 3), 0) - 1.1).max() < 0.05


def test_palette_reads_hair_color_and_rejects_bald(monkeypatch):
    from workers.appearance import segment
    from workers.hair import dress

    im = np.full((400, 400, 3), 200, np.uint8)
    im[40:200, 100:300] = (90, 60, 50)
    prob = np.zeros((400, 400, 6), np.float32)
    prob[40:200, 100:300, segment.HAIR] = 1
    monkeypatch.setattr(segment, "classes", lambda *a: prob)
    c, amount = dress.palette(im, (120, 100, 280, 300))
    assert np.abs(c * 255 - [90, 60, 50]).max() < 2 and amount > 0.3
    prob[:] = 0
    with pytest.raises(common.JobError):
        dress.palette(im, (120, 100, 280, 300))


@pytest.mark.skipif(not shutil.which("bun") or not (common.ROOT / "vendor/mesh-2-hair/node_modules/three/package.json").is_file(), reason="未安裝 mesh-2-hair")
def test_hair_is_a_separate_part(skull, tmp_path):
    import cv2

    from workers.appearance import eyes
    from workers.gnm import export, model, verify
    from workers.hair import dress

    r = dress.make(skull.v)
    assert r["info"]["cards"] > 4000 and r["info"]["groom"] == "mesh-2-hair"
    png = lambda a: cv2.imencode(".png", a)[1].tobytes()
    g = np.full((64, 64, 3), 150, np.uint8)
    look = {"meshes": {"neutral": {"lash": eyes.lashes(skull.v), "cap": r["cap"], "cards": r["cards"]}},
            "images": {"basecolor.png": png(g), "eyes.png": png(g), "lash.png": png(eyes.lash_texture([0.2, 0.1, 0.1])), "hair.png": png(r["atlas"])}}
    q = np.asarray(model.head().quads)
    for only, want in ((None, {"Hair_Cap", "Hair_Cards", "Eyelashes"}), ("head", {"Eyelashes"})):
        f = tmp_path / f"{only}.glb"
        export.write_glb(f, skull.v, None, look, "neutral", only)
        c = verify.check_glb(f, skull.v, q)
        assert c["passed"] and set(c["look"]["parts"]) == want
    f = tmp_path / "hair.glb"
    export.write_glb(f, skull.v, None, look, "neutral", "hair")
    c = verify.check_look(f, True)
    assert c["passed"] and set(c["parts"]) == {"Hair_Cap", "Hair_Cards"}
