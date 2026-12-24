"""角色換臉：GLB 容器、部件判斷、色調、組裝與服務流程。角色為程式合成；臉部偵測與 mesh-2-hair 另以真實模型人工檢查。"""
import io
import json
import struct
import uuid
import zipfile

import numpy as np
import pytest
from PIL import Image

from tests.test_api import api, fake_dir  # noqa: F401
from tests.test_geometry import needs_model, result  # noqa: F401
from workers.character import glb, swap, tone
from workers.common import JobError


def png(color, size=8):
    b = io.BytesIO()
    Image.new("RGB", (size, size), color).save(b, "PNG")
    return b.getvalue()


def ball(center, r, n=24):
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(-np.pi / 2, np.pi / 2, n))
    d = np.stack([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)], -1).reshape(-1, 3)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    t = np.concatenate([np.stack([i, i + 1, i + n + 1], 1), np.stack([i, i + n + 1, i + n], 1)])
    uv = np.stack([a / (2 * np.pi), b / np.pi + 0.5], -1).reshape(-1, 2)
    return np.array(center) + d * r, d, uv, t


def character(scale=1.0, parts=("Body", "HeadMesh", "Hair", "HairTie"), color=(200, 150, 120)):
    shapes = {"Body": ([0, 1.1, 0], [0.2, 0.35, 0.12]), "HeadMesh": ([0, 1.62, 0.02], [0.08, 0.16, 0.1]), "Hair": ([0, 1.68, 0], [0.09, 0.12, 0.11]), "HairTie": ([0, 1.8, -0.05], [0.02, 0.01, 0.02])}
    b = glb.Builder()
    m = b.once("materials", {"name": "gear", "pbrMetallicRoughness": {"baseColorTexture": b.png(png(color)), "metallicFactor": 0}})
    for p in parts:
        c, r = shapes[p]
        v, n, uv, t = ball(np.array(c) * scale, np.array(r) * scale)
        b.mesh(p, v, n, uv, t, m)
    return glb.write(b.doc())


@pytest.mark.parametrize("name,role", [("HeadMesh", "head"), ("Wolf3D_Head", "head"), ("EyeLeft", "face"), ("Wolf3D_Teeth", "face"), ("Ponytail", "hair"), ("Wolf3D_Hair", "hair"), ("HairTie", "deco"),
                                       ("FaceShield", "keep"), ("Headphones", "keep"), ("Jacket", "keep"), ("頭部", "head"), ("頭髮", "hair"), ("眼睛", "face"), ("Head_Lamp_Light", "keep")])
def test_guess(name, role):
    assert swap.guess(name) == role


def test_merge_shares_texture_and_uses_file_names():
    one = [(n, character(parts=(n,))) for n in ("Body", "HeadMesh", "Hair")]
    for _, d in one:
        assert glb.read(d)
    d = glb.merge(one)
    assert [p.name for p in glb.parts(d)] == ["Body", "HeadMesh", "Hair"] and len(d.g["images"]) == len(d.g["materials"]) == 1


def test_skinned_part_is_read_in_world_pose():
    b = glb.Builder()
    v, n, uv, t = ball([0, 0, 0], 0.1)
    m = b.once("materials", {"name": "m"})
    i = b.mesh("Head", v, n, uv, t, m)
    bone = b.node({"name": "bone", "translation": [1, 2, 3], "scale": [2, 2, 2]})
    p = b.g["meshes"][0]["primitives"][0]["attributes"]
    p["JOINTS_0"] = b.accessor(np.zeros((len(v), 4), "u1"), "VEC4", 34962)
    p["WEIGHTS_0"] = b.accessor(np.tile(np.array([1, 0, 0, 0], "<f4"), (len(v), 1)), "VEC4", 34962)
    b.g["skins"].append({"joints": [bone]})
    b.g["nodes"][i]["skin"] = 0
    d = glb.merge([("x", glb.write(b.doc()))])
    q = glb.parts(d)[0]
    assert np.allclose(q.v, v * 2 + [1, 2, 3], atol=1e-5) and d.g["nodes"][q.joints[0]]["name"] == "bone"


def _broken(change):
    raw = character()
    n = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20:20 + n])
    change(g)
    js = json.dumps(g).encode()
    js += b" " * (-len(js) % 4)
    rest = raw[20 + n:]
    return struct.pack("<4sII", b"glTF", 2, 20 + len(js) + len(rest)) + struct.pack("<I4s", len(js), b"JSON") + js + rest


@pytest.mark.parametrize("data", [
    b"", b"glTF", b"PK\3\4" + b"0" * 60, character()[:-40],
    _broken(lambda g: g["bufferViews"][0].update(byteLength=10 ** 9)), _broken(lambda g: g["accessors"][0].update(count=10 ** 7)), _broken(lambda g: g["accessors"][0].update(bufferView=99)),
    _broken(lambda g: g["nodes"][0].update(children=[0])), _broken(lambda g: g.update(extensionsRequired=["KHR_draco_mesh_compression"])),
    _broken(lambda g: g["images"][0].update(uri="file:///etc/passwd") or g["images"][0].pop("bufferView")), _broken(lambda g: g["buffers"][0].update(uri="http://127.0.0.1/x"))])
def test_bad_files_give_clear_error(data):
    with pytest.raises(JobError) as e:
        glb.merge([("x", data)])
    assert e.value.code == "bad_glb"


def test_unsplit_model_rejected(tmp_path):
    with pytest.raises(JobError) as e:
        swap.imported([("x", character(parts=("Body",)))], tmp_path)
    assert e.value.code == "not_split"


def test_tone_bake_matches_formula_and_groups():
    d = glb.read(character(color=(200, 100, 50)))
    d.g["materials"][0]["extras"] = {"yhsGroup": "hair"}
    same = tone.bake(d, {"face": {"brightness": 0.5}})
    assert np.array_equal(same.texture(same.g["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]), d.texture(d.g["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]))
    t = {"hair": {"brightness": 0.2, "warmth": -0.3}, "all": {"saturation": -0.5, "contrast": 0.1}}
    r = tone.bake(d, t)
    got = r.texture(r.g["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"])[0, 0, :3]
    assert np.abs(got - tone.chain(np.array([200, 100, 50]) / 255, t, "hair") * 255).max() <= 1 and len(r.g["images"]) == 1
    a, b = np.array([.9, .72, .67]), np.array([.7, .5, .4])
    assert np.abs(tone.apply(a, tone.match(a, b, 1.0)) - b).max() < 0.06


@pytest.fixture(scope="session")
def skinned_result(fake_dir):  # noqa: F811
    """替測試用的頭加上最小外觀。"""
    from workers.appearance import eyes

    d = fake_dir / "result"
    head = np.load(d / "params.npz")
    arr = {}
    for var in ("neutral", "observed"):
        m = eyes.lashes(head[f"{var}_vertices"].astype(float))
        arr |= {f"{var}_lash_v": m.v, f"{var}_lash_n": m.n, "lash_uv": m.uv, "lash_tris": m.tris}
    np.savez(d / "appearance.npz", **arr)
    for n, c in (("basecolor.png", (225, 180, 165)), ("eyes.png", (90, 60, 40))):
        (d / n).write_bytes(png(c, 32))
    Image.new("RGBA", (32, 32), (20, 15, 10, 255)).save(d / "lash.png")
    old = (d / "qa.json").read_text()
    (d / "qa.json").write_text(json.dumps(json.loads(old) | {"appearance": {"coverage": 1, "hair": None}}))
    yield d
    (d / "qa.json").write_text(old)
    for n in ("appearance.npz", "basecolor.png", "eyes.png", "lash.png"):
        (d / n).unlink()


@needs_model
@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_assemble_any_unit(tmp_path, skinned_result, monkeypatch, scale):
    """公尺或公分的角色結果相同；原頭移除、其他部件一點不動、頭髮在皮膚外。"""
    from workers.gnm import analyze

    monkeypatch.setattr(analyze, "detect", lambda *_: [])
    i = swap.imported([("x", character(scale))], tmp_path)
    roles = {p["id"]: p["role"] for p in i["parts"]}
    r = swap.assemble(skinned_result, (tmp_path / "model.glb").read_bytes(), roles, {"hair": "original"}, tmp_path)
    assert r["align"]["method"] == "bounds" and [w["code"] for w in r["warnings"]] == ["align_estimated"] and r["check"]["passed"]
    src = {p.name: p for p in glb.parts(glb.read((tmp_path / "model.glb").read_bytes()))}
    out = {p.name: p for p in glb.parts(glb.read((tmp_path / "character.glb").read_bytes()))}
    assert "HeadMesh" not in out and np.allclose(out["Body"].v, src["Body"].v)
    skin = out["Head_Skin"].v / scale
    assert abs(skin[:, 1].max() - 1.78) < 0.01 and np.ptp(skin[:, 1]) < 0.45
    assert np.abs(out["Hair"].v - src["Hair"].v).max() / scale < 0.08
    with pytest.raises(JobError):
        swap.assemble(skinned_result, (tmp_path / "model.glb").read_bytes(), dict.fromkeys(roles, "keep"), {}, tmp_path)


@needs_model
def test_character_service_flow(api, skinned_result):  # noqa: F811
    pid = api.project()
    sid = api.source(pid)
    api.wait(api.fit(pid, sid).json()["jobId"])
    rid = api.get(pid)["activeRevision"]
    up = lambda files, **k: api.c.post(f"/v1/projects/{pid}/bodies", files=[("files", f) for f in files], data=k)
    good = [(f"../{n}.glb", character(parts=(n,))) for n in ("Body", "HeadMesh")]
    assert up(good).json()["code"] == "rights_required"
    assert up([("a.glb", b"nope")], rights="confirmed").status_code == 415
    assert api.wait(up([("a.glb", character(parts=("Body",)))], rights="confirmed").json()["jobId"])["error"]["code"] == "not_split"
    j = api.wait(up(good, rights="confirmed").json()["jobId"])
    assert j["state"] == "succeeded", j
    bid = j["outputRefs"]["bodyId"]
    assert not list(api.data.rglob("inc_*"))  # 上傳暫存已清
    b = api.get(pid)["bodies"][0]
    assert [p["name"] for p in b["info"]["parts"]] == ["Body", "HeadMesh"] and list(b["roles"].values()) == ["keep", "head"]
    head = next(k for k, v in b["roles"].items() if v == "head")
    make = lambda **o: api.c.post(f"/v1/bodies/{bid}/characters", json={"revisionId": rid, "options": {"hair": "none", **o}}, headers={"Idempotency-Key": uuid.uuid4().hex})
    assert api.c.patch(f"/v1/bodies/{bid}", json={"roles": {"99:0": "head"}}).status_code == 422
    api.c.patch(f"/v1/bodies/{bid}", json={"roles": {head: "keep"}})
    assert make().json()["code"] == "no_head_part"
    api.c.patch(f"/v1/bodies/{bid}", json={"roles": {head: "head"}})
    assert make(hair="head").json()["code"] == "no_own_hair" and make(scale=9).status_code == 422
    j = api.wait(make().json()["jobId"], t=90)
    assert j["state"] == "succeeded", j
    cid = j["outputRefs"]["characterId"]
    t = {"all": {"brightness": -0.2}, "face": {}, "hair": {}, "body": {}}
    assert api.c.patch(f"/v1/characters/{cid}", json={"tone": {"all": {"brightness": 3}}}).status_code == 422
    assert api.c.patch(f"/v1/characters/{cid}", json={"tone": t}).json()["tone"]["all"]["brightness"] == -0.2
    assert api.c.get(f"/v1/characters/{cid}/package.zip").status_code == 404
    j = api.wait(api.c.post(f"/v1/characters/{cid}/exports", headers={"Idempotency-Key": "e"}).json()["jobId"], t=60)
    assert j["state"] == "succeeded", j
    z = zipfile.ZipFile(io.BytesIO(api.c.get(f"/v1/characters/{cid}/package.zip").content))
    assert {"character.glb", "manifest.json", "licenses/NOTICE.txt"} <= set(z.namelist())
    d = glb.read(z.read("character.glb"))
    body = next(p for p in glb.parts(d) if p.name == "Body")
    assert d.texture(d.g["materials"][body.material]["pbrMetallicRoughness"]["baseColorTexture"])[0, 0, 0] < 180  # 原為 200
    new = api.c.post(f"/v1/projects/{pid}/duplicate").json()["projectId"]
    api.c.delete(f"/v1/projects/{pid}")
    q = api.get(new)
    assert q["characters"][0]["bodyId"] == q["bodies"][0]["id"] and api.c.get(f"/v1/characters/{q['characters'][0]['id']}/character.glb").status_code == 200
    api.c.delete(f"/v1/bodies/{q['bodies'][0]['id']}")
    assert api.c.get(f"/v1/characters/{q['characters'][0]['id']}/character.glb").status_code == 200  # 結果不依賴原模型


@needs_model
def test_rigged_character_keeps_skeleton(tmp_path, skinned_result, monkeypatch):
    """新的頭掛在原頭骨下，跟著骨架動；身體的骨架與權重保留。"""
    from workers.gnm import analyze

    monkeypatch.setattr(analyze, "detect", lambda *_: [])
    b = glb.Builder()
    m = b.once("materials", {"name": "gear", "pbrMetallicRoughness": {"baseColorTexture": b.png(png((200, 150, 120))), "metallicFactor": 0}})
    ids = []
    for c, r, n in (([0, 1.1, 0], [0.2, 0.35, 0.12], "Body"), ([0, 1.62, 0.02], [0.08, 0.16, 0.1], "Head")):
        v, nn, uv, t = ball(c, r)
        ids.append((b.mesh(n, v, nn, uv, t, m), len(v)))
    bones = [b.node({"name": "hips"}), b.node({"name": "head_bone", "translation": [0, 1.5, 0]})]
    b.g["nodes"][bones[1]].pop("parent", None)
    inv = np.stack([np.eye(4, dtype="<f4")] * 2)
    inv[1, 3, 1] = -1.5  # 欄優先
    b.g["skins"].append({"joints": bones, "inverseBindMatrices": b.accessor(inv.reshape(2, 16), "MAT4")})
    for k, (i, n) in enumerate(ids):
        a = b.g["meshes"][b.g["nodes"][i]["mesh"]]["primitives"][0]["attributes"]
        a["JOINTS_0"] = b.accessor(np.tile(np.array([k, 0, 0, 0], "u1"), (n, 1)), "VEC4", 34962)
        a["WEIGHTS_0"] = b.accessor(np.tile(np.array([1, 0, 0, 0], "<f4"), (n, 1)), "VEC4", 34962)
        b.g["nodes"][i]["skin"] = 0
    i = swap.imported([("x", glb.write(b.doc()))], tmp_path)
    assert i["rigged"]
    r = swap.assemble(skinned_result, (tmp_path / "model.glb").read_bytes(), {p["id"]: p["role"] for p in i["parts"]}, {"hair": "none"}, tmp_path)
    d = glb.read((tmp_path / "character.glb").read_bytes())
    N = d.g["nodes"]
    parent = next(n for n in N if any(N[c].get("name") == "Swapped_Head" for c in n.get("children", [])))
    assert r["rigged"] and parent["name"] == "head_bone" and len(d.g["skins"][0]["joints"]) == 2
    before = next(p for p in glb.parts(d) if p.name == "Head_Skin").v
    parent["translation"] = [0.1, 1.5, 0]
    after = next(p for p in glb.parts(d) if p.name == "Head_Skin").v
    assert np.allclose(after - before, [0.1, 0, 0], atol=1e-5)
