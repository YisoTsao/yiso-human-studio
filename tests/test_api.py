"""服務流程。擬合使用測試替身（tests/fake_worker.py），匯出為真實程式。"""
import io
import json
import pathlib
import sys
import time
import uuid
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tests.test_geometry import needs_model, result  # noqa: F401
from workers import common

pytestmark = needs_model
HERE = pathlib.Path(__file__).parent


def photo(seed=0, size=(320, 400)):
    b = io.BytesIO()
    a = np.random.default_rng(seed).integers(0, 255, (size[1] // 8, size[0] // 8, 3), np.uint8)
    ex = Image.Exif()
    ex.get_ifd(0x8825)[1] = "N"  # 位置資訊
    Image.fromarray(a).resize(size).save(b, "JPEG", exif=ex)
    return b.getvalue()


@pytest.fixture(scope="session")
def fake_dir(tmp_path_factory, result):  # noqa: F811
    from workers.gnm import export, model, pipeline, verify

    d = tmp_path_factory.mktemp("fake")
    r = d / "result"
    r.mkdir()
    g, h = pipeline.split(result), model.head()
    for n in ("neutral", "observed"):
        export.write_glb(r / f"{n}.glb", g[n])
    np.savez(r / "params.npz", neutral_vertices=g["neutral"], observed_vertices=g["observed"], quads=np.asarray(h.quads), topology_id=model.topology_id())
    for n, m in (("overlay.png", "RGB"), ("photo.jpg", "RGB"), ("preview.png", "RGB"), ("thumb.jpg", "RGB")):
        Image.new(m, (8, 8)).save(r / n)
    for n in ("camera.json", "landmarks.json"):
        (r / n).write_text("{}")
    (r / "qa.json").write_text(json.dumps({
        "schemaVersion": 1, "status": "passed", "modelVersion": common.MODEL_VERSION, "gnmCommit": common.GNM_COMMIT, "topologyId": model.topology_id(),
        "vertices": h.num_vertices, "quads": len(h.quads), "triangles": 2 * len(h.quads), "scale": "estimated", "focalScale": 1, "mode": "fast",
        "reprojection": {"medianPct": 1}, "timings": {}, "warnings": [{"code": "scale_estimated", "message": "估算"}],
        "geometry": {n: pipeline.mesh_checks(g[n]) for n in ("neutral", "observed")}}))
    (r / "readback.json").write_text(json.dumps(verify.verify(r)))
    return d


class Api:
    def __init__(self, data, start=True):
        from services.api.app import create_app

        self.data = data
        self.app = create_app(data, "tok", [sys.executable, str(HERE / "fake_worker.py")])
        self.c = TestClient(self.app, base_url="http://127.0.0.1:8765", headers={"Authorization": "Bearer tok"})

    def wait(self, jid, *states, t=30):
        states = states or ("succeeded", "failed", "cancelled", "interrupted")
        for _ in range(t * 20):
            j = self.c.get(f"/v1/jobs/{jid}").json()
            if j["state"] in states:
                return j
            time.sleep(0.05)
        raise AssertionError(j)

    def project(self, **k):
        return self.c.post("/v1/projects", json={"name": "Iris", **k}).json()["projectId"]

    def source(self, pid, seed=0):
        r = self.c.post(f"/v1/projects/{pid}/sources", files={"file": ("私人.jpg", photo(seed))}, data={"rights": "confirmed"})
        assert r.status_code == 201, r.text
        self.wait(r.json()["analysisJobId"])
        return r.json()["sourceId"]

    def fit(self, pid, sid, base=None, key=None, **k):
        return self.c.post(f"/v1/projects/{pid}/jobs", headers={"Idempotency-Key": key or uuid.uuid4().hex},
                           json={"type": "fit_head", "baseRevision": base, "sourceIds": [sid], "options": {"mode": "fast"}, **k})

    def get(self, pid):
        return self.c.get(f"/v1/projects/{pid}").json()


@pytest.fixture
def api(tmp_path, fake_dir, monkeypatch):
    monkeypatch.setenv("FAKE_DIR", str(fake_dir))
    monkeypatch.setenv("PYTHONPATH", str(common.ROOT))
    (fake_dir / "mode").write_text("ok")
    (fake_dir / "hold").unlink(missing_ok=True)
    a = Api(tmp_path / "data")
    a.fake = fake_dir
    with a.c:
        yield a


def test_security(api):
    c = api.c
    assert c.get("/v1/projects", headers={"Authorization": "x"}).status_code == 401
    assert c.get("/v1/projects", headers={"Host": "evil.com"}).status_code == 403
    assert c.get("/v1/projects", headers={"Origin": "http://evil.com"}).status_code == 403
    assert c.post("/v1/session", json={"token": "bad"}).status_code == 401
    r = c.post("/v1/session", json={"token": "tok"})
    assert "HttpOnly" in r.headers["set-cookie"] and "samesite=strict" in r.headers["set-cookie"].lower()
    assert c.get("/v1/projects", headers={"Authorization": ""}).status_code == 200
    assert c.get("/v1/artifacts/..%2f..%2fstudio.db").status_code == 404


def test_full_flow_and_private_data_not_exported(api):
    pid = api.project()
    sid = api.source(pid)
    j = api.wait(api.fit(pid, sid).json()["jobId"])
    assert j["state"] == "succeeded", j
    p = api.get(pid)
    rid = p["activeRevision"]
    assert p["revisions"][0]["status"] == "committed" and p["thumbId"]
    chk = api.c.get(f"/v1/revisions/{rid}/checks").json()
    assert not chk["blocked"]
    body = {"formats": ["glb", "obj"], "variants": ["neutral", "observed"]}
    r = api.c.post(f"/v1/revisions/{rid}/exports", json=body, headers={"Idempotency-Key": "e1"})
    assert r.status_code == 422 and r.json()["warnings"] == ["scale_estimated"]
    r = api.c.post(f"/v1/revisions/{rid}/exports", json={**body, "warningsAccepted": ["scale_estimated"]}, headers={"Idempotency-Key": "e2"})
    j = api.wait(r.json()["jobId"])
    assert j["state"] == "succeeded", j
    r = api.c.get(f"/v1/artifacts/{j['outputRefs']['artifactId']}")
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert set(z.namelist()) == {"model/neutral.glb", "model/observed.glb", "model/neutral.obj", "model/neutral.mtl", "model/observed.obj", "model/observed.mtl",
                                 "qa.json", "manifest.json", "preview.png", "licenses/GNM-LICENSE.txt", "licenses/NOTICE.txt"}
    m = json.loads(z.read("manifest.json"))
    assert any("OBJ" in n for n in m["notes"])  # T11：明示靜態限制
    assert b"sourceDigest" not in z.read("qa.json")
    part = api.c.get(f"/v1/artifacts/{j['outputRefs']['artifactId']}", headers={"Range": "bytes=0-3"})
    assert part.status_code == 206 and part.content == r.content[:4]


@pytest.mark.parametrize("mode,code", [("noface", "no_face"), ("multi", "multiple_faces")])
def test_bad_faces_never_create_job(api, mode, code):
    """T03。"""
    (api.fake / "mode").write_text(mode)
    pid = api.project()
    sid = api.source(pid)
    r = api.fit(pid, sid)
    assert r.status_code == 422 and r.json()["code"] == code
    assert not [j for j in api.get(pid)["jobs"] if j["type"] == "fit_head"]
    if mode == "multi":
        api.c.patch(f"/v1/sources/{sid}", json={"face": 1})
        for _ in range(200):
            if api.get(pid)["sources"][0]["analysis"]:
                break
            time.sleep(0.05)
        assert api.fit(pid, sid).status_code == 202


def test_upload_limits(api):
    pid = api.project()
    up = lambda d, rights="confirmed": api.c.post(f"/v1/projects/{pid}/sources", files={"file": ("a.jpg", d)}, data={"rights": rights})
    assert up(b"x" * (25 * 1024 * 1024 + 1)).status_code == 413
    assert up(b"x" * (27 * 1024 * 1024)).status_code == 413
    assert up(b"GIF89a").status_code == 415
    assert up(photo(), "").status_code == 422
    assert up(photo()).status_code == 201
    assert up(photo()).status_code == 409
    assert not list(api.data.glob("projects/*/sources/*/*.tmp"))


def test_previews_drop_exif(api):
    pid = api.project()
    sid = api.source(pid)
    for n in ("full", "thumb"):
        im = Image.open(io.BytesIO(api.c.get(f"/v1/sources/{sid}/{n}").content))
        assert not dict(im.getexif())


def test_idempotency(api):
    pid = api.project()
    sid = api.source(pid)
    a, b = api.fit(pid, sid, key="k"), api.fit(pid, sid, key="k")
    assert a.json() == b.json()
    assert api.fit(pid, sid, base="other", key="k").json()["code"] == "idempotency_conflict"


def test_cancel_leaves_nothing(api):
    """T05：取消不提交半成品。"""
    pid = api.project()
    sid = api.source(pid)
    (api.fake / "mode").write_text("slow")
    jid = api.fit(pid, sid).json()["jobId"]
    api.wait(jid, "running")
    time.sleep(0.5)
    api.c.post(f"/v1/jobs/{jid}/cancel")
    assert api.wait(jid)["state"] == "cancelled"
    p = api.get(pid)
    assert p["activeRevision"] is None and not p["revisions"]
    time.sleep(0.2)
    assert not list(api.data.glob("projects/*/tmp/*"))


@pytest.mark.parametrize("mode,code", [("crash", "worker_crashed"), ("oom", "out_of_memory"), ("error", "no_face")])
def test_failures_keep_previous(api, mode, code):
    pid = api.project()
    sid = api.source(pid)
    api.wait(api.fit(pid, sid).json()["jobId"])
    base = api.get(pid)["activeRevision"]
    (api.fake / "mode").write_text(mode)
    j = api.wait(api.fit(pid, sid, base).json()["jobId"])
    assert j["state"] == "failed" and j["error"]["code"] == code and str(api.data) not in json.dumps(j)
    assert api.get(pid)["activeRevision"] == base


def test_restart_after_power_loss(tmp_path, fake_dir, monkeypatch):
    """T05：直接改成斷電當下的狀態再重啟。"""
    monkeypatch.setenv("FAKE_DIR", str(fake_dir))
    monkeypatch.setenv("PYTHONPATH", str(common.ROOT))
    (fake_dir / "mode").write_text("ok")
    a = Api(tmp_path / "d")
    with a.c:
        pid = a.project()
        sid = a.source(pid)
        ok = a.fit(pid, sid).json()["jobId"]
        a.wait(ok)
        rid = a.get(pid)["activeRevision"]
        (fake_dir / "mode").write_text("slow")
        jid = a.fit(pid, sid, rid).json()["jobId"]
        a.wait(jid, "running")
    junk = tmp_path / "d/projects" / pid / "revisions/rev_orphan"
    junk.mkdir()
    (junk / "neutral.glb").write_bytes(b"half")
    (fake_dir / "mode").write_text("ok")
    b = Api(tmp_path / "d")
    with b.c:
        j = b.c.get(f"/v1/jobs/{jid}").json()
        assert j["state"] == "interrupted" and j["error"]["retryable"]
        assert not junk.exists() and not (tmp_path / "d/projects" / pid / "tmp").exists()
        p = b.get(pid)
        assert p["activeRevision"] == rid and len(p["revisions"]) == 1
        assert not b.c.get(f"/v1/revisions/{rid}/checks").json()["blocked"]


def test_result_becomes_candidate_when_base_moved(api):
    """T06：精算期間版本已改變，結果只成為候選。"""
    pid = api.project()
    sid = api.source(pid)
    api.wait(api.fit(pid, sid).json()["jobId"])
    v1 = api.get(pid)["activeRevision"]
    (api.fake / "hold").touch()
    jid = api.fit(pid, sid, v1).json()["jobId"]
    api.wait(jid, "running")
    r = api.c.post(f"/v1/projects/{pid}/revisions", headers={"If-Match": f'"{v1}"'}, json={"action": "restore", "revisionId": v1})
    v2 = r.json()["revisionId"]
    (api.fake / "hold").unlink()
    j = api.wait(jid)
    p = api.get(pid)
    assert j["outputRefs"]["candidate"] and p["activeRevision"] == v2
    cand = j["outputRefs"]["revisionId"]
    bad = api.c.post(f"/v1/projects/{pid}/revisions", headers={"If-Match": f'"{v1}"'}, json={"action": "adopt", "revisionId": cand})
    assert bad.status_code == 409
    api.c.post(f"/v1/projects/{pid}/revisions", headers={"If-Match": f'"{v2}"'}, json={"action": "adopt", "revisionId": cand}).raise_for_status()
    assert api.get(pid)["activeRevision"] == cand


def test_purge_source_removes_photo_everywhere(api, tmp_path):
    """T12：工作副本與含照片的衍生檔都取不回，外部原件仍在。"""
    ext = tmp_path / "mine.jpg"
    ext.write_bytes(photo())
    pid = api.project()
    sid = api.source(pid)
    api.wait(api.fit(pid, sid).json()["jobId"])
    arts = api.get(pid)["revisions"][0]["artifacts"]
    assert api.c.get(f"/v1/artifacts/{arts['photo']}").headers["cache-control"] == "no-store"
    assert api.c.delete(f"/v1/sources/{sid}").status_code == 204
    for u in (f"/v1/sources/{sid}/full", f"/v1/sources/{sid}/thumb", f"/v1/artifacts/{arts['photo']}", f"/v1/artifacts/{arts['overlay']}"):
        assert api.c.get(u).status_code == 410
    assert not list(api.data.rglob("photo.jpg")) and not list(api.data.rglob("original")) and ext.exists()
    assert api.c.get(f"/v1/artifacts/{arts['neutral_glb']}").status_code == 200


def test_retention_purges_after_fit(api):
    pid = api.project(retention="purge_after_fit")
    sid = api.source(pid)
    api.wait(api.fit(pid, sid).json()["jobId"])
    time.sleep(0.3)
    p = api.get(pid)
    assert p["activeRevision"] and not p["sources"] and not list(api.data.rglob("original"))


def test_delete_project_while_running(api):
    pid = api.project()
    sid = api.source(pid)
    (api.fake / "mode").write_text("slow")
    api.wait(api.fit(pid, sid).json()["jobId"], "running")
    r = api.c.delete(f"/v1/projects/{pid}")
    assert r.status_code == 202 and api.c.get(f"/v1/purges/{r.json()['purgeId']}").json()["state"] == "succeeded"
    assert api.c.get(f"/v1/projects/{pid}").status_code == 404
    time.sleep(0.5)
    assert not list((api.data / "projects").iterdir())


def test_duplicate_is_independent(api):
    pid = api.project()
    sid = api.source(pid)
    api.wait(api.fit(pid, sid).json()["jobId"])
    new = api.c.post(f"/v1/projects/{pid}/duplicate").json()["projectId"]
    api.c.delete(f"/v1/projects/{pid}")
    p = api.get(new)
    assert not api.c.get(f"/v1/revisions/{p['activeRevision']}/checks").json()["blocked"]
    assert api.c.get(f"/v1/sources/{p['sources'][0]['id']}/full").status_code == 200


def test_corrupt_revision_blocks_export(api):
    pid = api.project()
    sid = api.source(pid)
    api.wait(api.fit(pid, sid).json()["jobId"])
    rid = api.get(pid)["activeRevision"]
    f = api.data / "projects" / pid / "revisions" / rid / "neutral.glb"
    f.write_bytes(f.read_bytes()[:-9])
    assert api.c.get(f"/v1/revisions/{rid}/checks").json()["blocked"]
    r = api.c.post(f"/v1/revisions/{rid}/exports", headers={"Idempotency-Key": "z"}, json={"formats": ["glb"], "variants": ["neutral"], "warningsAccepted": ["scale_estimated"]})
    assert r.json()["code"] == "export_blocked"


def test_events_resume(api):
    pid = api.project()
    sid = api.source(pid)
    jid = api.fit(pid, sid).json()["jobId"]
    api.wait(jid)
    read = lambda **k: [json.loads(l[6:]) for l in api.c.get(f"/v1/jobs/{jid}/events", **k).text.splitlines() if l.startswith("data: ")]
    ev = read()
    assert [e["seq"] for e in ev] == list(range(1, len(ev) + 1)) and ev[-1]["state"] == "succeeded"
    assert read(headers={"Last-Event-ID": "3"}) == ev[3:]


def test_analysis_result_for_old_crop_ignored(api):
    pid = api.project()
    sid = api.source(pid)
    r = api.c.patch(f"/v1/sources/{sid}", json={"crop": [0.1, 0.1, 0.9, 0.9]}).json()
    assert r["analysis"] is None and r["transformVersion"] == 1
    assert api.c.patch(f"/v1/sources/{sid}", json={"crop": [0.5, 0.1, 0.4, 0.9]}).status_code == 422
    assert api.c.patch(f"/v1/sources/{sid}", json={"rotate": 90}).json()["crop"] is None


def test_several_photos_in_one_fit(api):
    pid = api.project()
    a, b = api.source(pid, 1), api.source(pid, 2)
    r = api.fit(pid, a, sourceIds=[a, a])
    assert r.status_code == 422 and r.json()["code"] == "too_many_photos"
    api.c.patch(f"/v1/sources/{b}", json={"excluded": True})
    assert api.fit(pid, a, sourceIds=[a, b]).json()["code"] == "source_excluded"
    api.c.patch(f"/v1/sources/{b}", json={"excluded": False})
    (api.fake / "hold").touch()  # 工作執行中檢查派送內容
    jid = api.fit(pid, a, sourceIds=[a, b]).json()["jobId"]
    api.wait(jid, "running")
    spec = next(f for _ in range(100) for f in [next(iter(api.app.state.store.project_dir(pid).glob(f"tmp/{jid}/spec.json")), None) or time.sleep(0.05)] if f)
    spec = json.loads(spec.read_text())
    assert a in spec["source"]["path"] and [b in x["path"] for x in spec["more"]] == [True]
    (api.fake / "hold").unlink()
    assert api.wait(jid)["state"] == "succeeded"
    assert api.get(pid)["revisions"][0]["sourceIds"] == [a, b]


def test_hair_needs_skin_and_current_base(api):
    pid = api.project()
    sid = api.source(pid)
    api.wait(api.fit(pid, sid).json()["jobId"])
    rid = api.get(pid)["activeRevision"]
    post = lambda k, **b: api.c.post(f"/v1/revisions/{rid}/hair", json=b, headers={"Idempotency-Key": k})
    assert post("h1", baseRevision="rev_old").json()["code"] == "stale_base"
    assert post("h2", baseRevision=rid).json()["code"] == "no_appearance"  # 替身只有灰模
    assert len(api.get(pid)["revisions"]) == 1
