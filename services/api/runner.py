"""單一重型工作執行器。每個工作在獨立子行程執行，取消就是結束整個行程群組並清掉暫存。"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import threading
import time

from services.api.store import Store, new_id
from workers import common

ACTIVE = ("queued", "running", "validating", "cancel_requested")
KINDS = {"neutral.glb": ("neutral_glb", "model/gltf-binary"), "observed.glb": ("observed_glb", "model/gltf-binary"),
         "overlay.png": ("overlay", "image/png"), "photo.jpg": ("photo", "image/jpeg"), "preview.png": ("preview", "image/png"),
         "thumb.jpg": ("thumb", "image/jpeg"), "camera.json": ("camera", "application/json"),
         "landmarks.json": ("landmarks", "application/json"), "qa.json": ("qa", "application/json"),
         "match.png": ("match", "image/png"), "basecolor.png": ("basecolor", "image/png"), "eyes.png": ("eyes", "image/png"),
         "lash.png": ("lash", "image/png"), "hair.png": ("hair", "image/png"), "appearance.npz": ("appearance", "application/octet-stream"),
         "readback.json": ("readback", "application/json"), "params.npz": ("params", "application/octet-stream")}
KINDS |= {f"photo_{i}.jpg": (f"photo_{i}", "image/jpeg") for i in range(2, 6)} | {"views.json": ("views", "application/json")}
PHOTO_KINDS = ("overlay", "photo", "match", *(f"photo_{i}" for i in range(2, 6)))  # 含原照像素的衍生檔，刪來源時一併清除


def digest(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


class Runner:
    def __init__(self, store: Store, command: list[str] | None = None):
        self.s = store
        self.command = command or [sys.executable, "-m", "workers.gnm", "job"]
        self.wake, self.stop = threading.Condition(), False
        self.proc: subprocess.Popen | None = None
        self.current: str | None = None
        self.thread = threading.Thread(target=self._loop, daemon=True)

    # ---- 生命週期
    def start(self):
        for j in self.s.all("SELECT * FROM jobs WHERE state IN ('running','validating','cancel_requested')"):
            if j["state"] == "cancel_requested":
                self._finish(j["id"], "cancelled")
            else:
                self._finish(j["id"], "interrupted", {"code": "interrupted", "message": "上次執行時服務中斷，已保留先前版本。", "action": "重試", "retryable": True})
        self.s.sweep()
        self.thread.start()

    def close(self):
        with self.wake:
            self.stop = True
            self.wake.notify_all()
        self._kill()
        if self.thread.is_alive():
            self.thread.join(10)

    def _kill(self):
        p = self.proc
        if p and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    # ---- 事件
    def event(self, jid: str, **data):
        with self.s.tx():
            seq = self.s.one("SELECT COALESCE(MAX(seq),0)+1 n FROM events WHERE jobId=?", jid)["n"]
            self.s.insert("events", jobId=jid, seq=seq, data=json.dumps(data, ensure_ascii=False))

    def _finish(self, jid: str, state: str, error: dict | None = None, **extra):
        with self.s.tx():
            self.s.update("jobs", jid, state=state, error=error, errorCode=error and error["code"], finishedAt=time.time(), progress=None, **extra)
            self.event(jid, state=state, stage=state, messageCode=error["code"] if error else state, progress=None)

    def submit(self, jid: str):
        self.event(jid, state="queued", stage="queued", messageCode="queued", progress=None)
        with self.wake:
            self.wake.notify_all()

    def cancel(self, jid: str) -> dict:
        with self.s.tx():
            j = self.s.one("SELECT * FROM jobs WHERE id=?", jid)
            if j["state"] == "queued":
                self._finish(jid, "cancelled")
            elif j["state"] in ("running", "validating"):
                self.s.update("jobs", jid, state="cancel_requested")
                self.event(jid, state="cancel_requested", stage=j["stage"], messageCode="cancel_requested", progress=None)
        if self.current == jid:
            self._kill()
        return self.s.one("SELECT * FROM jobs WHERE id=?", jid)

    def drop_project(self, pid: str):
        """刪專案前先停工作並等子行程離開。"""
        for j in self.s.all("SELECT id FROM jobs WHERE projectId=? AND state IN ('queued','running','validating')", pid):
            self.cancel(j["id"])
        for _ in range(100):
            if not self.s.one("SELECT id FROM jobs WHERE projectId=? AND state='cancel_requested'", pid):
                return
            time.sleep(0.1)

    # ---- 執行
    def _loop(self):
        while True:
            if self.stop:
                return
            # 查詢放在 wake 之外：提交端持有資料庫鎖時會取 wake，順序相反會死結
            j = self.s.one("SELECT * FROM jobs WHERE state='queued' ORDER BY (type='fit_head'), createdAt LIMIT 1")
            if not j:
                with self.wake:
                    self.wake.wait(0.3)
                continue
            try:
                self._run(j)
            except Exception:  # noqa: BLE001 - 執行器不可因單一工作停擺
                if self.stop:
                    return
                if self.s.one("SELECT id FROM jobs WHERE id=?", j["id"]):
                    self._finish(j["id"], "failed", {"code": "internal", "message": "工作發生未預期的錯誤，先前版本已保留。", "action": "重試", "retryable": True})
            finally:
                self.current = self.proc = None

    def _run(self, j: dict):
        jid, pl = j["id"], j["payload"]
        tmp = self.s.project_dir(j["projectId"]) / "tmp" / jid
        shutil.rmtree(tmp, ignore_errors=True)
        out = tmp / "out"
        out.mkdir(parents=True)
        with self.s.tx():
            if self.s.one("SELECT state FROM jobs WHERE id=?", jid)["state"] != "queued":
                return
            self.s.update("jobs", jid, state="running", startedAt=time.time(), heartbeat=time.time(), stage="starting")
        self.event(jid, state="running", stage="starting", messageCode="starting", progress=None)
        spec = {"type": j["type"], **pl}
        if j["type"] in ("analyze", "fit_head"):
            srcs = [self.s.one("SELECT * FROM sources WHERE id=?", x) for x in pl["sourceIds"]]
            if any(not x or x["purgedAt"] for x in srcs):
                return self._finish(jid, "failed", {"code": "source_missing", "message": "來源照片已刪除。", "action": "重新匯入照片", "retryable": False})
            spec["source"], *spec["more"] = [{"path": str(self.s.source_dir(x) / "original"), **t} for x, t in zip(srcs, [pl["transform"], *pl.get("more", [])], strict=True)]
        elif j["type"] == "import_body":
            spec["files"] = [{**f, "path": str(self.s.project_dir(j["projectId"]) / "incoming" / pl["folder"] / str(i))} for i, f in enumerate(pl["files"])]
        elif j["type"] == "export_character":
            c = self.s.one("SELECT * FROM characters WHERE id=?", pl["characterId"])
            if not c:
                return self._finish(jid, "failed", {"code": "not_found", "message": "這個角色已被刪除。", "action": "", "retryable": False})
            spec["characterDir"] = str(self.s.character_dir(c))
        else:
            if j["type"] == "swap_head":
                b = self.s.one("SELECT * FROM bodies WHERE id=?", pl["bodyId"])
                if not b:
                    return self._finish(jid, "failed", {"code": "not_found", "message": "匯入的模型已被刪除。", "action": "重新匯入模型", "retryable": False})
                spec["bodyDir"] = str(self.s.body_dir(b))
            rev = self.s.one("SELECT * FROM revisions WHERE id=?", pl["revisionId"])
            spec["revisionDir"] = str(self.s.revision_dir(rev))
            srcs = [self.s.one("SELECT * FROM sources WHERE id=?", x["id"]) for x in pl.get("colorSources", [])]
            if srcs:
                spec["colorSources"] = [{**x, "path": str(self.s.source_dir(s) / "original")} for x, s in zip(pl["colorSources"], srcs, strict=True) if s and not s["purgedAt"]]
        common.write_json(tmp / "spec.json", spec)
        err, last = None, {}
        try:
            with (tmp / "worker.err").open("w") as errf:
                self.current = jid
                self.proc = p = subprocess.Popen([*self.command, str(tmp / "spec.json"), str(out)], stdout=subprocess.PIPE, stderr=errf,
                                                 text=True, encoding="utf-8", errors="replace", cwd=common.ROOT, start_new_session=True)
                # 取消可能發生在行程建立之前
                if self.s.one("SELECT state FROM jobs WHERE id=?", jid)["state"] == "cancel_requested" or self.stop:
                    self._kill()
                for line in p.stdout:
                    if not line.startswith("@@"):
                        continue
                    last = json.loads(line[2:])
                    if last["stage"] in ("failed", "done"):
                        continue
                    st = "validating" if last["stage"] == "validating" else "running"
                    with self.s.tx():
                        cur = self.s.one("SELECT state FROM jobs WHERE id=?", jid)["state"]
                        if cur == "cancel_requested":
                            continue
                        self.s.update("jobs", jid, state=st, stage=last["stage"], progress=last["progress"], heartbeat=time.time())
                        self.event(jid, state=st, stage=last["stage"], messageCode=last["messageCode"], progress=last["progress"])
                code = p.wait()
            if self.stop:
                return  # 留在 running，下次啟動標為 interrupted
            if self.s.one("SELECT state FROM jobs WHERE id=?", jid)["state"] == "cancel_requested":
                return self._finish(jid, "cancelled")
            if code != 0:
                if last.get("stage") == "failed":
                    err = {"code": last["messageCode"], "message": last["message"], "action": last["action"], "retryable": last["retryable"]}
                elif code in (-signal.SIGKILL, 137):
                    err = {"code": "out_of_memory", "message": "系統中止了運算，可能是記憶體不足。", "action": "關閉其他程式，或改用快速預覽", "retryable": True}
                else:
                    err = {"code": "worker_crashed", "message": "運算程序異常結束，先前版本已保留。", "action": "重試", "retryable": True}
                return self._finish(jid, "failed", err)
            getattr(self, f"_commit_{j['type']}")(j, out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            if j["type"] == "import_body":
                shutil.rmtree(self.s.project_dir(j["projectId"]) / "incoming" / pl["folder"], ignore_errors=True)

    def _done(self, jid: str, **refs):
        self._finish(jid, "succeeded", outputRefs=refs)

    def _claim(self, jid: str) -> bool:
        """提交點：取消若先到就放棄結果。須在交易內呼叫。"""
        if self.s.one("SELECT state FROM jobs WHERE id=?", jid)["state"] == "cancel_requested":
            self._finish(jid, "cancelled")
            return False
        return True

    def _commit_analyze(self, j, out):
        a = common.read_json(out / "analysis.json")
        with self.s.tx():
            if not self._claim(j["id"]):
                return
            src = self.s.one("SELECT * FROM sources WHERE id=?", j["payload"]["sourceIds"][0])
            if src and src["transformVersion"] == j["payload"]["transformVersion"] and not src["purgedAt"]:
                self.s.update("sources", src["id"], analysis=a, angle=src["angle"] or a["angle"], face=a["selected"])
            self._done(j["id"], sourceId=src and src["id"])

    def _artifacts(self, d: pathlib.Path, names: dict, **own):
        for f in sorted(d.iterdir()):
            if f.name in names:
                kind, mime = names[f.name]
                yield {"id": new_id("art"), "kind": kind, "mime": mime, "uri": str(f.relative_to(self.s.files)), "bytes": f.stat().st_size,
                       "digest": digest(f), "provenance": "photo" if kind in PHOTO_KINDS else "generated", **own}

    def _commit_style_hair(self, j, out):
        self._commit_fit_head(j, out, "hair", "加上髮型")

    def _commit_fit_head(self, j, out, origin="fit", note=""):
        pid, qa, rid = j["projectId"], common.read_json(out / "qa.json"), new_id("rev")
        dst = self.s.project_dir(pid) / "revisions" / rid
        dst.parent.mkdir(exist_ok=True)
        summary = {k: qa[k] for k in ("status", "vertices", "quads", "triangles", "reprojection", "warnings", "timings", "focalScale", "mode")}
        summary |= {"appearance": qa.get("appearance"), "views": qa.get("views")}
        out.replace(dst)
        try:
            arts = list(self._artifacts(dst, KINDS, projectId=pid, revisionId=rid))
            with self.s.tx():
                if not self._claim(j["id"]):
                    shutil.rmtree(dst, ignore_errors=True)
                    return
                proj = self.s.one("SELECT * FROM projects WHERE id=?", pid)
                # 運算期間基準版本若已改變，結果只存為候選，不覆寫新修改
                fresh = proj["activeRevision"] == j["revisionId"]
                n = self.s.one("SELECT COALESCE(MAX(number),0)+1 n FROM revisions WHERE projectId=?", pid)["n"]
                self.s.insert("revisions", id=rid, projectId=pid, number=n, parentId=j["revisionId"], schemaVersion=common.SCHEMA_VERSION,
                              modelVersion=qa["modelVersion"], topologyId=qa["topologyId"], sourceIds=j["payload"]["sourceIds"],
                              status="committed" if fresh else "candidate", origin=origin, note=note, summary=summary, jobId=j["id"], createdAt=time.time())
                for a in arts:
                    self.s.insert("artifacts", **a)
                if fresh:
                    self.s.update("projects", pid, activeRevision=rid, updatedAt=time.time())
                self._done(j["id"], revisionId=rid, candidate=not fresh)
        except BaseException:
            shutil.rmtree(dst, ignore_errors=True)
            raise
        if origin == "fit" and proj["retention"] == "purge_after_fit":
            for sid in j["payload"]["sourceIds"]:
                self.purge_source(sid)

    def _store(self, j, out, table: str, sub: str, row: dict, **refs):
        """資料夾先就位再提交資料列；沒有資料列的資料夾下次啟動會清掉。"""
        dst = self.s.project_dir(j["projectId"]) / sub / row["id"]
        dst.parent.mkdir(exist_ok=True)
        out.replace(dst)
        try:
            with self.s.tx():
                if not self._claim(j["id"]):
                    shutil.rmtree(dst, ignore_errors=True)
                    return
                self.s.insert(table, projectId=j["projectId"], createdAt=time.time(), **row)
                self.s.touch(j["projectId"])
                self._done(j["id"], **refs)
        except BaseException:
            shutil.rmtree(dst, ignore_errors=True)
            raise

    def _commit_import_body(self, j, out):
        info, bid = common.read_json(out / "body.json"), new_id("bod")
        self._store(j, out, "bodies", "bodies", {"id": bid, "name": j["payload"]["name"], "info": info, "roles": {p["id"]: p["role"] for p in info["parts"]}}, bodyId=bid)

    def _commit_swap_head(self, j, out):
        info, cid, pl = common.read_json(out / "character.json"), new_id("chr"), j["payload"]
        self._store(j, out, "characters", "characters", {"id": cid, "bodyId": pl["bodyId"], "revisionId": pl["revisionId"], "options": pl["options"], "info": info,
                                                         "tone": info["suggestedTone"]}, characterId=cid)

    def _commit_export_character(self, j, out):
        pl = j["payload"]
        with self.s.tx():
            c = self.s.one("SELECT * FROM characters WHERE id=?", pl["characterId"])
            if not c:
                return self._finish(j["id"], "cancelled")
            if not self._claim(j["id"]):
                return
            (out / "package.zip").replace(self.s.character_dir(c) / "package.zip")
            self.s.update("characters", c["id"], packageAt=time.time(), packageTone=pl["tone"])
            self._done(j["id"], characterId=c["id"])

    def _commit_export(self, j, out):
        pid, pl, eid = j["projectId"], j["payload"], new_id("exp")
        dst = self.s.project_dir(pid) / "exports" / eid
        dst.parent.mkdir(exist_ok=True)
        shutil.rmtree(out / "work", ignore_errors=True)
        out.replace(dst)
        try:
            arts = list(self._artifacts(dst, {"package.zip": ("package", "application/zip"), "report.json": ("export_report", "application/json")},
                                        projectId=pid, revisionId=pl["revisionId"], exportId=eid))
            by = {a["kind"]: a["id"] for a in arts}
            with self.s.tx():
                if not self._claim(j["id"]):
                    shutil.rmtree(dst, ignore_errors=True)
                    return
                for a in arts:
                    self.s.insert("artifacts", **a)
                self.s.insert("exports", id=eid, projectId=pid, revisionId=pl["revisionId"], presetVersion=1, artifactIds=[by["package"]],
                              warningsAccepted=pl["warningsAccepted"], reportId=by["export_report"], createdAt=time.time())
                self._done(j["id"], exportId=eid, artifactId=by["package"], reportId=by["export_report"])
        except BaseException:
            shutil.rmtree(dst, ignore_errors=True)
            raise

    def purge_source(self, sid: str):
        """刪工作副本與所有含照片像素的衍生檔；不碰使用者的外部原檔。"""
        with self.s.tx():
            src = self.s.one("SELECT * FROM sources WHERE id=?", sid)
            now = time.time()
            arts = [a for r in self.s.all("SELECT * FROM revisions WHERE projectId=?", src["projectId"]) if sid in r["sourceIds"]
                    for a in self.s.all("SELECT * FROM artifacts WHERE revisionId=? AND purgedAt IS NULL", r["id"]) if a["kind"] in PHOTO_KINDS]
            for a in arts:
                self.s.update("artifacts", a["id"], purgedAt=now)
            self.s.update("sources", sid, purgedAt=now, analysis=None, isMain=0)
        for a in arts:
            self.s.artifact_path(a).unlink(missing_ok=True)
        shutil.rmtree(self.s.source_dir(src), ignore_errors=True)
