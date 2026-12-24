"""本機 HTTP 服務。只綁回環介面；所有 /v1 請求需啟動權杖換得的工作階段。"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import io
import json
import logging
import pathlib
import secrets
import shutil
import subprocess
import sys
import time
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from services.api.runner import ACTIVE, KINDS, PHOTO_KINDS, Runner, digest
from services.api.store import Store, new_id
from tools import fetch_models
from workers import common
from workers.common import JobError
from workers.gnm import imageio

log = logging.getLogger("yhs")
MAX_BODY = imageio.MAX_BYTES + 64 * 1024
MAX_MODEL = 400 * 1024 * 1024  # 匯入角色：所有部件檔合計
MAX_MODEL_FILES, MAX_BODIES, MAX_CHARACTERS = 80, 10, 30
MAX_SOURCES = 12
API_VERSION = 2  # 介面需要的端點有變就加一，並同步 apps/studio/lib/api.ts；用來發現更新後忘了重新啟動
MAX_PHOTOS = 5  # 一次重建最多用幾張
MIN_FREE = 1_000_000_000
SAMPLES = {f"image_0{i}": common.ROOT / f"vendor/GNM/gnm/prediction/fitter/sample_data/single_image/image_0{i}.jpg" for i in range(1, 5)}
STATUS = {"too_large": 413, "bad_format": 415}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, action: str = "", retryable: bool = False, **extra):
        self.status, self.code, self.message, self.action, self.retryable, self.extra = status, code, message, action, retryable, extra


def error_response(status, code, message, action="", retryable=False, **extra):
    trace = secrets.token_hex(6)
    log.info("error %s %s %s", status, code, trace)
    return JSONResponse({"code": code, "message": message, "action": action, "retryable": retryable, "traceId": trace, **extra}, status)


class Guard:
    """純 ASGI：主機名稱、來源、權杖與請求大小。擋 DNS rebinding 與其他網頁的跨站請求。"""

    def __init__(self, app, token: str):
        self.app, self.token = app, token

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        h = {k.decode("latin1"): v.decode("latin1") for k, v in scope["headers"]}
        host = h.get("host", "").rsplit(":", 1)[0]
        path = scope["path"]
        model = scope["method"] == "POST" and path.startswith("/v1/projects/") and path.endswith("/bodies")
        limit = MAX_MODEL if model else MAX_BODY
        big = ("too_large", "模型檔合計超過 400 MB。", "縮小貼圖或減少部件") if model else ("too_large", "圖片超過 25 MB，請縮小後再匯入。", "換照片")
        if host not in ("127.0.0.1", "localhost"):
            return await error_response(403, "bad_host", "只接受本機連線。")(scope, receive, send)
        if path.startswith("/v1"):
            origin = h.get("origin")
            if (origin and origin != f"http://{h['host']}") or h.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
                return await error_response(403, "bad_origin", "拒絕來自其他網頁的請求。")(scope, receive, send)
            if path != "/v1/session":
                cookies = dict(c.strip().split("=", 1) for c in h.get("cookie", "").split(";") if "=" in c)
                given = h.get("authorization", "").removeprefix("Bearer ") or cookies.get("yhs_session", "")
                if not hmac.compare_digest(given.encode(), self.token.encode()):
                    return await error_response(401, "unauthorized", "連線已失效，請從啟動器重新開啟。", "重新開啟")(scope, receive, send)
            if int(h.get("content-length") or 0) > limit:
                return await error_response(413, *big)(scope, receive, send)
        seen, started, over = 0, False, False

        async def limited():
            nonlocal seen, over
            m = await receive()
            seen += len(m.get("body", b""))
            if seen > limit:  # 沒有 Content-Length 的串流
                over = True
                raise ApiError(413, *big)
            return m

        async def tagged(m):
            nonlocal started
            if m["type"] == "http.response.start":
                started = True
                m = {**m, "headers": [*m["headers"], (b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer"),
                                      (b"x-frame-options", b"DENY")]}
            await send(m)

        try:
            await self.app(scope, limited, tagged)
        except ApiError as e:
            if started:
                raise
            await error_response(e.status, e.code, e.message, e.action)(scope, receive, send)


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class NewProject(Body):
    name: Name
    purpose: Literal["game", "film", "other"] = "game"
    retention: Literal["keep", "purge_after_fit"] = "keep"


class EditProject(Body):
    name: Name | None = None
    pinned: bool | None = None
    archived: bool | None = None


class EditSource(Body):
    rotate: Literal[0, 90, 180, 270] | None = None
    crop: list[float] | None = None
    clearCrop: bool = False
    face: int | None = Field(None, ge=0, le=20)
    angle: Literal["front", "left45", "right45", "left90", "right90"] | None = None
    excluded: bool | None = None
    main: Literal[True] | None = None

    @field_validator("crop")
    @classmethod
    def _crop(cls, v):
        if v is not None and not (len(v) == 4 and all(np.isfinite(v)) and 0 <= v[0] < v[2] <= 1 and 0 <= v[1] < v[3] <= 1):
            raise ValueError("crop")
        return v


class Options(Body):
    model: Literal["gnm-v4-head"] = "gnm-v4-head"
    mode: Literal["fast", "refined"] = "refined"


class NewJob(Body):
    type: Literal["fit_head", "analyze"]
    baseRevision: str | None = None
    sourceIds: list[str] = Field(min_length=1, max_length=MAX_SOURCES)
    options: Options = Options()


class NewRevision(Body):
    action: Literal["adopt", "restore"]
    revisionId: str
    note: Annotated[str, StringConstraints(max_length=200)] = ""


class NewExport(Body):
    formats: list[Literal["glb", "obj"]] = Field(min_length=1)
    variants: list[Literal["neutral", "observed"]] = Field(min_length=1)
    warningsAccepted: list[str] = []
    hair: Literal["split", "with", "none"] = "split"


class NewHair(Body):
    style: Literal["updo"] = "updo"
    baseRevision: str | None = None
    colorSource: str | None = None  # 沒有指定時，自動選頭髮最多的照片


class EditBody(Body):
    name: Name | None = None
    roles: dict[str, Literal["head", "face", "hair", "deco", "keep", "drop"]] | None = None


class SwapOptions(Body):
    hair: Literal["natural", "original", "head", "none"] = "natural"
    scale: float = Field(1, ge=0.7, le=1.4, allow_inf_nan=False)
    up: float = Field(0, ge=-60, le=60, allow_inf_nan=False)       # 公釐，以真人頭部大小計
    forward: float = Field(0, ge=-60, le=60, allow_inf_nan=False)


class NewCharacter(Body):
    revisionId: str
    options: SwapOptions = SwapOptions()


Amount = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]


class Tone(Body):
    brightness: Amount = 0
    contrast: Amount = 0
    saturation: Amount = 0
    warmth: Amount = 0


class ToneSet(Body):
    all: Tone = Tone()
    face: Tone = Tone()
    hair: Tone = Tone()
    body: Tone = Tone()


class EditCharacter(Body):
    tone: ToneSet


class Sample(Body):
    name: str


def _materials(qa: dict, rb: dict) -> str:
    look = rb["neutral"].get("look")
    if not look:
        return "8 組灰模材質，UV 皆在 0–1。這個版本沒有皮膚貼圖，請重新建立。"
    hair = (qa.get("appearance") or {}).get("hair")
    return f"皮膚 {look['skinTexture'][0]}px 貼圖" + (f"、髮片 {hair['cards'] + hair.get('wisps', 0):,} 片" if hair else "") + "，貼圖已內嵌，UV 皆在 0–1。"


def create_app(data: pathlib.Path, token: str | None = None, command: list[str] | None = None) -> FastAPI:
    token = token or secrets.token_urlsafe(32)
    store = Store(data)
    runner = Runner(store, command)

    @contextlib.asynccontextmanager
    async def lifespan(_):
        runner.start()
        yield
        runner.close()
        store.close()

    app = FastAPI(title="Yiso Human Studio", version="1", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url="/v1/openapi.json")
    app.state.token, app.state.store, app.state.runner = token, store, runner
    app.add_middleware(Guard, token=token)

    @app.exception_handler(ApiError)
    async def _api(_, e: ApiError):
        return error_response(e.status, e.code, e.message, e.action, e.retryable, **e.extra)

    @app.exception_handler(JobError)
    async def _job(_, e: JobError):
        return error_response(STATUS.get(e.code, 422), e.code, e.message, e.action, e.retryable)

    @app.exception_handler(RequestValidationError)
    async def _val(_, e: RequestValidationError):
        fields = sorted({".".join(str(x) for x in d["loc"][1:]) for d in e.errors()})
        return error_response(422, "invalid_request", "輸入內容不正確：" + "、".join(fields), "修正後重試")

    @app.exception_handler(Exception)
    async def _any(_, e: Exception):
        log.error("unhandled %s", type(e).__name__)
        return error_response(500, "internal", "服務發生未預期的錯誤。", "重試", True)

    def get(table: str, id: str, label: str) -> dict:
        r = store.one(f"SELECT * FROM {table} WHERE id=?", id)
        if not r:
            raise ApiError(404, "not_found", f"找不到這個{label}，可能已被刪除。", "回到專案庫")
        return r

    def source_view(s):
        s = {k: v for k, v in s.items() if k not in ("digest",)}
        s["excluded"], s["isMain"] = bool(s["excluded"]), bool(s["isMain"])
        return s

    def project_view(p):
        rev = store.one("SELECT * FROM revisions WHERE id=?", p["activeRevision"] or "")
        size = sum(f.stat().st_size for f in store.project_dir(p["id"]).rglob("*") if f.is_file())
        thumb = rev and store.one("SELECT id FROM artifacts WHERE revisionId=? AND kind='thumb'", rev["id"])
        missing = store.one("SELECT COUNT(*) n FROM sources WHERE projectId=? AND purgedAt IS NOT NULL", p["id"])["n"]
        return {**p, "pinned": bool(p["pinned"]), "archived": bool(p["archived"]), "diskBytes": size, "thumbId": thumb and thumb["id"],
                "revisionNumber": rev and rev["number"], "missingSources": missing,
                "sourceCount": store.one("SELECT COUNT(*) n FROM sources WHERE projectId=? AND purgedAt IS NULL", p["id"])["n"]}

    def idempotent(key: str | None, scope: str, body: dict, make):
        """相同鍵重送回同一結果；相同鍵不同內容回 409。"""
        if not key or len(key) > 200:
            raise ApiError(400, "missing_idempotency_key", "建立工作需要 Idempotency-Key。")
        d = hashlib.sha256(json.dumps([scope, body], sort_keys=True).encode()).hexdigest()
        with store.tx():
            old = store.one("SELECT * FROM idempotency WHERE key=?", key)
            if old:
                if old["digest"] != d:
                    raise ApiError(409, "idempotency_conflict", "同一個請求編號已用於不同內容。", "重新送出")
                return JSONResponse(json.loads(old["body"]), old["status"])
            jid, res = make()
            store.insert("idempotency", key=key, digest=d, status=202, body=json.dumps(res), projectId=scope, createdAt=time.time())
            runner.submit(jid)
        return JSONResponse(res, 202)

    def add_job(pid, type_, payload, base=None):
        jid = new_id("job")
        store.insert("jobs", id=jid, projectId=pid, revisionId=base, type=type_, payload=payload, state="queued", stage="queued", attempt=1,
                     inputDigest=hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), createdAt=time.time())
        return jid

    def transform(s):
        return {"rotate": s["rotate"], "crop": s["crop"], "face": s["face"]}

    def queue_analysis(s):
        for j in store.all("SELECT * FROM jobs WHERE projectId=? AND type='analyze' AND state IN ('queued','running')", s["projectId"]):
            if j["payload"]["sourceIds"] == [s["id"]]:
                runner.cancel(j["id"])
        jid = add_job(s["projectId"], "analyze", {"sourceIds": [s["id"]], "transform": transform(s), "transformVersion": s["transformVersion"]})
        runner.submit(jid)
        return jid

    def need_space():
        if shutil.disk_usage(store.root).free < MIN_FREE:
            raise ApiError(503, "disk_full", "磁碟空間不足 1 GB，已保留先前版本。", "清出空間後重試", True)

    def make_previews(s):
        """展示用小圖：full 為旋轉後未裁切。重新編碼，不帶 EXIF 與位置資訊。"""
        d = store.source_dir(s)
        img, _ = imageio.load((d / "original").read_bytes(), s["rotate"])
        im = Image.fromarray(img)
        for name, size, q in (("full", 1600, 90), ("thumb", 240, 82)):
            t = im.copy()
            t.thumbnail((size, size), Image.LANCZOS)
            b = io.BytesIO()
            t.save(b, "JPEG", quality=q)
            tmp = d / f"{name}.tmp"
            tmp.write_bytes(b.getvalue())
            tmp.replace(d / f"{name}.jpg")

    def add_source(pid: str, data: bytes, rights: str) -> dict:
        get("projects", pid, "專案")
        need_space()
        if store.one("SELECT COUNT(*) n FROM sources WHERE projectId=? AND purgedAt IS NULL", pid)["n"] >= MAX_SOURCES:
            raise ApiError(422, "too_many_sources", f"每個專案最多 {MAX_SOURCES} 張照片。", "刪除不需要的照片")
        info = imageio.probe(data)
        dg = hashlib.sha256(data).hexdigest()
        dup = store.one("SELECT id FROM sources WHERE projectId=? AND digest=? AND purgedAt IS NULL", pid, dg)
        if dup:
            raise ApiError(409, "duplicate_source", "這張照片已經在專案裡。", "選擇其他照片", sourceId=dup["id"])
        s = {"id": new_id("src"), "projectId": pid, "digest": dg, **{k: info[k] for k in ("mime", "width", "height", "orientation", "focal35")},
             "bytes": len(data), "rotate": 0, "crop": None, "face": None, "excluded": 0, "rights": rights, "transformVersion": 0, "createdAt": time.time()}
        d = store.source_dir(s)
        d.mkdir(parents=True)
        try:
            (d / "original").write_bytes(data)
            (d / "original").chmod(0o400)
            make_previews(s)
            with store.tx():
                s["isMain"] = int(not store.one("SELECT id FROM sources WHERE projectId=? AND isMain=1", pid))
                store.insert("sources", **s)
                store.touch(pid)
                s["analysisJobId"] = queue_analysis(s)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        return {"sourceId": s["id"], "width": info["width"], "height": info["height"], "analysisJobId": s["analysisJobId"],
                "warnings": [] if info["focal35"] else ["focal_missing"]}

    # ---- 工作階段與系統
    @app.post("/v1/session")
    async def session(req: Request):
        try:
            given = str((await req.json()).get("token", ""))
        except (ValueError, AttributeError):
            given = ""
        if not hmac.compare_digest(given.encode(), token.encode()):
            raise ApiError(401, "unauthorized", "啟動權杖不正確，請從啟動器重新開啟。", "重新開啟")
        r = JSONResponse({"ok": True})
        r.set_cookie("yhs_session", token, httponly=True, samesite="strict", path="/v1")
        return r

    @app.get("/v1/system")
    def system():
        free = shutil.disk_usage(store.root).free
        return {"apiVersion": API_VERSION, "modelVersion": common.MODEL_VERSION, "missingWeights": fetch_models.missing(), "freeBytes": free, "lowDisk": free < MIN_FREE,
                "samples": [k for k, p in SAMPLES.items() if p.is_file()], "platform": sys.platform}

    @app.get("/v1/samples/{name}")
    def sample_image(name: str):
        if name not in SAMPLES or not SAMPLES[name].is_file():
            raise ApiError(404, "not_found", "找不到範例。")
        return FileResponse(SAMPLES[name], media_type="image/jpeg")

    # ---- 專案
    @app.get("/v1/projects")
    def projects():
        return [project_view(p) for p in store.all("SELECT * FROM projects ORDER BY pinned DESC, updatedAt DESC")]

    @app.post("/v1/projects", status_code=201)
    def create_project(b: NewProject):
        pid, now = new_id("prj"), time.time()
        store.project_dir(pid).mkdir()
        store.insert("projects", id=pid, ownerId="local", name=b.name, purpose=b.purpose, retention=b.retention, createdAt=now, updatedAt=now)
        return {"projectId": pid}

    @app.get("/v1/projects/{pid}")
    def project(pid: str):
        p = project_view(get("projects", pid, "專案"))
        arts: dict[str, dict] = {}
        for a in store.all("SELECT * FROM artifacts WHERE projectId=? AND exportId IS NULL", pid):
            if not a["purgedAt"]:
                arts.setdefault(a["revisionId"], {})[a["kind"]] = a["id"]
        revs = store.all("SELECT * FROM revisions WHERE projectId=? ORDER BY number DESC", pid)
        jobs = store.all("SELECT * FROM jobs WHERE projectId=? ORDER BY createdAt DESC LIMIT 30", pid)
        return {**p, "sources": [source_view(s) for s in store.all("SELECT * FROM sources WHERE projectId=? AND purgedAt IS NULL ORDER BY createdAt", pid)],
                "revisions": [{**r, "artifacts": arts.get(r["id"], {})} for r in revs],
                "jobs": [job_view(j) for j in jobs],
                "exports": store.all("SELECT * FROM exports WHERE projectId=? ORDER BY createdAt DESC", pid),
                "bodies": store.all("SELECT * FROM bodies WHERE projectId=? ORDER BY createdAt DESC", pid),
                "characters": store.all("SELECT * FROM characters WHERE projectId=? ORDER BY createdAt DESC", pid)}

    @app.patch("/v1/projects/{pid}")
    def edit_project(pid: str, b: EditProject):
        get("projects", pid, "專案")
        v = b.model_dump(exclude_none=True)
        if v:
            store.update("projects", pid, **{k: int(x) if isinstance(x, bool) else x for k, x in v.items()}, updatedAt=time.time())
        return project_view(get("projects", pid, "專案"))

    @app.post("/v1/projects/{pid}/duplicate", status_code=201)
    def duplicate(pid: str):
        need_space()
        p, new, now = get("projects", pid, "專案"), new_id("prj"), time.time()
        ids: dict[str, str] = {}
        src = store.all("SELECT * FROM sources WHERE projectId=? AND purgedAt IS NULL", pid)
        revs = store.all("SELECT * FROM revisions WHERE projectId=? ORDER BY number", pid)
        arts = store.all("SELECT * FROM artifacts WHERE projectId=? AND exportId IS NULL AND purgedAt IS NULL", pid)
        bods = store.all("SELECT * FROM bodies WHERE projectId=?", pid)
        chars = store.all("SELECT * FROM characters WHERE projectId=?", pid)
        for r in (*src, *revs, *bods, *chars):
            ids[r["id"]] = new_id(r["id"].split("_")[0])
        d = store.project_dir(new)
        d.mkdir()
        try:
            for s in src:
                shutil.copytree(store.source_dir(s), d / "sources" / ids[s["id"]])
            for r in revs:
                shutil.copytree(store.revision_dir(r), d / "revisions" / ids[r["id"]])
            for b in bods:
                shutil.copytree(store.body_dir(b), d / "bodies" / ids[b["id"]])
            for c in chars:
                shutil.copytree(store.character_dir(c), d / "characters" / ids[c["id"]])
            with store.tx():
                store.insert("projects", **{**p, "id": new, "name": (p["name"][:74] + " 複本"), "activeRevision": ids.get(p["activeRevision"]),
                                            "pinned": 0, "archived": 0, "createdAt": now, "updatedAt": now})
                for s in src:
                    store.insert("sources", **{**s, "id": ids[s["id"]], "projectId": new})
                for r in revs:
                    store.insert("revisions", **{**r, "id": ids[r["id"]], "projectId": new, "parentId": ids.get(r["parentId"]), "jobId": None,
                                                 "sourceIds": [ids.get(x, x) for x in r["sourceIds"]]})
                for b in bods:
                    store.insert("bodies", **{**b, "id": ids[b["id"]], "projectId": new})
                for c in chars:
                    store.insert("characters", **{**c, "id": ids[c["id"]], "projectId": new, "bodyId": ids.get(c["bodyId"]), "revisionId": ids.get(c["revisionId"])})
                for a in arts:
                    store.insert("artifacts", **{**a, "id": new_id("art"), "projectId": new, "revisionId": ids[a["revisionId"]],
                                                 "uri": f"{new}/revisions/{ids[a['revisionId']]}/{pathlib.PurePath(a['uri']).name}"})
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        return {"projectId": new}

    @app.delete("/v1/projects/{pid}", status_code=202)
    def delete_project(pid: str):
        get("projects", pid, "專案")
        pg = new_id("pur")
        store.insert("purges", id=pg, state="running", createdAt=time.time())
        runner.drop_project(pid)
        with store.tx():
            store.db.execute("DELETE FROM idempotency WHERE projectId=?", (pid,))
            store.db.execute("DELETE FROM projects WHERE id=?", (pid,))
        shutil.rmtree(store.project_dir(pid), ignore_errors=True)
        gone = not store.project_dir(pid).exists()
        store.update("purges", pg, state="succeeded" if gone else "running", finishedAt=time.time() if gone else None)
        return {"purgeId": pg}

    @app.get("/v1/purges/{id}")
    def purge(id: str):
        return get("purges", id, "清除紀錄")

    # ---- 來源
    @app.post("/v1/projects/{pid}/sources", status_code=201)
    def upload(pid: str, file: Annotated[UploadFile, File()], rights: Annotated[str, Form()] = ""):
        if rights != "confirmed":
            raise ApiError(422, "rights_required", "請先確認你有權使用這張照片。", "勾選使用權確認")
        return add_source(pid, file.file.read(imageio.MAX_BYTES + 1), "user_confirmed")

    @app.post("/v1/projects/{pid}/sources/sample", status_code=201)
    def add_sample(pid: str, b: Sample):
        if b.name not in SAMPLES or not SAMPLES[b.name].is_file():
            raise ApiError(404, "not_found", "找不到範例。")
        return add_source(pid, SAMPLES[b.name].read_bytes(), "sample:google-gnm:Apache-2.0")

    def live_source(sid):
        s = get("sources", sid, "照片")
        if s["purgedAt"]:
            raise ApiError(410, "source_purged", "這張照片的工作副本已刪除。", "重新匯入照片")
        return s

    @app.get("/v1/sources/{sid}/{name}")
    def source_file(sid: str, name: Literal["full", "thumb"]):
        return FileResponse(store.source_dir(live_source(sid)) / f"{name}.jpg", media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.patch("/v1/sources/{sid}")
    def edit_source(sid: str, b: EditSource):
        s, v = live_source(sid), {}
        rot, crop = s["rotate"] if b.rotate is None else b.rotate, s["crop"]
        if b.clearCrop or rot != s["rotate"]:
            crop = None  # 旋轉後舊裁切框失去意義
        if b.crop is not None:
            crop = b.crop
        moved = rot != s["rotate"] or crop != s["crop"]
        face = b.face if b.face is not None else (None if moved else s["face"])
        if moved or face != s["face"]:
            if crop:
                imageio.load((store.source_dir(s) / "original").read_bytes(), rot, crop)  # 先驗證裁切可行
            v = {"rotate": rot, "crop": crop, "face": face, "analysis": None, "transformVersion": s["transformVersion"] + 1}
        if b.angle:
            v["angle"] = b.angle
        if b.excluded is not None:
            v["excluded"] = int(b.excluded)
        with store.tx():
            if b.main:
                store.db.execute("UPDATE sources SET isMain=0 WHERE projectId=?", (s["projectId"],))
                v["isMain"], v["excluded"] = 1, 0
            if v:
                store.update("sources", sid, **v)
                store.touch(s["projectId"])
            if "transformVersion" in v:
                queue_analysis({**s, **v})
        if rot != s["rotate"]:
            make_previews({**s, **v})
        return source_view(get("sources", sid, "照片"))

    @app.delete("/v1/sources/{sid}", status_code=204)
    def delete_source(sid: str):
        s = live_source(sid)
        for j in store.all("SELECT * FROM jobs WHERE projectId=? AND state IN ('queued','running','validating')", s["projectId"]):
            if sid in j["payload"].get("sourceIds", []):
                runner.cancel(j["id"])
        runner.purge_source(sid)
        nxt = store.one("SELECT id FROM sources WHERE projectId=? AND purgedAt IS NULL ORDER BY createdAt LIMIT 1", s["projectId"])
        if s["isMain"] and nxt:
            store.update("sources", nxt["id"], isMain=1)
        store.touch(s["projectId"])

    # ---- 工作
    def job_view(j):
        t1 = j["finishedAt"] or time.time()
        return {**{k: j[k] for k in ("id", "projectId", "revisionId", "type", "state", "stage", "progress", "attempt", "errorCode", "error", "outputRefs", "createdAt", "startedAt", "finishedAt")},
                "sourceIds": j["payload"].get("sourceIds", []), "mode": j["payload"].get("mode"), "elapsed": round(t1 - j["startedAt"], 1) if j["startedAt"] else None}

    @app.post("/v1/projects/{pid}/jobs", status_code=202)
    def create_job(pid: str, b: NewJob, idempotency_key: Annotated[str | None, Header()] = None):
        def make():
            p = get("projects", pid, "專案")
            srcs = [store.one("SELECT * FROM sources WHERE id=? AND projectId=?", x, pid) for x in b.sourceIds]
            if any(s is None or s["purgedAt"] for s in srcs):
                raise ApiError(404, "source_missing", "找不到選用的照片。", "重新選擇照片")
            if len({s["id"] for s in srcs}) < len(srcs) or len(srcs) > (MAX_PHOTOS if b.type == "fit_head" else 1):
                raise ApiError(422, "too_many_photos", f"一次重建最多使用 {MAX_PHOTOS} 張不同的照片。", "排除不需要的照片")
            s = srcs[0]  # 主照片
            pl = {"sourceIds": [x["id"] for x in srcs], "transform": transform(s), "transformVersion": s["transformVersion"], **({"more": [transform(x) for x in srcs[1:]]} if srcs[1:] else {})}
            if b.type == "analyze":
                jid = add_job(pid, "analyze", pl)
                return jid, {"jobId": jid}
            if fetch_models.missing():
                raise ApiError(503, "weights_missing", "模型權重尚未下載完成。", "執行安裝程式", True)
            need_space()
            for s in srcs:
                if s["excluded"]:
                    raise ApiError(422, "source_excluded", "這張照片已被排除。", "取消排除或選擇其他照片")
                a = s["analysis"]
                if a is None:
                    raise ApiError(409, "analysis_pending", "照片還在檢查，請稍候。", "等待檢查完成", True)
                if not a["faceCount"]:
                    raise ApiError(422, "no_face", "沒有找到清楚的人臉，請放大臉部或改用正面照。", "重新裁切、換照片")
                if a["selected"] is None:
                    raise ApiError(422, "multiple_faces", f"偵測到 {a['faceCount']} 張臉，請先選擇要重建的主體。", "選擇人臉")
            if b.baseRevision != p["activeRevision"]:
                raise ApiError(409, "stale_base", "專案版本已更新，請以最新版本重新送出。", "重新整理", True)
            if store.one("SELECT id FROM jobs WHERE projectId=? AND type IN ('fit_head','style_hair') AND state IN ('queued','running','validating')", pid):
                raise ApiError(409, "job_running", "這個專案已有重建工作進行中。", "等待完成或取消")
            jid = add_job(pid, "fit_head", {**pl, "mode": b.options.mode}, p["activeRevision"])
            return jid, {"jobId": jid}

        return idempotent(idempotency_key, pid, b.model_dump(), make)

    @app.get("/v1/jobs/{jid}")
    def job(jid: str):
        return job_view(get("jobs", jid, "工作"))

    @app.post("/v1/jobs/{jid}/cancel")
    def cancel(jid: str):
        get("jobs", jid, "工作")
        return job_view(runner.cancel(jid))

    @app.get("/v1/jobs/{jid}/events")
    async def events(jid: str, req: Request, after: int = 0, last_event_id: Annotated[str | None, Header()] = None):
        get("jobs", jid, "工作")
        start = max(after, int(last_event_id) if (last_event_id or "").isdigit() else 0)

        async def stream():
            seq, idle = start, 0
            while True:
                # 先看狀態再讀事件，結束事件才不會漏掉
                j = store.one("SELECT state FROM jobs WHERE id=?", jid)
                rows = store.all("SELECT seq, data FROM events WHERE jobId=? AND seq>? ORDER BY seq", jid, seq)
                for r in rows:
                    seq, idle = r["seq"], 0
                    yield f"id: {seq}\ndata: {json.dumps({'seq': seq, **json.loads(r['data'])}, ensure_ascii=False)}\n\n"
                if not j or j["state"] not in ACTIVE or await req.is_disconnected():
                    return
                idle += 1
                if idle % 40 == 0:
                    yield ": keep-alive\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    # ---- 版本
    @app.post("/v1/projects/{pid}/revisions", status_code=201)
    def create_revision(pid: str, b: NewRevision, if_match: Annotated[str | None, Header()] = None):
        p, r = get("projects", pid, "專案"), get("revisions", b.revisionId, "版本")
        if r["projectId"] != pid:
            raise ApiError(404, "not_found", "找不到這個版本。")
        want = (if_match or "").strip('"')
        if not want:
            raise ApiError(428, "if_match_required", "需要 If-Match 指明目前版本。")

        def check():
            if (store.one("SELECT activeRevision a FROM projects WHERE id=?", pid)["a"] or "none") != want:
                raise ApiError(409, "revision_conflict", "專案已有較新的版本，未套用這次變更。", "重新整理後再試", True)

        check()
        if b.action == "adopt":
            if r["status"] != "candidate":
                raise ApiError(409, "not_candidate", "只有候選結果可以採用。")
            with store.tx():
                check()
                store.update("revisions", r["id"], status="committed", note=b.note)
                store.update("projects", pid, activeRevision=r["id"], updatedAt=time.time())
            return {"revisionId": r["id"], "number": r["number"]}
        need_space()
        rid = new_id("rev")
        dst = store.project_dir(pid) / "revisions" / rid
        shutil.copytree(store.revision_dir(r), dst)
        try:
            arts = store.all("SELECT * FROM artifacts WHERE revisionId=? AND exportId IS NULL AND purgedAt IS NULL", r["id"])
            with store.tx():
                check()
                n = store.one("SELECT MAX(number)+1 n FROM revisions WHERE projectId=?", pid)["n"]
                store.insert("revisions", **{**r, "id": rid, "number": n, "parentId": p["activeRevision"], "status": "committed", "origin": "restore",
                                             "note": b.note or f"還原自 v{r['number']:02d}", "createdAt": time.time()})
                for a in arts:
                    store.insert("artifacts", **{**a, "id": new_id("art"), "revisionId": rid, "uri": f"{pid}/revisions/{rid}/{pathlib.PurePath(a['uri']).name}"})
                store.update("projects", pid, activeRevision=rid, updatedAt=time.time())
        except BaseException:
            shutil.rmtree(dst, ignore_errors=True)
            raise
        return {"revisionId": rid, "number": n}

    def inspect(r) -> list[dict]:
        """S11：重新核對檔案摘要，並整理成錯誤（阻擋）、警告（可接受）、通過。"""
        out = []
        add = lambda id, level, title, detail, target=None: out.append({"id": id, "level": level, "title": title, "detail": detail, "target": target})
        d = store.revision_dir(r)
        bad = []
        for a in store.all("SELECT * FROM artifacts WHERE revisionId=? AND exportId IS NULL AND purgedAt IS NULL", r["id"]):
            f = store.artifact_path(a)
            if not f.is_file() or digest(f) != a["digest"]:
                bad.append(a["kind"])
        if bad:
            add("files", "error", "檔案缺失或損壞", "這個版本的檔案與紀錄不符，請還原其他版本或重新建立。")
        else:
            add("files", "ok", "檔案完整", "所有檔案摘要相符。")
        if {"qa", "params", "readback"} & set(bad):
            return out
        qa, rb = common.read_json(d / "qa.json"), common.read_json(d / "readback.json")
        g = qa["geometry"]
        ok = all(x["finite"] and x["indicesValid"] and x["normalsUnit"] and x["signedVolumePositive"] and not x["zeroAreaTriangles"] for x in g.values())
        add("geometry", "ok" if ok else "error", "網格", f"{qa['vertices']:,} 頂點、{qa['quads']:,} 四邊面、{qa['triangles']:,} 三角面。" if ok else "座標、索引、面積或法線檢查未通過。")
        add("readback", "ok" if rb["passed"] else "error", "回讀檢查", "獨立重新載入後，面數、座標與朝向一致。" if rb["passed"] else "重新載入後與原始結果不一致。")
        add("materials", "ok", "材質與 UV", _materials(qa, rb))
        for w in qa["warnings"]:
            title = {"reprojection_high": "對位誤差過高", "reprojection_review": "對位需複查", "focal_assumed": "焦距為假設值",
                     "scale_estimated": "估算尺度", "template_regions": "含推估區域", "no_hair": "沒有頭髮", "hair_cropped": "頭髮被裁切", "appearance_failed": "外觀未完成", "photo_skipped": "有照片未採用", "hair_template": "範本髮型", "hair_color": "預設髮色"}.get(w["code"], "提醒")
            add(w["code"], "warn", title, w["message"], "compare" if w["code"].startswith("reprojection") or w["code"] == "focal_assumed" else "back" if w["code"] == "template_regions" else None)
        return out

    @app.get("/v1/revisions/{rid}/checks")
    def checks(rid: str):
        c = inspect(get("revisions", rid, "版本"))
        return {"items": c, "blocked": any(x["level"] == "error" for x in c)}

    @app.post("/v1/revisions/{rid}/exports", status_code=202)
    def create_export(rid: str, b: NewExport, idempotency_key: Annotated[str | None, Header()] = None):
        def make():
            r = get("revisions", rid, "版本")
            need_space()
            c = inspect(r)
            if any(x["level"] == "error" for x in c):
                raise ApiError(422, "export_blocked", "有未修復的錯誤，無法匯出。", "查看檢查結果")
            need = {x["id"] for x in c if x["level"] == "warn"} - set(b.warningsAccepted)
            if need:
                raise ApiError(422, "warnings_not_accepted", "還有警告尚未確認。", "確認警告後匯出", warnings=sorted(need))
            p = get("projects", r["projectId"], "專案")
            jid = add_job(p["id"], "export", {"revisionId": rid, "revisionLabel": f"v{r['number']:02d}", "name": p["name"], "formats": sorted(set(b.formats)),
                                              "variants": sorted(set(b.variants)), "hair": b.hair, "warningsAccepted": sorted(set(b.warningsAccepted))}, rid)
            return jid, {"jobId": jid}

        return idempotent(idempotency_key, get("revisions", rid, "版本")["projectId"], {"r": rid, **b.model_dump()}, make)

    @app.post("/v1/revisions/{rid}/hair", status_code=202)
    def create_hair(rid: str, b: NewHair, idempotency_key: Annotated[str | None, Header()] = None):
        """在這個版本的頭上加髮型，完成後成為新版本。"""
        def make():
            r = get("revisions", rid, "版本")
            p = get("projects", r["projectId"], "專案")
            if b.baseRevision != p["activeRevision"]:
                raise ApiError(409, "stale_base", "專案版本已更新，請以最新版本重新送出。", "重新整理", True)
            if not (r["summary"] or {}).get("appearance"):
                raise ApiError(422, "no_appearance", "這個版本只有灰模，無法加上髮型。", "重新建立版本")
            need_space()
            srcs = [s for s in store.all("SELECT * FROM sources WHERE projectId=? AND purgedAt IS NULL ORDER BY createdAt", p["id"])
                    if (s["analysis"] or {}).get("selected") is not None and (b.colorSource is None or s["id"] == b.colorSource)]
            if b.colorSource and not srcs:
                raise ApiError(404, "source_missing", "找不到選用的照片。", "重新選擇照片")
            if store.one("SELECT id FROM jobs WHERE projectId=? AND type IN ('fit_head','style_hair') AND state IN ('queued','running','validating')", p["id"]):
                raise ApiError(409, "job_running", "這個專案已有工作進行中。", "等待完成或取消")
            colors = [{"id": s["id"], **transform(s), "width": s["analysis"]["width"], "box": s["analysis"]["faces"][s["analysis"]["selected"]]["box"]} for s in srcs]
            jid = add_job(p["id"], "style_hair", {"revisionId": rid, "sourceIds": r["sourceIds"], "style": b.style, "colorSources": colors, "strictColor": b.colorSource is not None}, p["activeRevision"])
            return jid, {"jobId": jid}

        return idempotent(idempotency_key, get("revisions", rid, "版本")["projectId"], {"r": rid, **b.model_dump()}, make)

    # ---- 換到角色上
    def busy(pid: str, *types: str):
        if store.one(f"SELECT id FROM jobs WHERE projectId=? AND type IN ({','.join('?' * len(types))}) AND state IN ('queued','running','validating')", pid, *types):
            raise ApiError(409, "job_running", "這個專案已有工作進行中。", "等待完成或取消")

    @app.post("/v1/projects/{pid}/bodies", status_code=202)
    def import_body(pid: str, files: Annotated[list[UploadFile], File()], rights: Annotated[str, Form()] = ""):
        """匯入已拆部件的角色：一個含多部件的 GLB，或每個部件一個 GLB。"""
        get("projects", pid, "專案")
        if rights != "confirmed":
            raise ApiError(422, "rights_required", "請先確認你有權使用這個模型。", "勾選使用權確認")
        if len(files) > MAX_MODEL_FILES:
            raise ApiError(422, "too_many_files", f"一次最多匯入 {MAX_MODEL_FILES} 個部件檔。", "合併部件後再匯入")
        if store.one("SELECT COUNT(*) n FROM bodies WHERE projectId=?", pid)["n"] >= MAX_BODIES:
            raise ApiError(422, "too_many_bodies", f"每個專案最多 {MAX_BODIES} 個角色模型。", "刪除不需要的模型")
        busy(pid, "import_body")
        need_space()
        folder = new_id("inc")
        d = store.project_dir(pid) / "incoming" / folder
        d.mkdir(parents=True)
        try:
            meta = []
            for i, f in enumerate(files):
                if f.file.read(4) != b"glTF":
                    raise ApiError(415, "bad_glb", "只能匯入 GLB 檔。", "選擇副檔名為 .glb 的檔案")
                f.file.seek(0)
                with (d / str(i)).open("wb") as o:
                    shutil.copyfileobj(f.file, o)
                meta.append({"name": pathlib.PurePath((f.filename or "").replace("\\", "/")).stem[:80] or f"部件 {i + 1}"})
            jid = add_job(pid, "import_body", {"folder": folder, "files": meta, "name": meta[0]["name"] if len(meta) == 1 else f"{len(meta)} 個部件的角色"})
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        runner.submit(jid)
        return {"jobId": jid}

    @app.patch("/v1/bodies/{bid}")
    def edit_body(bid: str, b: EditBody):
        o = get("bodies", bid, "模型")
        v = b.model_dump(exclude_none=True)
        if "roles" in v:
            if set(v["roles"]) - set(o["roles"]):
                raise ApiError(422, "invalid_request", "部件不存在。", "重新整理")
            v["roles"] = {**o["roles"], **v["roles"]}
        if v:
            store.update("bodies", bid, **v)
            store.touch(o["projectId"])
        return get("bodies", bid, "模型")

    @app.delete("/v1/bodies/{bid}", status_code=204)
    def delete_body(bid: str):
        """只刪匯入的模型；已換好的角色是獨立檔案，不受影響。"""
        o = get("bodies", bid, "模型")
        busy(o["projectId"], "swap_head")
        with store.tx():
            store.db.execute("DELETE FROM bodies WHERE id=?", (bid,))
            store.touch(o["projectId"])
        shutil.rmtree(store.body_dir(o), ignore_errors=True)

    @app.post("/v1/bodies/{bid}/characters", status_code=202)
    def create_character(bid: str, b: NewCharacter, idempotency_key: Annotated[str | None, Header()] = None):
        o = get("bodies", bid, "模型")

        def make():
            r = get("revisions", b.revisionId, "版本")
            if r["projectId"] != o["projectId"]:
                raise ApiError(404, "not_found", "找不到這個版本。")
            look = (r["summary"] or {}).get("appearance")
            if not look:
                raise ApiError(422, "no_appearance", "這個版本只有灰模，無法換到角色上。", "重新建立版本")
            if "head" not in o["roles"].values():
                raise ApiError(422, "no_head_part", "還沒有指定哪個部件是原本的頭。", "在部件清單選擇「頭（替換）」")
            if b.options.hair == "head" and not look.get("hair"):
                raise ApiError(422, "no_own_hair", "這個版本還沒有髮型。", "先加上髮型，或改用角色的頭髮")
            if store.one("SELECT COUNT(*) n FROM characters WHERE projectId=?", o["projectId"])["n"] >= MAX_CHARACTERS:
                raise ApiError(422, "too_many_characters", f"每個專案最多保留 {MAX_CHARACTERS} 個換臉結果。", "刪除不需要的結果")
            busy(o["projectId"], "swap_head")
            need_space()
            jid = add_job(o["projectId"], "swap_head", {"bodyId": bid, "revisionId": r["id"], "roles": o["roles"], "options": b.options.model_dump()}, r["id"])
            return jid, {"jobId": jid}

        return idempotent(idempotency_key, o["projectId"], {"b": bid, **b.model_dump()}, make)

    @app.patch("/v1/characters/{cid}")
    def edit_character(cid: str, b: EditCharacter):
        get("characters", cid, "角色")
        store.update("characters", cid, tone=b.tone.model_dump())
        return get("characters", cid, "角色")

    @app.delete("/v1/characters/{cid}", status_code=204)
    def delete_character(cid: str):
        c = get("characters", cid, "角色")
        with store.tx():
            store.db.execute("DELETE FROM characters WHERE id=?", (cid,))
            store.touch(c["projectId"])
        shutil.rmtree(store.character_dir(c), ignore_errors=True)

    @app.post("/v1/characters/{cid}/exports", status_code=202)
    def export_character(cid: str, idempotency_key: Annotated[str | None, Header()] = None):
        c = get("characters", cid, "角色")

        def make():
            busy(c["projectId"], "export_character")
            need_space()
            jid = add_job(c["projectId"], "export_character", {"characterId": cid, "name": get("projects", c["projectId"], "專案")["name"], "tone": c["tone"]})
            return jid, {"jobId": jid}

        return idempotent(idempotency_key, c["projectId"], {"c": cid, "tone": c["tone"]}, make)

    def model_file(folder: pathlib.Path, name: str, download: str | None = None):
        f = folder / name
        if not f.is_file():
            raise ApiError(404, "not_found", "找不到這個檔案。", "重新匯出")
        mime = {"glb": "model/gltf-binary", "jpg": "image/jpeg", "zip": "application/zip"}[name.rsplit(".", 1)[1]]
        return FileResponse(f, media_type=mime, filename=download, headers={"Cache-Control": "no-store"})

    @app.get("/v1/bodies/{bid}/{name}")
    def body_file(bid: str, name: Literal["model.glb", "thumb.jpg"]):
        return model_file(store.body_dir(get("bodies", bid, "模型")), name)

    @app.get("/v1/characters/{cid}/{name}")
    def character_file(cid: str, name: Literal["character.glb", "thumb.jpg", "package.zip"]):
        c = get("characters", cid, "角色")
        title = "".join(x if x.isalnum() or x in "-_ " else "_" for x in get("projects", c["projectId"], "專案")["name"]).strip()
        return model_file(store.character_dir(c), name, f"{title}_角色.zip" if name == "package.zip" else None)

    @app.get("/v1/artifacts/{aid}")
    def artifact(aid: str):
        a = get("artifacts", aid, "檔案")
        f = store.artifact_path(a)
        if a["purgedAt"] or not f.is_file():
            raise ApiError(410, "artifact_gone", "這個檔案已被清除。", "重新匯出或重新建立")
        name = None
        if a["kind"] == "package":
            r, p = get("revisions", a["revisionId"], "版本"), get("projects", a["projectId"], "專案")
            name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in p["name"]).strip() + f"_v{r['number']:02d}.zip"
        # 含照片的檔案不進瀏覽器快取，刪除後才不會從快取取回
        cache = "no-store" if a["kind"] in PHOTO_KINDS else "private, max-age=31536000, immutable"
        return FileResponse(f, media_type=a["mime"], filename=name, headers={"Cache-Control": cache})

    @app.post("/v1/exports/{eid}/reveal", status_code=204)
    def reveal(eid: str):
        e = get("exports", eid, "匯出")
        f = store.artifact_path(get("artifacts", e["artifactIds"][0], "檔案"))
        if sys.platform != "darwin" or not f.is_file():
            raise ApiError(422, "reveal_unavailable", "無法開啟資料夾，請改用下載。", "下載")
        subprocess.run(["open", "-R", str(f)], check=False)

    ui = common.ROOT / "apps/studio/out"
    if ui.is_dir():
        app.mount("/", StaticFiles(directory=ui, html=True))
    return app
