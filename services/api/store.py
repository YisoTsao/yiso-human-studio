"""SQLite 與專案檔案。資料列提交是唯一的成功標記；沒有對應資料列的資料夾一律視為殘檔。"""
from __future__ import annotations

import contextlib
import json
import pathlib
import shutil
import sqlite3
import threading
import time
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, ownerId TEXT NOT NULL, name TEXT NOT NULL, purpose TEXT NOT NULL,
  retention TEXT NOT NULL, activeRevision TEXT, pinned INTEGER DEFAULT 0, archived INTEGER DEFAULT 0, createdAt REAL, updatedAt REAL);
CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY, projectId TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  digest TEXT, mime TEXT, width INTEGER, height INTEGER, bytes INTEGER, orientation INTEGER, focal35 REAL,
  rotate INTEGER DEFAULT 0, crop TEXT, face INTEGER, excluded INTEGER DEFAULT 0, isMain INTEGER DEFAULT 0, angle TEXT,
  rights TEXT NOT NULL, transformVersion INTEGER DEFAULT 0, analysis TEXT, purgeAt REAL, purgedAt REAL, createdAt REAL);
CREATE TABLE IF NOT EXISTS revisions(id TEXT PRIMARY KEY, projectId TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  number INTEGER, parentId TEXT, schemaVersion INTEGER, modelVersion TEXT, topologyId TEXT, sourceIds TEXT, status TEXT,
  origin TEXT, note TEXT, summary TEXT, jobId TEXT, createdAt REAL);
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, projectId TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  revisionId TEXT, type TEXT, inputDigest TEXT, payload TEXT, state TEXT, stage TEXT, progress REAL, attempt INTEGER DEFAULT 1,
  heartbeat REAL, errorCode TEXT, error TEXT, outputRefs TEXT, createdAt REAL, startedAt REAL, finishedAt REAL);
CREATE TABLE IF NOT EXISTS events(jobId TEXT REFERENCES jobs(id) ON DELETE CASCADE, seq INTEGER, data TEXT, PRIMARY KEY(jobId, seq));
CREATE TABLE IF NOT EXISTS artifacts(id TEXT PRIMARY KEY, projectId TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  revisionId TEXT, exportId TEXT, kind TEXT, uri TEXT, mime TEXT, bytes INTEGER, digest TEXT, validation TEXT, provenance TEXT, purgedAt REAL);
CREATE TABLE IF NOT EXISTS exports(id TEXT PRIMARY KEY, projectId TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  revisionId TEXT, presetVersion INTEGER, artifactIds TEXT, warningsAccepted TEXT, reportId TEXT, createdAt REAL);
CREATE TABLE IF NOT EXISTS bodies(id TEXT PRIMARY KEY, projectId TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  name TEXT, info TEXT, roles TEXT, createdAt REAL);
CREATE TABLE IF NOT EXISTS characters(id TEXT PRIMARY KEY, projectId TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  bodyId TEXT, revisionId TEXT, options TEXT, info TEXT, tone TEXT, packageAt REAL, packageTone TEXT, createdAt REAL);
CREATE TABLE IF NOT EXISTS idempotency(key TEXT PRIMARY KEY, digest TEXT, status INTEGER, body TEXT, projectId TEXT, createdAt REAL);
CREATE TABLE IF NOT EXISTS purges(id TEXT PRIMARY KEY, state TEXT, createdAt REAL, finishedAt REAL);
"""
JSON_FIELDS = {"crop", "analysis", "sourceIds", "summary", "payload", "error", "outputRefs", "artifactIds", "warningsAccepted", "validation", "info", "roles", "options", "tone", "packageTone"}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class Store:
    def __init__(self, root: pathlib.Path):
        self.root = pathlib.Path(root)
        self.files = self.root / "projects"
        self.files.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.root / "studio.db", check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA secure_delete=ON")
        self.db.executescript(SCHEMA)

    def close(self):
        with self.lock:
            self.db.close()

    @contextlib.contextmanager
    def tx(self):
        with self.lock:
            if self.db.in_transaction:  # 已在外層交易內
                yield
                return
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.db.execute("COMMIT")

    @staticmethod
    def _row(r):
        return {k: json.loads(v) if k in JSON_FIELDS and v is not None else v for k, v in dict(r).items()}

    @staticmethod
    def _enc(k, v):
        return json.dumps(v, ensure_ascii=False) if k in JSON_FIELDS and v is not None else v

    def all(self, sql: str, *a) -> list[dict]:
        with self.lock:
            return [self._row(r) for r in self.db.execute(sql, a).fetchall()]

    def one(self, sql: str, *a) -> dict | None:
        r = self.all(sql, *a)
        return r[0] if r else None

    def insert(self, table: str, **v) -> dict:
        with self.lock:
            self.db.execute(f"INSERT INTO {table}({','.join(v)}) VALUES({','.join('?' * len(v))})", [self._enc(k, x) for k, x in v.items()])
        return v

    def update(self, table: str, id: str, **v) -> None:
        with self.lock:
            self.db.execute(f"UPDATE {table} SET {','.join(k + '=?' for k in v)} WHERE id=?", [*(self._enc(k, x) for k, x in v.items()), id])

    def touch(self, pid: str) -> None:
        self.update("projects", pid, updatedAt=time.time())

    def body_dir(self, b: dict) -> pathlib.Path:
        return self.files / b["projectId"] / "bodies" / b["id"]

    def character_dir(self, c: dict) -> pathlib.Path:
        return self.files / c["projectId"] / "characters" / c["id"]

    # 路徑只由資料庫內的 ID 組成，從不接受使用者字串
    def project_dir(self, pid: str) -> pathlib.Path:
        return self.files / pid

    def source_dir(self, s: dict) -> pathlib.Path:
        return self.files / s["projectId"] / "sources" / s["id"]

    def revision_dir(self, r: dict) -> pathlib.Path:
        return self.files / r["projectId"] / "revisions" / r["id"]

    def artifact_path(self, a: dict) -> pathlib.Path:
        p = (self.files / a["uri"]).resolve()
        if not p.is_relative_to(self.files.resolve()):
            raise PermissionError
        return p

    def sweep(self) -> None:
        """啟動時清掉沒有提交的殘檔與已刪除專案的資料夾。"""
        known = {r["id"] for r in self.all("SELECT id FROM projects")}
        for d in self.files.iterdir():
            if not d.is_dir():
                continue
            if d.name not in known:
                shutil.rmtree(d, ignore_errors=True)
                continue
            shutil.rmtree(d / "tmp", ignore_errors=True)
            shutil.rmtree(d / "incoming", ignore_errors=True)
            for sub, table in (("revisions", "revisions"), ("exports", "exports"), ("sources", "sources"), ("bodies", "bodies"), ("characters", "characters")):
                ids = {r["id"] for r in self.all(f"SELECT id FROM {table} WHERE projectId=?", d.name)}
                for x in (d / sub).iterdir() if (d / sub).is_dir() else ():
                    if x.name not in ids:
                        shutil.rmtree(x, ignore_errors=True)
        for p in self.all("SELECT * FROM purges WHERE state='running'"):
            self.update("purges", p["id"], state="succeeded", finishedAt=time.time())
        with self.lock:
            self.db.execute("DELETE FROM idempotency WHERE createdAt<?", (time.time() - 86400 * 7,))
