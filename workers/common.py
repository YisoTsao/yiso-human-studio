"""共用路徑、環境與進度回報。必須在匯入 gnm／jax 之前載入。"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = pathlib.Path(os.environ.get("YHS_MODELS_DIR", ROOT / "models"))
os.environ.setdefault("GNM_CACHE_DIR", str(MODELS))
os.environ.setdefault("GNM_PREDICTION_CACHE_DIR", str(MODELS / "prediction"))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

GNM_COMMIT = "69a73d4e70c0daacdb2af9e71cc8e52260868781"
M2H_COMMIT = "7024f0399b3382e0c490a2a0fcf12e113f9886e9"
MODEL_VERSION = "gnm-v4_0"
SCHEMA_VERSION = 1

_t0 = time.time()


class JobError(Exception):
    """有明確代碼的失敗；訊息給使用者看，不含路徑。"""

    def __init__(self, code: str, message: str, action: str = "", retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.action, self.retryable = code, message, action, retryable


def report(stage: str, code: str = "", progress: float | None = None, **extra) -> None:
    """一行一筆 JSON，由工作服務轉成 SSE。只有可量測時才給 progress。"""
    print("@@" + json.dumps({"stage": stage, "messageCode": code or stage, "progress": progress,
                             "elapsed": round(time.time() - _t0, 2), **extra}, ensure_ascii=False), flush=True)


def write_json(path, obj) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(p)


def read_json(path):
    return json.loads(pathlib.Path(path).read_text("utf-8"))


def utf8_stdout() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
