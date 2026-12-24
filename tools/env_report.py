"""環境紀錄：GNM commit、權重摘要、授權、Python 與平台。用法：python -m tools.env_report [--out 檔案]"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import subprocess
import sys

from tools import fetch_models
from workers import common


def _run(*cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except OSError:
        return ""


def collect() -> dict:
    gnm = common.ROOT / "vendor/GNM"
    commit = _run("git", "-C", str(gnm), "rev-parse", "HEAD")
    pk = ["google-gnm", "jax", "jaxlib", "numpy", "ai-edge-litert", "mitsuba", "drjit", "numba", "opencv-python", "trimesh", "fastapi"]
    return {"platform": platform.platform(), "machine": platform.machine(), "chip": _run("sysctl", "-n", "machdep.cpu.brand_string"),
            "memoryGB": round(int(_run("sysctl", "-n", "hw.memsize") or 0) / 2**30), "python": platform.python_version(),
            "bun": _run("bun", "--version"), "gnmCommit": commit, "gnmCommitExpected": common.GNM_COMMIT,
            "gnmCommitMatches": commit == common.GNM_COMMIT, "gnmLicense": "Apache-2.0", "modelVersion": common.MODEL_VERSION,
            "missingWeights": fetch_models.missing(),
            "weights": json.loads(fetch_models.LOCK.read_text("utf-8")) if fetch_models.LOCK.exists() else [],
            "packages": {p: md.version(p) for p in pk}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    r = collect()
    if a.out:
        common.write_json(a.out, r)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    sys.exit(0 if r["gnmCommitMatches"] and not r["missingWeights"] else 1)
