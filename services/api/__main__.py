"""啟動器：檢查環境 → 啟動本機服務 → 開瀏覽器。用法：python -m services.api [--port 8765] [--no-browser]"""
from __future__ import annotations

import argparse
import logging
import os
import pathlib
import secrets
import shutil
import socket
import sys
import threading
import webbrowser

from workers import common


def preflight() -> list[str]:
    from tools import fetch_models

    bad = []
    if sys.version_info[:2] != (3, 12):
        bad.append("需要 Python 3.12，請執行 tools/setup.sh")
    if fetch_models.missing():
        bad.append("缺少模型權重，請執行 .venv/bin/python -m tools.fetch_models（約 4 GB，來源 Hugging Face google/gnm-v4）")
    if not (common.ROOT / "vendor/GNM/LICENSE").is_file():
        bad.append("缺少 GNM 原始碼，請執行 tools/setup.sh")
    if not (common.ROOT / "apps/studio/out/index.html").is_file():
        bad.append("介面尚未建置，請執行 bun install && bun run build")
    if shutil.disk_usage(common.ROOT).free < 1_000_000_000:
        bad.append("可用磁碟空間不足 1 GB")
    return bad


def main() -> int:
    common.utf8_stdout()
    ap = argparse.ArgumentParser(prog="services.api")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path(os.environ.get("YHS_DATA_DIR", common.ROOT / "data")))
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    bad = preflight()
    if bad:
        print("無法啟動：\n  - " + "\n  - ".join(bad))
        return 1
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", a.port)) == 0:
            print(f"連接埠 {a.port} 已被使用。若工作室已開啟，請回到原本的視窗；否則加上 --port 換一個。")
            return 1
    import uvicorn

    from services.api.app import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # 測試可指定權杖；平常每次啟動都重新產生
    token = os.environ.get("YHS_TOKEN") or secrets.token_urlsafe(32)
    a.data.mkdir(parents=True, exist_ok=True)
    os.chmod(a.data, 0o700)
    url = f"http://127.0.0.1:{a.port}/#token={token}"
    print(f"Yiso Human Studio：{url}", flush=True)
    if not a.no_browser:
        threading.Timer(1, webbrowser.open, [url]).start()
    uvicorn.run(create_app(a.data, token), host="127.0.0.1", port=a.port, access_log=False, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
