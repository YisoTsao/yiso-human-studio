"""下載 GNM v4 官方權重（可續傳、核對 SHA-256）。

用法：python -m tools.fetch_models [--check]
下載前會列出來源與容量；完成後即可斷網使用。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import pathlib
import shutil
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = pathlib.Path(os.environ.get("YHS_MODELS_DIR", ROOT / "models"))
HF = "https://huggingface.co/google"

FILES = [
    ("GNM Head v4 形狀模型", f"{HF}/gnm-v4/resolve/main/v4_0/gnm_head.npz", "v4_0/gnm_head.npz"),
    ("GNM OpenXR Head v4（68 表情）", f"{HF}/gnm-v4/resolve/main/v4_0/gnm_openxr_head.npz", "v4_0/gnm_openxr_head.npz"),
    ("GNM Body v4 預覽版", f"{HF}/gnm-v4/resolve/main/v4_0/gnm_body.npz", "v4_0/gnm_body.npz"),
    ("GLR 特徵點（輕量）", f"{HF}/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite", "prediction/v4_0/landmarks/head/edge_xxs/model.tflite"),
    ("GLR 輕量 metadata", f"{HF}/glr-v4/resolve/main/v4_0/tflite/glr_head_small/metadata.json", "prediction/v4_0/landmarks/head/edge_xxs/metadata.json"),
    ("GLR 特徵點（高精度）", f"{HF}/glr-v4/resolve/main/v4_0/tflite/glr_head_large/model.tflite", "prediction/v4_0/landmarks/head/vit_large/model.tflite"),
    ("GLR 高精度 metadata", f"{HF}/glr-v4/resolve/main/v4_0/tflite/glr_head_large/metadata.json", "prediction/v4_0/landmarks/head/vit_large/metadata.json"),
    ("GMR 網格回歸", f"{HF}/gmr-v4/resolve/main/v4_0/tflite/gmr_head/model.tflite", "prediction/v4_0/gmr/head/vit_large/model.tflite"),
    ("GMR metadata", f"{HF}/gmr-v4/resolve/main/v4_0/tflite/gmr_head/metadata.json", "prediction/v4_0/gmr/head/vit_large/metadata.json"),
]
SEG = "segmentation/selfie_multiclass_256x256.tflite"
FILES.append(("MediaPipe 頭髮與皮膚分割", "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite", SEG))
PINNED = {SEG: "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"}  # 來源不提供 SHA-256，改用固定值
LOCK = MODELS / "models.lock.json"


def _head(url: str) -> tuple[int, str | None]:
    """回傳 (大小, sha256)。LFS 檔的 X-Linked-Etag 就是 SHA-256。"""
    sha, size = None, 0

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "gnm-client-python"})
    try:
        r = opener.open(req, timeout=30)
        headers = r.headers
    except urllib.error.HTTPError as e:  # 302 會落在這裡
        if e.code not in (301, 302, 307, 308):
            raise
        headers = e.headers
    tag = (headers.get("X-Linked-Etag") or "").strip('"')
    if len(tag) == 64:
        sha = tag
    size = int(headers.get("X-Linked-Size") or headers.get("Content-Length") or 0)
    return size, sha


def _sha(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def fetch(item) -> dict:
    name, url, rel = item
    dst = MODELS / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    size, sha = _head(url)
    sha = sha or PINNED.get(rel)
    part = dst.with_suffix(dst.suffix + ".part")
    if not dst.exists():
        for attempt in range(3):  # 首次＋最多自動重試兩次
            have = part.stat().st_size if part.exists() else 0
            if sha and have == size:
                break
            headers = {"User-Agent": "gnm-client-python"}
            if have:
                headers["Range"] = f"bytes={have}-"
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                    mode = "ab" if have and r.status == 206 else "wb"
                    with part.open(mode) as f:
                        shutil.copyfileobj(r, f, 1 << 20)
                break
            except Exception as e:  # noqa: BLE001
                print(f"  {name} 第 {attempt + 1} 次失敗：{e}", flush=True)
                if attempt == 2:
                    raise
        digest = _sha(part)
        if sha and digest != sha:
            part.unlink()
            raise RuntimeError(f"{name} 摘要不符，已移除殘檔")
        part.replace(dst)
    else:
        digest = _sha(dst)
        if sha and digest != sha:
            raise RuntimeError(f"{rel} 與官方摘要不符，請刪除後重新下載")
    print(f"完成 {name}  {dst.stat().st_size / 1e6:.1f} MB", flush=True)
    return {"file": rel, "url": url, "bytes": dst.stat().st_size, "sha256": digest, "license": "Apache-2.0"}


def missing() -> list[str]:
    return [rel for _, _, rel in FILES if not (MODELS / rel).exists()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只檢查缺項，不連網")
    a = ap.parse_args()
    if a.check:
        m = missing()
        print("權重齊全" if not m else "缺少：\n  " + "\n  ".join(m))
        return 1 if m else 0
    print("來源：Hugging Face google/gnm-v4、glr-v4、gmr-v4，以及 Google MediaPipe（皆為 Apache-2.0），合計約 4 GB")
    with cf.ThreadPoolExecutor(3) as ex:
        out = list(ex.map(fetch, FILES))
    LOCK.write_text(json.dumps(out, indent=2, ensure_ascii=False), "utf-8")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
