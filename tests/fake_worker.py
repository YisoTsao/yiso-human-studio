"""測試替身：不做推論。analyze 與 fit_head 回傳預先合成的資料，只驗證服務流程，不計入模型驗收。

行為由 FAKE_DIR/mode 控制：ok、slow、crash、oom、noface、multi、error。export 一律走真實程式。
"""
import json
import os
import pathlib
import shutil
import signal
import sys
import time

spec, out = json.loads(pathlib.Path(sys.argv[1]).read_text()), pathlib.Path(sys.argv[2])
fake = pathlib.Path(os.environ["FAKE_DIR"])
mode = (fake / "mode").read_text() if (fake / "mode").exists() else "ok"
say = lambda stage, code=None, progress=None, **k: print("@@" + json.dumps({"stage": stage, "messageCode": code or stage, "progress": progress, "elapsed": 0, **k}), flush=True)

if spec["type"] in ("export", "style_hair", "import_body", "swap_head", "export_character"):
    from workers import common, jobs

    try:
        jobs.run(spec, out)
    except common.JobError as e:  # 與 workers.gnm job 相同的回報方式
        say("failed", e.code, message=e.message, action=e.action, retryable=e.retryable)
        sys.exit(2)
elif spec["type"] == "analyze":
    n = {"noface": 0, "multi": 2}.get(mode, 1)
    face = spec["source"]["face"]
    sel = (face if face is not None else 0 if n == 1 else None) if n else None
    (out / "analysis.json").write_text(json.dumps({"width": 100, "height": 100, "faceCount": n, "faces": [{"box": [1, 1, 9, 9], "confidence": 1}] * n,
                                                   "selected": sel, "checks": [], "angle": "front" if n else None, "landmarks": []}))
else:
    say("landmarks")
    say("refine", "optimizing", 0.5)
    if mode == "slow":
        (out / "half.glb").write_bytes(b"x")
        time.sleep(60)
    if mode == "crash":
        sys.exit(3)
    if mode == "oom":
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == "error":
        say("failed", "no_face", message="沒有找到清楚的人臉", action="換照片", retryable=False)
        sys.exit(2)
    while (fake / "hold").exists():
        time.sleep(0.05)
    say("validating", "readback")
    for f in (fake / "result").iterdir():
        shutil.copy(f, out / f.name)
say("done", "succeeded", 1.0)
