"""命令列。

python -m workers.gnm fit --input 照片 --out 資料夾 [--mode fast|refined] [--face N] [--rotate 90] [--crop x0,y0,x1,y1]
python -m workers.gnm verify 資料夾
python -m workers.gnm job 工作.json 輸出資料夾      （供本機服務呼叫）
"""
from __future__ import annotations

import argparse
import errno
import json
import pathlib
import resource
import sys
import time

from workers import common


def main() -> int:
    common.utf8_stdout()
    ap = argparse.ArgumentParser(prog="workers.gnm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="單照重建")
    f.add_argument("--input", required=True)
    f.add_argument("--side", action="append", default=[], help="同一人的其他角度照片，可重複使用")
    f.add_argument("--out", required=True)
    f.add_argument("--mode", choices=["fast", "refined"], default="refined")
    f.add_argument("--hair", action="store_true", help="由照片推估髮型（實驗中，預設只輸出頭部）")
    f.add_argument("--face", type=int, help="多臉時指定主體編號（由 0 起，依臉寬排序）")
    f.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0)
    f.add_argument("--crop", type=lambda s: [float(v) for v in s.split(",")])
    v = sub.add_parser("verify", help="獨立回讀檢查")
    v.add_argument("folder")
    j = sub.add_parser("job", help="執行服務派送的工作")
    j.add_argument("spec")
    j.add_argument("out")
    a = ap.parse_args()
    try:
        if a.cmd == "job":
            from workers import jobs

            jobs.run(common.read_json(a.spec), pathlib.Path(a.out))
            common.report("done", "succeeded", 1.0)
            return 0
        if a.cmd == "verify":
            from workers.gnm import verify

            r = verify.verify(a.folder)
            common.write_json(pathlib.Path(a.folder) / "readback.json", r)
            print(json.dumps(r, indent=2))
            return 0 if r["passed"] else 1
        t = time.time()
        src, sides = pathlib.Path(a.input), [pathlib.Path(x) for x in a.side]
        if not all(x.is_file() for x in (src, *sides)):
            raise common.JobError("missing_input", "找不到輸入照片。", "確認檔案位置")
        from workers.gnm import pipeline

        qa = pipeline.reconstruct(src.read_bytes(), a.out, mode=a.mode, face=a.face, rotate=a.rotate, crop=a.crop, extra=[{"data": x.read_bytes()} for x in sides], with_hair=a.hair)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
        qa["timings"]["total"] = round(time.time() - t, 2)
        qa["peakMemoryGB"] = round(rss, 2)
        common.write_json(pathlib.Path(a.out) / "qa.json", qa)
        common.report("done", "succeeded", 1.0, status=qa["status"])
        return 0
    except common.JobError as e:
        common.report("failed", e.code, message=e.message, action=e.action, retryable=e.retryable)
        return 2
    except MemoryError:
        common.report("failed", "out_of_memory", message="記憶體不足，請關閉其他程式或改用快速預覽。", action="改用快速預覽", retryable=True)
        return 2
    except OSError as e:
        if e.errno != errno.ENOSPC:
            raise
        common.report("failed", "disk_full", message="磁碟空間不足，上次成功的版本不受影響。", action="清出空間後重試", retryable=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
