"""服務派送的工作：analyze、fit_head、style_hair、export，以及角色換臉的 import_body、swap_head、export_character。只寫入指定的暫存資料夾，由服務決定是否提交。"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import zipfile

import numpy as np

from workers import common
from workers.common import JobError, report


def run(spec: dict, out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    {"analyze": _analyze, "fit_head": _fit, "style_hair": _style, "export": _export, "import_body": _import_body, "swap_head": _swap,
     "export_character": _export_character}[spec["type"]](spec, out)


def _analyze(spec, out):
    from workers.gnm import analyze, imageio

    report("quality", "analyze")
    s = spec["source"]
    img, _ = imageio.load(pathlib.Path(s["path"]).read_bytes(), s["rotate"], s["crop"])
    common.write_json(out / "analysis.json", analyze.analyze(img, s["face"]))


def _fit(spec, out):
    from workers.gnm import pipeline, verify

    s = spec["source"]
    pipeline.reconstruct(pathlib.Path(s["path"]).read_bytes(), out, mode=spec["mode"], face=s["face"], rotate=s["rotate"], crop=s["crop"],
                         extra=[{"data": pathlib.Path(x["path"]).read_bytes(), "face": x["face"], "rotate": x["rotate"], "crop": x["crop"]} for x in spec.get("more", [])])
    report("validating", "readback")
    r = verify.verify(out)
    common.write_json(out / "readback.json", r)
    if not r["passed"]:
        raise JobError("readback_failed", "重新載入模型時與原始結果不一致，未建立新版本。", "重試", True)


def _style(spec, out):
    """在既有版本上加頭髮，存成新版本；臉型與皮膚原封不動。"""
    from workers.gnm import imageio, verify
    from workers.hair import dress

    src = pathlib.Path(spec["revisionDir"])
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, out / f.name)
    photos = []
    for s in spec.get("colorSources", []):
        f = pathlib.Path(s["path"])
        if f.is_file():
            img, _ = imageio.load(f.read_bytes(), s["rotate"], s["crop"])
            k = img.shape[1] / s["width"]
            photos.append((img, [v * k for v in s["box"]]))
    dress.run(out, photos, strict=spec.get("strictColor", False))
    report("validating", "readback")
    r = verify.verify(out)
    common.write_json(out / "readback.json", r)
    if not r["passed"]:
        raise JobError("readback_failed", "重新載入模型時與原始結果不一致，未建立新版本。", "重試", True)


def _import_body(spec, out):
    """合併匯入的部件檔；原檔由服務在工作結束後刪除。"""
    from workers.character import swap

    swap.imported([(f["name"], pathlib.Path(f["path"]).read_bytes()) for f in spec["files"]], out)


def _swap(spec, out):
    from workers.character import swap

    swap.assemble(spec["revisionDir"], (pathlib.Path(spec["bodyDir"]) / "model.glb").read_bytes(), spec["roles"], spec["options"], out)


def _export_character(spec, out):
    """把色調烘進貼圖 → 獨立重新載入 → 打包。"""
    from workers.character import glb, swap, tone
    from workers.gnm import pipeline

    src = pathlib.Path(spec["characterDir"])
    info = common.read_json(src / "character.json")
    report("export", "tone")
    d = tone.bake(glb.read((src / "character.glb").read_bytes()), spec["tone"])
    tmp = out / "work"
    tmp.mkdir()
    (tmp / "character.glb").write_bytes(glb.write(d))
    report("export", "preview")
    pipeline.write_image(tmp / "preview.png", np.hstack([swap.closeup(d, info["focus"], y, 640) for y in (0, 45, 180)]))
    report("validating", "readback")
    c = swap.check(tmp / "character.glb", set())
    if not c["passed"] or c["triangles"] != info["triangles"]:
        raise JobError("readback_failed", "重新載入角色時發現不一致，沒有匯出。", "重試", True)
    groomed, own = bool(info["strands"]), info["hair"] == "head"
    notes = ["臉部貼圖取自照片，看得出當事人的臉。", "角色其他部件來自你匯入的模型，授權依原模型的規定。", "色調已寫入貼圖。"]
    if info["rigged"]:
        notes.append("新的頭與頭髮剛性跟隨原本的頭骨；原頭部的表情形變與頭髮骨架不保留。")
    files = {"character.glb": (tmp / "character.glb").read_bytes(), "preview.png": (tmp / "preview.png").read_bytes(),
             "licenses/GNM-LICENSE.txt": (common.ROOT / "vendor/GNM/LICENSE").read_bytes(),
             "licenses/NOTICE.txt": ("Head topology and shape model: GNM Head v4, Copyright Google LLC, Apache-2.0.\n"
                                     f"https://github.com/google/GNM  commit {common.GNM_COMMIT}\n"
                                     "Hair and skin segmentation: MediaPipe Selfie Multiclass, Copyright Google LLC, Apache-2.0 (used for processing, not included).\n"
                                     + (f"Hair strands generated with mesh-2-hair, Copyright (c) 2026 VibeGameEngine, MIT.\nhttps://github.com/vibegameengine/mesh-2-hair  commit {common.M2H_COMMIT}\n" if groomed or own else "")
                                     + "Body, clothing and other parts: supplied by the user; their original licence applies.\n").encode()}
    if groomed or own:
        files["licenses/mesh-2-hair-LICENSE.txt"] = (common.ROOT / "vendor/mesh-2-hair/LICENSE").read_bytes()
    files["manifest.json"] = _j({"schemaVersion": common.SCHEMA_VERSION, "name": spec["name"], "up": "+Y", "modelVersion": common.MODEL_VERSION, "hair": info["hair"], "tone": spec["tone"],
                                 "align": info["align"], "warnings": info["warnings"], "notes": notes, "readback": c,
                                 "files": [{"path": k, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for k, b in sorted(files.items())]})
    with zipfile.ZipFile(out / "package.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in sorted(files.items()):
            z.writestr(k, b)
    with zipfile.ZipFile(out / "package.zip") as z:
        if z.testzip():
            raise JobError("package_corrupt", "交付包寫入不完整。", "重試", True)
    shutil.rmtree(tmp)


def _export(spec, out):
    """寫暫存 → 重新載入驗證 → 打包。原照、疊圖與可重建外型的參數不進交付包。"""
    from workers.appearance import build
    from workers.gnm import export, verify

    rev = pathlib.Path(spec["revisionDir"])
    p = np.load(rev / "params.npz")
    from workers.gnm import model

    if str(p["topology_id"]) != model.topology_id():
        raise JobError("incompatible_topology", "這個版本使用另一個頭部模型，無法匯出。", "重新建立版本")
    report("export", "write_mesh")
    qa = common.read_json(rev / "qa.json")
    look = build.load(rev)
    # split：完整模型之外，另附單獨的頭部與頭髮；none：不含頭髮
    has_hair = bool(look and "cards" in look["meshes"]["neutral"])
    mode = spec.get("hair", "split") if has_hair else "none"
    if has_hair and mode == "none":
        look = {"images": {k: b for k, b in look["images"].items() if k != "hair.png"}, "meshes": {v: {"lash": m["lash"]} for v, m in look["meshes"].items()}}
    files: dict[str, bytes] = {}
    checks = {}
    tmp = out / "work"
    tmp.mkdir()
    for variant in spec["variants"]:
        v = p[f"{variant}_vertices"]
        if "glb" in spec["formats"]:
            f = tmp / f"{variant}.glb"
            export.write_glb(f, v, {"variant": variant}, look, variant)
            checks[f.name] = verify.check_glb(f, v, p["quads"])
            files[f"model/{f.name}"] = f.read_bytes()
            for part in ("head", "hair") if mode == "split" else ():
                f = tmp / f"{variant}_{part}.glb"
                export.write_glb(f, v, {"variant": variant, "part": part}, look, variant, part)
                checks[f.name] = verify.check_glb(f, v, p["quads"]) if part == "head" else verify.check_look(f, True)
                files[f"model/{f.name}"] = f.read_bytes()
        if "obj" in spec["formats"]:
            f = tmp / f"{variant}.obj"
            export.write_obj(f, v, look)
            checks[f.name] = verify.check_obj(f, v, p["quads"])
            files[f"model/{f.name}"] = f.read_bytes()
            files[f"model/{variant}.mtl"] = f.with_suffix(".mtl").read_bytes()
            if look:
                for part, keys in (("lashes", ("lash",)), *([("hair", build.HAIR)] if mode != "none" else [])):
                    h = tmp / f"{variant}_{part}.obj"
                    export.write_hair_obj(h, look, variant, keys)
                    files[f"model/{h.name}"], files[f"model/{h.stem}.mtl"] = h.read_bytes(), h.with_suffix(".mtl").read_bytes()
    if look:
        files |= {f"model/textures/{n}": b for n, b in look["images"].items()}
    report("validating", "readback")
    bad = [k for k, c in checks.items() if not c["passed"]]
    if bad:
        raise JobError("readback_failed", f"重新載入 {'、'.join(bad)} 時發現不一致，原版本已保留。", "重試", True)

    notes = ["尺寸為估算值，不可當作人體量測。"]
    if look:
        notes.append("皮膚與眼睛的貼圖取自照片，因此含有當事人的臉部外觀；照片沒拍到的部位由模型推估。")
        blend = _blender(tmp, "glb" in spec["formats"] and spec["variants"])
        files |= blend
        notes.append("含 Blender 母檔，貼圖已內嵌。" if blend else "未附 Blender 母檔；GLB 可直接匯入 Blender。")
    else:
        notes.append("材質為灰模，不含照片貼圖。")
    if mode == "split" and "glb" in spec["formats"]:
        notes.append("*_head.glb 只有頭部，*_hair.glb 只有頭髮；兩者原點相同，匯入同一場景會自動對齊。")
    if "obj" in spec["formats"]:
        notes.append("OBJ 僅為靜態網格，不含骨架、表情與形變。")
    public_qa = {k: qa[k] for k in ("schemaVersion", "status", "modelVersion", "gnmCommit", "topologyId", "vertices", "quads",
                                    "triangles", "scale", "reprojection", "geometry", "warnings")}
    public_qa |= {"appearance": qa.get("appearance"), "views": qa.get("views")}
    public_qa["readback"] = checks
    files["qa.json"] = _j(public_qa)
    files["preview.png"] = (rev / "preview.png").read_bytes()
    lic = common.ROOT / "vendor/GNM/LICENSE"
    if not lic.is_file():
        raise JobError("missing_license", "缺少 GNM 授權檔，無法建立交付包。", "重新執行安裝程式")
    groomed = mode != "none" and ((qa.get("appearance") or {}).get("hair") or {}).get("groom") == "mesh-2-hair" and (common.ROOT / "vendor/mesh-2-hair/LICENSE").is_file()
    files["licenses/GNM-LICENSE.txt"] = lic.read_bytes()
    files["licenses/NOTICE.txt"] = (f"Head topology and shape model: GNM Head v4, Copyright Google LLC, Apache-2.0.\n"
                                    f"https://github.com/google/GNM  commit {common.GNM_COMMIT}\n"
                                    + ("Hair and skin segmentation: MediaPipe Selfie Multiclass, Copyright Google LLC, Apache-2.0 (used for processing, not included).\n" if look else "")
                                    + ("Hair strands generated with mesh-2-hair, Copyright (c) 2026 VibeGameEngine, MIT.\n"
                                       f"https://github.com/vibegameengine/mesh-2-hair  commit {common.M2H_COMMIT}\n" if groomed else "")).encode()
    if groomed:
        files["licenses/mesh-2-hair-LICENSE.txt"] = (common.ROOT / "vendor/mesh-2-hair/LICENSE").read_bytes()
    files["manifest.json"] = _j({
        "schemaVersion": common.SCHEMA_VERSION, "name": spec["name"], "revision": spec["revisionLabel"], "revisionId": spec["revisionId"],
        "presetVersion": 1, "units": "meter", "up": "+Y", "forward": "+Z", "scale": "estimated", "variants": spec["variants"],
        "modelVersion": common.MODEL_VERSION, "topologyId": model.topology_id(), "warningsAccepted": spec["warningsAccepted"], "notes": notes,
        "files": [{"path": k, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for k, b in sorted(files.items())]})
    with zipfile.ZipFile(out / "package.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in sorted(files.items()):
            z.writestr(k, b)
    with zipfile.ZipFile(out / "package.zip") as z:
        if z.testzip():
            raise JobError("package_corrupt", "交付包寫入不完整，原版本已保留。", "重試", True)
    common.write_json(out / "report.json", {"checks": checks, "notes": notes, "files": sorted(files)})


def _blender(tmp: pathlib.Path, variants) -> dict[str, bytes]:
    """有安裝 Blender 時附上 .blend 與算圖。失敗不影響 GLB 交付。YHS_BLENDER 可指定執行檔，設為空字串則停用。"""
    exe = os.environ.get("YHS_BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
    exe = exe if os.path.isfile(exe) else shutil.which("blender") if exe else None
    if not exe or not variants:
        return {}
    report("export", "blender")
    v = "neutral" if "neutral" in variants else variants[0]
    out, png, js = tmp / f"{v}.blend", tmp / "render.png", tmp / "blender.json"
    try:
        subprocess.run([exe, "-b", "--factory-startup", "-P", str(common.ROOT / "workers/blender/master.py"), "--", str(tmp / f"{v}.glb"), str(out), str(png), str(js)],
                       capture_output=True, timeout=240, check=True)
        r = common.read_json(js)
        if r["missingUV"] or not all(i[3] for i in r["images"]):
            return {}
        return {f"blender/{v}.blend": out.read_bytes(), "blender/render.png": png.read_bytes()}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def _j(o) -> bytes:
    return json.dumps(o, ensure_ascii=False, indent=2).encode()
