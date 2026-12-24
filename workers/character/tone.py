"""色調微調。公式與 apps/studio/lib/tone.ts 的著色器相同：畫面上看到的，就是匯出時烘進貼圖的。"""
from __future__ import annotations

import copy
import io

import numpy as np
from PIL import Image

from workers.appearance.render import to_linear, to_srgb
from workers.character import glb

GROUPS = ("all", "face", "hair", "body")
KEYS = ("brightness", "contrast", "saturation", "warmth")  # 皆為 -1 到 1，0 為不變
LUMA = np.array([0.2126, 0.7152, 0.0722])


def apply(c: np.ndarray, t: dict) -> np.ndarray:
    """c 為 sRGB 0–1。"""
    b, k, s, w = (float(t.get(x, 0)) for x in KEYS)
    c = c * 2 ** b * np.array([1 + 0.2 * w, 1.0, 1 - 0.2 * w])
    y = (c @ LUMA)[..., None]
    c = y + (c - y) * (1 + s)
    return np.clip((c - 0.45) * (1 + 0.6 * k) + 0.45, 0, 1)


def chain(c, tone: dict, group: str):
    """先套部位，再套整體。"""
    return apply(apply(c, tone.get(group) or {}), tone.get("all") or {})


def neutral(tone: dict, group: str) -> bool:
    return not any(abs(float((tone.get(g) or {}).get(k, 0))) > 1e-6 for g in ("all", group) for k in KEYS)


def match(color, target, amount: float = 0.5) -> dict:
    """讓 color 往 target 靠近 amount 所需的亮度、飽和與冷暖。"""
    from scipy.optimize import least_squares

    a, b = np.asarray(color, float), np.asarray(target, float)
    want = a + (b - a) * amount
    names = ("brightness", "saturation", "warmth")
    r = least_squares(lambda x: np.r_[apply(a, dict(zip(names, x))) - want, 0.01 * x], np.zeros(3), bounds=(-0.6, 0.6))
    return {k: round(float(v), 2) for k, v in zip(names, r.x)} | {"contrast": 0.0}


def bake(d: glb.Doc, tone: dict) -> glb.Doc:
    """把色調烘進底色貼圖；材質底色係數一併併入，避免非線性公式重複套用。"""
    g = copy.deepcopy(d.g)
    blob, done = bytearray(d.blob), {}
    for m in g.get("materials", []):
        group = (m.get("extras") or {}).get("yhsGroup", "body")
        if neutral(tone, group):
            continue
        p = m.setdefault("pbrMetallicRoughness", {})
        f = np.array(p.get("baseColorFactor", (1, 1, 1, 1)), float)
        info = p.get("baseColorTexture")
        if not info:
            p["baseColorFactor"] = [*np.clip(to_linear(chain(to_srgb(f[:3]), tone, group)), 0, 1).tolist(), f[3]]
            continue
        key = (info["index"], tuple(f[:3]), group)
        if key not in done:
            im = d.texture(info)
            c = to_srgb(to_linear(im[..., :3] / 255.0) * f[:3])
            out = (chain(c, tone, group) * 255 + 0.5).astype(np.uint8)
            b = io.BytesIO()
            clear = im[..., 3].min() < 255
            Image.fromarray(np.dstack([out, im[..., 3]]) if clear else out).save(b, "PNG", compress_level=6)
            blob.extend(b"\0" * (-len(blob) % 4))
            g["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": b.tell()})
            blob.extend(b.getvalue())
            g["images"].append({"mimeType": "image/png", "bufferView": len(g["bufferViews"]) - 1})
            t = {k: v for k, v in g["textures"][info["index"]].items() if k == "sampler"}
            g["textures"].append({**t, "source": len(g["images"]) - 1})
            done[key] = len(g["textures"]) - 1
        p["baseColorTexture"] = {**info, "index": done[key]}
        p["baseColorFactor"] = [1, 1, 1, f[3]]
    # 重新打包，去掉不再使用的原貼圖
    b = glb.Builder()
    b.add(glb.Doc(g, bytes(blob)))
    return b.doc(**(d.g["asset"].get("extras") or {}))
