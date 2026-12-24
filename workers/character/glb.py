"""外來 GLB 的讀取、合併與重寫。只取用得到的內容並全部重新打包，因此匯入檔中多餘或可疑的資料不會流到輸出。

部件的單位是「節點＋圖元」：同一節點以材質分開的也算不同部件。
"""
from __future__ import annotations

import base64
import binascii
import dataclasses
import hashlib
import io
import json
import struct

import numpy as np
from PIL import Image

from workers.common import JobError

DTYPE = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
# 只影響材質外觀、或可直接照抄的擴充；其餘必要擴充一律擋下，不猜
SAFE = ("KHR_materials_", "KHR_texture_transform", "KHR_mesh_quantization", "EXT_texture_webp")
MAX_VERTICES, MAX_NODES, MAX_PIXELS = 3_000_000, 5000, 8192 * 8192


def bad(message: str, action: str = "重新匯出成一般的 GLB") -> JobError:
    return JobError("bad_glb", message, action)


@dataclasses.dataclass
class Doc:
    g: dict
    blob: bytes

    def list(self, k: str) -> list:
        return self.g.get(k, [])

    def view(self, i: int) -> bytes:
        v = self.g["bufferViews"][i]
        o, n = v.get("byteOffset", 0), v["byteLength"]
        if v["buffer"] != 0 or o < 0 or n < 0 or o + n > len(self.blob):
            raise ValueError("bufferView")
        return self.blob[o:o + n]

    def array(self, i: int) -> np.ndarray:
        """accessor → 緊密排列的原始型別陣列 (count, width)。展開交錯與稀疏。"""
        a = self.g["accessors"][i]
        dt, w, n = np.dtype(DTYPE[a["componentType"]]), WIDTH[a["type"]], a["count"]
        if not 0 <= n <= 3 * MAX_VERTICES * 2:
            raise ValueError("count")

        def grab(view, offset, dt, w, n, stride=None):
            b, size = self.view(view), dt.itemsize * w
            stride = stride or size
            if offset < 0 or stride < size or (n and offset + stride * (n - 1) + size > len(b)):
                raise ValueError("accessor")
            return np.ndarray((n, w), dt, b, offset, (stride, dt.itemsize)).copy()

        x = grab(a["bufferView"], a.get("byteOffset", 0), dt, w, n, self.g["bufferViews"][a["bufferView"]].get("byteStride")) if "bufferView" in a else np.zeros((n, w), dt)
        if s := a.get("sparse"):
            j = grab(s["indices"]["bufferView"], s["indices"].get("byteOffset", 0), np.dtype(DTYPE[s["indices"]["componentType"]]), 1, s["count"]).ravel()
            x[j] = grab(s["values"]["bufferView"], s["values"].get("byteOffset", 0), dt, w, s["count"])
        return x

    def floats(self, i: int) -> np.ndarray:
        x, a = self.array(i), self.g["accessors"][i]
        if x.dtype.kind == "f":
            return x.astype(float)
        return np.maximum(x / np.iinfo(x.dtype).max, -1.0) if a.get("normalized") else x.astype(float)

    def image(self, i: int) -> bytes:
        m = self.g["images"][i]
        if "bufferView" in m:
            return self.view(m["bufferView"])
        if m.get("uri", "").startswith("data:"):
            return base64.b64decode(m["uri"].split(",", 1)[1], validate=True)
        raise bad("貼圖沒有內嵌在 GLB 裡。", "匯出時選擇內嵌貼圖")

    def texture(self, info: dict | None) -> np.ndarray | None:
        """textureInfo → RGBA。"""
        if not info:
            return None
        t = self.g["textures"][info["index"]]
        s = t.get("extensions", {}).get("EXT_texture_webp", {}).get("source", t.get("source"))
        return None if s is None else np.asarray(open_image(self.image(s)).convert("RGBA"))

    def worlds(self) -> dict[int, np.ndarray]:
        """場景中每個節點的世界矩陣。"""
        out: dict[int, np.ndarray] = {}
        todo = [(r, np.eye(4)) for r in self.roots()]
        while todo:
            i, M = todo.pop()
            if i in out:
                raise ValueError("cycle")
            out[i] = M = M @ local(self.g["nodes"][i])
            todo += [(c, M) for c in self.g["nodes"][i].get("children", [])]
        return out

    def roots(self) -> list[int]:
        if self.list("scenes"):
            return self.g["scenes"][self.g.get("scene", 0)].get("nodes", [])
        kids = {c for n in self.list("nodes") for c in n.get("children", [])}
        return [i for i in range(len(self.list("nodes"))) if i not in kids]


def local(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    x, y, z, w = np.array(n.get("rotation", (0, 0, 0, 1)), float)
    M = np.eye(4)
    M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(n.get("scale", (1, 1, 1)), float)
    M[:3, 3] = n.get("translation", (0, 0, 0))
    return M


def open_image(b: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(b), formats=("PNG", "JPEG", "WEBP"))
    if im.width * im.height > MAX_PIXELS:
        raise bad("貼圖超過 8192 × 8192。", "縮小貼圖後重新匯出")
    return im


def read(data: bytes) -> Doc:
    if data[:4] != b"glTF":
        raise bad("這不是 GLB 檔。", "選擇副檔名為 .glb 的檔案")
    try:
        version, total = struct.unpack_from("<II", data, 4)
        if version != 2 or total > len(data):
            raise bad("GLB 版本不支援，或檔案不完整。")
        pos, g, blob = 12, None, b""
        while pos + 8 <= total:
            n, kind = struct.unpack_from("<I4s", data, pos)
            body = data[pos + 8:pos + 8 + n]
            if len(body) != n:
                raise ValueError("chunk")
            if kind == b"JSON" and g is None:
                g = json.loads(body)
            elif kind == b"BIN\0" and not blob:
                blob = body
            pos += 8 + n
        used = [*g.get("extensionsRequired", []), *(x for x in g.get("extensionsUsed", []) if "compression" in x or "basisu" in x)]
        if no := sorted({x for x in used if not x.startswith(SAFE)}):
            raise bad(f"這個 GLB 使用了不支援的壓縮或擴充（{'、'.join(no)}）。", "匯出時關閉 Draco／Meshopt／KTX2 壓縮")
        if any("uri" in b for b in g.get("buffers", [])[:1]) or len(g.get("buffers", [])) > 1:
            raise bad("模型資料沒有內嵌在 GLB 裡。")
        if len(g.get("nodes", [])) > MAX_NODES:
            raise bad("節點太多，無法匯入。", "合併不需要的節點")
        return Doc(g, blob)
    except (struct.error, ValueError, KeyError, AttributeError, TypeError) as e:
        raise bad("GLB 內容損壞，無法讀取。") from e


class Builder:
    """逐項重新打包；相同的圖片、貼圖與材質只存一份。"""

    def __init__(self):
        self.g: dict[str, list] = {k: [] for k in ("nodes", "meshes", "materials", "textures", "images", "samplers", "accessors", "bufferViews", "skins", "animations")}
        self.roots: list[int] = []
        self.blob = bytearray()
        self.seen: dict = {}

    def view(self, b: bytes, **k) -> int:
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        self.g["bufferViews"].append({"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(b), **k})
        self.blob.extend(b)
        return len(self.g["bufferViews"]) - 1

    def once(self, table: str, item: dict) -> int:
        k = (table, json.dumps(item, sort_keys=True))
        if k not in self.seen:
            self.g[table].append(item)
            self.seen[k] = len(self.g[table]) - 1
        return self.seen[k]

    def image(self, b: bytes) -> int:
        k = ("image", hashlib.sha256(b).digest())
        if k not in self.seen:
            f = open_image(b).format
            self.g["images"].append({"mimeType": f"image/{f.lower()}", "bufferView": self.view(b)})
            self.seen[k] = len(self.g["images"]) - 1
        return self.seen[k]

    def accessor(self, x: np.ndarray, kind: str, target: int | None = None, normalized=False, bounds=False) -> int:
        x = np.asarray(x)
        x = x.reshape(len(x), -1) if x.size else x.reshape(0, WIDTH[kind])
        size = x.dtype.itemsize * x.shape[1]
        k = {"target": target} if target else {}
        if target == 34962 and size % 4:  # 頂點屬性須以 4 位元組對齊
            pad = np.zeros((len(x), -(-size // 4) * 4), np.uint8)
            pad[:, :size] = np.ascontiguousarray(x).view(np.uint8).reshape(len(x), size)
            v = self.view(pad.tobytes(), byteStride=pad.shape[1], **k)
        else:
            v = self.view(np.ascontiguousarray(x).tobytes(), **k)
        code = next(c for c, d in DTYPE.items() if np.dtype(d) == x.dtype)
        a = {"bufferView": v, "componentType": code, "count": len(x), "type": kind, **({"normalized": True} if normalized else {})}
        if bounds and len(x):
            a["min"], a["max"] = x.min(0).tolist(), x.max(0).tolist()
        self.g["accessors"].append(a)
        return len(self.g["accessors"]) - 1

    def material(self, d: Doc, i: int) -> int:
        def tex(j):
            t = d.g["textures"][j]
            webp = t.get("extensions", {}).get("EXT_texture_webp", {}).get("source")
            s = t.get("source") if webp is None else webp
            if s is None:
                raise bad("貼圖格式不支援。", "改用 PNG 或 JPEG 貼圖")
            out = {}
            im = self.image(d.image(s))
            if self.g["images"][im]["mimeType"] == "image/webp":
                out["extensions"] = {"EXT_texture_webp": {"source": im}}
            else:
                out["source"] = im
            if "sampler" in t:
                out["sampler"] = self.once("samplers", {k: v for k, v in d.g["samplers"][t["sampler"]].items() if k in ("magFilter", "minFilter", "wrapS", "wrapT")})
            return self.once("textures", out)

        def walk(x, key=""):
            if isinstance(x, dict):
                r = {k: walk(v, k) for k, v in x.items() if k != "extras" and not (key == "extensions" and not k.startswith(SAFE))}
                if key.endswith("Texture") and "index" in r:
                    r["index"] = tex(x["index"])
                return r
            return [walk(v) for v in x] if isinstance(x, list) else x

        m = d.g["materials"][i]
        group = (m.get("extras") or {}).get("yhsGroup") if isinstance(m.get("extras"), dict) else None
        return self.once("materials", walk(m) | ({"extras": {"yhsGroup": group}} if group else {}))

    def add(self, d: Doc, prefix: str = "", drop=frozenset()) -> dict[int, int]:
        """複製場景。drop 為要略過的 (節點, 圖元)。回傳舊節點 → 新節點。"""
        acc: dict = {}

        def copy(i, target=None, bounds=False):
            k = (i, target)
            if k not in acc:
                a = d.g["accessors"][i]
                acc[k] = self.accessor(d.array(i), a["type"], target, a.get("normalized", False), bounds or "min" in a)
            return acc[k]

        nodes = sorted(d.worlds())
        at = {n: len(self.g["nodes"]) + k for k, n in enumerate(nodes)}
        meshes: dict = {}
        for n in nodes:
            s = d.g["nodes"][n]
            o = {k: s[k] for k in ("matrix", "translation", "rotation", "scale") if k in s}
            o["name"] = str(s.get("name") or f"node_{n}")[:120]
            if s.get("children"):
                o["children"] = [at[c] for c in s["children"]]
            if "mesh" in s:
                keep = tuple(j for j in range(len(d.g["meshes"][s["mesh"]]["primitives"])) if (n, j) not in drop)
                key = (s["mesh"], keep)
                if keep and key not in meshes:
                    m, prims = d.g["meshes"][s["mesh"]], []
                    for j in keep:
                        p = m["primitives"][j]
                        q = {"attributes": {k: copy(v, 34962, k == "POSITION") for k, v in p["attributes"].items()}, **{k: p[k] for k in ("mode",) if k in p}}
                        if "indices" in p:
                            q["indices"] = copy(p["indices"], 34963)
                        if "material" in p:
                            q["material"] = self.material(d, p["material"])
                        if p.get("targets"):
                            q["targets"] = [{k: copy(v, 34962, k == "POSITION") for k, v in t.items()} for t in p["targets"]]
                        prims.append(q)
                    self.g["meshes"].append({"name": str(m.get("name") or o["name"])[:120], "primitives": prims, **({"weights": m["weights"]} if "weights" in m else {})})
                    meshes[key] = len(self.g["meshes"]) - 1
                if keep:
                    o["mesh"] = meshes[key]
                    if "skin" in s:
                        o["skin"] = ("skin", s["skin"])
            self.g["nodes"].append(o)
        skins: dict = {}
        for n in nodes:
            o = self.g["nodes"][at[n]]
            if "skin" in o:
                j = o["skin"][1]
                if j not in skins:
                    s = d.g["skins"][j]
                    if any(x not in at for x in s["joints"]):
                        raise bad("骨架節點不在場景中。")
                    self.g["skins"].append({"joints": [at[x] for x in s["joints"]], **({"inverseBindMatrices": copy(s["inverseBindMatrices"])} if "inverseBindMatrices" in s else {}),
                                            **({"skeleton": at[s["skeleton"]]} if s.get("skeleton") in at else {})})
                    skins[j] = len(self.g["skins"]) - 1
                o["skin"] = skins[j]
        for a in d.list("animations"):
            ch, sm = [], []
            for c in a["channels"]:
                t = c["target"]
                if t.get("node") not in at or t["path"] not in ("translation", "rotation", "scale", "weights") or (t["path"] == "weights" and "mesh" not in self.g["nodes"][at[t["node"]]]):
                    continue
                s = a["samplers"][c["sampler"]]
                sm.append({"input": copy(s["input"], None, True), "output": copy(s["output"]), "interpolation": s.get("interpolation", "LINEAR")})
                ch.append({"sampler": len(sm) - 1, "target": {"node": at[t["node"]], "path": t["path"]}})
            if ch:
                self.g["animations"].append({"name": str(a.get("name") or prefix or "animation")[:120], "channels": ch, "samplers": sm})
        self.roots += [at[r] for r in d.roots()]
        return at

    def mesh(self, name: str, v, n, uv, tris, material: int, parent: int | None = None, matrix=None) -> int:
        """新增一個節點與網格；parent 為 None 時放在場景根。"""
        p = {"attributes": {"POSITION": self.accessor(np.asarray(v, "<f4"), "VEC3", 34962, bounds=True), "NORMAL": self.accessor(np.asarray(n, "<f4"), "VEC3", 34962),
                            "TEXCOORD_0": self.accessor(np.asarray(uv, "<f4"), "VEC2", 34962)},
             "indices": self.accessor(np.asarray(tris, "<u4").reshape(-1, 1), "SCALAR", 34963), "material": material}
        self.g["meshes"].append({"name": name, "primitives": [p]})
        return self.node({"name": name, "mesh": len(self.g["meshes"]) - 1}, parent, matrix)

    def node(self, o: dict, parent: int | None = None, matrix=None) -> int:
        if matrix is not None:
            o["matrix"] = np.asarray(matrix, float).T.ravel().tolist()
        self.g["nodes"].append(o)
        i = len(self.g["nodes"]) - 1
        if parent is None:
            self.roots.append(i)
        else:
            self.g["nodes"][parent].setdefault("children", []).append(i)
        return i

    def png(self, b: bytes) -> dict:
        s = self.once("samplers", {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071})
        return {"index": self.once("textures", {"source": self.image(b), "sampler": s})}

    def doc(self, **extras) -> Doc:
        used = sorted({k for t in ("materials", "textures") for x in self.g[t] for k in _extensions(x)} | ({"KHR_mesh_quantization"} if self._quantized() else set()))
        need = [k for k in used if k in ("EXT_texture_webp", "KHR_mesh_quantization")]
        g = {"asset": {"version": "2.0", "generator": "Yiso Human Studio", **({"extras": extras} if extras else {})}, "scene": 0, "scenes": [{"nodes": self.roots}],
             **{k: v for k, v in self.g.items() if v}, "buffers": [{"byteLength": len(self.blob)}], **({"extensionsUsed": used} if used else {}), **({"extensionsRequired": need} if need else {})}
        return Doc(g, bytes(self.blob))

    def _quantized(self) -> bool:
        return any(self.g["accessors"][i]["componentType"] != 5126 for m in self.g["meshes"] for p in m["primitives"] for k, i in p["attributes"].items() if k in ("POSITION", "NORMAL", "TANGENT"))


def _extensions(x) -> set[str]:
    if isinstance(x, dict):
        return set(x.get("extensions", {})) | {k for v in x.values() for k in _extensions(v)}
    return {k for v in x for k in _extensions(v)} if isinstance(x, list) else set()


def write(d: Doc) -> bytes:
    b = d.blob + b"\0" * (-len(d.blob) % 4)
    js = json.dumps({**d.g, "buffers": [{"byteLength": len(b)}]}, separators=(",", ":"), ensure_ascii=False).encode()
    js += b" " * (-len(js) % 4)
    return struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(b)) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(b), b"BIN\0") + b


def merge(files: list[tuple[str, bytes]]) -> Doc:
    """多個部件檔合成一份；只有一個網格節點的檔案以檔名為部件名。"""
    b = Builder()
    try:
        for name, data in files:
            d = read(data)
            own = [n for n in d.worlds() if "mesh" in d.g["nodes"][n]]
            if len(files) > 1 and len(own) == 1:
                d.g["nodes"][own[0]]["name"] = name
            b.add(d, name)
        return b.doc()
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError, OSError, Image.DecompressionBombError, binascii.Error) as e:
        raise bad("GLB 內容損壞，無法讀取。") from e


@dataclasses.dataclass
class Part:
    node: int
    prim: int
    name: str
    v: np.ndarray       # 世界座標（骨架模型為目前姿勢）
    uv: np.ndarray
    tris: np.ndarray
    material: int | None
    normals: np.ndarray | None
    joints: np.ndarray | None = None  # 每點影響最大的骨架節點

    @property
    def id(self) -> str:
        return f"{self.node}:{self.prim}"


def parts(d: Doc) -> list[Part]:
    W, out = d.worlds(), []
    for n in sorted(W):
        s = d.g["nodes"][n]
        if "mesh" not in s:
            continue
        prims = d.g["meshes"][s["mesh"]]["primitives"]
        for j, p in enumerate(prims):
            if p.get("mode", 4) != 4:
                continue
            A = p["attributes"]
            v = d.floats(A["POSITION"])
            t = (d.array(p["indices"]).ravel() if "indices" in p else np.arange(len(v))).astype(np.int64)
            t = t[:len(t) // 3 * 3].reshape(-1, 3)
            if not len(t):
                continue
            if t.max() >= len(v) or not np.isfinite(v).all() or len(v) > MAX_VERTICES:
                raise bad("網格索引或座標不正確。")
            nr = d.floats(A["NORMAL"]) if "NORMAL" in A else None
            M, jt = np.broadcast_to(W[n], (len(v), 4, 4)), None
            if "skin" in s and "JOINTS_0" in A:
                sk = d.g["skins"][s["skin"]]
                J = np.stack([W[k] for k in sk["joints"]])
                if "inverseBindMatrices" in sk:
                    J = J @ d.floats(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
                w, ji = d.floats(A["WEIGHTS_0"]), d.array(A["JOINTS_0"]).astype(int)
                w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
                M = np.einsum("nk,nkij->nij", w, J[ji])
                jt = np.asarray(sk["joints"])[ji[np.arange(len(w)), w.argmax(1)]]
            v = np.einsum("nij,nj->ni", M[:, :3, :3], v) + M[:, :3, 3]
            if nr is not None:
                nr = np.einsum("nij,nj->ni", np.linalg.inv(M[:, :3, :3] + 1e-12 * np.eye(3)).transpose(0, 2, 1), nr)
                nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12)
            uv = d.floats(A["TEXCOORD_0"]) if "TEXCOORD_0" in A else np.zeros((len(v), 2))
            name = s.get("name") or f"part_{n}"
            if len(prims) > 1:
                mat = d.g["materials"][p["material"]].get("name") if "material" in p else None
                name = f"{name} · {mat or j + 1}"
            out.append(Part(n, j, name, v, uv, t, p.get("material"), nr, jt))
    return out
