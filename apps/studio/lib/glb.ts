import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

export type LocalPart = { id: string; name: string; triangles: number };
export type LocalInfo = { parts: LocalPart[]; triangles: number; materials: number; clips: string[]; size: [number, number, number]; bytes: number };
export type LocalModel = { scene: THREE.Group; clips: { clip: THREE.AnimationClip; root: THREE.Object3D }[]; meshes: Map<string, THREE.Mesh>; info: LocalInfo; dispose: () => void };

export const isGlb = (f: File) => /\.glb$/i.test(f.name);
export const glbs = (l: Iterable<File> | null | undefined) => [...(l ?? [])].filter(isGlb);
const stem = (f: File) => f.name.replace(/\.glb$/i, "");

async function sha(b: ArrayBuffer) {
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256", b))].map((x) => x.toString(16).padStart(2, "0")).join("");
}

function check(f: File, b: ArrayBuffer) {
  const v = new DataView(b);
  if (b.byteLength < 20 || v.getUint32(0, true) !== 0x46546c67) throw new Error(`「${f.name}」不是有效的 GLB 檔。`);
  let g: { extensionsRequired?: string[]; buffers?: { uri?: string }[]; images?: { uri?: string }[] };
  try { g = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 20, v.getUint32(12, true)))); } catch { throw new Error(`「${f.name}」已損壞或沒有下載完整。`); }
  if (g.extensionsRequired?.some((x) => /draco|meshopt|basisu/i.test(x))) throw new Error(`「${f.name}」使用了 Draco、Meshopt 或 KTX2 壓縮，目前無法讀取。請匯出未壓縮的 GLB。`);
  if ([...(g.buffers ?? []), ...(g.images ?? [])].some((x) => x.uri && !x.uri.startsWith("data:"))) throw new Error(`「${f.name}」引用了外部檔案。請匯出成單一 GLB。`);
}

/** 在瀏覽器裡讀取一或多個 GLB，不上傳。各部件檔常重複內嵌同一張大貼圖，相同內容只解碼一次，否則顯示記憶體會不夠。 */
export async function loadLocal(files: File[]): Promise<LocalModel> {
  const shared = new Map<string, Promise<THREE.Texture | null>>();
  const scene = new THREE.Group(), clips: LocalModel["clips"] = [], meshes: LocalModel["meshes"] = new Map(), parts: LocalPart[] = [];
  const dispose = () => {
    scene.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      o.geometry.dispose();
      for (const m of [o.material].flat()) (m as THREE.Material).dispose();
    });
    for (const t of shared.values()) t.then((x) => { x?.dispose(); (x?.image as ImageBitmap | undefined)?.close?.(); }).catch(() => {});
  };
  try {
    for (const f of files) {
      const buf = await f.arrayBuffer();
      check(f, buf);
      const loader = new GLTFLoader();
      loader.register((parser) => ({
        name: "YHS_shared_textures",
        loadTexture: (i: number) => {
          const d = parser.json.textures[i], view = parser.json.images?.[d.source]?.bufferView;
          if (view === undefined) return null;
          return (async () => {
            const key = `${await sha(await parser.getDependency("bufferView", view))}|${JSON.stringify(parser.json.samplers?.[d.sampler] ?? null)}`;
            if (!shared.has(key)) shared.set(key, parser.loadTexture(i));
            const t = await shared.get(key)!;
            if (t) parser.associations.set(t, { textures: i });
            return t;
          })() as Promise<THREE.Texture>;
        },
      }));
      const g = await loader.parseAsync(buf, "").catch(() => { throw new Error(`「${f.name}」已損壞或格式不支援。`); });
      const own: THREE.Mesh[] = [];
      g.scene.traverse((o) => { if (o instanceof THREE.Mesh) own.push(o); });
      for (const m of own) {
        const n = m.geometry.index?.count ?? m.geometry.attributes.position?.count ?? 0, mat = m.material as THREE.MeshStandardMaterial;
        m.frustumCulled = false;
        if (mat.alphaTest > 0) mat.alphaToCoverage = true;
        if (mat.map) mat.map.anisotropy = 8;
        meshes.set(m.uuid, m);
        parts.push({ id: m.uuid, name: files.length > 1 && own.length === 1 ? stem(f) : m.name || `部件 ${parts.length + 1}`, triangles: Math.floor(n / 3) });
      }
      scene.add(g.scene);
      for (const clip of g.animations) clips.push({ clip, root: g.scene });
    }
    if (!parts.length) throw new Error("檔案裡沒有可顯示的模型。");
  } catch (e) {
    dispose();
    throw e;
  }
  const size = new THREE.Box3().setFromObject(scene).getSize(new THREE.Vector3());
  const mats = new Set([...meshes.values()].flatMap((m) => m.material));
  return { scene, clips, meshes, dispose, info: { parts, triangles: parts.reduce((a, p) => a + p.triangles, 0), materials: mats.size, clips: clips.map((c, i) => c.clip.name || `動畫 ${i + 1}`), size: [size.x, size.y, size.z], bytes: files.reduce((a, f) => a + f.size, 0) } };
}
