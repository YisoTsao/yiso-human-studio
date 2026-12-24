/**
 * 頭髮體積 → 由髮根到髮尾的連續髮絲。使用 vibegameengine/mesh-2-hair（MIT）的核心流程，不含其介面。
 *
 * bun workers/hair/groom.ts 資料夾 髮絲數 longFemale|shortMedium
 * 讀 head_v.f32 head_t.u32 hair_v.f32 hair_uv.f32 hair_t.u32 tex.rgba（tex.json 為寬高），寫 strands.f32 與 strands.json。
 * 有 flow.f32（每個髮面三角一個方向，長度為可信度 0–1）時，以它修正自動估計的走向。
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import * as THREE from "../../vendor/mesh-2-hair/node_modules/three";
import { createDefaultPipelineConfig, applyPresetToConfig } from "../../vendor/mesh-2-hair/packages/plugin-mesh2hair/src/mesh2hair/presets";
import { extractIntermediateSurface } from "../../vendor/mesh-2-hair/packages/plugin-mesh2hair/src/mesh2hair/stages/1_surfaceExtractor";
import { solveSurfaceFlowField } from "../../vendor/mesh-2-hair/packages/plugin-mesh2hair/src/mesh2hair/stages/2_flowFieldSolver";
import { segmentHairVolume } from "../../vendor/mesh-2-hair/packages/plugin-mesh2hair/src/mesh2hair/stages/3_regionSegmenter";
import { traceStrandCloud } from "../../vendor/mesh-2-hair/packages/plugin-mesh2hair/src/mesh2hair/stages/4_strandTracer";

const [dir, count, style] = process.argv.slice(2);
const raw = (n: string) => Uint8Array.from(readFileSync(`${dir}/${n}`));
const f32 = (n: string) => new Float32Array(raw(n).buffer), u32 = (n: string) => new Uint32Array(raw(n).buffer);

const root = new THREE.Group();
function add(pos: Float32Array, index: Uint32Array, uv: Float32Array | null, mat: InstanceType<typeof THREE.Material>) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  if (uv) g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  g.setIndex(new THREE.BufferAttribute(index, 1));
  g.computeVertexNormals();
  root.add(new THREE.Mesh(g, mat));
}
// 它以綠幕色分辨皮膚與頭髮
add(f32("head_v.f32"), u32("head_t.u32"), null, new THREE.MeshStandardMaterial({ color: 0x16e038 }));
const { width, height } = JSON.parse(readFileSync(`${dir}/tex.json`, "utf8"));
const map = new THREE.DataTexture(raw("tex.rgba"), width, height);
map.colorSpace = THREE.SRGBColorSpace;
map.flipY = false;
add(f32("hair_v.f32"), u32("hair_t.u32"), f32("hair_uv.f32"), new THREE.MeshStandardMaterial({ map }));

const c = applyPresetToConfig(createDefaultPipelineConfig(), "natural");
Object.assign(c.segmentation, { hairstyleType: style, facialHairMode: "none", enableMustache: "off", enableBeard: "off", enableStubble: "off", enableEyebrows: "off", useAccessoryKey: false });
Object.assign(c.trace, { strandCount: +count, scalpUnderlayerRatio: 0.12, curlAmount: 0.1, tipFlyaways: 0.12, clumping: 0.35, silhouetteLock: 0.9 });
const surface = solveSurfaceFlowField(extractIntermediateSurface(root, "hair", 1.8));
if (existsSync(`${dir}/flow.f32`)) {
  const flow = f32("flow.f32"), first = surface.totalTriangles - flow.length / 3; // 皮膚的三角排在前面
  if (first !== u32("head_t.u32").length / 3) throw new Error("triangle order");
  for (let t = 0; t < flow.length / 3; t++) {
    const s = surface.samples[first + t], d = [flow[t * 3], flow[t * 3 + 1], flow[t * 3 + 2]], w = Math.hypot(...d);
    if (w < 0.05) continue;
    const sign = d[0] * s.fgx + d[1] * s.fgy + d[2] * s.fgz < 0 ? -1 : 1; // 根→尾的正負沿用它的判斷
    const mix = [s.ftx, s.fty, s.ftz].map((x, i) => x * (1 - w) + (d[i] / w) * sign * w), l = Math.hypot(...mix) || 1;
    [s.ftx, s.fty, s.ftz] = [s.fgx, s.fgy, s.fgz] = [mix[0] / l, mix[1] / l, mix[2] / l];
  }
}
const volume = segmentHairVolume(surface, c.segmentation);
const cloud = traceStrandCloud(surface, volume, c.trace);

const P = cloud.pointsPerStrand, keep: number[] = [];
for (let i = 0; i < cloud.strandCount; i++) if (cloud.strandGroupIds[i] === 0 && (cloud.strandActive?.[i] ?? 1)) keep.push(i);
const out = new Float32Array(keep.length * P * 3), s = surface.normalizationScale, o = surface.normalizationOffset;
keep.forEach((k, n) => { for (let i = 0; i < P * 3; i++) out[n * P * 3 + i] = cloud.positions[k * P * 3 + i] / s - o[i % 3]; });
writeFileSync(`${dir}/strands.f32`, new Uint8Array(out.buffer));
writeFileSync(`${dir}/strands.json`, JSON.stringify({ count: keep.length, points: P, method: cloud.resolvedGenerationMethod }));
