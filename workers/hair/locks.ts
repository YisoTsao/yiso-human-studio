/**
 * 設計好的髮束 → 髮絲。使用 vibegameengine/mesh-2-hair（MIT）的髮束展開（macro-locks），不含其介面。
 *
 * bun workers/hair/locks.ts 資料夾 髮絲數
 * 讀 head_v.f32 head_t.u32 tube_v.f32 tube_t.u32 tube_lock.u32 path.f32 normal.f32 half.f32 thick.f32 與 locks.json（count、stations）；
 * 寫 strands.f32、strands.json。座標皆為公尺。
 */
import { readFileSync, writeFileSync } from "node:fs";
import * as THREE from "../../vendor/mesh-2-hair/node_modules/three";
import { createDefaultPipelineConfig, applyPresetToConfig } from "../../vendor/mesh-2-hair/packages/plugin-mesh2hair/src/mesh2hair/presets";
import { extractIntermediateSurface } from "../../vendor/mesh-2-hair/packages/plugin-mesh2hair/src/mesh2hair/stages/1_surfaceExtractor";
import { solveSurfaceFlowField } from "../../vendor/mesh-2-hair/packages/plugin-mesh2hair/src/mesh2hair/stages/2_flowFieldSolver";
import { segmentHairVolume } from "../../vendor/mesh-2-hair/packages/plugin-mesh2hair/src/mesh2hair/stages/3_regionSegmenter";
import { traceStrandCloud } from "../../vendor/mesh-2-hair/packages/plugin-mesh2hair/src/mesh2hair/stages/4_strandTracer";

const [dir, total] = process.argv.slice(2);
const raw = (n: string) => Uint8Array.from(readFileSync(`${dir}/${n}`));
const f32 = (n: string) => new Float32Array(raw(n).buffer), u32 = (n: string) => new Uint32Array(raw(n).buffer);
const { count, stations: M } = JSON.parse(readFileSync(`${dir}/locks.json`, "utf8"));
const path = f32("path.f32"), normal = f32("normal.f32"), half = f32("half.f32"), thick = f32("thick.f32"), tubeLock = u32("tube_lock.u32");

const root = new THREE.Group();
function add(pos: Float32Array, index: Uint32Array, color: number) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(new THREE.BufferAttribute(index, 1));
  g.computeVertexNormals();
  root.add(new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color })));
}
const headTris = u32("head_t.u32");
add(f32("head_v.f32"), headTris, 0x16e038); // 它以綠幕色分辨皮膚
add(f32("tube_v.f32"), u32("tube_t.u32"), 0x4a3026);

const c = applyPresetToConfig(createDefaultPipelineConfig(), "natural");
Object.assign(c.segmentation, { hairstyleType: "longFemale", facialHairMode: "none", enableMustache: "off", enableBeard: "off", enableStubble: "off", enableEyebrows: "off", useAccessoryKey: false });
Object.assign(c.trace, { generationMethod: "macroLocks", strandCount: +total, scalpUnderlayerRatio: 0, curlAmount: 0.06, tipFlyaways: 0.1, clumping: 0.3, silhouetteLock: 1, lockRootLift: 0.1, fitAccessories: false });
const surface = solveSurfaceFlowField(extractIntermediateSurface(root, "hair", 1.8));
const volume = segmentHairVolume(surface, c.segmentation);

// 以設計好的髮束取代它自動分析的結果
const s = surface.normalizationScale, o = surface.normalizationOffset;
const locks = [];
for (let l = 0; l < count; l++) {
  const at = (a: Float32Array) => a.slice(l * M * 3, (l + 1) * M * 3);
  const spinePositions = at(path).map((x, i) => (x + o[i % 3]) * s), normalAxes = at(normal);
  const spineTangents = new Float32Array(M * 3), widthAxes = new Float32Array(M * 3), spineColors = new Float32Array(M * 3).fill(0.05);
  let arcLength = 0, surfaceArea = 0;
  const scale = (a: Float32Array) => a.slice(l * M, (l + 1) * M).map((x) => x * s);
  const halfWidths = scale(half), halfThicknesses = scale(thick);
  const v = (a: Float32Array, i: number) => new THREE.Vector3(a[i * 3], a[i * 3 + 1], a[i * 3 + 2]);
  for (let i = 0; i < M; i++) {
    const t = v(spinePositions, Math.min(i + 1, M - 1)).sub(v(spinePositions, Math.max(i - 1, 0))).normalize();
    t.toArray(spineTangents, i * 3);
    v(normalAxes, i).cross(t).normalize().toArray(widthAxes, i * 3);
    if (i) {
      const d = v(spinePositions, i).distanceTo(v(spinePositions, i - 1));
      arcLength += d;
      surfaceArea += d * (halfWidths[i] + halfWidths[i - 1]);
    }
  }
  const r: [number, number, number] = [spinePositions[0], spinePositions[1], spinePositions[2]];
  const stationRootPositions = new Float32Array(M * 3), stationScalpWeights = new Float32Array(M);
  for (let i = 0; i < M; i++) stationRootPositions.set(r, i * 3);
  locks.push({ id: l, arcLength, surfaceArea, stationCount: M, inferredRootOrigin: r, spinePositions, spineTangents, widthAxes, normalAxes, halfWidths, halfThicknesses,
    spineColors, spineProxyNormals: normalAxes.slice(), spineCavities: new Float32Array(M), stationRootPositions, stationScalpWeights });
}
const n = headTris.length / 3;
volume.macroLocks = { locks, triangleLockIds: Int32Array.from({ length: surface.totalTriangles }, (_, i) => (i < n ? -1 : (tubeLock[i - n] ?? -1))) };
const cloud = traceStrandCloud(surface, volume, c.trace);

const P = cloud.pointsPerStrand, keep: number[] = [];
for (let i = 0; i < cloud.strandCount; i++) if (cloud.strandGroupIds[i] === 0) keep.push(i);
const out = new Float32Array(keep.length * P * 3);
keep.forEach((k, j) => { for (let i = 0; i < P * 3; i++) out[j * P * 3 + i] = cloud.positions[k * P * 3 + i] / s - o[i % 3]; });
writeFileSync(`${dir}/strands.f32`, new Uint8Array(out.buffer));
writeFileSync(`${dir}/strands.json`, JSON.stringify({ count: keep.length, points: P, method: cloud.resolvedGenerationMethod, triangles: surface.totalTriangles, head: n }));
