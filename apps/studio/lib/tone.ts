import * as THREE from "three";
import type { ToneSet } from "./api";

export const GROUPS = [["all", "整體"], ["face", "臉部"], ["hair", "頭髮"], ["body", "身體"]] as const;
export const SLIDERS = [["brightness", "亮度"], ["contrast", "對比"], ["saturation", "飽和"], ["warmth", "冷暖"]] as const;
export type Uniforms = Record<string, { value: THREE.Vector4 }>;
export const uniforms = (): Uniforms => Object.fromEntries(["all", "face", "hair", "body", "none"].map((k) => [k, { value: new THREE.Vector4(0, 0, 0, 0) }])); // 預設的 w 是 1，會變成最暖

export function setTone(u: Uniforms, t: ToneSet) {
  for (const [g] of GROUPS) u[g].value.set(...(SLIDERS.map(([k]) => t[g]?.[k] ?? 0) as [number, number, number, number]));
}

/** 公式須與 workers/character/tone.py 相同，畫面才等於匯出結果。在 sRGB 空間調整底色，不影響反光。 */
export function attachTone(m: THREE.Material, u: Uniforms) {
  const own = u[(m.userData.yhsGroup as string) ?? "body"] ?? u.none;
  m.onBeforeCompile = (s) => {
    s.uniforms.toneOwn = own;
    s.uniforms.toneAll = u.all;
    s.fragmentShader = s.fragmentShader.replace("#include <common>", `#include <common>
uniform vec4 toneOwn; uniform vec4 toneAll;
vec3 toneStep(vec3 c, vec4 t) {
  c *= exp2(t.x) * vec3(1.0 + 0.2 * t.w, 1.0, 1.0 - 0.2 * t.w);
  float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = y + (c - y) * (1.0 + t.z);
  return clamp((c - 0.45) * (1.0 + 0.6 * t.y) + 0.45, 0.0, 1.0);
}`).replace("#include <color_fragment>", `#include <color_fragment>
if (toneOwn != vec4(0.0) || toneAll != vec4(0.0)) {
  vec3 tc = max(diffuseColor.rgb, 0.0);
  tc = mix(tc * 12.92, 1.055 * pow(tc, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, tc));
  tc = toneStep(toneStep(tc, toneOwn), toneAll);
  diffuseColor.rgb = mix(tc / 12.92, pow((tc + 0.055) / 1.055, vec3(2.4)), step(0.04045, tc));
}`);
  };
  m.customProgramCacheKey = () => "yhs-tone";
}
