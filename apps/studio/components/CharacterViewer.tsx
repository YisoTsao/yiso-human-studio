"use client";
import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useLoader, useThree } from "@react-three/fiber";
import { type ComponentRef, Suspense, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { ToneSet } from "@/lib/api";
import { type Uniforms, attachTone, setTone, uniforms } from "@/lib/tone";
import { Boundary } from "./Viewer";

export type Focus = { center: [number, number, number]; span: number; yaw: number };
export type Shot = { yaw: number; full: boolean; n: number };
type Props = { url: string; focus?: Focus; shot: Shot; tone?: ToneSet; highlight?: string | null };

export const mark = new THREE.MeshStandardMaterial({ color: "#75d6cb", emissive: "#1d5a54", roughness: 0.6, side: THREE.DoubleSide });

/** 主光跟著鏡頭轉，每個角度看到的明暗一致；固定的背光會讓金屬材質的肩甲與頭頂出現白斑。 */
export function Lights() {
  const g = useRef<THREE.Group>(null);
  useFrame(({ camera }) => { g.current?.quaternion.copy(camera.quaternion); });
  return (
    <>
      <hemisphereLight args={["#ffffff", "#b9aeaa", 1.9]} />
      <group ref={g}><directionalLight position={[-0.9, 1.2, 2.2]} intensity={1.25} color="#fff8f1" /><directionalLight position={[1.6, 0.6, 1.4]} intensity={0.45} color="#eef4ff" /></group>
    </>
  );
}

/** 依外框或臉部對好鏡頭，之後交給滑鼠旋轉縮放。 */
export function Orbit({ object, focus, shot }: { object: THREE.Object3D; focus?: Focus; shot: Shot }) {
  const { camera, size, invalidate } = useThree();
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  useEffect(() => {
    const b = new THREE.Box3().setFromObject(object), all = b.getCenter(new THREE.Vector3()), s = b.getSize(new THREE.Vector3());
    const face = focus && !shot.full, aspect = size.width / Math.max(1, size.height);
    const c = face ? new THREE.Vector3(...focus.center) : all, span = face ? focus.span * 1.15 : Math.max(s.y, Math.max(s.x, s.z) / aspect) * 1.1;
    const cam = camera as THREE.PerspectiveCamera, a = THREE.MathUtils.degToRad(shot.yaw + (focus?.yaw ?? 0)), d = (span / 2 / Math.tan(THREE.MathUtils.degToRad(12))) * Math.max(1, 0.85 / aspect) + (face ? 0 : Math.max(s.x, s.z) / 2); // 透視下靠近鏡頭的一面會變大
    Object.assign(cam, { fov: 24, aspect, near: d / 200, far: d * 20 + s.length() * 4 });
    cam.position.set(c.x + Math.sin(a) * d, c.y, c.z + Math.cos(a) * d);
    cam.updateProjectionMatrix();
    controls.current?.target.copy(c);
    controls.current?.update();
    invalidate();
  }, [object, focus, shot, camera, size.width, size.height, invalidate]);
  return <OrbitControls ref={controls} enableDamping={false} onChange={() => invalidate()} />;
}

function Model({ url, focus, shot, tone, highlight, u }: Props & { u: Uniforms }) {
  const gltf = useLoader(GLTFLoader, url);
  const invalidate = useThree((s) => s.invalidate);
  const parts = useMemo(() => {
    const out: { id: string; mesh: THREE.Mesh; own: THREE.Material | THREE.Material[] }[] = [];
    gltf.scene.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      const m = o.material as THREE.MeshStandardMaterial, a = gltf.parser.associations;
      o.frustumCulled = false; // 骨架模型的包圍盒是綁定姿勢
      if (m.alphaTest > 0) m.alphaToCoverage = true;
      if (m.map) m.map.anisotropy = 8;
      attachTone(m, u);
      m.needsUpdate = true;
      let n: THREE.Object3D | null = o, node: number | undefined;
      while (n && (node = (a.get(n) as { nodes?: number } | undefined)?.nodes) === undefined) n = n.parent;
      out.push({ id: `${node}:${(a.get(o) as { primitives?: number } | undefined)?.primitives ?? 0}`, mesh: o, own: m });
    });
    return out;
  }, [gltf, u]);
  useEffect(() => { setTone(u, tone ?? {}); invalidate(); }, [u, tone, invalidate]);
  useEffect(() => {
    for (const p of parts) p.mesh.material = p.id === highlight ? mark : p.own;
    invalidate();
    return () => { for (const p of parts) p.mesh.material = p.own; };
  }, [parts, highlight, invalidate]);
  return <><primitive object={gltf.scene} /><Orbit object={gltf.scene} focus={focus} shot={shot} /></>;
}

export default function CharacterViewer(p: Props) {
  const u = useMemo(uniforms, []); // 與畫布同壽命：材質會被快取，換模型再換回來仍要指向同一組
  return (
    <Boundary url={p.url}>
      <Canvas flat frameloop="demand" dpr={[1, 2]} gl={{ alpha: true, antialias: true, preserveDrawingBuffer: true }} aria-label="角色模型檢視" role="img">
        <Lights />
        <Suspense fallback={null}><Model key={p.url} {...p} u={u} /></Suspense>
      </Canvas>
    </Boundary>
  );
}
