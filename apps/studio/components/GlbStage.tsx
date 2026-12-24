"use client";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { LoaderCircle } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { type LocalInfo, type LocalModel, loadLocal } from "@/lib/glb";
import { Lights, Orbit, type Shot, mark } from "./CharacterViewer";

/** 金屬材質沒有環境可反射會變全黑；角色步驟之外的模型材質不一，補一點室內環境光。 */
function Room() {
  const { gl, scene, invalidate } = useThree();
  useEffect(() => {
    const g = new THREE.PMREMGenerator(gl), r = new RoomEnvironment(), t = g.fromScene(r, 0.04);
    scene.environment = t.texture;
    scene.environmentIntensity = 0.35;
    invalidate();
    return () => { scene.environment = null; t.dispose(); g.dispose(); r.dispose(); };
  }, [gl, scene, invalidate]);
  return null;
}

function Local({ m, shot, highlight, clip }: { m: LocalModel; shot: Shot; highlight?: string | null; clip: number | null }) {
  const invalidate = useThree((s) => s.invalidate);
  const mixer = useMemo(() => (clip === null ? null : new THREE.AnimationMixer(m.clips[clip].root)), [m, clip]);
  useEffect(() => {
    if (!mixer || clip === null) return;
    mixer.clipAction(m.clips[clip].clip).play();
    invalidate();
    return () => { mixer.stopAllAction(); invalidate(); };
  }, [mixer, m, clip, invalidate]);
  useFrame((_, dt) => { if (mixer) { mixer.update(Math.min(dt, 0.1)); invalidate(); } });
  useEffect(() => {
    const x = highlight ? m.meshes.get(highlight) : null;
    if (!x) return;
    const own = x.material;
    x.material = mark;
    invalidate();
    return () => { x.material = own; invalidate(); };
  }, [m, highlight, invalidate]);
  return <><primitive object={m.scene} dispose={null} /><Orbit object={m.scene} shot={shot} /></>;
}

/** 直接顯示電腦上的 GLB。files 必須是穩定的參照，換了才重新載入。 */
export default function GlbStage({ files, shot, highlight, clip = null, onInfo }: { files: File[]; shot: Shot; highlight?: string | null; clip?: number | null; onInfo?: (i: LocalInfo | null) => void }) {
  const [m, setM] = useState<LocalModel | null>(null), [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    let off = false, got: LocalModel | null = null;
    setM(null); setErr(null); onInfo?.(null);
    loadLocal(files).then((x) => { if (off) return x.dispose(); got = x; setM(x); onInfo?.(x.info); }, (e: Error) => { if (!off) setErr(e.message); });
    return () => { off = true; got?.dispose(); };
  }, [files]); // eslint-disable-line react-hooks/exhaustive-deps
  if (err) return <div className="empty" role="alert"><p>{err}</p></div>;
  if (!m) return <div className="empty" role="status"><LoaderCircle className="ic spin" />讀取模型…</div>;
  return (
    <Canvas flat frameloop="demand" dpr={[1, 2]} gl={{ alpha: true, antialias: true, preserveDrawingBuffer: true }} aria-label="GLB 預覽" role="img">
      <Lights /><Room /><Local m={m} shot={shot} highlight={highlight} clip={clip !== null && clip < m.clips.length ? clip : null} />
    </Canvas>
  );
}
