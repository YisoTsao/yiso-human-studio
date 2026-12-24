"use client";
import { OrbitControls } from "@react-three/drei";
import { Canvas, useLoader, useThree } from "@react-three/fiber";
import { Component, type ComponentRef, type ReactNode, Suspense, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { useView } from "@/lib/view";

export type PhotoCam = { width: number; height: number; K: number[][]; observedToCamera: number[][] };
export type Rect = { x: number; y: number; w: number; h: number };

type Controls = ComponentRef<typeof OrbitControls>;

const clay = new THREE.MeshStandardMaterial({ color: "#b9b5b0", roughness: 0.72 });
const wire = new THREE.MeshBasicMaterial({ color: "#1b2027", wireframe: true, transparent: true, opacity: 0.35 });

function Head({ url }: { url: string }) {
  const gltf = useLoader(GLTFLoader, url);
  const { look, wire: showWire, hair, set } = useView();
  const invalidate = useThree((s) => s.invalidate);
  const scene = useMemo(() => {
    const s = gltf.scene.clone(true);
    const meshes: THREE.Mesh[] = [];
    s.traverse((o) => { if (o instanceof THREE.Mesh) meshes.push(o); });
    for (const m of meshes) {
      m.userData.own = m.material;
      const mat = m.material as THREE.MeshStandardMaterial;
      m.userData.cornea = mat.name === "cornea";
      m.userData.extra = ["hair", "hair_front", "hair_cap", "eyelash"].includes(mat.name);
      if (mat.alphaTest > 0) mat.alphaToCoverage = true; // 髮絲邊緣用多重取樣柔化，不需排序
      if (mat.map) mat.map.anisotropy = 8;
      const w = new THREE.Mesh(m.geometry, wire);
      w.userData.wire = true;
      w.raycast = () => {};
      m.add(w);
    }
    return s;
  }, [gltf]);
  useEffect(() => {
    const b = new THREE.Box3().setFromObject(gltf.scene);
    set({ frame: { y: (b.min.y + b.max.y) / 2, span: (b.max.y - b.min.y) * 1.14 } }); // 髮髻會高過頭頂
  }, [gltf, set]);
  useEffect(() => {
    scene.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      if (o.userData.wire) o.visible = showWire && !o.parent?.userData.cornea && !o.parent?.userData.extra;
      else {
        o.material = look === "clay" ? clay : o.userData.own;
        if (o.userData.cornea) o.visible = look === "parts"; // 灰模下角膜會遮住虹膜
        if (o.userData.extra) o.visible = look === "parts" && hair; // 灰模用來檢查臉型，不顯示頭髮
      }
    });
    invalidate();
  }, [scene, look, showWire, hair, invalidate]);
  return <primitive object={scene} />;
}

/** 以擬合相機的內參重現照片視角；rect 是照片在檢視區內的位置，縮放平移時兩邊同步。 */
function MatchedCamera({ cam, rect }: { cam: PhotoCam; rect: Rect }) {
  const { set, size, invalidate } = useThree();
  const camera = useMemo(() => {
    const c = new THREE.PerspectiveCamera();
    (c as THREE.PerspectiveCamera & { manual?: boolean }).manual = true;
    c.matrixAutoUpdate = false;
    return c;
  }, []);
  useEffect(() => {
    const sx = rect.w / cam.width, sy = rect.h / cam.height, K = cam.K, n = 0.01, f = 20;
    const fx = K[0][0] * sx, fy = K[1][1] * sy, cx = K[0][2] * sx + rect.x, cy = K[1][2] * sy + rect.y;
    // prettier-ignore
    camera.projectionMatrix.set(
      2 * fx / size.width, 0, 1 - 2 * cx / size.width, 0,
      0, 2 * fy / size.height, 2 * cy / size.height - 1, 0,
      0, 0, -(f + n) / (f - n), -2 * f * n / (f - n),
      0, 0, -1, 0);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    const m = cam.observedToCamera.flat() as number[];
    const view = new THREE.Matrix4().makeScale(1, -1, -1).multiply(new THREE.Matrix4().set(...(m as Parameters<THREE.Matrix4["set"]>)));
    camera.matrix.copy(view).invert();
    camera.matrixWorld.copy(camera.matrix);
    camera.matrixWorldInverse.copy(view);
    camera.matrixWorldNeedsUpdate = true;
    set({ camera });
    invalidate();
  }, [camera, cam, rect.x, rect.y, rect.w, rect.h, size.width, size.height, set, invalidate]);
  return null;
}


function FreeCamera() {
  const { ortho, shot, frame } = useView();
  const CENTER = useMemo(() => new THREE.Vector3(0, frame.y, 0.01), [frame.y]), SPAN = frame.span;
  const { size, set, invalidate, scene } = useThree();
  const controls = useRef<Controls>(null);
  const aspect = size.width / Math.max(1, size.height);
  const camera = useMemo(() => (ortho ? new THREE.OrthographicCamera() : new THREE.PerspectiveCamera(24, 1, 0.01, 20)), [ortho]);
  const place = (yaw: number) => {
    const a = THREE.MathUtils.degToRad(yaw), d = (SPAN / 2 / Math.tan(THREE.MathUtils.degToRad(12))) * Math.max(1, 0.85 / aspect);
    camera.position.set(CENTER.x + Math.sin(a) * d, CENTER.y, CENTER.z + Math.cos(a) * d);
    camera.zoom = 1;
    camera.lookAt(CENTER);
    controls.current?.target.copy(CENTER);
    camera.updateProjectionMatrix();
    controls.current?.update();
    invalidate();
  };
  useEffect(() => {
    if (camera instanceof THREE.OrthographicCamera) {
      const h = (SPAN / 2) * Math.max(1, 0.85 / aspect);
      Object.assign(camera, { left: -h * aspect, right: h * aspect, top: h, bottom: -h, near: 0.01, far: 20 });
    } else camera.aspect = aspect;
    camera.updateProjectionMatrix();
    set({ camera });
    invalidate();
  }, [camera, aspect, SPAN, set, invalidate]);
  useEffect(() => { place(shot.yaw); }, [camera, shot, CENTER, SPAN]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <>
      <OrbitControls ref={controls} camera={camera} enableDamping={false} minDistance={0.15} maxDistance={4} onChange={() => invalidate()} />
      <DoubleClickFocus onHit={(p) => {
        const c = controls.current;
        if (!c) return;
        const dir = camera.position.clone().sub(c.target).multiplyScalar(0.6);
        c.target.copy(p);
        camera.position.copy(p).add(dir);
        if (camera instanceof THREE.OrthographicCamera) { camera.zoom *= 1.6; camera.updateProjectionMatrix(); }
        c.update();
        invalidate();
      }} scene={scene} camera={camera} />
    </>
  );
}

function DoubleClickFocus({ onHit, scene, camera }: { onHit: (p: THREE.Vector3) => void; scene: THREE.Scene; camera: THREE.Camera }) {
  const el = useThree((s) => s.gl.domElement);
  const cb = useRef(onHit);
  cb.current = onHit;
  useEffect(() => {
    const f = (e: MouseEvent) => {
      const b = el.getBoundingClientRect(), r = new THREE.Raycaster();
      r.setFromCamera(new THREE.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, 1 - ((e.clientY - b.top) / b.height) * 2), camera);
      const hit = r.intersectObject(scene, true)[0];
      if (hit) cb.current(hit.point);
    };
    el.addEventListener("dblclick", f);
    return () => el.removeEventListener("dblclick", f);
  }, [el, scene, camera]);
  return null;
}

export class Boundary extends Component<{ children: ReactNode; url: string }, { bad: boolean }> {
  state = { bad: false };
  static getDerivedStateFromError() { return { bad: true }; }
  componentDidUpdate(p: { url: string }) { if (p.url !== this.props.url && this.state.bad) this.setState({ bad: false }); }
  render() {
    if (!this.state.bad) return this.props.children;
    return (
      <div className="empty" role="alert">
        <p>模型載入失敗。</p>
        <button className="btn" onClick={() => { useLoader.clear(GLTFLoader, this.props.url); this.setState({ bad: false }); }}>重試</button>
      </div>
    );
  }
}

export default function Viewer({ url, match }: { url: string; match?: { cam: PhotoCam; rect: Rect } | null }) {
  return (
    <Boundary url={url}>
      <Canvas flat frameloop="demand" dpr={[1, 2]} gl={{ alpha: true, antialias: true, preserveDrawingBuffer: true }} aria-label="三維模型檢視" role="img">
        {/* 貼圖取自照片，用柔和的正面光與不壓縮的色調，才能直接和照片比對 */}
        <hemisphereLight args={["#ffffff", "#b9aeaa", 1.9]} />
        <directionalLight position={[-0.9, 1.2, 2.2]} intensity={1.25} color="#fff8f1" />
        <directionalLight position={[1.6, 0.6, 1.4]} intensity={0.45} color="#eef4ff" />
        <directionalLight position={[0, 1, -2]} intensity={0.6} />
        <Suspense fallback={null}><Head url={url} /></Suspense>
        {match ? <MatchedCamera {...match} /> : <FreeCamera />}
      </Canvas>
    </Boundary>
  );
}
