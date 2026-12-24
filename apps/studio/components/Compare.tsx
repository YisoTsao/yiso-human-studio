"use client";
import { ChevronsLeftRight, Crosshair, Minus, Plus } from "lucide-react";
import dynamic from "next/dynamic";
import { type KeyboardEvent, type PointerEvent, useEffect, useRef, useState } from "react";
import useSWR from "swr";
import { type Revision, api } from "@/lib/api";
import { type Layout, useView } from "@/lib/view";
import type { PhotoCam, Rect } from "./Viewer";

const Viewer = dynamic(() => import("./Viewer"), { ssr: false, loading: () => <div className="empty">載入檢視器…</div> });
const LAYOUTS: [Layout, string][] = [["wipe", "拉桿"], ["side", "並排"], ["overlay", "疊圖"], ["model", "模型"]];

export default function Compare({ rev, modelOnly }: { rev: Revision; modelOnly?: boolean }) {
  const v = useView(), a = rev.artifacts;
  const { data: cam } = useSWR<PhotoCam>(a.camera ? `/artifacts/${a.camera}` : null, api, { revalidateOnFocus: false });
  const { data: marks } = useSWR<{ detected: number[][]; model: number[][] }>(v.marks && a.landmarks ? `/artifacts/${a.landmarks}` : null, api, { revalidateOnFocus: false });
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState([0, 0]);
  useEffect(() => {
    const o = new ResizeObserver(([e]) => setSize([e.contentRect.width, e.contentRect.height]));
    o.observe(ref.current!);
    return () => o.disconnect();
  }, []);
  const layout: Layout = modelOnly || !a.photo ? "model" : v.layout;
  const free = layout === "model" || (layout === "side" && v.free);
  const paneW = layout === "side" ? size[0] / 2 : size[0];
  let rect: Rect = { x: 0, y: 0, w: 1, h: 1 };
  if (cam && size[1]) {
    const k = Math.min(paneW / cam.width, size[1] / cam.height) * v.zoom, w = cam.width * k, h = cam.height * k;
    rect = { x: (paneW - w) / 2 + v.pan[0], y: (size[1] - h) / 2 + v.pan[1], w, h };
  }
  const zoom = (f: number, cx = paneW / 2, cy = size[1] / 2) => {
    const z = Math.min(12, Math.max(1, v.zoom * f)), r = z / v.zoom;
    v.set({ zoom: z, pan: z === 1 ? [0, 0] : [cx - paneW / 2 - (cx - paneW / 2 - v.pan[0]) * r, cy - size[1] / 2 - (cy - size[1] / 2 - v.pan[1]) * r] });
  };
  const pts = useRef(new Map<number, [number, number]>());
  const matched = !free;
  const onDown = (e: PointerEvent) => { if (!matched) return; e.currentTarget.setPointerCapture(e.pointerId); pts.current.set(e.pointerId, [e.clientX, e.clientY]); };
  const onMove = (e: PointerEvent) => {
    const last = pts.current.get(e.pointerId);
    if (!last || !matched) return;
    const others = [...pts.current].filter(([i]) => i !== e.pointerId).map(([, p]) => p);
    pts.current.set(e.pointerId, [e.clientX, e.clientY]);
    if (others[0]) {
      const d = (p: [number, number]) => Math.hypot(p[0] - others[0][0], p[1] - others[0][1]);
      zoom(d([e.clientX, e.clientY]) / Math.max(1, d(last)));
    } else if (v.zoom > 1) v.set({ pan: [v.pan[0] + e.clientX - last[0], v.pan[1] + e.clientY - last[1]] });
  };
  const onUp = (e: PointerEvent) => pts.current.delete(e.pointerId);
  const wheel = useRef(zoom);
  wheel.current = zoom;
  useEffect(() => {
    const el = ref.current!;
    if (!matched) return;
    const f = (e: globalThis.WheelEvent) => {
      e.preventDefault();
      const b = el.getBoundingClientRect(), x = e.clientX - b.left;
      wheel.current(Math.exp(-e.deltaY * 0.002), layout === "side" ? x % (b.width / 2) : x, e.clientY - b.top);
    };
    el.addEventListener("wheel", f, { passive: false });
    return () => el.removeEventListener("wheel", f);
  }, [matched, layout]);

  const setWipe = (x: number) => v.set({ wipe: Math.min(1, Math.max(0, x)) });
  const onWipe = (e: PointerEvent) => {
    e.stopPropagation();
    const t = e.currentTarget as HTMLElement, b = ref.current!.getBoundingClientRect();
    t.setPointerCapture(e.pointerId);
    t.onpointermove = (m) => setWipe((m.clientX - b.left) / b.width);
    t.onpointerup = t.onpointercancel = () => { t.onpointermove = null; };
  };
  const wipeKey = (e: KeyboardEvent) => { const d = { ArrowLeft: -0.02, ArrowRight: 0.02, Home: -1, End: 1 }[e.key]; if (d) { e.preventDefault(); setWipe(v.wipe + d); } };

  const dots = v.marks && marks && cam && (
    <svg style={{ position: "absolute", left: rect.x, top: rect.y, width: rect.w, height: rect.h, overflow: "visible", pointerEvents: "none" }} viewBox={`0 0 ${cam.width} ${cam.height}`} aria-hidden>
      {marks.detected.map((d, i) => (
        <g key={i}><line x1={d[0]} y1={d[1]} x2={marks.model[i][0]} y2={marks.model[i][1]} stroke="#ff8888" strokeWidth={(1 * cam.width) / rect.w} />
          <circle cx={d[0]} cy={d[1]} r={(1.4 * cam.width) / rect.w} fill="#75d6cb" /></g>
      ))}
    </svg>
  );
  const photo = a.photo && <img src={`/v1/artifacts/${a.photo}`} alt="重建使用的照片" draggable={false} style={{ left: rect.x, top: rect.y, width: rect.w, height: rect.h }} />;
  const url = `/v1/artifacts/${matched || v.variant === "observed" ? a.observed_glb : a.neutral_glb}`;
  const model = size[0] > 0 && (matched ? cam : true) && <Viewer url={url} match={matched && cam ? { cam, rect } : null} />;
  const toggle = (k: "wire" | "hair" | "marks" | "ortho", label: string, off = false) => <button aria-pressed={v[k]} disabled={off} onClick={() => v.set({ [k]: !v[k] })}>{label}</button>;

  return (
    <>
      <div className="tools">
        {!modelOnly && a.photo && <div className="seg" role="radiogroup" aria-label="比對方式">{LAYOUTS.map(([k, n]) => <button key={k} role="radio" aria-checked={layout === k} onClick={() => v.set({ layout: k })}>{n}</button>)}</div>}
        {layout === "side" && <div className="seg" role="radiogroup" aria-label="模型鏡頭"><button role="radio" aria-checked={!v.free} onClick={() => v.set({ free: false })}>同步照片</button><button role="radio" aria-checked={v.free} onClick={() => v.set({ free: true })}>自由旋轉</button></div>}
        {free && (
          <>
            <div className="seg" role="group" aria-label="視角">{([["正面", 0], ["左 45°", 45], ["右 45°", -45], ["左側面", 90], ["右側面", -90], ["背面", 180]] as const).map(([n, y]) => <button key={n} onClick={() => v.look_at(y)}>{n}</button>)}</div>
            <div className="seg" role="radiogroup" aria-label="模型版本"><button role="radio" aria-checked={v.variant === "neutral"} onClick={() => v.set({ variant: "neutral" })}>中性</button><button role="radio" aria-checked={v.variant === "observed"} onClick={() => v.set({ variant: "observed" })}>照片表情</button></div>
          </>
        )}
        <div className="seg" role="group" aria-label="顯示">
          <button aria-pressed={v.look === "clay"} onClick={() => v.set({ look: v.look === "clay" ? "parts" : "clay" })}>灰模</button>
          {a.hair && toggle("hair", "頭髮", v.look === "clay")}
          {toggle("wire", "線框")}{!free && toggle("marks", "特徵點")}{free && toggle("ortho", "正交")}
        </div>
        {layout === "overlay" && <label className="row small sub">模型<input type="range" min={0} max={1} step={0.01} value={v.opacity} onChange={(e) => v.set({ opacity: +e.target.value })} style={{ width: 120 }} aria-label="模型不透明度" /></label>}
        {matched && v.zoom > 1 && <button className="btn" onClick={v.resetPhoto}><Crosshair />重設縮放</button>}
      </div>
      <div className={`stage ${matched ? "pannable" : ""}`} ref={ref} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp}>
        {layout === "side" ? (
          <>
            <div className="half l"><div className="layer">{photo}{dots}</div><span className="chip" style={{ left: 12 }}>原始照片</span></div>
            <div className="half r"><div className="layer">{model}</div><span className="chip" style={{ right: 12 }}>模型</span></div>
          </>
        ) : (
          <>
            {layout !== "model" && <div className="layer">{photo}</div>}
            <div className="layer" style={layout === "wipe" ? { clipPath: `inset(0 0 0 ${v.wipe * 100}%)` } : layout === "overlay" ? { opacity: v.opacity } : undefined}>{model}</div>
            {layout !== "model" && dots}
            {layout === "wipe" && (
              <>
                <span className="chip" style={{ left: 12 }}>原始照片</span><span className="chip" style={{ right: 12 }}>模型</span>
                <div className="wiper" role="slider" tabIndex={0} aria-label="照片與模型分隔線" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(v.wipe * 100)} style={{ left: `${v.wipe * 100}%` }} onPointerDown={onWipe} onKeyDown={wipeKey}><i><ChevronsLeftRight size={18} /></i></div>
              </>
            )}
          </>
        )}
        {matched && (
          <div className="stack" style={{ position: "absolute", right: 12, bottom: 12, gap: 4 }} onPointerDown={(e) => e.stopPropagation()}>
            <button className="btn icon" style={{ background: "var(--panel)" }} aria-label="放大" onClick={() => zoom(1.4)}><Plus /></button>
            <button className="btn icon" style={{ background: "var(--panel)" }} aria-label="縮小" onClick={() => zoom(1 / 1.4)}><Minus /></button>
          </div>
        )}
      </div>
    </>
  );
}
