"use client";
import { ArrowLeft, Box, Play, Square, Upload } from "lucide-react";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useRef, useState } from "react";
import { bytes } from "@/lib/api";
import { type LocalInfo, glbs } from "@/lib/glb";
import type { Shot } from "./CharacterViewer";

const Stage = dynamic(() => import("./GlbStage"), { ssr: false, loading: () => <div className="empty">載入檢視器…</div> });
export const VIEWS = [["正面", 0], ["左 45°", 45], ["右 45°", -45], ["側面", 90], ["背面", 180]] as const;

export function LocalFacts({ info, setPart }: { info: LocalInfo; setPart: (id: string | null) => void }) {
  const n = (x: number) => (x >= 100 ? x.toFixed(0) : x.toFixed(2));
  return (
    <>
      <dl className="kv num"><dt>三角面</dt><dd>{info.triangles.toLocaleString()}</dd><dt>部件</dt><dd>{info.parts.length}</dd><dt>材質</dt><dd>{info.materials}</dd><dt>寬 × 高 × 深</dt><dd>{info.size.map(n).join(" × ")}</dd><dt>檔案大小</dt><dd>{bytes(info.bytes)}</dd></dl>
      <section className="stack"><h2>部件</h2><p className="small sub">指向部件會在模型上標示。</p>
        <ul className="parts">{info.parts.map((p) => <li key={p.id}><button onPointerEnter={() => setPart(p.id)} onPointerLeave={() => setPart(null)} onFocus={() => setPart(p.id)} onBlur={() => setPart(null)}><span>{p.name}</span><small className="sub num">{p.triangles.toLocaleString()} 面</small></button></li>)}</ul></section>
    </>
  );
}

/** 整頁的 GLB 預覽：拖進來就能看，檔案不離開瀏覽器、不存進專案。 */
export default function GlbPreview({ initial, onClose }: { initial: File[]; onClose: () => void }) {
  const [files, setFiles] = useState(initial), [info, setInfo] = useState<LocalInfo | null>(null), [part, setPart] = useState<string | null>(null);
  const [shot, setShot] = useState<Shot>({ yaw: 0, full: true, n: 0 }), [clip, setClip] = useState(0), [play, setPlay] = useState(false);
  const [over, setOver] = useState(false), [bad, setBad] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const open = useCallback((l: Iterable<File> | null) => {
    const g = glbs(l);
    setBad(!g.length);
    if (g.length) { setFiles(g); setPart(null); setPlay(false); setClip(0); setShot((s) => ({ ...s, yaw: 0, n: s.n + 1 })); }
  }, []);
  useEffect(() => {
    const f = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    addEventListener("keydown", f);
    return () => removeEventListener("keydown", f);
  }, [onClose]);
  return (
    <div className="preview" data-preview onDragOver={(e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); e.stopPropagation(); setOver(true); } }} onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node)) setOver(false); }}
      onDrop={(e) => { e.preventDefault(); e.stopPropagation(); setOver(false); open(e.dataTransfer.files); }}>
      <header className="top"><button className="btn icon" aria-label="關閉預覽" onClick={onClose}><ArrowLeft /></button>
        <span className="brand grow" style={{ display: "block", overflow: "hidden", textOverflow: "ellipsis" }}>{!files.length ? "預覽 GLB" : files.length > 1 ? `${files.length} 個檔案` : files[0].name}</span>
        {files.length > 0 && <button className="btn" onClick={() => input.current?.click()}><Upload />開啟其他 GLB</button>}</header>
      <div className={`preview-body ${files.length ? "" : "bare"}`}>
        <main className={`mid ${over ? "drag-on" : ""}`}>
          {files.length > 0 && <div className="tools">
            <div className="seg" role="group" aria-label="視角">{VIEWS.map(([n, y]) => <button key={n} onClick={() => setShot((s) => ({ ...s, yaw: y, n: s.n + 1 }))}>{n}</button>)}</div>
            {!!info?.clips.length && <div className="row"><button className="btn" onClick={() => setPlay(!play)}>{play ? <Square /> : <Play />}{play ? "停止" : "播放動畫"}</button>
              {info.clips.length > 1 && <select className="search" style={{ width: "auto" }} aria-label="動畫" value={clip} onChange={(e) => setClip(+e.target.value)}>{info.clips.map((c, i) => <option key={i} value={i}>{c}</option>)}</select>}</div>}
          </div>}
          <div className="stage">{files.length ? <Stage files={files} shot={shot} highlight={part} clip={play ? clip : null} onInfo={setInfo} /> : (
            <div className="empty"><Box size={32} /><h1 style={{ color: "var(--text)" }}>把 GLB 拖到這裡</h1><p>放開就能看，拖曳旋轉、滾輪縮放。<br />多個部件檔可以一起拖進來。</p>
              <button className="btn primary big" onClick={() => input.current?.click()}><Upload />選擇 GLB</button><p className="small">只在這個視窗顯示，不會存進專案。</p></div>)}
          </div>
          {bad && <p className="note warn" role="alert" style={{ margin: 10 }}>只能預覽副檔名為 .glb 的檔案。</p>}
        </main>
        {files.length > 0 && <aside className="pane" aria-label="模型資訊">{info ? <LocalFacts info={info} setPart={setPart} /> : <p className="sub">讀取後會列出面數、尺寸與部件。</p>}</aside>}
      </div>
      <input ref={input} type="file" accept=".glb,model/gltf-binary" multiple hidden aria-label="預覽的 GLB" onChange={(e) => { open([...(e.target.files ?? [])]); e.target.value = ""; }} />
    </div>
  );
}
