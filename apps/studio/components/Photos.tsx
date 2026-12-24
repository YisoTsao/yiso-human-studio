"use client";
import { ArrowRight, Check as Tick, CircleAlert, CircleCheck, Crop, ImagePlus, LoaderCircle, RotateCw, Star, Trash2, TriangleAlert } from "lucide-react";
import { type PointerEvent, useEffect, useRef, useState } from "react";
import { ANGLES, type Angle, MAX_PHOTOS, type Project, type Source, usable } from "@/lib/api";

export const Icon = ({ s }: { s: "ok" | "warn" | "error" }) =>
  s === "ok" ? <CircleCheck className="ok" aria-label="通過" /> : s === "warn" ? <TriangleAlert className="warn" aria-label="警告" /> : <CircleAlert className="error" aria-label="錯誤" />;

export const worst = (s: Source) => (!s.analysis ? null : s.analysis.checks.some((c) => c.status === "error") ? "error" : s.analysis.checks.some((c) => c.status === "warn") ? "warn" : "ok");
/** 旋轉與 EXIF 之後的顯示尺寸 */
const shown = (s: Source): [number, number] => ((s.orientation >= 5 ? 1 : 0) ^ ((s.rotate / 90) % 2) ? [s.height, s.width] : [s.width, s.height]);

export function Guide() {
  return (
    <ul className="guide">
      {["正視鏡頭，自然閉嘴", "露出眉毛、眼睛與下巴，拿掉眼鏡", "均勻柔光，避免強烈側光", "用 2 倍鏡頭或站遠一點，避免廣角變形", "關閉美顏與濾鏡", "再加左右 45° 與側面照，側臉與耳朵會更準；頭髮往後紮、露出額頭最好（選用）"].map((t) => <li key={t}><Tick />{t}</li>)}
    </ul>
  );
}

export function PhotoStage({ s, cropping, setCropping, zoomBox, onPatch }: {
  s: Source; cropping: boolean; setCropping: (v: boolean) => void; zoomBox: number[] | null; onPatch: (b: object) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState([0, 0]);
  const [box, setBox] = useState([0.1, 0.1, 0.9, 0.9]);
  useEffect(() => {
    const o = new ResizeObserver(([e]) => setSize([e.contentRect.width, e.contentRect.height]));
    o.observe(ref.current!);
    return () => o.disconnect();
  }, []);
  useEffect(() => { if (cropping) setBox(s.crop ?? [0.05, 0.05, 0.95, 0.95]); }, [cropping, s.crop]);
  const [iw, ih] = shown(s), c = s.crop ?? [0, 0, 1, 1], a = s.analysis;
  const k0 = Math.min((size[0] - 48) / iw, (size[1] - 72) / ih);
  // 點警示時放大到對應區域；分析座標以裁切後影像為準
  const z = zoomBox && !cropping ? { x: c[0] * iw + (zoomBox[0] + zoomBox[2]) / 2, y: c[1] * ih + (zoomBox[1] + zoomBox[3]) / 2, k: Math.min(size[0] / (zoomBox[2] - zoomBox[0]), size[1] / (zoomBox[3] - zoomBox[1])) * 0.85 } : null;
  const k = Math.max(0.0001, z ? z.k : k0), w = iw * k, h = ih * k;
  const left = z ? size[0] / 2 - z.x * k : (size[0] - w) / 2, top = z ? size[1] / 2 - z.y * k : (size[1] - h) / 2;
  const drag = (corner: number | null) => (e: PointerEvent) => {
    e.preventDefault(); e.stopPropagation();
    const t = e.currentTarget as HTMLElement, x0 = e.clientX, y0 = e.clientY, b0 = box;
    t.setPointerCapture(e.pointerId);
    t.onpointermove = (m) => setBox(moved(b0, corner, (m.clientX - x0) / w, (m.clientY - y0) / h));
    t.onpointerup = t.onpointercancel = () => { t.onpointermove = null; };
  };
  const moved = (b: number[], corner: number | null, dx: number, dy: number) => {
    const cl = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v)), m = 0.08;
    if (corner === null) { const x = cl(dx, -b[0], 1 - b[2]), y = cl(dy, -b[1], 1 - b[3]); return [b[0] + x, b[1] + y, b[2] + x, b[3] + y]; }
    const n = [...b];
    if (corner % 2) n[2] = cl(b[2] + dx, b[0] + m, 1); else n[0] = cl(b[0] + dx, 0, b[2] - m);
    if (corner > 1) n[3] = cl(b[3] + dy, b[1] + m, 1); else n[1] = cl(b[1] + dy, 0, b[3] - m);
    return n;
  };
  const pct = (v: number) => `${v * 100}%`;
  return (
    <div className="stage" ref={ref}>
      {size[0] > 0 && (
        <div className="photo" style={{ left, top, width: w, height: h }}>
          <img src={`/v1/sources/${s.id}/full?r=${s.rotate}`} alt="已匯入的照片" draggable={false} />
          {!cropping && a && (
            <>
              <svg viewBox={`0 0 ${iw} ${ih}`} aria-hidden>
                {s.crop && <path fillRule="evenodd" fill="#0b0d10a8" d={`M0 0H${iw}V${ih}H0ZM${c[0] * iw} ${c[1] * ih}H${c[2] * iw}V${c[3] * ih}H${c[0] * iw}Z`} />}
                {a.landmarks.filter((_, i) => i % 4 === 0).map(([x, y], i) => <circle key={i} cx={c[0] * iw + x} cy={c[1] * ih + y} r={1.6 / k} fill="#75d6cb" />)}
              </svg>
              {a.faces.length > 1 && a.faces.map((f, i) => (
                <button key={i} className="facebtn" aria-pressed={a.selected === i} aria-label={`選擇人臉 ${i + 1}`} onClick={() => onPatch({ face: i })}
                  style={{ left: (c[0] * iw + f.box[0]) * k, top: (c[1] * ih + f.box[1]) * k, width: (f.box[2] - f.box[0]) * k, height: (f.box[3] - f.box[1]) * k }}><span>{a.selected === i ? "主體" : "選這張臉"}</span></button>
              ))}
            </>
          )}
          {cropping && (
            <div style={{ position: "absolute", inset: 0, overflow: "hidden" }}>
              <div className="crop" style={{ left: pct(box[0]), top: pct(box[1]), width: pct(box[2] - box[0]), height: pct(box[3] - box[1]) }} onPointerDown={drag(null)}>
                {["左上", "右上", "左下", "右下"].map((n, i) => (
                  <button key={n} aria-label={`調整${n}角，可用方向鍵`} style={{ left: i % 2 ? "100%" : 0, top: i > 1 ? "100%" : 0, cursor: i === 0 || i === 3 ? "nwse-resize" : "nesw-resize" }} onPointerDown={drag(i)}
                    onKeyDown={(e) => { const d = { ArrowLeft: [-0.01, 0], ArrowRight: [0.01, 0], ArrowUp: [0, -0.01], ArrowDown: [0, 0.01] }[e.key]; if (d) { e.preventDefault(); setBox((b) => moved(b, i, d[0], d[1])); } }} />
                ))}
              </div>
            </div>
          )}
        </div>
      )}
      {cropping && (
        <div className="row" style={{ position: "absolute", bottom: 14, left: "50%", transform: "translateX(-50%)" }}>
          <button className="btn" style={{ background: "var(--panel)" }} onClick={() => setCropping(false)}>取消</button>
          {s.crop && <button className="btn" style={{ background: "var(--panel)" }} onClick={() => { onPatch({ clearCrop: true }); setCropping(false); }}>移除裁切</button>}
          <button className="btn primary" onClick={() => { onPatch({ crop: box.map((v) => Math.round(v * 1e4) / 1e4) }); setCropping(false); }}>套用裁切</button>
        </div>
      )}
    </div>
  );
}

export function SourceList({ p, sel, pick, add, ro }: { p: Project; sel: Source | null; pick: (id: string) => void; add: () => void; ro: boolean }) {
  return (
    <section className="stack">
      <div className="row between"><h2>參考照片</h2><button className="btn icon" aria-label="加入照片" disabled={ro} onClick={add}><ImagePlus /></button></div>
      <ul className="srcs stack">
        {p.sources.map((s) => {
          const w = worst(s);
          return (
            <li key={s.id}><button className={`pick ${s.excluded ? "off" : ""}`} aria-pressed={sel?.id === s.id} onClick={() => pick(s.id)}>
              <img src={`/v1/sources/${s.id}/thumb?r=${s.rotate}`} alt="" />
              <span>{s.angle ? ANGLES[s.angle] : "未判定角度"}<br /><small className="sub">{s.excluded ? "已排除" : s.isMain ? "主圖" : ""}</small></span>
              {w ? <Icon s={w} /> : <LoaderCircle className="ic spin sub" aria-label="檢查中" />}</button></li>
          );
        })}
      </ul>
      {!p.sources.length && <p className="small sub">{p.missingSources ? "照片的工作副本已刪除。" : "還沒有照片。"}</p>}
    </section>
  );
}

/** 說明這次會用哪些照片，以及還缺哪個角度。 */
function Using({ list, total }: { list: Source[]; total: number }) {
  if (!total) return null;
  const has = (side: string) => list.some((s) => s.angle?.startsWith(side));
  const missing = [["left", "左側"], ["right", "右側"]].filter(([k]) => !has(k)).map(([, n]) => n);
  return (
    <p className="small sub">
      {total > 1 ? `使用：${list.map((s) => (s.angle ? ANGLES[s.angle] : "未判定角度")).join("、")}。` : ""}
      {missing.length ? `加入${missing.join("與")}的照片，側臉與耳朵會更準。` : ""}
      {total >= MAX_PHOTOS ? `一次最多用 ${MAX_PHOTOS} 張。` : ""}
    </p>
  );
}

export function QualityPanel({ s, onPatch, onAdd, onDelete, onZoom, zoomed, cropping, setCropping, mode, setMode, start, busy, ro, hasMany, using, pending }: {
  s: Source; onPatch: (b: object) => void; onAdd: () => void; onDelete: () => void; onZoom: (id: string | null, b: number[] | null) => void; zoomed: string | null; cropping: boolean;
  setCropping: (v: boolean) => void; mode: "fast" | "refined"; setMode: (m: "fast" | "refined") => void; start: () => void; busy: boolean; ro: boolean; hasMany: boolean; using: Source[]; pending: boolean;
}) {
  const w = worst(s), warns = s.analysis?.checks.filter((c) => c.status === "warn").length ?? 0;
  const [accepted, setAccepted] = useState("");
  const key = `${s.id}:${s.transformVersion}`, ok = w === "ok" || (w === "warn" && accepted === key);
  return (
    <>
      <section className="stack">
        <h2>照片檢查</h2>
        <div className="row wrap">
          <button className="btn" disabled={ro || busy} onClick={() => onPatch({ rotate: (s.rotate + 90) % 360 })}><RotateCw />旋轉</button>
          <button className="btn" disabled={ro || busy} aria-pressed={cropping} onClick={() => setCropping(!cropping)}><Crop />裁切</button>
          <button className="btn icon" disabled={ro || busy} aria-label="刪除照片" onClick={onDelete}><Trash2 /></button>
        </div>
        <label className="field"><span>拍攝角度</span>
          <select value={s.angle ?? ""} disabled={ro} onChange={(e) => onPatch({ angle: e.target.value as Angle })}>{!s.angle && <option value="">未判定</option>}{Object.entries(ANGLES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
        {hasMany && !s.isMain && <button className="btn" disabled={ro} onClick={() => onPatch({ main: true })}><Star />設為主圖</button>}
      </section>
      <section aria-live="polite">
        {!s.analysis ? <p className="row sub"><LoaderCircle className="ic spin" />檢查清晰度、曝光與人臉…</p> : s.analysis.checks.map((c) => c.box ? (
          <button className="check" key={c.id} aria-pressed={zoomed === c.id} onClick={() => (zoomed === c.id ? onZoom(null, null) : onZoom(c.id, c.box))}><Icon s={c.status} /><b>{c.title}</b><span>{c.detail}</span></button>
        ) : <div className="check" key={c.id}><Icon s={c.status} /><b>{c.title}</b><span>{c.detail}</span></div>)}
      </section>
      <div className="foot">
        {s.excluded ? <button className="btn wide" disabled={ro} onClick={() => onPatch({ excluded: false })}>取消排除</button> : (
          <>
            {(w === "warn" || w === "error") && accepted !== key && (
              <div className={`note ${w}`}><span>{w === "error" ? "這張照片無法重建。" : `有 ${warns} 項提醒，可能影響結果。`}</span>
                <div className="row wrap"><button className="btn" disabled={ro} onClick={onAdd}>補拍</button><button className="btn" disabled={ro} onClick={() => onPatch({ excluded: true })}>排除</button>
                  {w === "warn" && <button className="btn" onClick={() => setAccepted(key)}>仍使用</button>}</div></div>
            )}
            <fieldset><legend>重建方式</legend>
              <div className="seg" role="radiogroup" aria-label="重建方式">{(["refined", "fast"] as const).map((m) => <button key={m} style={{ flex: 1 }} role="radio" aria-checked={mode === m} onClick={() => setMode(m)}>{m === "refined" ? "精細擬合" : "快速預覽"}</button>)}</div>
            </fieldset>
            <Using list={using} total={using.length} />
            <button className="btn primary wide big" disabled={!ok || !using.length || pending || busy || ro} onClick={start}>{pending ? "照片檢查中…" : using.length > 1 ? `用 ${using.length} 張照片重建` : "開始重建"}<ArrowRight /></button>
          </>
        )}
      </div>
    </>
  );
}
