"use client";
import { Boxes, Download, LoaderCircle, Trash2, Upload } from "lucide-react";
import dynamic from "next/dynamic";
import { type DragEvent, useEffect, useMemo, useRef, useState } from "react";
import { type HairMode, type Job, type Project, type Revision, type Role, type SwapOptions, type ToneSet, ApiError, api, isActive, refresh, useJobEvents, vname, when } from "@/lib/api";
import { type LocalInfo, glbs } from "@/lib/glb";
import { GROUPS, SLIDERS } from "@/lib/tone";
import type { Shot } from "./CharacterViewer";
import { LocalFacts, VIEWS } from "./GlbPreview";

const Viewer = dynamic(() => import("./CharacterViewer"), { ssr: false, loading: () => <div className="empty">載入檢視器…</div> });
const Local = dynamic(() => import("./GlbStage"), { ssr: false, loading: () => <div className="empty">載入檢視器…</div> });
const ROLES: [Role, string][] = [["head", "頭（替換）"], ["face", "眼睛、牙齒（替換）"], ["hair", "頭髮"], ["deco", "髮飾"], ["keep", "保留"], ["drop", "移除"]];
const HAIRS: [HairMode, string, string][] = [["natural", "自然髮絲", "用 mesh-2-hair 把角色的頭髮長成髮絲"], ["original", "保留原本", "沿用角色的頭髮，只貼合新頭型"], ["head", "這個版本的髮型", "使用「比對」步驟加上的髮型"], ["none", "不要頭髮", ""]];
const STAGE: Record<string, string> = { queued: "排隊中", body: "讀取部件…", locate: "對齊臉部…", swap: "換臉中…", validating: "重新載入驗證…", export: "寫入色調並打包…" };
const START: SwapOptions = { hair: "natural", scale: 1, up: 0, forward: 0 };
const FIT = [["scale", "大小", 0.7, 1.4, 0.01, (v: number) => `${Math.round(v * 100)}%`], ["up", "上下", -40, 40, 1, (v: number) => `${v} mm`], ["forward", "前後", -40, 40, 1, (v: number) => `${v} mm`]] as const;
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const full = (t: ToneSet | null) => GROUPS.map(([g]) => SLIDERS.map(([k]) => t?.[g]?.[k] ?? 0));

export default function CharacterStep({ p, rev, ro, fail, drawer, dropped }: { dropped: File[] | null; p: Project; rev: Revision; ro: boolean; fail: (e: unknown) => void; drawer: "left" | "right" | null }) {
  const [bodyId, setBody] = useState<string | null>(null), [charId, setChar] = useState<string | null>(null);
  const [part, setPart] = useState<string | null>(null), [shot, setShot] = useState<Shot>({ yaw: 0, full: false, n: 0 });
  const [files, setFiles] = useState<File[] | null>(dropped), [info, setInfo] = useState<LocalInfo | null>(null), [rights, setRights] = useState(false), [sending, setSending] = useState(false), [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const char = p.characters.find((c) => c.id === charId) ?? (bodyId ? null : p.characters[0]) ?? null;
  const body = p.bodies.find((b) => b.id === (bodyId ?? char?.bodyId)) ?? (char ? null : p.bodies[0]) ?? null;
  const last = (t: Job["type"]) => p.jobs.find((j) => j.type === t);
  const job = p.jobs.find((j) => ["import_body", "swap_head", "export_character"].includes(j.type) && isActive(j)), live = useJobEvents(job, p.id);
  const [opt, setOpt] = useState<SwapOptions>(char?.options ?? START), [tone, setTone] = useState<ToneSet>(char?.tone ?? {}), [group, setGroup] = useState<(typeof GROUPS)[number][0]>("all");
  const pending = useRef<{ id: string; tone: ToneSet } | null>(null), timer = useRef<ReturnType<typeof setTimeout>>(undefined);

  // 完成後自動切到新結果
  const watched = useRef<string | null>(null);
  useEffect(() => {
    if (job) { watched.current = job.id; return; }
    const j = p.jobs.find((x) => x.id === watched.current);
    if (!j) return;
    watched.current = null;
    if (j.outputRefs?.bodyId) { setBody(j.outputRefs.bodyId); setChar(null); setOpt(START); setShot((s) => ({ ...s, full: true })); }
    if (j.type === "swap_head" && j.outputRefs?.characterId) { setChar(j.outputRefs.characterId); setBody(null); setPart(null); setShot((s) => ({ yaw: 0, full: false, n: s.n + 1 })); }
  }, [job, p.jobs]);
  // 只在切換角色時載入它的設定，不覆蓋正在拖曳的滑桿
  const shown = char?.id;
  useEffect(() => { if (char) { setTone(char.tone); setOpt(char.options); } }, [shown]); // eslint-disable-line react-hooks/exhaustive-deps

  const flush = async () => {
    clearTimeout(timer.current);
    const x = pending.current;
    pending.current = null;
    if (x) await api(`/characters/${x.id}`, { method: "PATCH", body: { tone: x.tone } });
  };
  useEffect(() => () => { void flush().catch(() => {}); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const act = async (f: () => Promise<unknown>) => { try { await flush(); await f(); } catch (e) { fail(e); } finally { await refresh(p.id); } };
  const paint = (t: ToneSet) => {
    if (!char) return;
    setTone(t);
    pending.current = { id: char.id, tone: t };
    clearTimeout(timer.current);
    timer.current = setTimeout(() => { flush().then(() => refresh(p.id)).catch(fail); }, 500);
  };
  const post = (path: string, b: object) => act(() => api(path, { method: "POST", headers: { "Idempotency-Key": crypto.randomUUID() }, body: b }));
  const choose = (l: FileList | null) => {
    if (!l?.length) return;
    const g = glbs(l);
    if (!g.length) return fail(new ApiError(415, { code: "bad_glb", message: "只能使用副檔名為 .glb 的模型。", action: "", retryable: false }));
    setRights(false); setPart(null); setFiles(g); setShot((s) => ({ yaw: 0, full: true, n: s.n + 1 }));
  };
  const upload = async () => {
    setSending(true);
    const b = new FormData();
    for (const f of files ?? []) b.append("files", f);
    b.append("rights", "confirmed");
    await act(() => api(`/projects/${p.id}/bodies`, { method: "POST", body: b }));
    setSending(false);
    setFiles(null);
  };
  const drop = (e: DragEvent) => { e.preventDefault(); setOver(false); if (!ro && !busy) choose(e.dataTransfer.files); };
  const failed = (["import_body", "swap_head", "export_character"] as const).map(last).filter((j): j is Job => !!j).sort((a, b) => b.createdAt - a.createdAt)[0];
  const heads = body ? Object.values(body.roles).filter((r) => r === "head").length : 0, own = !!rev.summary.appearance?.hair;
  const focus = useMemo(() => char?.info.focus, [shown]); // eslint-disable-line react-hooks/exhaustive-deps
  const url = char ? `/v1/characters/${char.id}/character.glb` : body ? `/v1/bodies/${body.id}/model.glb` : null;
  const t = tone[group] ?? {}, packed = char?.packageAt && same(full(char.packageTone), full(tone));
  const busy = !!job || sending;

  return (
    <div className="work" data-character onDragOver={(e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); if (!ro) setOver(true); } }} onDragLeave={(e) => { if (!e.relatedTarget) setOver(false); }} onDrop={drop}>
      <aside className={`pane left ${drawer === "left" ? "open" : ""}`} aria-label="角色與結果">
        <section className="stack"><h2>角色模型</h2>
          {p.bodies.map((b) => (
            <div key={b.id} className={`rev ${!char && body?.id === b.id ? "on" : ""}`}>
              <button onClick={() => { setFiles(null); setBody(b.id); setChar(null); setShot((s) => ({ ...s, full: true })); }}><img src={`/v1/bodies/${b.id}/thumb.jpg`} alt="" /><span>{b.name}<br /><small className="sub num">{b.info.parts.length} 個部件 · {when(b.createdAt)}</small></span></button>
              {!char && body?.id === b.id && <button className="btn" style={{ display: "flex" }} disabled={ro || busy} onClick={() => { setBody(null); act(() => api(`/bodies/${b.id}`, { method: "DELETE" })); }}><Trash2 />移除模型</button>}
            </div>
          ))}
          <button className="btn wide" disabled={ro || busy} onClick={() => input.current?.click()}><Upload />選擇其他 GLB</button>
        </section>
        {p.characters.length > 0 && <section className="stack"><h2>合併結果</h2>
          {p.characters.map((c) => {
            const r = p.revisions.find((x) => x.id === c.revisionId);
            return (
              <div key={c.id} className={`rev ${char?.id === c.id ? "on" : ""}`}>
                <button onClick={() => act(async () => { setFiles(null); setChar(c.id); setBody(null); setPart(null); setShot((s) => ({ ...s, full: false })); })}><img src={`/v1/characters/${c.id}/thumb.jpg`} alt="" /><span>{r ? `${vname(r.number)} 的臉` : "換臉"}<br /><small className="sub num">{HAIRS.find(([k]) => k === c.info.hair)?.[1]} · {when(c.createdAt)}</small></span></button>
                {char?.id === c.id && <button className="btn" style={{ display: "flex" }} disabled={ro || busy} onClick={() => { pending.current = null; setChar(null); act(() => api(`/characters/${c.id}`, { method: "DELETE" })); }}><Trash2 />刪除結果</button>}
              </div>
            );
          })}</section>}
      </aside>

      <main className={`mid ${over ? "drag-on" : ""}`}>
        {(files || url) && <div className="tools">
          <div className="seg" role="group" aria-label="視角">{VIEWS.map(([n, y]) => <button key={n} onClick={() => setShot((s) => ({ ...s, yaw: y, n: s.n + 1 }))}>{n}</button>)}</div>
          {char && !files && <div className="seg" role="radiogroup" aria-label="範圍"><button role="radio" aria-checked={!shot.full} onClick={() => setShot((s) => ({ ...s, full: false }))}>臉部</button><button role="radio" aria-checked={shot.full} onClick={() => setShot((s) => ({ ...s, full: true }))}>全身</button></div>}
        </div>}
        <div className="stage">
          {files ? <Local files={files} shot={shot} highlight={part} onInfo={setInfo} /> : url ? <Viewer url={url} focus={focus} shot={shot} tone={char ? tone : undefined} highlight={char ? null : part} /> : (
            <div className="empty"><Boxes size={32} /><h1 style={{ color: "var(--text)" }}>選擇要合併的角色模型</h1><p>模型要先拆好部件：頭、頭髮、身體分開。<br />可以是一個 GLB，或一次選取每個部件的 GLB。<br />選好後先看預覽，再換上 {vname(rev.number)} 的臉。</p>
              <button className="btn primary big" disabled={ro || busy} onClick={() => input.current?.click()}>{job ? <LoaderCircle className="spin" /> : <Upload />}{job ? "讀取部件…" : "選擇 GLB"}</button><p className="small">也可以把檔案拖進來，合計 400 MB 以內。不支援 Draco、Meshopt 壓縮。</p></div>
          )}
        </div>
      </main>

      <aside className={`pane right ${drawer === "right" ? "open" : ""}`} aria-label="換臉設定">
        {files ? (
          <>
            <h2>{files.length > 1 ? `${files.length} 個部件檔` : files[0].name}</h2>
            {info ? <LocalFacts info={info} setPart={setPart} /> : <p className="sub">讀取後會列出面數、尺寸與部件。</p>}
            {info && info.parts.length < 2 && <div className="note warn"><span>這個模型只有一個部件，無法換臉。請先把頭和身體拆開。</span></div>}
            <div className="foot">
              <label className="tick"><input type="checkbox" checked={rights} onChange={(e) => setRights(e.target.checked)} /><span>我有權使用並修改這個模型。</span></label>
              <button className="btn primary wide big" disabled={!rights || !info || info.parts.length < 2 || busy || ro} onClick={upload}>{sending ? "匯入中…" : "使用這個模型"}</button>
              <button className="btn wide" disabled={sending} onClick={() => { setFiles(null); setPart(null); }}>取消</button>
              <p className="small sub">檔案會複製一份到專案裡，只在這台電腦上處理。</p>
            </div>
          </>
        ) : <>
        {!job && failed && ["failed", "interrupted"].includes(failed.state) && failed.error && <div className="note error" role="alert"><b>{failed.error.message}</b>{failed.error.action && <span className="small sub">建議：{failed.error.action}</span>}</div>}
        {char && (
          <section className="stack"><h2>色調</h2>
            <div className="seg" role="radiogroup" aria-label="調整範圍" style={{ justifySelf: "start" }}>{GROUPS.map(([k, n]) => <button key={k} role="radio" aria-checked={group === k} onClick={() => setGroup(k)}>{n}</button>)}</div>
            {SLIDERS.map(([k, n]) => <label className="field" key={k}><span className="row between"><span>{n}</span><span className="num">{Math.round((t[k] ?? 0) * 100)}</span></span>
              <input type="range" min={-0.6} max={0.6} step={0.01} value={t[k] ?? 0} disabled={ro} aria-label={n} onChange={(e) => paint({ ...tone, [group]: { ...t, [k]: +e.target.value } })} /></label>)}
            <div className="row wrap"><button className="btn" disabled={ro || !char.info.suggestedTone.face} onClick={() => paint({ ...tone, ...char.info.suggestedTone })}>膚色配合角色</button><button className="btn" disabled={ro} onClick={() => paint({})}>全部歸零</button></div>
            <p className="small sub">換臉後會自動讓膚色往角色原本的膚色靠近一半。調整即時顯示，匯出時才寫進貼圖。</p>
          </section>
        )}
        {char?.info.warnings.map((w) => <div className="note warn" key={w.code}><span>{w.message}</span></div>)}
        {body && !char && (
          <section className="stack"><h2>部件</h2>
            <p className="small sub">已依名稱推測用途，請確認。指向部件會在模型上標示。</p>
            {body.info.parts.map((x) => (
              <label className="field" key={x.id} onPointerEnter={() => setPart(x.id)} onPointerLeave={() => setPart(null)}><span style={{ overflowWrap: "anywhere" }}>{x.name}</span>
                <select value={body.roles[x.id]} disabled={ro || busy} onFocus={() => setPart(x.id)} onBlur={() => setPart(null)} onChange={(e) => act(() => api(`/bodies/${body.id}`, { method: "PATCH", body: { roles: { [x.id]: e.target.value } } }))}>{ROLES.map(([k, n]) => <option key={k} value={k}>{n}</option>)}</select></label>
            ))}
          </section>
        )}
        {body && (
          <>
            <fieldset><legend>頭髮</legend>{HAIRS.map(([k, n, d]) => <label className="tick" key={k}><input type="radio" name="swap-hair" checked={opt.hair === k} disabled={ro || (k === "head" && !own)} onChange={() => setOpt({ ...opt, hair: k })} /><span>{n}{d && <><br /><small className="sub">{k === "head" && !own ? "這個版本還沒有髮型" : d}</small></>}</span></label>)}</fieldset>
            <section className="stack"><h2>頭部微調</h2>
              {FIT.map(([k, n, a, b, st, f]) => <label className="field" key={k}><span className="row between"><span>{n}</span><span className="num">{f(opt[k])}</span></span><input type="range" min={a} max={b} step={st} value={opt[k]} disabled={ro} aria-label={n} onChange={(e) => setOpt({ ...opt, [k]: +e.target.value })} /></label>)}
              <p className="small sub">位置會自動對齊，通常不用調。改動後要重新合併。</p></section>
          </>
        )}
        {char && !body && <div className="note"><span>原本的角色模型已移除，仍可調色與匯出；要重新換臉請再匯入一次。</span></div>}
        {(body || char) && (
          <div className="foot">
            {job ? <button className="btn wide" disabled={ro || job.state === "cancel_requested"} onClick={() => act(() => api(`/jobs/${job.id}/cancel`, { method: "POST" }))}><LoaderCircle className="spin" />{STAGE[live?.stage ?? job.stage] ?? "處理中…"}（取消）</button> : (
              <>
                {body && <button className={`btn wide ${char ? "" : "primary big"}`} disabled={ro || busy || !heads} onClick={() => post(`/bodies/${body.id}/characters`, { revisionId: rev.id, options: opt })}>{char ? "用目前設定重新合併" : `合併：換上 ${vname(rev.number)} 的臉`}</button>}
                {body && !heads && <p className="small warn">請先把原本的頭設為「頭（替換）」。</p>}
                {char && packed && <a className="btn wide" href={`/v1/characters/${char.id}/package.zip`} download><Download />下載角色</a>}
                {char && !packed && <button className="btn primary wide big" disabled={ro || busy} onClick={() => post(`/characters/${char.id}/exports`, {})}>匯出角色 GLB</button>}
              </>
            )}
          </div>
        )}
        </>}
      </aside>
      <input ref={input} type="file" accept=".glb,model/gltf-binary" multiple hidden aria-label="角色 GLB" onChange={(e) => { choose(e.target.files); e.target.value = ""; }} />
    </div>
  );
}
