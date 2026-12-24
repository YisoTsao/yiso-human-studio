"use client";
import { ArrowLeft, Check, Circle, Image as Img, ImagePlus, LoaderCircle, PackageCheck, PanelLeft, PanelRight, PersonStanding, ScanFace } from "lucide-react";
import { type DragEvent, Fragment, useCallback, useEffect, useRef, useState } from "react";
import CharacterStep from "@/components/Character";
import Compare from "@/components/Compare";
import Dialog from "@/components/Dialog";
import ExportPanel from "@/components/ExportPanel";
import GlbPreview from "@/components/GlbPreview";
import { Guide, PhotoStage, QualityPanel, SourceList } from "@/components/Photos";
import { Blocked, Outdated, Toast } from "@/components/Problem";
import { API_VERSION, type ApiProblem, type Job, MAX_PHOTOS, type Revision, api, isActive, problem, refresh, useJobEvents, useProject, useSystem, usable, vname, when } from "@/lib/api";
import { glbs } from "@/lib/glb";
import { useView } from "@/lib/view";

type Step = "photos" | "compare" | "character" | "export";
const STAGES: [string, string][] = [["quality", "確認主體"], ["landmarks", "偵測特徵點"], ["initial_mesh", "估計臉型"], ["refine", "精算對位"], ["export", "建立模型"], ["appearance", "皮膚與眼睛"], ["validating", "重新載入驗證"]];

export default function Page() {
  const [id, setId] = useState<string | null | undefined>(undefined);
  useEffect(() => setId(new URLSearchParams(location.search).get("id")), []);
  if (id === undefined) return null;
  if (!id) return <Blocked p={{ code: "not_found", message: "沒有指定專案。", action: "", retryable: false }} retry={() => location.reload()} />;
  return <Workspace id={id} />;
}

/** 同一專案只有第一個視窗可寫；第一個關閉後，等待中的視窗自動接手。 */
function useWriter(id: string) {
  const [w, setW] = useState<boolean | null>(null);
  useEffect(() => {
    const ac = new AbortController();
    let release = () => {};
    const hold = () => new Promise<void>((r) => { release = r; });
    navigator.locks.request(`yhs-${id}`, { signal: ac.signal }, () => { setW(true); return ac.signal.aborted ? undefined : hold(); }).catch(() => {});
    const t = setTimeout(() => setW((x) => x ?? false), 400);
    return () => { clearTimeout(t); ac.abort(); release(); };
  }, [id]);
  return w;
}

function Workspace({ id }: { id: string }) {
  const { data: p, error, mutate } = useProject(id);
  const { data: sys } = useSystem();
  const writer = useWriter(id), ro = writer === false;
  const [step, setStep] = useState<Step | null>(null);
  const [selId, setSel] = useState<string | null>(null), [revId, setRev] = useState<string | null>(null);
  const [cropping, setCropping] = useState(false), [zoom, setZoom] = useState<{ id: string; box: number[] } | null>(null);
  const [mode, setMode] = useState<"fast" | "refined">("refined");
  const [err, setErr] = useState<ApiProblem | null>(null);
  const [files, setFiles] = useState<File[] | null>(null), [rights, setRights] = useState(false), [sending, setSending] = useState(false);
  const [purge, setPurge] = useState<string | null>(null);
  const [drawer, setDrawer] = useState<"left" | "right" | null>(null), [over, setOver] = useState(false);
  const [glb, setGlb] = useState<File[] | null>(null), [peek, setPeek] = useState<File[] | null>(null);
  const [tint, setTint] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const fail = useCallback((e: unknown) => setErr(problem(e)), []);
  const v = useView();

  const fit = p?.jobs.find((j) => j.type === "fit_head");
  const live = useJobEvents(fit, id);
  const hairJob = p?.jobs.find((j) => j.type === "style_hair");
  const hairLive = useJobEvents(hairJob, id);
  const active = p?.revisions.find((r) => r.id === p.activeRevision) ?? null;
  const rev = p?.revisions.find((r) => r.id === revId) ?? active;
  const sel = p?.sources.find((s) => s.id === selId) ?? p?.sources.find((s) => s.isMain) ?? p?.sources[0] ?? null;
  const cur: Step = step ?? (active ? "compare" : "photos");
  const running = isActive(fit), styling = isActive(hairJob);
  // 主圖排第一；其他角度的照片自動一起用，每個角度先取一張
  const main = p?.sources.find((s) => s.isMain && usable(s)) ?? (sel && usable(sel) ? sel : p?.sources.find(usable)) ?? null;
  const rest = (p?.sources ?? []).filter((s) => usable(s) && s.id !== main?.id);
  const fresh = rest.filter((s, i) => s.angle !== main?.angle && rest.findIndex((x) => x.angle === s.angle) === i);
  const using = main ? [main, ...fresh, ...rest.filter((s) => !fresh.includes(s))].slice(0, MAX_PHOTOS) : [];
  const pending = !!p?.sources.some((s) => !s.excluded && !s.analysis);

  // 這個視窗看著它跑完才自動切到比對
  const watched = useRef<string | null>(null);
  const making = running ? fit : styling ? hairJob : p?.jobs.find((j) => j.id === watched.current);
  useEffect(() => {
    if (!making) return;
    if (isActive(making)) watched.current = making.id;
    else if (watched.current === making.id) {
      watched.current = null;
      if (making.state === "succeeded" && making.outputRefs?.revisionId) {
        setRev(making.outputRefs.revisionId);
        setStep("compare");
        v.resetPhoto();
        if (making.type === "style_hair") { v.set({ layout: "model", hair: true, look: "parts" }); v.look_at(30); }
      }
    }
  }, [making, v]);
  useEffect(() => {
    const f = (e: KeyboardEvent) => {
      if (e.key === "Escape") { setCropping(false); setZoom(null); setDrawer(null); return; }
      if (e.metaKey || e.ctrlKey || e.altKey || (e.target as HTMLElement).closest("input,select,textarea,dialog")) return;
      if (document.querySelector("[data-character],[data-preview]")) return; // 換角色步驟有自己的鏡頭
      const s = useView.getState();
      const go = (yaw: number) => { if (s.layout === "side") s.set({ free: true }); else if (s.layout !== "model") s.set({ layout: "model" }); s.look_at(yaw); };
      if (e.key === "1") go(0);
      else if (e.key === "3") go(90);
      else if (e.key === "5") s.set({ ortho: !s.ortho });
      else if (e.key.toLowerCase() === "f") { if (s.layout === "model" || (s.layout === "side" && s.free)) s.look_at(s.shot.yaw); else s.resetPhoto(); }
    };
    addEventListener("keydown", f);
    return () => removeEventListener("keydown", f);
  }, []);
  useEffect(() => { if (p) document.title = `${p.name} · Yiso Human Studio`; }, [p]);

  if (error && !p) return <Blocked p={problem(error)} retry={() => mutate()} />;
  if (!p) return <div className="center" role="status"><LoaderCircle className="ic spin" />開啟專案…</div>;

  const old = !!sys && sys.apiVersion !== API_VERSION; // 服務還是更新前啟動的那一個
  const act = async (f: () => Promise<unknown>) => { try { await f(); } catch (e) { fail(e); } finally { await refresh(id); } };
  const patch = (body: object) => sel && act(() => api(`/sources/${sel.id}`, { method: "PATCH", body }));
  const start = () => using.length > 0 && act(() => api(`/projects/${id}/jobs`, { method: "POST", headers: { "Idempotency-Key": crypto.randomUUID() }, body: { type: "fit_head", baseRevision: p.activeRevision, sourceIds: using.map((s) => s.id), options: { mode } } }));
  const addHair = () => rev && act(() => api(`/revisions/${rev.id}/hair`, { method: "POST", headers: { "Idempotency-Key": crypto.randomUUID() }, body: { baseRevision: p.activeRevision, colorSource: tint || null } }));
  const revise = (action: "adopt" | "restore", r: Revision) => act(async () => {
    const n = await api<{ revisionId: string }>(`/projects/${id}/revisions`, { method: "POST", headers: { "If-Match": `"${p.activeRevision ?? "none"}"` }, body: { action, revisionId: r.id } });
    setRev(n.revisionId);
  });
  const choose = (l: FileList | null) => { if (l?.length) { setRights(false); setFiles([...l]); } };
  const upload = async () => {
    setSending(true);
    let last: string | null = null;
    for (const f of files ?? []) {
      const b = new FormData();
      b.append("file", f);
      b.append("rights", "confirmed");
      try { last = (await api<{ sourceId: string }>(`/projects/${id}/sources`, { method: "POST", body: b })).sourceId; } catch (e) { fail(e); }
    }
    await refresh(id);
    if (last) { setSel(last); setStep("photos"); }
    setSending(false);
    setFiles(null);
  };
  const drop = (e: DragEvent) => {
    e.preventDefault(); setOver(false);
    const g = glbs(e.dataTransfer.files);
    // 模型拖到哪一步都行：可以換臉就帶去換臉，否則純預覽
    if (g.length) { if (rev?.summary.appearance && !ro && !old) { setGlb(g); setStep("character"); } else setPeek(g); return; }
    if (!ro) choose(e.dataTransfer.files);
  };
  const s = rev?.summary;

  return (
    <div style={{ height: "100%" }} onDragOver={(e) => { if ((cur !== "character" || old) && e.dataTransfer.types.includes("Files")) { e.preventDefault(); setOver(true); } }} onDragLeave={(e) => { if (!e.relatedTarget) setOver(false); }} onDrop={cur === "character" && !old ? undefined : drop}>
      <header className="top">
        <a className="btn icon" href="/" aria-label="回到專案庫"><ArrowLeft /></a>
        <button className="btn icon only-narrow" aria-label="素材與版本" aria-expanded={drawer === "left"} onClick={() => setDrawer(drawer === "left" ? null : "left")}><PanelLeft /></button>
        <span className="brand grow" style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{p.name}{active && <span className="sub num" style={{ fontWeight: 400, marginLeft: 10 }}>{vname(active.number)}</span>}</span>
        <nav className="steps" aria-label="步驟">
          {([["photos", "照片", Img], ["compare", "比對", ScanFace], ["character", "換到角色", PersonStanding], ["export", "匯出", PackageCheck]] as const).map(([k, n, I]) => <button key={k} aria-current={cur === k ? "step" : undefined} disabled={k !== "photos" && !rev} onClick={() => { setGlb(null); setStep(k); }}><I className="ic" />{n}</button>)}
        </nav>
        <span className="grow" />
        <button className="btn icon only-tablet" aria-label="設定與檢查" aria-expanded={drawer === "right"} onClick={() => setDrawer(drawer === "right" ? null : "right")}><PanelRight /></button>
      </header>
      {cur === "character" && (old || !p.bodies) ? <div style={{ height: "calc(100% - 84px)" }}><Outdated /></div> : cur === "character" && rev ? <CharacterStep key={rev.id} p={p} rev={rev} ro={ro} fail={fail} drawer={drawer} dropped={glb} /> : <div className="work">
        <aside className={`pane left ${drawer === "left" ? "open" : ""}`} aria-label="素材與版本">
          <SourceList p={p} sel={cur === "photos" ? sel : null} ro={ro} add={() => input.current?.click()} pick={(x) => { setSel(x); setStep("photos"); setCropping(false); setZoom(null); setDrawer(null); }} />
          {p.revisions.length > 0 && (
            <section className="stack"><h2>版本</h2>
              {p.revisions.map((r) => (
                <div className={`rev ${rev?.id === r.id && cur !== "photos" ? "on" : ""}`} key={r.id}>
                  <button onClick={() => { setRev(r.id); if (cur === "photos") setStep("compare"); setDrawer(null); }} aria-label={`檢視 ${vname(r.number)}`}>
                    <img src={`/v1/artifacts/${r.artifacts.thumb}`} alt="" /><span><b className="num">{vname(r.number)}</b> {r.id === p.activeRevision ? <span className="tag now">目前</span> : r.status === "candidate" ? <span className="tag cand">候選</span> : null}<br />
                      <small className="sub num">{r.note || (r.summary.mode === "fast" ? "快速預覽" : "精細擬合")} · {when(r.createdAt)}</small></span></button>
                  {rev?.id === r.id && cur !== "photos" && r.id !== p.activeRevision && <button className="btn" style={{ display: "flex" }} disabled={ro} onClick={() => revise(r.status === "candidate" ? "adopt" : "restore", r)}>{r.status === "candidate" ? "採用這個結果" : "還原為新版本"}</button>}
                </div>
              ))}</section>
          )}
        </aside>
        <main className={`mid ${over ? "drag-on" : ""}`}>
          {ro && <p className="note warn" style={{ margin: 10 }} role="status">這個專案已在另一個視窗開啟，這裡只能檢視。</p>}
          {cur === "photos" ? (sel ? <PhotoStage key={sel.id} s={sel} cropping={cropping} setCropping={setCropping} zoomBox={zoom?.box ?? null} onPatch={patch} /> : (
            <div className="stage"><div className="empty"><h1 style={{ color: "var(--text)" }}>加入一張正面照</h1><Guide />
              <button className="btn primary big" disabled={ro} onClick={() => input.current?.click()}><ImagePlus />選擇照片</button><p className="small">也可以把照片拖進來。JPEG、PNG、WebP，25 MB 以內。</p></div></div>
          )) : rev && <Compare rev={rev} modelOnly={cur === "export"} />}
        </main>
        <aside className={`pane right ${drawer === "right" ? "open" : ""}`} aria-label="設定與檢查">
          {cur === "photos" && running && fit ? <Progress job={fit} live={live} cancel={() => act(() => api(`/jobs/${fit.id}/cancel`, { method: "POST" }))} ro={ro} />
            : cur === "photos" ? (
              <>
                {fit && ["failed", "interrupted"].includes(fit.state) && fit.error && <div className="note error" role="alert"><b>{fit.error.message}</b>{fit.error.action && <span className="small sub">建議：{fit.error.action}</span>}</div>}
                {sel ? <QualityPanel s={sel} hasMany={p.sources.length > 1} onPatch={patch} onAdd={() => input.current?.click()} onDelete={() => setPurge(sel.id)} zoomed={zoom?.id ?? null} onZoom={(i, b) => { setZoom(i && b ? { id: i, box: b } : null); setDrawer(null); }}
                  cropping={cropping} setCropping={(c) => { setCropping(c); setZoom(null); setDrawer(null); }} mode={mode} setMode={setMode} start={start} using={using} pending={pending} busy={running} ro={ro} /> : <p className="sub">加入照片後會檢查清晰度、曝光、遮擋與臉部大小。</p>}
              </>
            ) : rev && s && (cur === "export" ? <ExportPanel key={rev.id} p={p} rev={rev} ro={ro} reveal={sys?.platform === "darwin"} fail={fail} /> : (
              <>
                {s.appearance?.hair && !s.appearance.hair.style && <div className="note"><span>這個版本含舊的推估髮型。重新建立後只會有乾淨的頭部，再另外加上髮型。</span></div>}
                <section className="stack"><h2>對位結果 <span className="tag num">{vname(rev.number)}</span></h2>
                  <dl className="kv num"><dt>誤差中位數</dt><dd className={s.reprojection.medianPct > 3 ? "warn" : ""}>{s.reprojection.medianPct.toFixed(2)}%</dd><dt>95% 的點低於</dt><dd>{s.reprojection.p95Pct.toFixed(2)}%</dd><dt>臉部轉向</dt><dd>{Math.abs(s.reprojection.yawDeg).toFixed(0)}°</dd></dl>
                  <p className="small sub">以{s.reprojection.metric === "interocular" ? "雙眼間距" : "臉框高度"}為基準。3% 以內為佳，超過 5% 需要重做。這個數字只代表五官位置，不代表像不像本人。</p></section>
                {(s.views?.length ?? 1) > 1 && <dl className="kv num">{s.views!.map((x) => <Fragment key={x.photo}><dt>{x.photo === 1 ? "主照片" : `照片 ${x.photo}`}（{Math.abs(x.yawDeg) < 10 ? "正面" : `${x.yawDeg > 0 ? "左" : "右"}側 ${Math.abs(x.yawDeg).toFixed(0)}°`}）</dt><dd>{x.medianPct.toFixed(2)}%</dd></Fragment>)}</dl>}
                <div className="note"><span>{s.views?.some((x) => Math.abs(x.yawDeg) > 30) ? "側臉由你提供的側面照決定；後腦仍是推估。" : "側臉與後腦由正面推估。加入左右側面照後重算，可以改善。"}</span></div>
                {!s.appearance && <div className="note warn"><span>這個版本只有灰模，沒有皮膚貼圖。按「調整照片或重算」重新建立就會加上。</span></div>}
                {!rev.artifacts.photo && <div className="note warn">照片的工作副本已刪除，無法再與照片比對。</div>}
                {s.appearance && (!s.appearance.hair || s.appearance.hair.style) && (
                  <section className="stack"><h2>髮型</h2>
                    <p className="small sub">{s.appearance.hair ? "髮髻＋長瀏海。頭髮是獨立部件，可用上方的「頭髮」開關，也可單獨匯出。" : "加上髮髻＋長瀏海的立體髮型，會存成新版本，臉不會改變。"}</p>
                    <label className="field"><span>髮色取自</span>
                      <select value={tint} disabled={ro || styling} onChange={(e) => setTint(e.target.value)}><option value="">自動：頭髮最多的照片</option>{p.sources.map((x, i) => <option key={x.id} value={x.id}>照片 {i + 1}</option>)}</select></label>
                    {hairJob && ["failed", "interrupted"].includes(hairJob.state) && hairJob.error && <div className="note error" role="alert"><b>{hairJob.error.message}</b>{hairJob.error.action && <span className="small sub">建議：{hairJob.error.action}</span>}</div>}
                    {styling && hairJob ? <button className="btn wide" disabled={ro || hairJob.state === "cancel_requested"} onClick={() => act(() => api(`/jobs/${hairJob.id}/cancel`, { method: "POST" }))}><LoaderCircle className="spin" />{hairLive?.stage === "validating" ? "重新載入驗證…" : "產生髮絲中…"}（取消）</button>
                      : <button className="btn wide" disabled={ro || running} onClick={addHair}>{s.appearance.hair ? "用這個髮色重做" : "加上髮型"}</button>}
                  </section>
                )}
                <div className="foot"><button className="btn wide" onClick={() => setStep("photos")}>調整照片或重算</button>{s.appearance && <button className="btn wide" onClick={() => { setGlb(null); setStep("character"); }}><PersonStanding />換到角色模型</button>}<button className="btn primary wide big" onClick={() => setStep("export")}>檢查並匯出</button></div>
              </>
            ))}
        </aside>
      </div>}
      <footer className="bottom num" role="status">
        <span>{styling ? "產生頭髮中" : running ? `重建中：${STAGES.find(([k]) => k === (live?.stage ?? fit?.stage))?.[1] ?? "準備中"}` : p.jobs.some((j) => j.type === "analyze" && isActive(j)) ? "檢查照片中" : active ? "已儲存" : "尚未重建"}</span>
        {s && cur !== "photos" && <><span>頂點 {s.vertices.toLocaleString()}</span><span>四邊面 {s.quads.toLocaleString()}</span><span>三角面 {s.triangles.toLocaleString()}</span><span>{s.appearance ? (s.appearance.hair ? `頭髮 ${s.appearance.hair.triangles.toLocaleString()} 面` : "皮膚貼圖") : "灰模，無貼圖"}</span><span>估算尺度</span></>}
      </footer>
      <input ref={input} type="file" accept="image/jpeg,image/png,image/webp" multiple hidden onChange={(e) => { choose(e.target.files); e.target.value = ""; }} />
      {files && (
        <Dialog title={files.length > 1 ? `加入 ${files.length} 張照片` : "加入照片"} onClose={() => !sending && setFiles(null)}>
          <ul className="small sub">{files.slice(0, 6).map((f) => <li key={f.name}>{f.name}</li>)}</ul>
          <label className="tick"><input type="checkbox" checked={rights} onChange={(e) => setRights(e.target.checked)} /><span>我有權使用{files.length > 1 ? "這些" : "這張"}照片，且照片中的人同意製作三維模型。</span></label>
          <p className="small sub">照片會複製一份到專案裡，只在這台電腦上處理。</p>
          <div className="acts"><button className="btn" disabled={sending} onClick={() => setFiles(null)}>取消</button><button className="btn primary" disabled={!rights || sending} onClick={upload}>{sending ? "加入中…" : "加入"}</button></div>
        </Dialog>
      )}
      {purge && (
        <Dialog title="刪除這張照片的工作副本？" onClose={() => setPurge(null)}>
          <p>由這張照片建立的版本會保留模型與貼圖，貼圖仍看得出當事人的臉；但無法再與照片比對，也不能用它重新擬合。若要連臉部外觀一起清除，請刪除整個專案。</p><p className="small sub">你電腦上的原始檔案不受影響。</p>
          <div className="acts"><button className="btn" autoFocus onClick={() => setPurge(null)}>保留</button><button className="btn danger" onClick={() => { const x = purge; setPurge(null); act(() => api(`/sources/${x}`, { method: "DELETE" })); }}>刪除副本</button></div>
        </Dialog>
      )}
      {peek && <GlbPreview initial={peek} onClose={() => setPeek(null)} />}
      <Toast p={err} onClose={() => setErr(null)} />
    </div>
  );
}

function Progress({ job, live, cancel, ro }: { job: Job; live: ReturnType<typeof useJobEvents>; cancel: () => void; ro: boolean }) {
  const stage = live?.stage ?? job.stage, at = STAGES.findIndex(([k]) => k === stage), pr = live ? live.progress : job.progress;
  const [t0] = useState(() => Date.now() - (job.elapsed ?? 0) * 1000), [now, setNow] = useState(Date.now());
  useEffect(() => { const t = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(t); }, []);
  const sec = Math.max(0, Math.floor((now - t0) / 1000)), stopping = job.state === "cancel_requested";
  return (
    <>
      <section className="stack"><div className="row between"><h2>{stopping ? "正在取消" : stage === "queued" ? "排隊中" : "重建中"}</h2><span className="num sub">{Math.floor(sec / 60)}:{String(sec % 60).padStart(2, "0")}</span></div>
        <ol className="stages">{STAGES.map(([k, n], i) => <li key={k} className={i === at ? "now" : ""}>{i < at ? <Check className="ok" /> : i === at ? <LoaderCircle className="spin ok" /> : <Circle />}{n}{i === at && pr != null && <span className="num sub">{Math.round(pr * 100)}%</span>}</li>)}</ol>
        {pr != null && <div className="bar-track" role="progressbar" aria-valuenow={Math.round(pr * 100)} aria-valuemin={0} aria-valuemax={100} aria-label="目前階段進度"><i style={{ width: `${pr * 100}%` }} /></div>}</section>
      <p className="small sub">可以離開這個頁面，重建會繼續進行。</p>
      <div className="foot"><button className="btn wide" disabled={stopping || ro} onClick={cancel}>取消重建</button></div>
    </>
  );
}
