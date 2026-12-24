"use client";
import { Download, FolderOpen, LoaderCircle } from "lucide-react";
import { useState } from "react";
import useSWR from "swr";
import { type Job, type Project, type Revision, type RevisionCheck, api, isActive, problem, refresh, vname, when } from "@/lib/api";
import { useView } from "@/lib/view";
import { Icon } from "./Photos";

const TARGETS = { master: ["Blender 母檔", Infinity], menu: ["PC 角色選單", 120000], race: ["PC 比賽", 60000], web: ["手機／網頁", 30000], far: ["遠景 NPC", 10000] } as const;

export default function ExportPanel({ p, rev, ro, reveal, fail }: { p: Project; rev: Revision; ro: boolean; reveal: boolean; fail: (e: unknown) => void }) {
  const { data, error, mutate } = useSWR<{ items: RevisionCheck[]; blocked: boolean }>(`/revisions/${rev.id}/checks`, api);
  const v = useView();
  const [target, setTarget] = useState<keyof typeof TARGETS>("master");
  const [fmt, setFmt] = useState({ glb: true, obj: false }), [vars, setVars] = useState({ neutral: true, observed: false });
  const [hair, setHair] = useState<"split" | "with" | "none">("split"), hasHair = !!rev.summary.appearance?.hair;
  const [ok, setOk] = useState(""), [sending, setSending] = useState(false), [all, setAll] = useState(false);
  const warns = data?.items.filter((c) => c.level === "warn") ?? [];
  const jobs = p.jobs.filter((j) => j.type === "export" && j.revisionId === rev.id), job: Job | undefined = jobs[0], busy = isActive(job) || sending;
  const [name, limit] = TARGETS[target], faces = rev.summary.triangles + (hair === "none" ? 0 : rev.summary.appearance?.hair?.triangles ?? 0), over = faces > limit;
  const on = (o: Record<string, boolean>) => Object.keys(o).filter((k) => o[k]);
  const go = async () => {
    setSending(true);
    try {
      await api(`/revisions/${rev.id}/exports`, { method: "POST", headers: { "Idempotency-Key": crypto.randomUUID() }, body: { formats: on(fmt), variants: on(vars), hair, warningsAccepted: warns.map((w) => w.id) } });
      await refresh(p.id);
    } catch (e) { fail(e); } finally { setSending(false); }
  };
  const locate = (t: string | null) => { if (t === "back") { v.set({ layout: "model" }); v.look_at(180); } };
  const rows = p.exports.filter((e) => e.revisionId === rev.id);
  return (
    <>
      <section>
        <h2>匯出檢查 <span className="tag num">{vname(rev.number)}</span></h2>
        {error ? <div className="note error" style={{ marginTop: 8 }}>{problem(error).message}<button className="btn" onClick={() => mutate()}>重試</button></div> : !data ? <p className="row sub" style={{ marginTop: 8 }}><LoaderCircle className="ic spin" />核對檔案…</p> : data.items.map((c) => c.target === "back"
          ? <button className="check" key={c.id} onClick={() => locate(c.target)}><Icon s={c.level} /><b>{c.title}</b><span>{c.detail}</span></button>
          : <div className="check" key={c.id}><Icon s={c.level} /><b>{c.title}</b><span>{c.detail}</span></div>)}
        <label className="field" style={{ marginTop: 14 }}><span>對照預算</span>
          <select value={target} onChange={(e) => setTarget(e.target.value as typeof target)}>{Object.entries(TARGETS).map(([k, t]) => <option key={k} value={k}>{t[0]}</option>)}</select></label>
        {limit !== Infinity && <p className={`small num ${over ? "warn" : "sub"}`} style={{ marginTop: 6 }}>{over ? `頭部與頭髮 ${faces.toLocaleString()} 面，已超過${name}整個角色的 ${limit.toLocaleString()} 面上限。匯出的是原始網格，不會自動減面。` : `頭部占${name}上限 ${limit.toLocaleString()} 面的 ${Math.round((faces / limit) * 100)}%。`}</p>}
      </section>
      <fieldset><legend>格式</legend>
        <label className="tick"><input type="checkbox" checked={fmt.glb} onChange={(e) => setFmt({ ...fmt, glb: e.target.checked })} /><span>GLB</span></label>
        <label className="tick"><input type="checkbox" checked={fmt.obj} onChange={(e) => setFmt({ ...fmt, obj: e.target.checked })} /><span>OBJ＋MTL<br /><small className="sub">四邊面，僅靜態網格，不含骨架與形變。</small></span></label></fieldset>
      <fieldset><legend>內容</legend>
        <label className="tick"><input type="checkbox" checked={vars.neutral} onChange={(e) => setVars({ ...vars, neutral: e.target.checked })} /><span>中性表情</span></label>
        <label className="tick"><input type="checkbox" checked={vars.observed} onChange={(e) => setVars({ ...vars, observed: e.target.checked })} /><span>照片當下的表情與姿態</span></label></fieldset>
      {hasHair && <fieldset><legend>頭髮</legend>
        {([["split", "完整模型，另附單獨的頭部與頭髮"], ["with", "只要完整模型"], ["none", "不含頭髮"]] as const).map(([k, n]) => <label className="tick" key={k}><input type="radio" name="hair" checked={hair === k} onChange={() => setHair(k)} /><span>{n}</span></label>)}</fieldset>}
      <div className="foot">
        {job?.state === "failed" && job.error && <div className="note error" role="alert">{job.error.message}</div>}
        {rows[0] && (
          <div className="note" role="status"><b className="ok">已匯出並通過回讀</b>
            {(all ? rows : rows.slice(0, 1)).map((e) => (
              <div className="row between" key={e.id}><span className="small sub num">{when(e.createdAt)}</span><span className="row">
                <a className="btn" href={`/v1/artifacts/${e.artifactIds[0]}`} download><Download />下載</a>
                {reveal && <button className="btn icon" aria-label="在 Finder 顯示" title="在 Finder 顯示" onClick={() => api(`/exports/${e.id}/reveal`, { method: "POST" }).catch(fail)}><FolderOpen /></button>}</span></div>
            ))}
            {rows.length > 1 && <button className="btn" onClick={() => setAll(!all)}>{all ? "只看最新" : `較早的 ${rows.length - 1} 次匯出`}</button>}
          </div>
        )}
        {warns.length > 0 && !data?.blocked && <label className="tick"><input type="checkbox" checked={ok === rev.id} onChange={(e) => setOk(e.target.checked ? rev.id : "")} /><span>我了解上述 {warns.length} 項警告，並記錄在報告中</span></label>}
        <button className="btn primary wide big" disabled={ro || busy || !data || data.blocked || (warns.length > 0 && ok !== rev.id) || !on(fmt).length || !on(vars).length} onClick={go}>
          {busy ? <><LoaderCircle className="spin" />{job?.state === "validating" ? "重新載入驗證…" : "匯出中…"}</> : "匯出"}</button>
        <p className="small sub">{rev.summary.appearance ? "交付包含模型、貼圖與 Blender 母檔（需已安裝 Blender）。貼圖取自照片，看得出當事人的臉；不含原始照片與臉型參數。" : "交付包不含原始照片與可重建臉型的參數。"}</p>
      </div>
    </>
  );
}
