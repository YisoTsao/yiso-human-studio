"use client";
import { Archive, ArchiveRestore, Box, Copy, EllipsisVertical, Pencil, Pin, PinOff, Plus, Trash2, UserRound } from "lucide-react";
import { type FormEvent, useMemo, useState } from "react";
import Dialog from "@/components/Dialog";
import GlbPreview from "@/components/GlbPreview";
import NewProject from "@/components/NewProject";
import { Blocked, Toast } from "@/components/Problem";
import { API_VERSION, type ApiProblem, type ProjectCard, api, bytes, problem, useProjects, useSystem, vname, when } from "@/lib/api";
import { glbs } from "@/lib/glb";

export default function Library() {
  const { data, error, mutate } = useProjects();
  const { data: sys } = useSystem();
  const [q, setQ] = useState(""), [sort, setSort] = useState<"updated" | "name" | "size">("updated"), [archived, setArchived] = useState(false);
  const [open, setOpen] = useState<"new" | "sample" | null>(null);
  const [rename, setRename] = useState<ProjectCard | null>(null), [del, setDel] = useState<ProjectCard | null>(null);
  const [err, setErr] = useState<ApiProblem | null>(null);
  const [peek, setPeek] = useState<File[] | null>(null), [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const list = useMemo(() => {
    const by = { updated: (a: ProjectCard, b: ProjectCard) => b.updatedAt - a.updatedAt, name: (a: ProjectCard, b: ProjectCard) => a.name.localeCompare(b.name, "zh-Hant"), size: (a: ProjectCard, b: ProjectCard) => b.diskBytes - a.diskBytes }[sort];
    return (data ?? []).filter((p) => p.archived === archived && p.name.toLowerCase().includes(q.trim().toLowerCase())).sort((a, b) => Number(b.pinned) - Number(a.pinned) || by(a, b));
  }, [data, q, sort, archived]);
  const run = async (f: () => Promise<unknown>) => {
    setBusy(true);
    try { await f(); await mutate(); setRename(null); setDel(null); } catch (e) { setErr(problem(e)); } finally { setBusy(false); }
  };
  if (error && !data) return <Blocked p={problem(error)} retry={() => mutate()} />;
  const patch = (p: ProjectCard, body: object) => run(() => api(`/projects/${p.id}`, { method: "PATCH", body }));
  const starters = (
    <>
      {!!sys?.samples.length && <button className="btn" onClick={() => setOpen("sample")}>試用範例</button>}
      <button className="btn primary" onClick={() => setOpen("new")}><Plus />建立角色</button>
    </>
  );
  return (
    <div style={{ height: "100%" }} className={over ? "drag-on" : ""} onDragOver={(e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); setOver(true); } }} onDragLeave={(e) => { if (!e.relatedTarget) setOver(false); }}
      onDrop={(e) => {
        e.preventDefault(); setOver(false);
        const g = glbs(e.dataTransfer.files);
        if (g.length) setPeek(g);
        else setErr({ code: "bad_glb", message: "這裡可以拖入 GLB 預覽。照片請先按「建立角色」。", action: "", retryable: false });
      }}>
      <header className="top"><span className="brand" style={{ display: "block" }}>Yiso Human Studio</span><span className="grow" /><button className="btn" onClick={() => setPeek([])}><Box />預覽 GLB</button>{!!data?.length && starters}</header>
      <main className="lib">
        {sys && sys.apiVersion !== API_VERSION && <p className="note warn" style={{ maxWidth: 1280, margin: "0 auto 16px" }}>程式已更新，請重新啟動工作室才能使用新功能。</p>}
        {sys?.lowDisk && <p className="note warn" style={{ maxWidth: 1280, margin: "0 auto 16px" }}>磁碟空間不足 1 GB，暫時無法建立新版本。</p>}
        {!data ? <p className="sub" role="status">載入專案…</p> : !data.length ? (
          <div className="center">
            <UserRound size={48} strokeWidth={1.2} className="sub" /><h1>從一張人像開始</h1>
            <p className="sub" style={{ maxWidth: 400 }}>選一張正面照，取得可旋轉、可在 Blender 開啟的頭部模型。照片只在這台電腦上處理。</p>
            <div className="row">{starters}</div>
          </div>
        ) : (
          <>
            <div className="bar">
              <h1>專案</h1>
              <input className="search" type="search" placeholder="搜尋名稱" aria-label="搜尋專案" value={q} onChange={(e) => setQ(e.target.value)} />
              <label className="row small sub">排序<select className="search" style={{ width: "auto" }} value={sort} onChange={(e) => setSort(e.target.value as typeof sort)}>
                <option value="updated">最近更新</option><option value="name">名稱</option><option value="size">磁碟用量</option></select></label>
              <div className="seg" role="group" aria-label="篩選"><button aria-pressed={!archived} onClick={() => setArchived(false)}>使用中</button><button aria-pressed={archived} onClick={() => setArchived(true)}>已封存</button></div>
            </div>
            {!list.length && <p className="sub" style={{ textAlign: "center", padding: 48 }}>{q ? `沒有名稱包含「${q}」的專案。` : archived ? "沒有封存的專案。" : "所有專案都已封存。"}</p>}
            <ul className="cards">
              {list.map((p) => (
                <li className="card" key={p.id}>
                  <a href={`/project/?id=${p.id}`}>
                    <div className="pic">{p.thumbId ? <img src={`/v1/artifacts/${p.thumbId}`} alt="" /> : <UserRound size={56} strokeWidth={1} />}</div>
                    <div className="meta"><b>{p.pinned && <Pin size={13} style={{ display: "inline", marginRight: 6 }} aria-label="已釘選" />}{p.name}</b>
                      <span className="small sub num">{p.revisionNumber ? vname(p.revisionNumber) : "尚未重建"} · {when(p.updatedAt)} · {bytes(p.diskBytes)}</span>
                      <span className="small sub">{p.sourceCount} 張照片{p.missingSources > 0 && <span className="warn">，{p.missingSources} 張已刪除</span>}</span></div>
                  </a>
                  <details className="menu-root" onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) e.currentTarget.open = false; }}>
                    <summary className="btn icon" aria-label={`${p.name} 的更多操作`}><EllipsisVertical /></summary>
                    <div className="menu" style={{ top: "auto", bottom: 40 }} onClick={(e) => { (e.currentTarget.parentElement as HTMLDetailsElement).open = false; }}>
                      <button onClick={() => patch(p, { pinned: !p.pinned })}>{p.pinned ? <PinOff className="ic" /> : <Pin className="ic" />}{p.pinned ? "取消釘選" : "釘選"}</button>
                      <button onClick={() => setRename(p)}><Pencil className="ic" />改名</button>
                      <button onClick={() => run(() => api(`/projects/${p.id}/duplicate`, { method: "POST" }))}><Copy className="ic" />複製</button>
                      <button onClick={() => patch(p, { archived: !p.archived })}>{p.archived ? <ArchiveRestore className="ic" /> : <Archive className="ic" />}{p.archived ? "取消封存" : "封存"}</button>
                      <button className="error" onClick={() => setDel(p)}><Trash2 className="ic" />刪除</button>
                    </div>
                  </details>
                </li>
              ))}
            </ul>
          </>
        )}
      </main>
      {open && <NewProject samples={sys?.samples ?? []} sample={open === "sample"} onClose={() => setOpen(null)} />}
      {rename && (
        <Dialog title="改名" onClose={() => setRename(null)}>
          <form className="stack" style={{ gap: 16 }} onSubmit={(e: FormEvent<HTMLFormElement>) => { e.preventDefault(); patch(rename, { name: new FormData(e.currentTarget).get("name") }); }}>
            <label className="field"><span>名稱</span><input name="name" defaultValue={rename.name} required maxLength={80} autoFocus /></label>
            <div className="acts"><button type="button" className="btn" onClick={() => setRename(null)}>取消</button><button className="btn primary" disabled={busy}>儲存名稱</button></div>
          </form>
        </Dialog>
      )}
      {del && (
        <Dialog title={`刪除「${del.name}」？`} onClose={() => setDel(null)}>
          <p>會永久刪除 {del.sourceCount} 張照片的工作副本、所有模型版本與匯出紀錄，共 {bytes(del.diskBytes)}。進行中的工作會停止。</p>
          <p className="sub small">你電腦上的原始照片與已下載的檔案不受影響。系統備份（例如 Time Machine）裡的副本需自行清除。</p>
          <div className="acts"><button className="btn" onClick={() => setDel(null)} autoFocus>保留</button>
            <button className="btn danger" disabled={busy} onClick={() => run(() => api(`/projects/${del.id}`, { method: "DELETE" }))}>刪除專案</button></div>
        </Dialog>
      )}
      {peek && <GlbPreview initial={peek} onClose={() => setPeek(null)} />}
      <Toast p={err} onClose={() => setErr(null)} />
    </div>
  );
}
