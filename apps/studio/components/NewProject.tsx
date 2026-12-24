"use client";
import { zodResolver } from "@hookform/resolvers/zod";
import { useState } from "react";
import { useForm } from "react-hook-form";
import { z } from "zod";
import { type ApiProblem, api, problem } from "@/lib/api";
import Dialog from "./Dialog";

const schema = z.object({
  name: z.string().trim().min(1, "請輸入名稱").max(80, "名稱最多 80 字"),
  purpose: z.enum(["game", "film", "other"]),
  retention: z.enum(["keep", "purge_after_fit"]),
});
type Values = z.infer<typeof schema>;

export default function NewProject({ samples, sample: withSample, onClose }: { samples: string[]; sample: boolean; onClose: () => void }) {
  const f = useForm<Values>({ resolver: zodResolver(schema), defaultValues: { name: withSample ? "範例角色" : "", purpose: "game", retention: "keep" } });
  const [pick, setPick] = useState(samples[0]);
  const [err, setErr] = useState<ApiProblem | null>(null);
  const submit = f.handleSubmit(async (v) => {
    try {
      const { projectId } = await api<{ projectId: string }>("/projects", { method: "POST", body: v });
      if (withSample) await api(`/projects/${projectId}/sources/sample`, { method: "POST", body: { name: pick } });
      location.href = `/project/?id=${projectId}`;
    } catch (e) { setErr(problem(e)); }
  });
  const e = f.formState.errors;
  return (
    <Dialog title={withSample ? "試用範例" : "建立角色"} onClose={onClose}>
      <form onSubmit={submit} className="stack" style={{ gap: 16 }} noValidate>
        {withSample && (
          <div className="stack">
            <div className="samples" role="group" aria-label="選擇範例人像">
              {samples.map((s, i) => (
                <button type="button" key={s} aria-pressed={pick === s} onClick={() => setPick(s)}><img src={`/v1/samples/${s}`} alt={`範例人像 ${i + 1}`} /></button>
              ))}
            </div>
            <p className="small sub">合成人像，由 Google GNM 以 Apache 2.0 授權提供。</p>
          </div>
        )}
        <label className="field"><span>名稱</span>
          <input {...f.register("name")} autoFocus aria-invalid={!!e.name} placeholder="例如：Iris" />{e.name && <em role="alert">{e.name.message}</em>}
        </label>
        <label className="field"><span>用途</span>
          <select {...f.register("purpose")}><option value="game">遊戲角色</option><option value="film">影片演出</option><option value="other">其他</option></select>
        </label>
        <fieldset><legend>原始照片</legend>
          <label className="tick"><input type="radio" value="keep" {...f.register("retention")} /><span>保留在專案裡，方便之後返修</span></label>
          <label className="tick"><input type="radio" value="purge_after_fit" {...f.register("retention")} />
            <span>重建完成後刪除工作副本<br /><small className="sub">刪除後無法再與照片比對或重新擬合，你電腦上的原檔不受影響。</small></span></label>
        </fieldset>
        {err && <p className="error" role="alert">{err.message}</p>}
        <div className="acts"><button type="button" className="btn" onClick={onClose}>取消</button>
          <button className="btn primary" disabled={f.formState.isSubmitting}>{withSample ? "開啟範例" : "建立"}</button></div>
      </form>
    </Dialog>
  );
}
