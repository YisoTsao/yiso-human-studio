"use client";
import { CircleAlert, X } from "lucide-react";
import { useEffect } from "react";
import type { ApiProblem } from "@/lib/api";

export function Toast({ p, onClose }: { p: ApiProblem | null; onClose: () => void }) {
  useEffect(() => {
    if (!p) return;
    const t = setTimeout(onClose, 9000);
    return () => clearTimeout(t);
  }, [p, onClose]);
  if (!p) return null;
  return (
    <div className="toast" role="alert">
      <CircleAlert className="ic error" /><span>{p.message}</span>
      <button className="btn icon" aria-label="關閉訊息" onClick={onClose}><X /></button>
    </div>
  );
}

/** 介面已更新，但背景的服務還是舊程式。 */
export function Outdated() {
  return (
    <div className="center" role="alert">
      <CircleAlert className="ic warn" /><h1>工作室需要重新啟動</h1>
      <p className="sub" style={{ maxWidth: 440 }}>程式已更新，但背景服務還是舊的，所以這個功能還不能用。請在執行工作室的終端機按 Control＋C，再執行一次：</p>
      <code>.venv/bin/python -m services.api</code>
      <p className="sub small">專案都已存檔，不會遺失。</p>
    </div>
  );
}

/** 整頁錯誤：連線中斷、權杖失效、專案不存在。 */
export function Blocked({ p, retry }: { p: ApiProblem; retry: () => void }) {
  return (
    <div className="center" role="alert">
      <CircleAlert className="ic error" /><h1>{p.message}</h1>
      <div className="row">
        {p.code !== "unauthorized" && <button className="btn" onClick={retry}>重試</button>}
        {p.code === "not_found" && <a className="btn primary" href="/">回到專案庫</a>}
      </div>
    </div>
  );
}
