"use client";
import { type ReactNode, useEffect, useRef } from "react";

/** 原生 dialog：焦點鎖定、Esc 關閉；關閉後把焦點還給觸發控制項。 */
export default function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const from = document.activeElement as HTMLElement | null, d = ref.current!;
    if (!d.open) d.showModal();
    return () => { d.close(); requestAnimationFrame(() => from?.isConnected && from.focus()); };
  }, []);
  return (
    <dialog ref={ref} aria-label={title} onCancel={(e) => { e.preventDefault(); onClose(); }} onMouseDown={(e) => e.target === ref.current && onClose()}>
      <div className="in"><h1>{title}</h1>{children}</div>
    </dialog>
  );
}
