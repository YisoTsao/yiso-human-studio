"use client";
import { create } from "zustand";

export type Layout = "wipe" | "side" | "overlay" | "model";
export type Shot = { yaw: number; n: number };
type View = {
  layout: Layout; free: boolean; variant: "neutral" | "observed"; look: "clay" | "parts"; wire: boolean; hair: boolean; frame: { y: number; span: number }; marks: boolean; ortho: boolean;
  wipe: number; opacity: number; zoom: number; pan: [number, number]; shot: Shot;
  set: (v: Partial<View>) => void; look_at: (yaw: number) => void; resetPhoto: () => void;
};
/** 檢視狀態只影響顯示，不寫入專案。 */
export const useView = create<View>((set) => ({
  layout: "wipe", free: false, variant: "observed", look: "parts", wire: false, hair: true, frame: { y: 0.262, span: 0.42 }, marks: false, ortho: false,
  wipe: 0.5, opacity: 0.6, zoom: 1, pan: [0, 0], shot: { yaw: 0, n: 0 },
  set: (v) => set(v),
  look_at: (yaw) => set((s) => ({ shot: { yaw, n: s.shot.n + 1 } })),
  resetPhoto: () => set({ zoom: 1, pan: [0, 0] }),
}));
