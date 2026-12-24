import "@fontsource-variable/inter";
import "@fontsource-variable/noto-sans-tc";
import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = { title: "Yiso Human Studio", description: "從一張照片建立可旋轉、可匯出的頭部模型" };
export const viewport: Viewport = { width: "device-width", initialScale: 1, themeColor: "#1b2027" };

export default function Root({ children }: { children: ReactNode }) {
  return <html lang="zh-Hant"><body>{children}</body></html>;
}
