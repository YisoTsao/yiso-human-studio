import type { NextConfig } from "next";

// 靜態輸出，由本機 Python 服務同源提供；執行時不需要 Node。
const config: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
  devIndicators: false,
};
export default config;
