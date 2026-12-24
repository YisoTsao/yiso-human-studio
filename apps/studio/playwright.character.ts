import base from "./playwright.config";

const data = process.env.YHS_E2E_DATA ?? "out/e2e-character";
export default {
  ...base, testIgnore: [], testMatch: "character.spec.ts",
  use: { ...base.use, baseURL: "http://127.0.0.1:8798" }, // 與一般測試不同埠，可以同時跑
  webServer: { ...(base.webServer as object), url: "http://127.0.0.1:8798/", command: `YHS_TOKEN=e2e-token .venv/bin/python -m services.api --port 8798 --no-browser --data ${data}` },
};
