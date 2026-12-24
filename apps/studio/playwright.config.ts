import { defineConfig } from "@playwright/test";

const token = "e2e-token";
// 真實服務與真實推論；使用本機已安裝的 Chrome，資料寫入獨立的暫存資料夾。
export default defineConfig({
  testDir: "e2e",
  testIgnore: "character.spec.ts", // 需要指定素材，見 playwright.character.ts
  outputDir: "../../test-results",
  timeout: 480_000,
  workers: 1,
  maxFailures: 1, // 後面的案例依賴前面建立的專案
  reporter: "list",
  use: { baseURL: "http://127.0.0.1:8799", channel: "chrome", viewport: { width: 1440, height: 900 }, trace: "retain-on-failure", locale: "zh-TW", actionTimeout: 10_000 },
  webServer: {
    command: `rm -rf out/e2e-data && YHS_TOKEN=${token} .venv/bin/python -m services.api --port 8799 --no-browser --data out/e2e-data`,
    cwd: "../..", url: "http://127.0.0.1:8799/", reuseExistingServer: false, timeout: 30_000,
  },
});
