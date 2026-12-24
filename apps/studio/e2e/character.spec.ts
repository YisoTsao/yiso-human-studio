import { expect, test } from "@playwright/test";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

/**
 * 真實角色換臉。需要已有專案的資料夾與部件檔，由環境變數指定：
 * YHS_E2E_DATA=資料夾（會直接寫入，請給複本） YHS_E2E_BODY=部件資料夾 bunx playwright test -c playwright.character.ts
 */
const dir = process.env.YHS_E2E_BODY ?? "", shots = join(__dirname, "../../../out/ui");

test("匯入部件、換臉、調色、匯出", async ({ page }) => {
  test.skip(!dir || !existsSync(dir), "沒有指定 YHS_E2E_BODY");
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error" && !m.location().url.endsWith("/favicon.ico")) errors.push(m.text()); });
  await page.goto("/#token=e2e-token");
  await page.locator(".card a").first().click();
  await page.getByRole("button", { name: "換到角色", exact: true }).click();
  await expect(page.getByText("選擇要合併的角色模型")).toBeVisible();
  await page.screenshot({ path: join(shots, "20-char-empty.png") });
  await page.getByLabel("角色 GLB").setInputFiles(readdirSync(dir).filter((f) => f.endsWith(".glb")).map((f) => join(dir, f)));
  const use = page.getByRole("button", { name: "使用這個模型" });
  await expect(page.getByRole("button", { name: /^HeadMesh/ })).toBeVisible({ timeout: 30_000 }); // 匯入前就看得到
  await expect(use).toBeDisabled();
  await page.waitForTimeout(1200);
  await page.screenshot({ path: join(shots, "20b-char-preview.png") });
  await page.getByText("我有權使用並修改").click();
  await use.click();
  const go = page.getByRole("button", { name: /^合併：換上 v\d+ 的臉$/ });
  await expect(go).toBeVisible({ timeout: 60_000 });
  await page.getByLabel("HeadMesh").focus();
  await page.waitForTimeout(1500);
  await page.screenshot({ path: join(shots, "21-char-parts.png") });
  await expect(page.getByLabel("HeadMesh")).toHaveValue("head");
  await expect(page.getByLabel("HairTie")).toHaveValue("deco");
  await go.click();
  await expect(page.getByRole("heading", { name: "色調" })).toBeVisible({ timeout: 150_000 });
  await page.waitForTimeout(2500);
  await page.screenshot({ path: join(shots, "22-char-face.png") });
  await page.getByRole("radio", { name: "頭髮", exact: true }).click();
  await page.getByRole("slider", { name: "亮度" }).fill("0.3");
  await page.getByRole("slider", { name: "冷暖" }).fill("-0.4");
  await page.getByRole("button", { name: "左 45°" }).click();
  await page.waitForTimeout(1500);
  await page.screenshot({ path: join(shots, "23-char-tone.png") });
  await page.getByRole("radio", { name: "全身" }).click();
  await page.waitForTimeout(700);
  await page.screenshot({ path: join(shots, "24-char-full.png") });
  // 換到原模型再換回來，滑桿仍要有作用
  const stage = page.locator(".stage canvas"), result = page.getByRole("button", { name: /v\d+ 的臉 自然髮絲/ });
  await page.getByRole("button", { name: /15 個部件/ }).click();
  await page.waitForTimeout(700);
  await result.click();
  await page.waitForTimeout(700);
  const before = await stage.screenshot();
  await page.getByRole("slider", { name: "亮度" }).fill("-0.5");
  await page.waitForTimeout(700);
  expect((await stage.screenshot()).equals(before)).toBe(false);
  await page.getByRole("slider", { name: "亮度" }).fill("0.3");
  await page.getByRole("button", { name: "匯出角色 GLB" }).click();
  const link = page.getByRole("link", { name: "下載角色" });
  await expect(link).toBeVisible({ timeout: 90_000 });
  const [dl] = await Promise.all([page.waitForEvent("download"), link.click()]);
  await dl.saveAs(join(shots, "character.zip"));
  expect(readFileSync(join(shots, "character.zip")).subarray(0, 2).toString()).toBe("PK");
  await page.reload();
  await page.getByRole("button", { name: "換到角色", exact: true }).click();
  await page.getByRole("radio", { name: "頭髮", exact: true }).click();
  await expect(page.getByRole("slider", { name: "亮度" })).toHaveValue("0.3"); // 色調有存檔
  await expect(link).toBeVisible();
  expect(errors).toEqual([]);
});
