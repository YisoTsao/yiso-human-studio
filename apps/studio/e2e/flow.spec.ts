import { expect, type Page, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const root = join(__dirname, "../../.."), shots = join(root, "out/ui");
const same = (i: number) => join(root, `vendor/GNM/gnm/prediction/fitter/sample_data/same_person_images/set_01/image_0${i}.jpg`);
const enter = (page: Page) => page.goto("/#token=e2e-token");
const shot = (page: Page, n: string) => page.screenshot({ path: join(shots, `${n}.png`) });

test("沒有權杖時不能讀取資料", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("連線已失效")).toBeVisible();
});

test("從照片到匯出，真實推論", async ({ page, context }) => {
  const outside: string[] = [], errors: string[] = [];
  page.on("request", (r) => { if (!/^(http:\/\/127\.0\.0\.1:8799|blob:|data:)/.test(r.url())) outside.push(r.url()); });
  page.on("pageerror", (e) => errors.push(e.message));
  await enter(page);
  await expect(page).toHaveURL("/"); // 權杖已從網址移除
  await expect(page.getByText("從一張人像開始")).toBeVisible();
  await shot(page, "01-empty");
  const create = page.getByRole("button", { name: "建立角色" });
  await create.click();
  await page.keyboard.press("Escape");
  await expect(create).toBeFocused(); // 關閉視窗後焦點回到觸發處
  await create.click();
  await page.getByRole("button", { name: "建立", exact: true }).click();
  await expect(page.getByText("請輸入名稱")).toBeVisible();
  await page.getByLabel("名稱").fill("Iris");
  await page.getByRole("button", { name: "建立", exact: true }).click();
  await expect(page.getByText("加入一張正面照")).toBeVisible();
  await shot(page, "02-guide");

  await page.locator("input[type=file]").setInputFiles([same(1), same(2)]); // 同一人兩張，一起重建
  await expect(page.getByRole("button", { name: "加入", exact: true })).toBeDisabled(); // 未確認使用權
  await page.getByText("我有權使用").click();
  await page.getByRole("button", { name: "加入", exact: true }).click();
  await expect(page.locator(".check").first()).toBeVisible({ timeout: 60_000 });
  await expect(page.getByRole("button", { name: "用 2 張照片重建" })).toBeVisible({ timeout: 60_000 });
  await shot(page, "03-photo");
  const keep = page.getByRole("button", { name: "仍使用" });
  if (await keep.isVisible()) await keep.click();
  await page.getByRole("radio", { name: "快速預覽" }).click();
  await page.getByRole("button", { name: "用 2 張照片重建" }).click();
  await expect(page.getByRole("button", { name: "取消重建" })).toBeVisible();
  await page.waitForTimeout(6000);
  await shot(page, "04-progress");

  const second = await context.newPage(); // 第二個視窗唯讀
  await second.goto(page.url());
  await expect(second.getByText("只能檢視")).toBeVisible();
  await second.close();

  await expect(page.getByText("對位結果")).toBeVisible({ timeout: 260_000 });
  await page.waitForTimeout(1500);
  await shot(page, "05-wipe");
  await expect(page.getByText("皮膚貼圖", { exact: true })).toBeVisible(); // 只有頭部與皮膚
  await expect(page.getByRole("button", { name: "頭髮" })).toHaveCount(0);
  const slider = page.getByRole("slider", { name: "照片與模型分隔線" });
  await slider.focus();
  await page.keyboard.press("ArrowLeft");
  await expect(slider).toHaveAttribute("aria-valuenow", "48");
  for (const [n, f] of [["並排", "06-side"], ["疊圖", "07-overlay"]] as const) {
    await page.getByRole("radio", { name: n }).click();
    if (n === "疊圖") await page.getByRole("button", { name: "特徵點" }).click();
    await page.waitForTimeout(500);
    await shot(page, f);
  }
  await page.keyboard.press("3");
  await page.waitForTimeout(500);
  await shot(page, "08-profile");
  await page.getByRole("radio", { name: "中性" }).click();
  await page.keyboard.press("1");
  await page.getByRole("button", { name: "線框" }).click();
  await page.waitForTimeout(700);
  await shot(page, "09-wire");

  await page.getByRole("button", { name: "線框" }).click();
  await page.getByRole("button", { name: "加上髮型" }).click();
  await expect(page.getByText(/^頭髮 [\d,]+ 面$/)).toBeVisible({ timeout: 150_000 }); // 自動切到新版本
  await page.waitForTimeout(1500);
  await shot(page, "15-hair");
  await page.getByRole("button", { name: "頭髮", exact: true }).click(); // 可單獨關閉
  await expect(page.getByRole("button", { name: "頭髮", exact: true })).toHaveAttribute("aria-pressed", "false");
  await page.waitForTimeout(500);
  await shot(page, "16-hair-off");

  await page.getByRole("button", { name: "檢查並匯出" }).click();
  await expect(page.getByText("另附單獨的頭部與頭髮")).toBeVisible();
  await expect(page.getByText("回讀檢查")).toBeVisible();
  const go = page.getByRole("button", { name: "匯出", exact: true }).last();
  await expect(go).toBeDisabled();
  await page.getByText("我了解上述").click();
  await page.getByText("OBJ＋MTL").click();
  await go.click();
  const link = page.getByRole("link", { name: "下載" });
  await expect(link).toBeVisible({ timeout: 90_000 }); // 含 Blender 母檔與算圖
  await shot(page, "10-export");
  const [dl] = await Promise.all([page.waitForEvent("download"), link.click()]);
  expect(dl.suggestedFilename()).toBe("Iris_v02.zip");
  expect(readFileSync((await dl.path())!).subarray(0, 2).toString()).toBe("PK");
  expect(outside).toEqual([]); // 介面沒有對外請求
  expect(errors).toEqual([]);
});

test("專案庫操作與窄視窗", async ({ page }) => {
  await enter(page);
  await expect(page.locator(".card")).toHaveCount(1);
  await page.getByLabel("Iris 的更多操作").click();
  await page.getByRole("button", { name: "複製" }).click();
  await expect(page.locator(".card")).toHaveCount(2);
  await shot(page, "11-library");
  await page.getByLabel("Iris 複本 的更多操作").click();
  await page.getByRole("button", { name: "刪除" }).click();
  await page.getByRole("button", { name: "刪除專案" }).click();
  await expect(page.locator(".card")).toHaveCount(1);
  await page.locator(".card a").click();
  for (const [w, h, n] of [[1280, 720, "12-1280"], [900, 1100, "13-tablet"], [390, 844, "14-mobile"]] as const) {
    await page.setViewportSize({ width: w, height: h });
    await page.waitForTimeout(900);
    await shot(page, n);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  }
  await page.getByRole("button", { name: "設定與檢查" }).click();
  await expect(page.getByRole("button", { name: "檢查並匯出" })).toBeVisible();
});
