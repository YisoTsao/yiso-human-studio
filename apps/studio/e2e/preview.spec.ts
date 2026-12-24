import { type Page, expect, test } from "@playwright/test";
import { join } from "node:path";
import * as THREE from "three";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";

const shots = join(__dirname, "../../../out/ui");

/** 兩個部件、一段動畫的小模型。 */
async function sample(): Promise<Buffer> {
  // @ts-expect-error GLTFExporter 在 Node 需要的最小替身
  globalThis.FileReader ??= class { result: unknown; onloadend?: () => void; readAsArrayBuffer(b: Blob) { b.arrayBuffer().then((r) => { this.result = r; this.onloadend?.(); }); } };
  const s = new THREE.Scene(), mat = (c: string) => new THREE.MeshStandardMaterial({ color: c });
  const a = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mat("#d05040")), b = new THREE.Mesh(new THREE.SphereGeometry(0.5), mat("#4080d0"));
  a.name = "Body"; b.name = "Head"; b.position.y = 1; s.add(a, b);
  const clip = new THREE.AnimationClip("Wave", 1, [new THREE.VectorKeyframeTrack("Head.position", [0, 0.5, 1], [0, 1, 0, 0.8, 1, 0, 0, 1, 0])]);
  return Buffer.from((await new GLTFExporter().parseAsync(s, { binary: true, animations: [clip] })) as ArrayBuffer);
}

async function drop(page: Page, target: string, files: { name: string; data: Buffer }[]) {
  const dt = await page.evaluateHandle((fs) => {
    const d = new DataTransfer();
    for (const f of fs) d.items.add(new File([Uint8Array.from(atob(f.b64), (c) => c.charCodeAt(0))], f.name));
    return d;
  }, files.map((f) => ({ name: f.name, b64: f.data.toString("base64") })));
  for (const t of ["dragenter", "dragover", "drop"]) await page.dispatchEvent(target, t, { dataTransfer: dt });
}

test("拖入 GLB 就能預覽，且不上傳", async ({ page }) => {
  const posts: string[] = [], errors: string[] = [], glb = await sample();
  page.on("request", (r) => { if (r.method() !== "GET" && !r.url().endsWith("/v1/session")) posts.push(r.url()); });
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/#token=e2e-token");
  await page.getByRole("button", { name: "預覽 GLB" }).click();
  await expect(page.getByText("把 GLB 拖到這裡")).toBeVisible();
  await page.screenshot({ path: join(shots, "30-preview-empty.png") });
  await page.getByRole("button", { name: "關閉預覽" }).click();
  await drop(page, "main.lib", [{ name: "demo.glb", data: glb }]); // 直接拖到專案庫
  await expect(page.getByRole("button", { name: /^Head/ })).toBeVisible({ timeout: 20_000 });
  await expect(page.locator(".preview dl")).toContainText("1.00 × 2.00 × 1.00");
  const canvas = page.locator(".preview canvas");
  await page.waitForTimeout(800);
  await page.screenshot({ path: join(shots, "31-preview.png") });
  const still = await canvas.screenshot();
  await page.getByRole("button", { name: /^Head/ }).hover();
  await page.waitForTimeout(400);
  expect((await canvas.screenshot()).equals(still)).toBe(false); // 標示部件
  await page.getByRole("button", { name: "播放動畫" }).hover();
  await page.getByRole("button", { name: "播放動畫" }).click();
  await page.waitForTimeout(300);
  const f1 = await canvas.screenshot();
  await page.waitForTimeout(200);
  expect((await canvas.screenshot()).equals(f1)).toBe(false);
  await drop(page, ".preview", [{ name: "Body.glb", data: glb }, { name: "b.glb", data: glb }]);
  await expect(page.locator(".preview .parts li")).toHaveCount(4);
  await drop(page, ".preview", [{ name: "bad.glb", data: Buffer.from("not a model, just some text") }]);
  await expect(page.getByText("「bad.glb」不是有效的 GLB 檔。")).toBeVisible();
  await drop(page, ".preview", [{ name: "a.png", data: Buffer.from("x") }]);
  await expect(page.getByText("只能預覽副檔名為 .glb 的檔案。")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.locator(".preview")).toHaveCount(0);
  expect(posts).toEqual([]);
  expect(errors).toEqual([]);
});

test("服務還是舊版時提示重新啟動，不會當掉", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  // 舊服務的回應：沒有 apiVersion、bodies、characters
  await page.route("**/v1/system", async (r) => { const x = await (await r.fetch()).json(); delete x.apiVersion; await r.fulfill({ json: x }); });
  await page.route(/\/v1\/projects$/, (r) => r.fulfill({ json: [] }));
  await page.route("**/v1/projects/prj_old", (r) => r.fulfill({ json: { id: "prj_old", name: "舊專案", sources: [], jobs: [], exports: [], activeRevision: "rev_a", revisions: [{ id: "rev_a", number: 1, status: "ready", createdAt: 1, artifacts: {}, summary: { vertices: 1, quads: 1, triangles: 1, reprojection: { medianPct: 1, p95Pct: 1, yawDeg: 0, metric: "interocular" }, appearance: {} } }] } }));
  await page.goto("/#token=e2e-token");
  await expect(page.getByText("請重新啟動工作室才能使用新功能")).toBeVisible();
  await page.goto("/project/?id=prj_old");
  await page.getByRole("button", { name: "換到角色", exact: true }).click();
  await expect(page.getByText("工作室需要重新啟動")).toBeVisible();
  await page.screenshot({ path: join(shots, "32-outdated.png") });
  expect(errors).toEqual([]);
});
