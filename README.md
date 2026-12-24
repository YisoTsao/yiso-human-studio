# Yiso Human Studio

從一張獲授權的人像（可再加左右側面照），在本機建立含皮膚貼圖、眼睛與睫毛的頭部模型，並可另外加上立體髮型（獨立部件，可單獨開關與匯出），可直接在 Blender 開啟。目前完成 M0、M1，以及 M2 的單照外觀，進度與實測見 [docs/progress.md](docs/progress.md)，需求見[規格書](Yiso_Human_Studio_Spec_v1.0_ZH-TW.md)。

## 安裝

需要 macOS Apple Silicon、[uv](https://docs.astral.sh/uv/)、[Bun](https://bun.sh)，以及 8 GB 可用空間。會下載約 4 GB 的 Google GNM v4 權重與 16 MB 的 MediaPipe 分割模型（皆為 Apache-2.0），以及產生髮絲用的 [mesh-2-hair](https://github.com/vibegameengine/mesh-2-hair)（MIT，不含其 GPL 子模組），完成後可斷網使用。

```bash
./tools/setup.sh
bun run build
```

## 開啟工作室

```bash
.venv/bin/python -m services.api
```

瀏覽器會自動開啟。服務只接受本機連線，每次啟動都換新權杖，請從啟動器印出的網址進入。資料放在 `data/`，可用 `--data` 指定其他位置。

## 命令列

```bash
.venv/bin/python -m workers.gnm fit --input 照片.jpg --out out/iris     # 重建；加 --mode fast 較快
.venv/bin/python -m workers.gnm fit --input 正面.jpg --side 左.jpg --side 右.jpg --out out/iris   # 同一人的多張照片
.venv/bin/python -m workers.hair.dress out/iris --color 有頭髮的照片.jpg      # 加上髮型，髮色取自照片
.venv/bin/python -m workers.character.swap out/iris out/hero 部件/*.glb --hair natural --tone   # 換到已拆部件的角色上
.venv/bin/python -m workers.gnm verify out/iris                          # 獨立回讀
.venv/bin/python -m tools.env_report                                     # 版本、權重摘要、授權
.venv/bin/python -m workers.appearance.bake out/iris                     # 只看皮膚投影與換光審查圖
.venv/bin/python -m workers.appearance.build out/iris                    # 只重做皮膚與眼睛，不重算臉型
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P workers/blender/readback.py -- $PWD/out/iris/neutral.glb $PWD/out/iris/blender.json
```

`fit` 會一併完成皮膚，預設不做頭髮；加上 `--hair` 可試用由照片推估的髮型（實驗中，側面品質不足）。多張照片最多 5 張，建議正面、左右 45°、左右側面，髮型與光線一致。若已安裝 Blender，從介面匯出時會附上 `.blend` 母檔與算圖；執行檔位置可用 `YHS_BLENDER` 指定。

輸出：`neutral.glb`（零表情、標準姿態）、`observed.glb`（照片當下）、`overlay.png`、`preview.png`、`params.npz`、`camera.json`、`qa.json`，以及貼圖 `basecolor.png`、`eyes.png`、`lash.png`、`hair.png` 和對照圖 `match.png`。GLB 已內嵌貼圖。座標為公尺、Y 向上、臉朝 +Z。

## 換到角色模型

在專案的「換到角色」步驟：選擇 GLB（可先預覽）→ 確認各部件用途 → 合併 → 調色 → 匯出。

- 模型要先拆好部件，至少把頭和身體分開。可以是一個 GLB，或一次選取每個部件各一個的 GLB；合計 400 MB 以內，不支援 Draco、Meshopt、KTX2 壓縮。
- 頭髮有四種：用 mesh-2-hair 長成自然髮絲、保留原本、用重建版本的髮型、不要頭髮。
- 色調分整體、臉部、頭髮、身體，各有亮度、對比、飽和、冷暖。畫面即時顯示，匯出時才寫進貼圖。
- 有骨架的角色會保留骨架與動畫，新的頭與頭髮剛性跟隨頭骨。

## 預覽 GLB

把 GLB 拖到專案庫，或按右上角「預覽 GLB」。可旋轉縮放、播放動畫、查看面數、尺寸與部件；多個部件檔可一起拖入。檔案只在瀏覽器裡讀取，不會存進專案。拖到專案裡則會帶到「換到角色」步驟。

更新程式後要重新啟動工作室；若忘了，介面會提示。

## 測試

```bash
.venv/bin/python -m pytest -n 3 tests     # 幾何、服務、真實偵測器
bun run test:e2e                          # 真實推論走完整個介面，需要 Google Chrome
# 真實角色換臉；資料夾會被寫入，請給複本
(cd apps/studio && YHS_E2E_DATA=資料複本 YHS_E2E_BODY=部件資料夾 bunx playwright test -c playwright.character.ts)
```

`tests/fake_worker.py` 是測試替身，只驗證服務流程，不算模型驗收。

照片、權重與輸出都在 `.gitignore` 內，請勿提交私人照片。
