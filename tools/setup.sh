#!/bin/bash
# 乾淨環境安裝：Python 3.12 虛擬環境、固定版本依賴、固定 commit 的 GNM、模型權重。可重複執行。
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=$(sed -n 's/^GNM_COMMIT = "\(.*\)"/\1/p' workers/common.py)
command -v uv >/dev/null || { echo "缺少 uv，請先執行：brew install uv"; exit 1; }
command -v bun >/dev/null || { echo "缺少 bun，請先執行：brew install oven-sh/bun/bun"; exit 1; }
FREE=$(df -g . | awk 'NR==2{print $4}')
[ "$FREE" -ge 8 ] || { echo "可用空間只有 ${FREE} GB，至少需要 8 GB"; exit 1; }
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock
if [ ! -d vendor/GNM/.git ]; then
  mkdir -p vendor/GNM && git -C vendor/GNM init -q
  git -C vendor/GNM remote add origin https://github.com/google/GNM
fi
if [ "$(git -C vendor/GNM rev-parse -q --verify HEAD || true)" != "$COMMIT" ]; then
  git -C vendor/GNM fetch -q --depth 1 origin "$COMMIT"
  git -C vendor/GNM checkout -q "$COMMIT"
fi
uv pip install --python .venv/bin/python --no-deps -e vendor/GNM
# 頭髮髮絲：只取 mesh-2-hair 本體（MIT）；它的 studio-engine 子模組是 GPL-3.0，用不到也不下載
M2H=$(sed -n 's/^M2H_COMMIT = "\(.*\)"/\1/p' workers/common.py)
if [ ! -d vendor/mesh-2-hair/.git ]; then
  mkdir -p vendor/mesh-2-hair && git -C vendor/mesh-2-hair init -q
  git -C vendor/mesh-2-hair remote add origin https://github.com/vibegameengine/mesh-2-hair
fi
if [ "$(git -C vendor/mesh-2-hair rev-parse -q --verify HEAD || true)" != "$M2H" ]; then
  git -C vendor/mesh-2-hair fetch -q --depth 1 origin "$M2H"
  git -C vendor/mesh-2-hair checkout -q "$M2H"
fi
.venv/bin/python -m tools.fetch_models --check || .venv/bin/python -m tools.fetch_models
bun install
mkdir -p vendor/mesh-2-hair/node_modules && ln -sfn ../../../apps/studio/node_modules/three vendor/mesh-2-hair/node_modules/three
echo "安裝完成"
