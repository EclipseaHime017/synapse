#!/usr/bin/env bash
# Build the video pose-estimation venv (PyTorch CUDA 12.8, Anny body model, Multi-HMR 2) and fetch the
# Multi-HMR 2 checkpoint. Needs network and git; no account or registration anywhere.
#
#   bash setup/hmr.sh [PYTHON] [ENV_DIR]
#
# Defaults: runtime/py312/bin/python3.12 and envs/hmr (relative to the repo root).
# The checkpoint (1.6 GB, NAVER non-commercial licence) goes to models/multihmr2/multihmr2.pt.
# Anny's assets are downloaded on first use into cache/anny (ANNY_CACHE_DIR, set by extract_hmr.py).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${1:-$ROOT/runtime/py312/bin/python3.12}"
ENV_DIR="$(realpath -m "${2:-$ROOT/envs/hmr}")"
MULTIHMR2_COMMIT=f066532d096034700e5ba8b7b1ca655729d3ea6e  # naver/multi-hmr2
CKPT_URL=https://download.europe.naverlabs.com/ComputerVision/MultiHMR/multihmr2.pt

[ -e "$ENV_DIR" ] && { echo "$ENV_DIR exists; remove it first" >&2; exit 1; }
"$PYTHON" -m venv "$ENV_DIR"
PY="$ENV_DIR/bin/python"
SP="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install -q anny==0.6.0 numpy pillow tqdm roma einops scikit-learn warp-lang torchmetrics termcolor scipy

mkdir -p "$ENV_DIR/src"
git clone -q https://github.com/naver/multi-hmr2.git "$ENV_DIR/src/multi-hmr2"
git -C "$ENV_DIR/src/multi-hmr2" checkout -q "$MULTIHMR2_COMMIT"
"$PY" - "$SP" "$ENV_DIR" "$ROOT" <<'PYEOF'
import os, sys
sp, env, root = sys.argv[1:]
open(os.path.join(sp, "multihmr2.pth"), "w").write(os.path.relpath(os.path.join(env, "src", "multi-hmr2", "src"), sp) + "\n")
open(os.path.join(sp, "synapse.pth"), "w").write(os.path.relpath(os.path.join(root, "src"), sp) + "\n")
PYEOF

CKPT="$ROOT/models/multihmr2/multihmr2.pt"
if [ ! -f "$CKPT" ]; then
  mkdir -p "$(dirname "$CKPT")"
  wget -q --show-progress -O "$CKPT.part" "$CKPT_URL"
  mv "$CKPT.part" "$CKPT"
fi

ANNY_CACHE_DIR="$ROOT/cache/anny" WARP_CACHE_PATH="$ROOT/cache/warp" "$PY" - <<'PYEOF'
import warnings; warnings.filterwarnings("ignore")
import torch, anny, multihmr2.api
anny.create_fullbody_model(local_changes=True, pose_parameterization="root_relative_world", remove_unattached_vertices=False)
print("hmr env OK: torch", torch.__version__, "cuda", torch.cuda.is_available())
PYEOF
