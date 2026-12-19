#!/usr/bin/env bash
# Build the small hand-landmark venv (MediaPipe, CPU) and fetch its model. Needs network; no registration.
# Kept apart from envs/hmr because it pins other numpy/OpenCV versions.
#
#   bash setup/hands.sh [PYTHON] [ENV_DIR]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${1:-$ROOT/runtime/py312/bin/python3.12}"
ENV_DIR="$(realpath -m "${2:-$ROOT/envs/hands}")"
MODEL="$ROOT/models/mediapipe/hand_landmarker.task"
MODEL_URL=https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
MODEL_SHA=fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1

[ -e "$ENV_DIR" ] && { echo "$ENV_DIR exists; remove it first" >&2; exit 1; }
"$PYTHON" -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install -q mediapipe==1.4.0 numpy==2.5.5 scipy==1.18.1 opencv-contrib-python==5.1.0.95
SP="$("$ENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
realpath --relative-to="$SP" "$ROOT/src" > "$SP/synapse.pth"  # the project's own code
# relative interpreter path, so the project directory can be moved
BIN="$(realpath --relative-to="$ENV_DIR" "$(dirname "$PYTHON")")"
sed -i -e "s|^home = .*|home = $BIN|" -e "s|^executable = .*|executable = $BIN/$(basename "$PYTHON")|" -e '/^command = /d' "$ENV_DIR/pyvenv.cfg"
ln -sfn "$(realpath --relative-to="$ENV_DIR/bin" "$PYTHON")" "$ENV_DIR/bin/$(basename "$PYTHON")"

if [ ! -f "$MODEL" ]; then
  mkdir -p "$(dirname "$MODEL")"
  wget -q -O "$MODEL.part" "$MODEL_URL"
  mv "$MODEL.part" "$MODEL"
fi
echo "$MODEL_SHA  $MODEL" | sha256sum -c -
"$ENV_DIR/bin/python" -c "import mediapipe, cv2, scipy; print('hands env OK: mediapipe', mediapipe.__version__)"
