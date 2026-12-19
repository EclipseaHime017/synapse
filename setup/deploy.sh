#!/usr/bin/env bash
# Build the relocatable deploy venv (numpy, onnxruntime, pyyaml, CycloneDDS 0.10.2,
# unitree_sdk2_python). Needs network, git, cmake and a C compiler.
#
#   bash setup/deploy.sh [PYTHON] [ENV_DIR]
#
# Defaults: runtime/py312/bin/python3.12 if present (the training machine), else the
# machine's own python3 (>= 3.8, with venv: apt install python3-venv); envs/deploy
# relative to the repo root. The result runs on x86_64 with glibc >= 2.34 (Ubuntu
# 22.04+), so it is normally built once and copied with the repo.
# cyclonedds 0.10.x has no wheels for new Pythons, so the C library is built from
# source into ENV_DIR/opt/cyclonedds and the Python binding is compiled against it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${1:-}"
if [ -z "$PYTHON" ]; then
  if [ -x "$ROOT/runtime/py312/bin/python3.12" ]; then
    PYTHON="$ROOT/runtime/py312/bin/python3.12"
  else
    PYTHON="$(command -v python3)" || { echo "no python3 on PATH" >&2; exit 1; }
  fi
fi
"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 8), sys.version' \
  || { echo "$PYTHON is older than 3.8" >&2; exit 1; }
for tool in git cmake cc; do
  command -v "$tool" >/dev/null || { echo "missing $tool (apt install git cmake build-essential)" >&2; exit 1; }
done
ENV_DIR="$(realpath -m "${2:-$ROOT/envs/deploy}")"
CYCLONEDDS_TAG=0.10.2
UNITREE_SDK_COMMIT=814556d15970dd2ecf1c9984e845ca02ab07e206  # unitree_sdk2_python, 2026-09-21

[ -e "$ENV_DIR" ] && { echo "$ENV_DIR exists; remove it first" >&2; exit 1; }
"$PYTHON" -m venv "$ENV_DIR"
PY="$ENV_DIR/bin/python"
SP="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q numpy onnxruntime pyyaml setuptools

mkdir -p "$ENV_DIR/src"
git clone -q --depth 1 -b "$CYCLONEDDS_TAG" https://github.com/eclipse-cyclonedds/cyclonedds.git "$ENV_DIR/src/cyclonedds"
# 0.10.2 bug: the config tracer (always on when unitree_sdk2py is given a network
# interface) calls snprintf(resp, 256, ...) at an offset into a 256-byte buffer.
# _FORTIFY_SOURCE=3 builds (Ubuntu 24.04+) abort there with "buffer overflow detected".
CFG_C="$ENV_DIR/src/cyclonedds/src/core/ddsi/src/ddsi_config.c"
sed -i 's/snprintf (resp, 256, /snprintf (resp, (size_t) (res + sizeof (res) - resp), /' "$CFG_C"
[ "$(grep -c 'snprintf (resp, (size_t) (res + sizeof (res) - resp), ' "$CFG_C")" = 2 ] \
  || { echo "cyclonedds patch did not apply" >&2; exit 1; }
# glibc >= 2.38 headers turn sscanf/fscanf in _GNU_SOURCE files into __isoc23_* symbols,
# which would make the library need glibc 2.38 (Ubuntu 24.04). Define them inside libddsc
# (hidden) on top of the classic functions, so a copied envs/deploy runs on glibc >= 2.34.
cat > "$ENV_DIR/src/cyclonedds/src/core/glibc_compat.c" <<'CEOF'
/* Built without _GNU_SOURCE, so vsscanf/vfscanf here bind to the pre-2.38 symbols. */
#include <stdarg.h>
#include <stdio.h>
int __isoc23_sscanf (const char *s, const char *fmt, ...);
int __isoc23_fscanf (FILE *f, const char *fmt, ...);
int __isoc23_sscanf (const char *s, const char *fmt, ...)
{ va_list ap; va_start (ap, fmt); int r = vsscanf (s, fmt, ap); va_end (ap); return r; }
int __isoc23_fscanf (FILE *f, const char *fmt, ...)
{ va_list ap; va_start (ap, fmt); int r = vfscanf (f, fmt, ap); va_end (ap); return r; }
CEOF
echo 'target_sources(ddsc PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/glibc_compat.c")' \
  >> "$ENV_DIR/src/cyclonedds/src/core/CMakeLists.txt"
cmake -S "$ENV_DIR/src/cyclonedds" -B "$ENV_DIR/src/cyclonedds/build" \
  -DCMAKE_INSTALL_PREFIX="$ENV_DIR/opt/cyclonedds" -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
  -DBUILD_IDLC=ON -DENABLE_SSL=OFF -DENABLE_SECURITY=OFF > "$ENV_DIR/src/cyclonedds-cmake.log"
cmake --build "$ENV_DIR/src/cyclonedds/build" --target install -j"$(nproc)" > "$ENV_DIR/src/cyclonedds-build.log"
CYCLONEDDS_HOME="$ENV_DIR/opt/cyclonedds" "$PY" -m pip install -q "cyclonedds==$CYCLONEDDS_TAG" --no-binary cyclonedds
# The binding records the absolute library path; make it relative to the venv.
cat > "$SP/cyclonedds/__library__.py" <<'PYEOF'
# Patched for a relocatable deploy venv: libddsc is built into <venv>/opt/cyclonedds.
import os
in_wheel = False
library_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "opt", "cyclonedds", "lib", "libddsc.so"))
PYEOF

git clone -q https://github.com/unitreerobotics/unitree_sdk2_python.git "$ENV_DIR/src/unitree_sdk2_python"
git -C "$ENV_DIR/src/unitree_sdk2_python" checkout -q "$UNITREE_SDK_COMMIT"
# Path files (relative, so the repo can move): the SDK source tree keeps its CRC .so files.
"$PY" - "$SP" "$ENV_DIR" "$ROOT" <<'PYEOF'
import os, sys
sp, env, root = sys.argv[1:]
open(os.path.join(sp, "unitree_sdk2py.pth"), "w").write(os.path.relpath(os.path.join(env, "src", "unitree_sdk2_python"), sp) + "\n")
open(os.path.join(sp, "synapse.pth"), "w").write(os.path.relpath(os.path.join(root, "src"), sp) + "\n")
PYEOF

"$PY" - <<'PYEOF'
from cyclonedds.domain import DomainParticipant
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC
import onnxruntime, deploy.policy
DomainParticipant(0)
CRC().Crc(unitree_hg_msg_dds__LowCmd_())
print("deploy env OK:", onnxruntime.__version__)
PYEOF
