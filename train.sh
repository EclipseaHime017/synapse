#!/usr/bin/env bash
# 从视频到策略：导入素材、重定向、训练、仿真评测。在训练机上用；真机运行用 run.sh。
#   ./train.sh              全部命令
#   ./train.sh reze         训练；选项见 ./train.sh reze -h
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/envs/deploy/bin/python"
[ -x "$PY" ] || { echo "[train] 错误：找不到 envs/deploy，运行 bash setup/deploy.sh 安装" >&2; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT/src"
exec "$PY" -m cli.train "$@"
