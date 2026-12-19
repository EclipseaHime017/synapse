#!/usr/bin/env bash
# 在 G1 上运行策略。在接机器人的电脑上用；训练和素材处理用 train.sh。
#   ./run.sh list           有哪些策略
#   ./run.sh reze/stable    运行；选项见 ./run.sh -h
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/envs/deploy/bin/python"
[ -x "$PY" ] || { echo "[run] 错误：找不到 envs/deploy：复制项目时要带上 envs/deploy 和 runtime/，或运行 bash setup/deploy.sh 重建" >&2; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT/src"
exec "$PY" -m cli.run "$@"
