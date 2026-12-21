#!/usr/bin/env bash
# 跳舞之前在 G1 上做的检查：链路、遥控器按键、站立。在接机器人的电脑上用；跳舞用 run.sh。
#   ./test.sh link       只收状态，看链路
#   ./test.sh buttons    只收状态，按遥控器看按键
#   ./test.sh stand      站起来由站立策略一直站着，不跳舞
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/envs/deploy/bin/python"
[ -x "$PY" ] || { echo "[test] 错误：找不到 envs/deploy：复制项目时要带上 envs/deploy 和 runtime/，或运行 bash setup/deploy.sh 重建" >&2; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT/src"
exec "$PY" -m cli.robot_test "$@"
