"""./test.sh: checks on the G1 before any dance: the link, the remote buttons, standing. Runs in envs/deploy."""

from __future__ import annotations

import argparse
import sys
from typing import List

from cli.common import env_on, say
from cli.run import check_machine, network, start
from library import LibraryError

DEFAULT_SECONDS = {"link": 10.0, "buttons": 20.0, "stand": 0.0}


def command(args) -> List[str]:
    """deploy.run arguments for one check (no clip: the stand policy gives the joint layout)."""
    argv = [sys.executable, "-m", "deploy.run", "--net", args.net]
    seconds = DEFAULT_SECONDS[args.check] if args.seconds is None else args.seconds
    if args.check in ("link", "buttons"):
        argv += ["--listen-only", "--max-seconds", f"{seconds:g}"]
    else:
        argv += ["--auto"] + (["--max-seconds", f"{seconds:g}"] if seconds else [])
    if args.stand_policy:
        argv += ["--stand-policy", args.stand_policy]
    return argv


def explain(check: str, seconds: float) -> None:
    if check == "link":
        say(f"只接收状态 {seconds:g} 秒，不发任何指令。退出时看摘要：rt/lowstate 约 500 Hz、age p99 < 5 ms；"
            "rt/lowcmd from other programs 在进调试模式前不为 0，之后为 0；pelvis tilt 是骨盆倾斜")
    elif check == "buttons":
        say(f"只接收状态 {seconds:g} 秒，不发任何指令。依次按遥控器 START、A、SELECT，"
            "每按一下应打印 remote: start pressed -> stand_up、A -> play、select -> damp")
    else:
        say("站立测试，不跳舞：3 s 后站起 → 站立策略接管，之后一直站着。先在吊架上做，"
            "按 START 前确认机器人基本竖直（上一项摘要里的 pelvis tilt 接近 0°）")
        say("推一下看能否站回；SELECT 或 Ctrl+C 阻尼退出" + (f"，{seconds:g} 秒后自动阻尼" if seconds else ""))


def run(args) -> None:
    check_machine(real=True)
    args.net = network(args.net or env_on("G1_NET"))
    seconds = DEFAULT_SECONDS[args.check] if args.seconds is None else args.seconds
    explain(args.check, seconds)
    start(command(args), real=args.check == "stand")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="./test.sh", formatter_class=argparse.RawDescriptionHelpFormatter, description="""\
跳舞之前在 G1 上做的检查，按顺序做。跳舞用 ./run.sh；上机步骤见 README 和 docs/deploy.md

  ./test.sh link [秒]      只收状态、不发指令，看链路（默认 10 秒）
  ./test.sh buttons [秒]   只收状态、不发指令，按遥控器看按键能否传到程序（默认 20 秒）
  ./test.sh stand [秒]     站起后由站立策略一直站着，不跳舞（默认直到 Ctrl+C / SELECT）""")
    p.add_argument("check", choices=("link", "buttons", "stand"), help="哪项检查")
    p.add_argument("seconds", type=float, nargs="?", metavar="秒", help="运行多久")
    p.add_argument("--net", help="接机器人的网口（默认自动找带 192.168.123.x 地址的那个）")
    p.add_argument("--stand-policy", metavar="素材/策略", help="这次用的站立策略（默认见 configs/deploy.yaml）")
    return p


def main() -> int:
    args = parser().parse_args()
    try:
        run(args)
        return 0
    except LibraryError as error:
        print(f"[test] 错误：{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[test] 已取消", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
