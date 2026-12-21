"""./run.sh <policy>: check this computer and the network interface, then run policies on the G1. Runs in envs/deploy."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List

from cli.common import ask, env_on, list_policies, say
from library import ROOT, Checkpoint, LibraryError, checkpoint, policies, shown

ROBOT_IP = "192.168.123.161"  # G1 motion-control board, only pinged
PC2_IP = "192.168.123.164"  # the G1's onboard computer
SYS_NET = Path("/sys/class/net")


def robot_interfaces(ip_addr_output: str) -> dict:
    """{interface: address} of `ip -4 -o addr show` lines in the robot's network 192.168.123.x."""
    found = {}
    for line in ip_addr_output.splitlines():
        parts = line.split()
        if len(parts) > 3 and re.match(r"192\.168\.123\.\d+/", parts[3]):
            found.setdefault(parts[1], parts[3].split("/")[0])
    return found


def choose_interface(found: dict, wanted: str) -> str:
    if wanted:
        return wanted
    if not found:
        raise LibraryError("没有网口带 192.168.123.x 地址。给接机器人的有线网口配静态 IP，例如：\n"
                           "    sudo ip addr add 192.168.123.222/24 dev <网口> && sudo ip link set <网口> up")
    if len(found) > 1:
        raise LibraryError(f"有多个网口带 192.168.123.x 地址：{' '.join(found)}。用 --net <网口> 指定")
    return next(iter(found))


def check_interface(net: str, found: dict, sys_net: Path = SYS_NET) -> None:
    if not (sys_net / net).exists():
        raise LibraryError(f"网口 {net} 不存在。现有网口：{' '.join(sorted(p.name for p in sys_net.iterdir()))}")
    if (sys_net / net / "wireless").exists():
        raise LibraryError(f"{net} 是无线网口，必须用网线连机器人")
    try:
        carrier = (sys_net / net / "carrier").read_text().strip()
    except OSError:  # reading it fails while the interface is down
        carrier = "0"
    if carrier != "1":
        raise LibraryError(f"{net} 没有链路：检查网线和机器人电源，或 sudo ip link set {net} up")
    address = found.get(net)
    if not address:
        raise LibraryError(f"{net} 没有 192.168.123.x 地址，例如：sudo ip addr add 192.168.123.222/24 dev {net}")
    if address == ROBOT_IP:
        raise LibraryError(f"{net} 的地址 {ROBOT_IP} 是机器人运动控制板的地址，换一个")
    if address == PC2_IP:
        say(f"注意：{PC2_IP} 是 G1 机载电脑 PC2 的地址；如果这台不是 PC2，会和它冲突")


def network(wanted: str) -> str:
    found = robot_interfaces(subprocess.run(["ip", "-4", "-o", "addr", "show"], check=True, capture_output=True, text=True).stdout)
    net = choose_interface(found, wanted)
    check_interface(net, found)
    if subprocess.call(["ping", "-c", "2", "-W", "1", ROBOT_IP], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
        say(f"网口 {net}（{found[net]}），能 ping 通 {ROBOT_IP}")
    else:
        say(f"注意：网口 {net}（{found[net]}）ping 不通 {ROBOT_IP}；5 s 内收不到 rt/lowstate 时程序会自行退出")
    return net


def check_machine(real: bool) -> None:
    """The deploy environment loads here and the deploy code passes its tests."""
    if real:
        probe = subprocess.run([sys.executable, "-c", "import cyclonedds.domain, onnxruntime, unitree_sdk2py"], capture_output=True, text=True)
        if probe.returncode:
            raise LibraryError(f"{probe.stderr.strip()}\n部署环境在这台机器上加载失败（需要 x86_64、glibc >= 2.34）。\n"
                               "    其他机器：删掉 envs/deploy，运行 bash setup/deploy.sh 在本机重建")
        running = subprocess.run(["pgrep", "-f", r"[-]m deploy\.run"], capture_output=True, text=True).stdout.split()
        if [p for p in running if int(p) != os.getpid()]:
            raise LibraryError("已有部署程序在运行（pgrep -af deploy.run 查看）；同一时间只能有一个程序发 rt/lowcmd")
    tests = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-p", "test_deploy.py"],
                           capture_output=True, text=True, cwd=str(ROOT))
    if tests.returncode:
        raise LibraryError(f"{tests.stderr.strip()}\n部署代码的单元测试没通过，不启动")


def choose(args) -> List[Checkpoint]:
    specs = list(args.policy) + list(args.ckpt or [])
    if not specs and args.listen is None:
        return []  # the home menu picks them
    if not specs:
        ready = [p for p in policies() if any((c / "policy_motion.onnx").is_file() for c in p.checkpoints.values())]
        picked = ask("运行哪个策略", [f"{p.spec:24s} {p.data.get('note', '')}" for p in ready])
        if picked is None:
            raise LibraryError("指定要运行的策略，例如 ./run.sh reze/stable（./run.sh list 查看全部）")
        specs = [ready[picked].spec]
    return [checkpoint(s, args.iter) for s in specs]


def sound_of(c: Checkpoint) -> str:
    """'file@seconds' of the music for this policy, or ''. Missing music is only worth a message."""
    if c.policy is None or c.policy.data.get("sound") is not True:
        return ""
    try:
        path, seconds = c.policy.music()
        say(f"{c.label} 的音频：{shown(path)}")
        return f"{path}@{seconds:.3f}"
    except Exception as error:  # whatever is wrong with the music, the policy has to run
        say(f"{c.label} 静音运行：{error}")
        return ""


def run(args) -> None:
    chosen = choose(args)
    menu = args.menu or not chosen
    if menu and (args.manual or args.listen is not None):
        raise LibraryError("主页不能和 --manual、--listen 一起用")
    if menu and not sys.stdin.isatty():
        raise LibraryError("主页要在终端里运行；无人值守用 ./run.sh <策略>")
    for c in chosen:
        c.onnx  # raises when the folder cannot be deployed
        say(f"策略 {c.label}" + (f"：{c.policy.data['note']}" if c.policy and c.policy.data.get("note") else ""))
    check_machine(real=not args.fake)
    argv = [sys.executable, "-m", "deploy.run"]
    for c in chosen:
        argv += ["--clip", f"{c.label}={c.dir}"]
        sound = "" if args.listen is not None else sound_of(c)
        if sound:
            argv += ["--sound", f"{c.label}={sound}"]
    if args.fake:
        argv += ["--fake"]
    else:
        argv += ["--net", network(args.net or env_on("G1_NET"))]
    if args.listen is not None:
        argv += ["--listen-only", "--max-seconds", str(args.listen)]
        say(f"只接收状态 {args.listen:g} 秒，不发任何指令")
    elif menu:
        argv += ["--menu"]
        say("主页：l 选项目和策略加载，s 站起，a 开始跳；跳完由站立策略站着，回到主页接着选。遥控器照常可用")
    elif args.manual:
        say("手动模式：START 站起（站稳后站立策略接管平衡），A 开始，B 回到不平衡的 PD 站立，上/下 切换策略，SELECT 阻尼")
    else:
        argv += ["--auto"]
        say("自动流程：3 s 后站起 → 站立策略接管，站 5 s → 跳完整个动作 → 交回站立策略继续站着")
    if args.stand_policy:
        argv += ["--stand-policy", args.stand_policy]
        if args.stand_policy == "none":
            say("注意：没有站立策略，只用 PD 站立，不平衡，要一直扶着或吊着；动作整段播放")
    if args.max_seconds and args.listen is None:
        argv += ["--max-seconds", str(args.max_seconds)]
    if args.first_frame:
        argv += ["--entry", "first_frame"]
        say("注意：会先把机器人插值到动作的第一帧，只能在吊架上用")
    if not args.fake:
        try:
            realtime = subprocess.run(["chrt", "-f", "80", "true"], capture_output=True).returncode == 0
        except OSError:
            realtime = False
        if realtime:
            argv = ["chrt", "-f", "80"] + argv
            say("实时优先级 SCHED_FIFO 80")
    say("Ctrl+C 随时进入阻尼并退出")
    os.environ.update(PYTHONNOUSERSITE="1", OMP_NUM_THREADS="2")
    os.execvp(argv[0], argv)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="./run.sh", formatter_class=argparse.RawDescriptionHelpFormatter, description="""\
在 G1 上运行策略。站立由一个统一的站立策略负责（configs/deploy.yaml 的 control.stand_policy），
动作前后直接交接；Ctrl+C 阻尼退出。上机步骤见 docs/deploy.md

  ./run.sh                          主页：选项目和策略、加载、跳，跳完回到主页接着选
  ./run.sh list                     有哪些策略
  ./run.sh reze/stable              无人值守：站起 → 跳一遍 → 站着；只写 reze 用默认策略
  ./run.sh chika/part1-lift --menu  主页，先加载这些策略
  ./run.sh --ckpt 路径/xxx.onnx     运行任意位置的检查点
  ./run.sh --fake                   没有机器人，在桌面上演练（可以和上面任意一种一起用）""")
    p.add_argument("policy", nargs="*", help="素材/策略；写多个时遥控器上/下键切换")
    p.add_argument("--ckpt", action="append", metavar="路径", help="检查点目录，或其中的 .onnx / .pt 文件")
    p.add_argument("--iter", type=int, metavar="N", help="用第 N 次迭代的检查点（默认最后一个）")
    p.add_argument("--net", help="接机器人的网口（默认自动找带 192.168.123.x 地址的那个）")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--manual", action="store_true", help="用遥控器一步一步控制")
    mode.add_argument("--listen", type=float, nargs="?", const=10.0, metavar="秒", help="只收状态、不发指令，检查链路（默认 10 秒）")
    mode.add_argument("--fake", action="store_true", help="没有机器人，在桌面上演练")
    p.add_argument("--max-seconds", type=float, default=0.0, metavar="秒", help="最多运行这么久")
    p.add_argument("--first-frame", action="store_true", help="动作不从站姿开始时，先插值到第一帧（只能在吊架上用）")
    p.add_argument("--menu", action="store_true", help="进入主页（不写策略时默认就是）")
    p.add_argument("--stand-policy", metavar="素材/策略", help="这次用的站立策略（默认见 configs/deploy.yaml；none 表示只用 PD 站立，不平衡，要扶）")
    return p


def main() -> int:
    args = parser().parse_args()
    try:
        if args.policy[:1] == ["list"]:
            list_policies(args.policy[1] if len(args.policy) > 1 else None)
        else:
            run(args)
        return 0
    except LibraryError as error:
        print(f"[run] 错误：{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[run] 已取消", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
