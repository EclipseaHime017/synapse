"""Run project modules in the environment they need, and share the GPU politely."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import List, Optional, Sequence

from library import CASES, ROOT, LibraryError, Policy, policies, resources

COMMANDS = ("train", "new", "prepare", "preview", "cut", "play", "eval", "list", "stand")  # of train.sh; no resource may be called so
USES = {"sim": "训练和仿真", "hmr": "视频人体估计", "hands": "视频手部检测", "deploy": "实机部署"}


def width(text: str) -> int:
    """Terminal columns: Chinese characters take two."""
    return sum(2 if ord(c) > 0x2E7F else 1 for c in text)


def pad(text: str, n: int) -> str:
    return text + " " * max(n - width(text), 1)


def say(text: str) -> None:
    print(f"[{os.path.basename(sys.argv[0])[:-3]}] {text}", flush=True)


def command(env: str, module: str, args: Sequence[object]) -> List[str]:
    """argv that runs `python -m module args` in envs/<env> with setup/env.sh loaded."""
    python = ROOT / "envs" / env / "bin" / "python"
    if not python.exists():
        hint = f"，用 bash setup/{env}.sh 安装" if (ROOT / "setup" / f"{env}.sh").is_file() else ""
        raise LibraryError(f"这台机器上没有 envs/{env}（{USES.get(env, env)}环境）{hint}")
    return ["bash", "-c", 'source "$0/setup/env.sh" && exec "$@"', str(ROOT), str(python), "-u", "-m", module, *map(str, args)]


def run(env: str, module: str, args: Sequence[object]) -> None:
    """Run in the foreground with its output shown; a failure stops the command."""
    code = subprocess.call(command(env, module, args), cwd=str(ROOT))
    if code:
        raise LibraryError(f"{module} 失败（退出码 {code}），见上面的输出")


def gpu_memory_of_others() -> int:
    """MiB of GPU memory held by running compute processes; call it before starting our own."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
                             check=True, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise LibraryError(f"读不到显卡状态（nvidia-smi）：{error}")
    return sum(int(line) for line in out.split() if line.isdigit())


def wait_for_gpu(limit_gb: float, poll_s: float = 30.0) -> None:
    """Return once other processes hold less than limit_gb; after a wait, only when it stays so for one more poll."""
    waited, calm = False, 0
    while True:
        used = gpu_memory_of_others() / 1024
        calm = calm + 1 if used < limit_gb else 0
        if calm >= (2 if waited else 1):
            if used > 0.5:
                say(f"其他进程占用显存 {used:.1f} GB，低于上限 {limit_gb:g} GB")
            return
        if not waited:
            say(f"其他进程占用显存 {used:.1f} GB，超过上限 {limit_gb:g} GB，等它释放（Ctrl+C 取消）")
            waited = True
        time.sleep(poll_s)


def terminate(process: "subprocess.Popen") -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def ask(question: str, options: Sequence[str]) -> Optional[int]:
    """Numbered choice on a terminal; None without one."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()) or not options:
        return None
    for i, option in enumerate(options, 1):
        print(f"  {i:2d}  {option}")
    while True:
        answer = input(f"{question}（1-{len(options)}，回车取消）：").strip()
        if not answer:
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return int(answer) - 1


def env_on(name: str) -> str:
    return os.environ.get(name, "")


# ---- what there is -----------------------------------------------------------------

def shorten(text: str, n: int) -> str:
    out = ""
    for c in text:
        if width(out + c) > n - 1:
            return out + "…"
        out += c
    return out


def verdict(p: Policy) -> str:
    """Falls over the standard cases only: the harsher ones were run for some policies and not for others."""
    cases = {k: v for k, v in p.results.items() if k in CASES}
    if not cases:
        return "未评测"
    falls, seeds = sum(c["falls"] for c in cases.values()), sum(c["seeds"] for c in cases.values())
    tilt = (cases.get("baseline") or {}).get("foot_tilt")
    return f"摔倒 {falls}/{seeds}" + (f"，脚倾斜 {tilt:g}°" if tilt is not None else "")


def list_policies(name: Optional[str] = None) -> None:
    """The policies of every resource, or of one; enough on the robot side, which may have policies only."""
    names = sorted({p.resource for p in policies()})
    if name and name not in names:
        raise LibraryError(f"没有 {name!r} 的策略。现有：{', '.join(names) or '（空）'}")
    for resource in [name] if name else names:
        print(f"\n{resource}")
        for p in policies(resource):
            here = "" if p.checkpoints else "（权重不在本机）"
            sound = "♪" if p.data.get("sound") is True else " "
            print(f"  {'*' if p.is_default else ' '} {sound} {pad(p.name, 16)}{pad(verdict(p), 28)}{here}{shorten(p.data.get('note', ''), 70)}")
    print("\n* 默认策略   ♪ 运行时播放音频")


def list_resources(name: Optional[str] = None) -> None:
    for r in resources():
        if name and r.name != name:
            continue
        print(f"\n{r.name}  {r.data.get('title', '')}")
        for version, v in r.versions.items():
            mark = "*" if version == r.data.get("default_version") else " "
            print(f"  {mark} {pad(version, 16)}{pad(str(v.get('seconds', '?')) + ' 秒', 10)}{shorten(v.get('note', ''), 80)}")
    print("\n* 默认版本")
