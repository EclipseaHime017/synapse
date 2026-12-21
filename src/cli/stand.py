"""./train.sh stand: train the PPO stand policy (src/train/stand.py) and register it as policies/stand/<name>/."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from cli.common import run, say, wait_for_gpu
from library import POLICIES, ROOT, LibraryError, check_name, policies, shown, write_yaml

STAND_ONNX = "policy_stand.onnx"  # deploy.policy.STAND_ONNX
RESOURCE = "stand"


def stand(args) -> None:
    name = check_name(args.name, "策略")
    target = POLICIES / RESOURCE / name
    if target.exists():
        raise LibraryError(f"{shown(target)} 已存在：换一个 --name")
    if args.source:
        folder = Path(args.source).expanduser().resolve()
    else:
        folder = ROOT / "runs" / "train" / f"stand-{name}-{datetime.now():%Y%m%d-%H%M%S}"
        wait_for_gpu(args.gpu_limit)
        say(f"训练站立策略（PPO）{args.iters} 次迭代，日志 {shown(folder)}")
        run("sim", "train.stand", ["--log-root", folder, "--iterations", args.iters, "--seed", args.seed])
    register(folder, target, args.note)


def latest_run(folder: Path) -> Path:
    """The run directory (holding model_*.pt) under folder, newest first."""
    runs = sorted({p.parent for p in folder.glob("**/model_*.pt")}, key=lambda p: p.stat().st_mtime)
    if not runs:
        raise LibraryError(f"{shown(folder)} 里没有 model_*.pt")
    return runs[-1]


def register(folder: Path, target: Path, note: str) -> None:
    run_dir = latest_run(folder)
    models = {int(p.stem.split("_")[-1]): p for p in run_dir.glob("model_*.pt")}
    last = max(models)
    onnx = run_dir / f"{run_dir.name}.onnx"  # mjlab exports the newest checkpoint at every save
    if not onnx.is_file() or onnx.stat().st_mtime + 1 < models[last].stat().st_mtime:
        raise LibraryError(f"{shown(run_dir)} 里没有和 model_{last}.pt 一起导出的 {onnx.name}")
    out = target / f"checkpoint-{last:06d}"
    first = not any(p.is_default for p in policies(RESOURCE))  # one default only, as for the dances
    out.mkdir(parents=True)
    try:
        shutil.copy2(onnx, out / STAND_ONNX)
        run("sim", "train.stand", ["--stamp", out / STAND_ONNX])
        shutil.copy2(models[last], out / models[last].name)
        if (run_dir / "params").is_dir():
            shutil.copytree(run_dir / "params", out / "params")
    except BaseException:
        shutil.rmtree(target)  # made just now: no half policy left behind
        raise
    write_yaml(target / "policy.yaml", {
        "note": note,
        "kind": "stand",
        "default": first,
        "trained": f"{datetime.now():%Y-%m-%d}",
        "iterations": last,
        "task": "Synapse-Stand-G1（src/train/stand.py）",
        "source": str(run_dir),
    })
    say(f"已登记 {shown(target)}（第 {last} 次迭代）" + ("，是默认站立策略" if first else
        f"。真机用它站立：configs/deploy.yaml 的 control.stand_policy 写 {target.parent.name}/{target.name}"))
