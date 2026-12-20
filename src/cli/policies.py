"""./train.sh <resource>, eval and play: make policies and look at them in simulation."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from cli.common import command, pad, run, say, terminate, wait_for_gpu, width
from library import (CASES, ONNX, POLICIES, ROOT, Checkpoint, LibraryError, Policy, Resource, check_name, checkpoint, policies,
                     read_yaml, resource_version, resources, sha256, shown)

RECIPES = ROOT / "configs" / "train.yaml"
START_TIMEOUT_S = 240  # environment creation hung now and then on 2026-12-15: restart a run that has not begun by then


# ---- recipes -----------------------------------------------------------------------

def recipe(name: Optional[str] = None) -> Dict[str, Any]:
    """A recipe of configs/train.yaml with everything it inherits: {name, description, options}."""
    config = read_yaml(RECIPES)
    name, known = name or config["default"], config["recipes"]
    if name not in known:
        raise LibraryError(f"没有配方 {name!r}。configs/train.yaml 里有：{', '.join(known)}")
    data = known[name]
    options = recipe(data["extends"])["options"] if data.get("extends") else {}
    options.update(data.get("options") or {})
    return {"name": name, "description": data.get("description", ""), "options": options}


def trainer_args(options: Dict[str, Any]) -> List[str]:
    out = []
    for key, value in options.items():
        if value is True:
            out.append(f"--{key}")
        elif value is not False and value is not None:
            out += [f"--{key}", str(value)]
    return out


# ---- train -------------------------------------------------------------------------

def plain_tail(path: Path, size: int = 200000) -> str:
    if not path.is_file():
        return ""
    with open(str(path), "rb") as f:
        f.seek(0, 2)
        f.seek(max(f.tell() - size, 0))
        return re.sub(r"\x1b\[[0-9;]*m", "", f.read().decode("utf-8", "replace"))


def progress(path: Path) -> Optional[Tuple[int, int]]:
    found = re.findall(r"Learning iteration (\d+)/(\d+)", plain_tail(path))
    return (int(found[-1][0]), int(found[-1][1])) if found else None


def start_training(argv: List[str], folder: Path) -> "subprocess.Popen":
    """Start the trainer and wait for its first iteration."""
    for attempt in range(1, 4):
        if folder.exists():
            shutil.rmtree(str(folder))
        folder.mkdir(parents=True)
        log = folder / "train.log"
        with open(str(log), "wb") as out:
            process = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, cwd=str(folder))
        begin = time.monotonic()
        try:
            while time.monotonic() - begin < START_TIMEOUT_S:
                if progress(log):
                    return process
                if process.poll() is not None:
                    raise LibraryError(f"训练启动失败，日志 {shown(log)} 的结尾：\n{plain_tail(log, 2500)}")
                time.sleep(2)
        except BaseException:
            terminate(process)
            raise
        terminate(process)
        say(f"第 {attempt} 次启动后 {START_TIMEOUT_S // 60} 分钟没有开始迭代，重启")
    raise LibraryError("训练三次都没有启动起来")


def policy_yaml(note: str, motion: str, recipe_name: str, trained: str, default: bool, sound: bool, on_robot: Optional[str] = None) -> str:
    """The text of a policy.yaml; written once, then edited by hand."""
    text = lambda value: json.dumps(value, ensure_ascii=False)  # noqa: E731  quoted, valid YAML
    lines = [f"note: {text(note)}",
             f"default: {str(default).lower():14s} # 只写素材名时用这个策略",
             f"sound: {str(sound).lower():16s} # 真机运行时同步播放 resources/<素材>/ 里的音频；找不到音频就静音运行",
             "",
             "# 来历（完整训练参数在 checkpoint-*/training-config.json，评测结果在 eval.yaml）",
             f"motion: {motion}", f"recipe: {recipe_name}", f"trained: {text(trained)}"]
    if on_robot:
        lines.append(f"on_robot: {text(on_robot)}")
    return "\n".join(lines) + "\n"


def register(folder: Path, resource: Resource, version: str, name: str, recipe_name: str, note: str) -> Policy:
    """File a finished training under policies/<resource>/<name>."""
    saved = sorted((p for p in folder.glob("logs/*/*/checkpoint-*") if p.is_dir()), key=lambda p: p.name)
    keep = [p for p in saved if int(p.name.split("-")[1]) > 1]  # the one after iteration 1 is untrained
    if not keep:
        raise LibraryError(f"{shown(folder)} 里没有训练好的检查点")
    raw, target = saved[0].parent, POLICIES / resource.name / name
    (target / "training").mkdir(parents=True)
    for path in keep:
        shutil.move(str(path), str(target / path.name))
    last = target / keep[-1].name
    for path in raw.iterdir():  # the trainer also keeps its latest weights outside the checkpoint folder
        if path.is_file() and (last / path.name).is_file() and sha256(path) == sha256(last / path.name):
            path.unlink()
    shutil.move(str(folder / "train.log"), str(target / "training" / "train.log"))
    try:
        sound = bool(resource.audio(version))
    except LibraryError:
        sound = False
    text = policy_yaml(note, version, recipe_name, date.today().isoformat(), not policies(resource.name), sound)
    (target / "policy.yaml").write_text(text, encoding="utf-8")
    return Policy(resource.name, name)


def train(args) -> None:
    resource, version = resource_version(args.motion)
    info, reference = resource.versions[version], resource.path(version)
    if sha256(reference) != info["sha256"]:
        raise LibraryError(f"{shown(reference)} 和 resource.yaml 里登记的哈希不一致：文件被改过。改动作请用 prepare 或 cut 生成新版本")
    chosen = recipe(args.recipe)
    options = chosen["options"]
    if info.get("iterations"):
        options["iterations"] = info["iterations"]
    if args.iters:
        options["iterations"] = args.iters
    if args.seed is not None:
        options["seed"] = args.seed
    for item in args.set or []:
        key, _, value = item.partition("=")
        if not value:
            raise LibraryError(f"--set 的格式是 选项=值，不是 {item!r}")
        options[key.strip("-")] = yaml.safe_load(value)
    name = check_name(args.name or chosen["name"], "策略")
    if (POLICIES / resource.name / name).exists():
        raise LibraryError(f"策略 {resource.name}/{name} 已存在，用 --name 换一个名字")
    iterations = int(options.pop("iterations"))
    call = trainer_args({**options, "iterations": iterations + 1, "save-interval": args.save_every or iterations})
    folder = ROOT / "runs" / "train" / f"{resource.name}-{name}-{datetime.now():%Y%m%d-%H%M%S}"
    argv = command("sim", "train.train", ["--motion-file", reference, "--output-dir", ".", "--run-name", f"{resource.name}-{name}", *call])
    argv[2] = 'source "$0/setup/env.sh" && cd "$RUN_DIR" && exec "$@"'
    say(f"训练 {resource.name}/{name}：动作 {resource.name}/{version}（{info.get('seconds', '?')} 秒），配方 {chosen['name']}，{iterations} 次迭代")
    say(f"配方：{chosen['description']}")
    if args.dry_run:
        print(" ".join(argv[4:]))
        return
    wait_for_gpu(args.gpu_limit)
    process = start_training(["env", f"RUN_DIR={folder}", *argv], folder)
    say(f"已开始，日志 {shown(folder / 'train.log')}（Ctrl+C 停止并放弃这次训练）")
    begin, shown_at = time.monotonic(), 0.0
    try:
        while process.poll() is None:
            time.sleep(2)
            state = progress(folder / "train.log")
            if state and state[0] and time.monotonic() - shown_at > 60:
                shown_at, part = time.monotonic(), state[0] / max(state[1], 1)
                left = (time.monotonic() - begin) * (1 - part) / part
                say(f"{100 * part:3.0f}%，已用 {(time.monotonic() - begin) / 60:.0f} 分钟，还要约 {left / 60:.0f} 分钟")
    except KeyboardInterrupt:
        terminate(process)
        raise LibraryError(f"已停止，没有登记策略；中间文件在 {shown(folder)}")
    if process.returncode:
        raise LibraryError(f"训练失败（退出码 {process.returncode}），日志 {shown(folder / 'train.log')} 的结尾：\n{plain_tail(folder / 'train.log', 2500)}")
    changed = "，".join(args.set or [])
    entry = register(folder, resource, version, name, chosen["name"], args.note or chosen["description"] + (f"（{changed}）" if changed else ""))
    say(f"训练完成，用时 {(time.monotonic() - begin) / 60:.0f} 分钟 → {shown(entry.dir)}")
    if not args.no_eval:
        evaluate([checkpoint(entry.spec)], CASES, 10, 4, args.gpu_limit, False)
    say(f"看效果：./train.sh play {entry.spec}；上真机：./run.sh {entry.spec}")


# ---- rollouts ----------------------------------------------------------------------

def stress_args(case: str) -> List[str]:
    """baseline, or any of gain0.85 push0.5 sole0.5 (cm) wrist0.5 (kg) delay1-3 (5 ms steps), joined by '+'."""
    if case == "baseline":
        return []
    out = []
    for part in case.split("+"):
        found = re.match(r"^(gain|push|sole|wrist|delay)([\d.]+)(?:-(\d+))?$", part)
        if not found or bool(found.group(3)) != (found.group(1) == "delay"):
            raise LibraryError(f"不认识的工况 {part!r}。可用：baseline、gain0.85（刚度和阻尼倍数）、push0.5（推力 m/s）、sole0.5（脚底每边缩小 cm）、"
                               "wrist0.5（手腕加重 kg）、delay1-3（延迟，单位 5 ms），可以用 + 组合")
        kind, value = found.group(1), found.group(2)
        out += {"gain": ["--stress-gain", value], "push": ["--stress-push", value], "sole": ["--stress-foot-shrink", str(float(value) / 100)],
                "wrist": ["--stress-wrist-mass", value], "delay": ["--stress-delay", value, found.group(3)]}[kind]
    return out


class Target:
    """A checkpoint with the motion it tracks and the folder of its rollouts."""

    def __init__(self, ck: Checkpoint):
        self.ck, self.label = ck, ck.label
        if not (ck.dir / "actor.pt").is_file():
            raise LibraryError(f"{shown(ck.dir)} 里没有 actor.pt，不能仿真")
        config = json.loads((ck.dir / "training-config.json").read_text(encoding="utf-8"))
        self.actor_sha, want = sha256(ck.dir / "actor.pt"), config["motion_sha256"]
        self.resource, self.version = next(((r, v) for r in resources() for v, e in r.versions.items() if e["sha256"] == want), (None, None))
        if self.resource is None:
            raise LibraryError(f"{self.label} 训练用的动作（哈希 {want[:12]}）不在素材库里，不能仿真")
        self.reference = self.resource.path(self.version)
        self.offset = float(self.resource.versions[self.version].get("offset_s", 0.0))
        if ck.policy:
            latest = ck.dir == ck.policy.checkpoint()
            self.folder = ROOT / "runs" / "eval" / ck.policy.resource / (ck.policy.name + ("" if latest else f"@{ck.dir.name.split('-')[-1]}"))
        else:
            self.folder = ROOT / "runs" / "eval" / "_other" / f"{re.sub(r'[^A-Za-z0-9._-]', '_', self.label)}-{self.actor_sha[:8]}"

    def rollout(self, case: str, seed: int) -> Path:
        return self.folder / f"{case}-s{seed}.npz"

    def has(self, case: str, seed: int) -> bool:
        """A finished rollout of exactly these weights on exactly this reference with the current fall rule."""
        path = self.rollout(case, seed)
        if not path.is_file():
            return False
        margin = (self.resource.data.get("eval") or {}).get("fall_height_margin")
        try:
            with np.load(str(path), allow_pickle=False) as z:
                recorded = float(z["fall_height_margin"])
                same_rule = np.isnan(recorded) if margin is None else np.isclose(recorded, margin)
                entry = self.resource.versions[self.version]
                whole = int(z["requested_reference_frames"]) == entry["frames"]
                return bool(same_rule) and whole and str(z["actor_sha256"]) == self.actor_sha and \
                    str(z["evaluation_reference_sha256"]) == entry["sha256"]
        except (OSError, KeyError, ValueError):
            return False

    def make(self, case: str, seed: int) -> str:
        path = self.rollout(case, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        margin = (self.resource.data.get("eval") or {}).get("fall_height_margin")
        argv = command("sim", "eval.rollout", ["--motion", self.reference, "--checkpoint", self.ck.dir, "--all-frames", "--simulation-seed", seed,
                                                       "--out", path, *(["--fall-height-margin", margin] if margin is not None else []), *stress_args(case)])
        log = path.with_suffix(".log")
        timeout = 180 + 0.2 * self.resource.versions[self.version].get("frames", 3000)
        for _ in range(3):  # a hanging start is killed by the timeout and tried again
            with open(str(log), "wb") as out:
                try:
                    code = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, cwd=str(ROOT), timeout=timeout).returncode
                except subprocess.TimeoutExpired:
                    continue
            if code == 0 and path.is_file():
                return "摔倒" if "fall=True" in plain_tail(log, 400) else "完成"
            raise LibraryError(f"仿真失败，日志 {shown(log)} 的结尾：\n{plain_tail(log, 1500)}")
        raise LibraryError(f"仿真三次都超时，日志 {shown(log)}")


def rollouts(targets: List[Target], cases: List[str], seeds: List[int], workers: int, gpu_limit: float, fresh: bool) -> None:
    for case in cases:
        stress_args(case)  # complain about a wrong name before doing any work
    jobs = [(t, c, s) for t in targets for c in cases for s in seeds if fresh or not t.has(c, s)]
    reused = len(targets) * len(cases) * len(seeds) - len(jobs)
    if reused:
        say(f"沿用 {reused} 次已有的仿真（权重、动作和判定规则都没变；--fresh 重跑）")
    if not jobs:
        return
    wait_for_gpu(gpu_limit)
    say(f"仿真 {len(jobs)} 次，{workers} 个并行")
    begin = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for i, (job, result) in enumerate(zip(jobs, pool.map(lambda j: j[0].make(j[1], j[2]), jobs)), 1):
            if i % max(len(jobs) // 8, 1) == 0 or i == len(jobs) or result == "摔倒":
                say(f"{i}/{len(jobs)}  {job[0].label} {job[1]} 种子 {job[2]}：{result}（{(time.monotonic() - begin) / 60:.1f} 分钟）")


# ---- evaluate ----------------------------------------------------------------------

def evaluate(checkpoints: List[Checkpoint], cases: List[str], seeds: int, workers: int, gpu_limit: float, fresh: bool) -> None:
    targets = [Target(c) for c in checkpoints]
    rollouts(targets, cases, list(range(1, seeds + 1)), workers, gpu_limit, fresh)
    jobs = [{"group": f"{t.label}|{c}", "rollout": str(t.rollout(c, s)), "reference": str(t.reference), "offset_s": t.offset,
             "highlights": (t.resource.data.get("eval") or {}).get("highlights", [])} for t in targets for c in cases for s in range(1, seeds + 1)]
    with tempfile.TemporaryDirectory(prefix="score-", dir=str(ROOT / "runs" / "eval")) as folder:
        job, result = Path(folder) / "jobs.json", Path(folder) / "score.json"
        job.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
        run("sim", "eval.score", ["--jobs", job, "--out", result])
        table = json.loads(result.read_text(encoding="utf-8"))
    print_table(table)
    for t in targets:
        entry = t.ck.policy
        if entry is None or t.ck.dir != entry.checkpoint():
            continue  # results of other iterations and of files outside the library are only printed
        results = entry.results
        for case in cases:
            results[case] = {"date": date.today().isoformat(), **table[f"{t.label}|{case}"]}
        entry.save_results(results)


def print_table(table: Dict[str, Any]) -> None:
    """One table per motion: each has its own highlights."""
    by_motion: Dict[str, Dict[str, Any]] = {}
    for group, row in table.items():
        by_motion.setdefault(group.split("/")[0], {})[group] = row
    columns = [("脚倾斜°", "foot_tilt"), ("着地少%", "few_contacts"), ("脚边距mm", "cop_margin"), ("抖动", "jitter"), ("腿误差°", "rmse")]
    for rows in by_motion.values():
        names = list(dict.fromkeys(h for row in rows.values() for h in row.get("highlights", {})))
        head = ["策略", "工况", "摔倒", *(title for title, _ in columns), *(f"{n}（参考）" for n in names)]
        body = []
        for group, r in rows.items():
            label, case = group.rsplit("|", 1)
            line = [label, case, f"{r['falls']}/{r['seeds']}", *(f"{r[key]:g}" if key in r else "-" for _, key in columns)]
            for n in names:
                value = r.get("highlights", {}).get(n)
                line.append(f"{value[0]:.0f}（{value[1]:.0f}）" if value else "-")
            body.append(line)
        widths = [max(width(line[i]) for line in [head, *body]) + 2 for i in range(len(head))]
        print()
        for line in [head, *body]:
            print("".join(pad(text, n) for text, n in zip(line, widths)).rstrip())
    print("\n脚倾斜：单脚支撑时支撑脚的倾斜，超过约 5° 说明在踩脚边缘；着地少：着地点不足 3 个的帧；脚边距：压力中心离脚底边缘的距离")


def eval_command(args) -> None:
    cases = [c for c in args.cases.split(",") if c]
    evaluate([checkpoint(p, args.iter) for p in args.policy], cases, args.seeds, args.workers, args.gpu_limit, args.fresh)


# ---- play --------------------------------------------------------------------------

def camera_report(resource: Resource, version: str) -> Optional[Path]:
    """The retargeting report of a version or of what it was made from: it knows the source video's camera."""
    while version in resource.versions:
        report = resource.path(version).with_suffix(".json")
        if report.is_file():
            return report
        version = resource.versions[version].get("from", "")
    return None


def dance_frames(path: Path) -> Tuple[int, int]:
    """First and one-past-last frame of the dance in a motion, without the stances around it."""
    with np.load(str(path), allow_pickle=False) as z:
        layout = z["buffer_layout_frames"] if "buffer_layout_frames" in z.files else [0, 0, len(z["joint_pos"])]
    first = int(layout[0] + layout[1])
    return first, first + int(layout[2])


def column(resource: Resource, version: str, file: Path, label: str) -> Dict[str, Any]:
    return {"motion": str(file), "frame": dance_frames(resource.path(version))[0], "offset_s": float(resource.versions[version].get("offset_s", 0.0)), "label": label}


def render(resource: Resource, version: str, columns: List[Dict[str, Any]], out: Path, slow: bool, labels: bool, full: bool) -> None:
    first, last = dance_frames(resource.path(version))
    offset = float(resource.versions[version].get("offset_s", 0.0))
    total = resource.versions[version].get("frames", last)
    start, end = (offset - first / 50, offset + (total - first) / 50) if full else (offset, offset + (last - first) / 50)
    fps = 50.0
    if resource.is_video and resource.source and resource.source.is_file():
        fps = 30.0
        columns = [{"video": str(resource.source), "label": "原视频", "clock": str(resource.path(version)), "frame": first, "offset_s": offset}, *columns]
    report = camera_report(resource, version) if resource.is_video else None
    jobs = []
    for speed in (1.0, 0.5) if slow else (1.0,):
        target = out if speed == 1 else out.with_name(out.stem + "-slow.mp4")
        job = {"out": str(target), "fps": fps, "speed": speed, "start_s": start, "end_s": end, "labels": labels,
               "camera_report": str(report) if report else None, "columns": columns}
        path = ROOT / "tmp" / f"render-{target.stem}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        jobs.append((subprocess.Popen(command("sim", "eval.render", ["--job", path]), cwd=str(ROOT)), path))
    failed = [path for process, path in jobs if process.wait()]
    if failed:
        raise LibraryError("渲染失败，见上面的输出")
    for _, path in jobs:
        path.unlink()
    say("从左到右：" + " | ".join(c["label"] for c in columns))


def play(args) -> None:
    targets = [Target(checkpoint(p, args.iter if i == 0 else None)) for i, p in enumerate([args.policy, *(args.compare or [])])]
    main = targets[0]
    if any(t.resource.name != main.resource.name for t in targets):
        raise LibraryError("只能对比同一个素材的策略")
    rollouts(targets, [args.case], [args.seed], min(len(targets), 4), args.gpu_limit, args.fresh)
    columns = [column(main.resource, main.version, main.reference, f"参考 {main.version}")]
    columns += [column(t.resource, t.version, t.rollout(args.case, args.seed), f"仿真 {t.label}") for t in targets]
    short = [re.sub(r"[^A-Za-z0-9._@-]", "_", t.label.split("/")[-1]) for t in targets]
    out = Path(args.out) if args.out else ROOT / "outputs" / "videos" / main.resource.name / \
        ("-vs-".join(short) + ("" if args.case == "baseline" else f"-{args.case}") + ".mp4")
    render(main.resource, main.version, columns, out, args.slow, args.labels, args.full)
