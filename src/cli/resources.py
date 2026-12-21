"""./train.sh new, prepare, cut and preview: from a video or a G1 motion file to a motion a policy can be trained on."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

import numpy as np

from cli.common import COMMANDS, run, say
from cli.policies import column, render
from library import RESOURCES, ROOT, LibraryError, Resource, check_name, policies, resource_version, shown, write_yaml

STEPS = ["pose", "hands", "retarget", "clear", "ready"]
STEP_HELP = {"pose": "人体姿态估计（GPU）", "hands": "手掌朝向检测", "retarget": "重定向到 G1", "clear": "手臂避让（橡胶手）", "ready": "修落脚点、加前后站立"}


def frames(path: Path) -> dict:
    with np.load(str(path), allow_pickle=False) as z:
        n = len(z["joint_pos"])
        fps = float(np.ravel(z["fps"])[0])
        stance = int(z["buffer_layout_frames"][:2].sum()) if "buffer_layout_frames" in z.files else 0
        return {"frames": n, "seconds": round(n / fps, 2), "lead_s": round(stance / fps, 3)}  # lead_s: stance before the dance


def trained_on(resource: Resource, version: str) -> List[str]:
    return [p.spec for p in policies(resource.name) if p.data.get("motion") == version]


def writable(resource: Resource, version: str) -> None:
    """A version some policy was trained on must stay as it is: evaluating that policy needs the very same file."""
    used = trained_on(resource, version)
    if used:
        raise LibraryError(f"版本 {resource.name}/{version} 已有策略在用（{', '.join(used)}），不能覆盖。用 --suffix 生成一套新版本，例如 --suffix -2")


# ---- new ---------------------------------------------------------------------------

def new(args) -> None:
    name = check_name(args.name, "素材")
    if name in COMMANDS:
        raise LibraryError(f"{name} 是命令名，素材换一个名字")
    folder = RESOURCES / name
    if folder.exists():
        raise LibraryError(f"素材 {name} 已存在：{shown(folder)}")
    given = Path(args.video or args.motion).expanduser()
    if not given.is_file():
        raise LibraryError(f"找不到 {given}")
    kind = "video" if args.video else "motion"
    if args.audio and not Path(args.audio).expanduser().is_file():
        raise LibraryError(f"找不到 {args.audio}")
    if kind == "motion" and given.suffix not in (".npz", ".csv"):
        raise LibraryError("--motion 要 mjlab 动作 .npz，或 36 列的 G1 .csv（根位置、四元数 xyzw、29 个关节）")
    for sub in ("source", "work", "versions"):
        (folder / sub).mkdir(parents=True)
    source = folder / "source" / f"{name}{given.suffix.lower()}"
    shutil.copy2(str(given), str(source))
    audio = add_audio(folder, given, args.audio)
    prepare_options = {"hands": True, "facing": [], "balance": 3} if kind == "video" else {"balance": 3}
    write_yaml(folder / "resource.yaml", {"title": args.title or name, "source": {"kind": kind, "file": f"source/{source.name}", "note": args.note or ""},
                                        **({"audio": {"file": audio, "start_s": 0.0}} if audio else {}), "default_version": None, "prepare": prepare_options, "eval": {"highlights": []}, "versions": {}})
    resource = Resource(name)
    if kind == "motion":
        raw = folder / "versions" / "raw.npz"
        if source.suffix == ".csv":
            run("sim", "motion.csv_to_npz", [source, "--input-fps", args.fps, "--out", raw])
        else:
            shutil.copy2(str(source), str(raw))
        resource.add_version("raw", raw, note="导入的原始动作", offset_s=0.0, **frames(raw))
    say(f"已建立 {shown(folder)}，原文件已复制进去" + (f"，音频 {audio}" if audio else "，没有音频（之后放 audio.wav 进去也行）"))
    say(f"下一步：./train.sh prepare {name}")


def add_audio(folder: Path, given: Path, wanted: Optional[str]) -> Optional[str]:
    """The music as audio.wav: from the file the user names, or from the source video's own sound."""
    source = Path(wanted).expanduser() if wanted else given
    if not source.is_file():
        raise LibraryError(f"找不到 {source}")
    out = folder / "audio.wav"
    done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-vn", "-c:a", "pcm_s16le", str(out)], capture_output=True, text=True)
    if done.returncode == 0 and out.is_file():
        return out.name
    if wanted:
        raise LibraryError(f"{source} 里读不出音频：{done.stderr.strip()[-300:]}")
    return None  # a motion file, or a video without sound


# ---- prepare -----------------------------------------------------------------------

def prepare(args) -> None:
    resource = Resource(args.motion)
    options = {"hands": True, "facing": [], "balance": 3, **(resource.data.get("prepare") or {})}
    if args.no_hands:
        options["hands"] = False
    if args.facing:
        options["facing"] = args.facing
    if args.balance is not None:
        options["balance"] = args.balance
    if args.squat is not None:
        options["squat"] = args.squat
    if args.balance_only is not None:
        options["balance_only"] = args.balance_only
    if args.max_turn is not None:
        options["max_turn"] = args.max_turn
    tail = args.suffix or ""
    if tail:
        check_name("x" + tail, "版本")
    names = {step: step + tail for step in ("retarget", "clear", "ready")}
    work, versions = resource.dir / "work", resource.dir / "versions"
    files = {"pose": work / "hmr.npz", "hands": work / "hands.npz", **{s: versions / f"{n}.npz" for s, n in names.items()}}
    steps = [s for s in STEPS if s != "hands" or options["hands"]] if resource.is_video else ["ready"]
    if args.start:
        if args.start not in steps:
            raise LibraryError(f"{resource.name} 的步骤是 {' → '.join(steps)}")
        steps = steps[steps.index(args.start):]
    else:  # go on where files are missing
        missing = [i for i, s in enumerate(steps) if not files[s].is_file()]
        if not missing:
            raise LibraryError(f"{resource.name} 的步骤都已完成。重做用 --from <步骤>：{' → '.join(steps)}")
        steps = steps[missing[0]:]
    for step in steps:
        if step in names and names[step] in resource.versions:
            writable(resource, names[step])
    work.mkdir(exist_ok=True)
    versions.mkdir(exist_ok=True)
    say(" → ".join(f"{s}（{STEP_HELP[s]}）" for s in steps))

    stem = lambda step: versions / names[step]  # noqa: E731

    def made(step: str) -> str:
        """Version an earlier step left: this run's (with the suffix) if it made one, else the existing one."""
        return names[step] if names[step] in resource.versions else step
    for step in steps:
        say(f"== {step}：{STEP_HELP[step]}")
        if step == "pose":
            run("hmr", "motion.extract_hmr", [resource.source, "--out", files["pose"]])
        elif step == "hands":
            run("hands", "motion.extract_hands", [resource.source, files["pose"], "--out", files["hands"],
                                                          *(["--facing", *options["facing"]] if options["facing"] else [])])
        elif step == "retarget":
            hands = ["--hands", relative(files["hands"])] if options["hands"] else []
            run("sim", "motion.retarget_g1", [relative(files["pose"]), *hands, "--out", relative(stem("retarget"))])
            resource.add_version(names[step], files[step], note="重定向", made_by="retarget_g1" + (" --hands" if hands else ""), offset_s=0.0, **frames(files[step]))
        elif step == "clear":
            run("sim", "motion.avoid_collisions", [relative(resource.path(made("retarget"))), "--out", relative(stem("clear"))])
            resource.add_version(names[step], files[step], note="手臂避让（橡胶手）", made_by="avoid_collisions", offset_s=0.0,
                               **{"from": made("retarget")}, **frames(files[step]))
        elif step == "ready":
            before = made("clear") if resource.is_video else resource.version("raw" if "raw" in resource.versions else None)
            how = ["--balance", options["balance"], *(["--balance-only", *options["balance_only"]] if options.get("balance_only") else []),
                   *(["--squat", *options["squat"]] if options.get("squat") else []),
                   *(["--max-turn", options["max_turn"]] if options.get("max_turn") else [])]
            planted = work / "planted.npz" if resource.is_video else files["ready"]
            run("sim", "motion.plant_feet", [resource.path(before), *how, "--out", planted])
            if resource.is_video:  # the legs have moved: keep the hands off them
                run("sim", "motion.avoid_collisions", [relative(planted), "--out", files["ready"]])
            resource.add_version(names[step], files[step], default=True, note="修落脚点，加前后站立", made_by=" ".join(map(str, ["plant_feet", *how])),
                               offset_s=resource.versions[before].get("offset_s", 0.0), **{"from": before}, **frames(files[step]))
    resource.data["prepare"] = options
    resource.save()
    say(f"完成。先看动作：./train.sh preview {resource.name}；再训练：./train.sh {resource.name}")


def relative(path: Path) -> str:
    """Reports store the paths they are given: keep them relative to the project so that it can move."""
    return str(path.relative_to(ROOT))


# ---- cut ---------------------------------------------------------------------------

def cut(args) -> None:
    resource, version = resource_version(args.motion)
    name = check_name(args.name, "版本")
    if name in resource.versions:
        raise LibraryError(f"版本 {resource.name}/{name} 已存在，换一个 --name")
    source, out = resource.path(version), resource.dir / "versions" / f"{name}.npz"
    span, work = [f"{args.start:g}", f"{args.end:g}"], resource.dir / "work"
    if args.no_stance:
        run("sim", "motion.clip_motion", [source, *span, "--out", out])
        made = " ".join(["clip_motion", *span])
    else:
        how = ["--span", *span, "--balance", (resource.data.get("prepare") or {}).get("balance", 3)]
        planted = work / f"planted-{name}.npz" if resource.is_video else out
        work.mkdir(exist_ok=True)
        run("sim", "motion.plant_feet", [source, *how, "--out", planted])
        if resource.is_video:
            run("sim", "motion.avoid_collisions", [relative(planted), "--out", out])
        made = " ".join(map(str, ["plant_feet", *how]))
    with np.load(str(source), allow_pickle=False) as z:
        lead = int(z["buffer_layout_frames"][:2].sum()) if "buffer_layout_frames" in z.files else 0
    with np.load(str(out), allow_pickle=False) as z:
        first = int(z["clip_frames"][0])
    resource.add_version(name, out, note=args.note or f"从 {version} 截取 {args.start:g}–{args.end:g} 秒", made_by=made,
                       offset_s=round(float(resource.versions[version].get("offset_s", 0.0)) + (first - lead) / 50, 3), **{"from": version}, **frames(out))
    say(f"已生成 {resource.name}/{name}：{resource.versions[name]['seconds']} 秒。训练：./train.sh {resource.name}/{name} --name <策略名>")


# ---- preview -----------------------------------------------------------------------

def preview(args) -> None:
    chosen = [resource_version(m) for m in args.motion]
    resource, version = chosen[0]
    if any(m.name != resource.name for m, _ in chosen):
        raise LibraryError("只能对比同一个素材的版本")
    folder = ROOT / "outputs" / "videos" / resource.name
    folder.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else folder / f"motion-{'-vs-'.join(v for _, v in chosen)}{'-detail' if args.detail else ''}.mp4"
    if args.detail:  # source with the estimated skeleton, and close-ups of both hands
        pose, hands = resource.dir / "work/hmr.npz", resource.dir / "work/hands.npz"
        stems = [resource.path(v).with_suffix("") for _, v in chosen]
        if not pose.is_file() or any(not s.with_suffix(".csv").is_file() for s in stems):
            raise LibraryError("--detail 只支持视频素材的 retarget、clear 这类带 .csv 和 .json 的版本")
        argv = [resource.source, pose, "--out", out, *(["--skeleton", hands] if hands.is_file() else []), *([] if args.labels else ["--no-text"])]
        for stem, (_, v) in zip(stems, chosen):
            argv += ["--motion", stem, v]
        run("sim", "motion.preview_hands", argv)
        return
    render(resource, version, [column(m, v, m.path(v), f"{m.name}/{v}") for m, v in chosen], out, args.slow, args.labels, args.full)

