"""The two libraries of the project: resources (what to dance) and policies (trained checkpoints that dance it).

  resources/<name>/resource.yaml           source, versions of the motion, audio, what to look at in an evaluation
            source/  work/  versions/      original material, intermediate files, G1 motions (.npz, some .csv/.json)
            audio.wav                      music to play with the dance (optional)
  policies/<resource>/<policy>/policy.yaml short: which motion and recipe, default, sound
            eval.yaml                      test results, written by ./train.sh eval
            checkpoint-<iteration>/        weights, policy_motion.onnx, training-config.json

Names on the command line: ``reze`` is the default version or policy of a resource, ``reze/stable`` a given one.
Only the standard library and PyYAML, Python 3.8: this also runs on the robot-side computer.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "resources"
POLICIES = ROOT / "policies"
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ONNX = "policy_motion.onnx"
CASES = ["baseline", "gain0.85", "push0.5", "sole0.5"]  # the standard evaluation of a policy


class LibraryError(Exception):
    """A name or file that does not resolve; the message says what is available."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(str(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_yaml(path: Path) -> Dict[str, Any]:
    with open(str(path), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_yaml(path: Path, data: Dict[str, Any], head: str = "") -> None:
    partial = path.with_name(path.name + ".partial")
    with open(str(partial), "w", encoding="utf-8") as f:
        f.write(head)
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False, width=110)
    os.replace(str(partial), str(path))


def shown(path: Path) -> str:
    """Path relative to the project when it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def check_name(name: str, what: str) -> str:
    if not NAME.match(name):
        raise LibraryError(f"{what}名只能用字母、数字和 . _ -：{name!r}")
    return name


def split(spec: str) -> List[str]:
    parts = spec.strip("/").split("/")
    if len(parts) > 2 or not all(parts):
        raise LibraryError(f"名字的格式是 <素材> 或 <素材>/<名字>，不是 {spec!r}")
    return parts


# ---- resources ---------------------------------------------------------------------

class Resource:
    def __init__(self, name: str):
        self.name = name
        self.dir = RESOURCES / name
        self.file = self.dir / "resource.yaml"
        if not self.file.is_file():
            raise LibraryError(f"没有素材 {name!r}。现有素材：{', '.join(r.name for r in resources()) or '（空）'}")
        self.data = read_yaml(self.file)
        self.data.setdefault("versions", {})

    def save(self) -> None:
        write_yaml(self.file, self.data)

    @property
    def versions(self) -> Dict[str, Dict[str, Any]]:
        return self.data["versions"]

    @property
    def source(self) -> Optional[Path]:
        name = (self.data.get("source") or {}).get("file")
        return self.dir / name if name else None

    @property
    def is_video(self) -> bool:
        return (self.data.get("source") or {}).get("kind") == "video"

    def version(self, name: Optional[str] = None) -> str:
        name = name or self.data.get("default_version")
        if not name:
            raise LibraryError(f"素材 {self.name} 还没有可训练的版本，先运行 ./train.sh prepare {self.name}")
        if name not in self.versions:
            raise LibraryError(f"素材 {self.name} 没有版本 {name!r}。现有版本：{', '.join(self.versions) or '（无）'}")
        return name

    def path(self, version: Optional[str] = None) -> Path:
        path = self.dir / self.versions[self.version(version)]["file"]
        if not path.is_file():
            raise LibraryError(f"{shown(path)} 不在这台机器上（素材的动作文件不进 git）")
        return path

    def add_version(self, name: str, file: Path, default: bool = False, **info: Any) -> None:
        check_name(name, "版本")
        entry = {"file": str(file.relative_to(self.dir))}
        entry.update({k: v for k, v in info.items() if v is not None})
        entry["sha256"] = sha256(file)
        self.versions[name] = entry
        if default or not self.data.get("default_version"):
            self.data["default_version"] = name
        self.save()

    def audio(self, version: str) -> Tuple[Path, float]:
        """The music file, and the time in it that belongs to the first frame of a motion version (negative: the
        music starts that much later). `audio: {file, start_s}` in resource.yaml; by default any audio.* file,
        starting with the dance, after the stance in front of it."""
        info = self.data.get("audio") or {}
        if info.get("file"):
            path = self.dir / info["file"]
        else:
            found = sorted(p for p in self.dir.glob("audio.*") if p.is_file())
            path = found[0] if found else self.dir / "audio.wav"
        if not path.is_file():
            raise LibraryError(f"没有音频文件 {shown(path)}")
        if version not in self.versions:
            raise LibraryError(f"素材 {self.name} 没有版本 {version!r}，不知道音乐从哪里开始")
        entry = self.versions[version]
        return path, float(entry.get("offset_s", 0.0)) - float(entry.get("lead_s", 0.0)) - float(info.get("start_s", 0.0))


def resources() -> List[Resource]:
    return [Resource(p.parent.name) for p in sorted(RESOURCES.glob("*/resource.yaml"))]


def resource_version(spec: str) -> Tuple[Resource, str]:
    """'reze' or 'reze/ready' -> (Resource, version name)."""
    parts = split(spec)
    resource = Resource(parts[0])
    return resource, resource.version(parts[1] if len(parts) == 2 else None)


# ---- policies ----------------------------------------------------------------------

class Policy:
    def __init__(self, resource: str, name: str):
        self.resource, self.name = resource, name
        self.dir = POLICIES / resource / name
        self.file = self.dir / "policy.yaml"
        if not self.file.is_file():
            known = ", ".join(p.name for p in policies(resource))
            raise LibraryError(f"{resource} 没有策略 {name!r}。现有策略：{known or '（无）'}")
        self.data = read_yaml(self.file)

    @property
    def spec(self) -> str:
        return f"{self.resource}/{self.name}"

    @property
    def is_default(self) -> bool:
        return self.data.get("default") is True

    def music(self) -> Optional[Tuple[Path, float]]:
        """(audio file, seconds into it at the clip's first frame) when policy.yaml says sound: true, else None.
        Raises LibraryError when the music is asked for but missing."""
        if self.data.get("sound") is not True:
            return None
        return Resource(self.resource).audio(self.data.get("motion", ""))

    @property
    def results(self) -> Dict[str, Any]:
        """Evaluation results by case."""
        path = self.dir / "eval.yaml"
        return read_yaml(path) if path.is_file() else {}

    def save_results(self, results: Dict[str, Any]) -> None:
        write_yaml(self.dir / "eval.yaml", results)

    @property
    def checkpoints(self) -> Dict[int, Path]:
        found = {}
        for path in self.dir.glob("checkpoint-*"):
            digits = path.name.split("-")[-1]
            if digits.isdigit():
                found[int(digits)] = path
        return dict(sorted(found.items()))

    def checkpoint(self, iteration: Optional[int] = None) -> Path:
        found = self.checkpoints
        if not found:
            raise LibraryError(f"策略 {self.spec} 的权重不在这台机器上（权重不进 git，复制 {shown(self.dir)}/ 即可）")
        if iteration is None:
            return found[max(found)]
        if iteration not in found:
            raise LibraryError(f"策略 {self.spec} 没有第 {iteration} 轮的检查点。现有：{', '.join(map(str, found))}")
        return found[iteration]


def policies(resource: Optional[str] = None) -> List[Policy]:
    return [Policy(p.parent.parent.name, p.parent.name) for p in sorted(POLICIES.glob(f"{resource or '*'}/*/policy.yaml"))]


def policy(spec: str) -> Policy:
    """'reze' (the resource's default policy) or 'reze/stable'."""
    parts = split(spec)
    if len(parts) == 2:
        if not (POLICIES / parts[0]).is_dir():
            raise LibraryError(f"没有 {parts[0]!r} 的策略。现有：{', '.join(sorted({p.resource for p in policies()})) or '（空）'}")
        return Policy(*parts)
    mine = policies(parts[0])
    if not mine:
        raise LibraryError(f"没有 {parts[0]!r} 的策略。现有：{', '.join(p.spec for p in policies()) or '（空）'}")
    chosen = [p for p in mine if p.is_default] or (mine if len(mine) == 1 else [])
    if len(chosen) != 1:
        raise LibraryError(f"{parts[0]} 有多个策略，请指定一个：{', '.join(p.spec for p in chosen or mine)}"
                           "（只想写素材名时，在其中一个的 policy.yaml 里写 default: true）")
    return chosen[0]


class Checkpoint:
    """A checkpoint folder to run, from the library or from anywhere on disk."""

    def __init__(self, dir: Path, label: str, entry: Optional[Policy] = None):
        self.dir, self.label, self.policy = dir, label, entry

    @property
    def onnx(self) -> Path:
        path = self.dir / ONNX
        if not path.is_file() and (self.dir / "policy_stand.onnx").is_file():
            raise LibraryError(f"{self.label} 是站立策略，不单独运行：./run.sh 在两段舞之间自动用它（configs/deploy.yaml 的 control.stand_policy）")
        if not path.is_file():
            raise LibraryError(f"{shown(self.dir)} 里没有 {ONNX}：真机用的是它，不是 .pt。用训练时一起导出的整个检查点目录")
        return path


def checkpoint(spec: str, iteration: Optional[int] = None) -> Checkpoint:
    """A policy name, or a path: a checkpoint folder, a .pt or .onnx in it, or a folder holding checkpoints."""
    path = Path(spec).expanduser()
    looks_like_path = spec.endswith((".pt", ".onnx")) or spec.startswith(("/", "./", "../", "~")) or spec.startswith("policies/")
    if not looks_like_path and not (path.exists() and len(Path(spec).parts) > 2):
        entry = policy(spec)
        return Checkpoint(entry.checkpoint(iteration), entry.spec, entry)
    if not path.exists():
        raise LibraryError(f"找不到 {spec}")
    folder = path if path.is_dir() else path.parent
    if path.is_dir() and not any((folder / f).is_file() for f in (ONNX, "actor.pt")):
        found = sorted(p for p in folder.glob("**/checkpoint-*") if p.is_dir())
        if iteration is not None:
            found = [p for p in found if p.name == f"checkpoint-{iteration:06d}"]
        if not found:
            raise LibraryError(f"{spec} 里没有检查点（要有 {ONNX} 或 actor.pt）")
        folder = found[-1]
    folder = folder.resolve()
    try:  # a path into the library still belongs to its policy
        resource, name = folder.relative_to(POLICIES).parts[:2]
        entry = Policy(resource, name)
        return Checkpoint(folder, f"{entry.spec}@{folder.name.split('-')[-1]}", entry)
    except (ValueError, LibraryError):
        return Checkpoint(folder, folder.name if not folder.name.startswith("checkpoint-") else f"{folder.parent.name}-{folder.name}")
