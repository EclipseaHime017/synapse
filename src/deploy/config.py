"""configs/deploy.yaml -> controller pieces. Paths in the config are relative to the project root."""

from __future__ import annotations

import os
from dataclasses import fields
from typing import Any, Dict, List

import numpy as np
import yaml

from .joint_map import per_joint
from .safety import SafetyConfig
from .state_machine import AutoTiming, Timing

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load(path: str) -> Dict[str, Any]:
  with open(path, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
  for key in ("robot", "control", "stand_gains", "joint_groups", "safety", "joint_limits", "buttons"):
    if key not in cfg:
      raise ValueError(f"config {path} is missing '{key}'")
  return cfg


def repo_path(p: str) -> str:
  return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def _dataclass_from(cls, values: Dict[str, Any]):
  known = {f.name for f in fields(cls)}
  unknown = set(values) - known
  if unknown:
    raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
  return cls(**values)


def timing(cfg) -> Timing:
  return _dataclass_from(Timing, cfg["control"].get("timing", {}))


def auto_timing(cfg) -> AutoTiming:
  return _dataclass_from(AutoTiming, cfg["control"].get("auto", {}))


def safety(cfg) -> SafetyConfig:
  return _dataclass_from(SafetyConfig, cfg["safety"])


SOUND = {"app_name": "synapse", "volume": None, "latency_s": 0.0}


def sound(cfg) -> Dict[str, Any]:
  """The robot speaker settings (section 'sound', optional): app_name, volume (0-100 or None), latency_s."""
  values = dict(cfg.get("sound") or {})
  unknown = set(values) - set(SOUND)
  if unknown:
    raise ValueError(f"unknown sound keys: {sorted(unknown)}")
  return {**SOUND, **values}


def stand_gains(cfg, joint_names: List[str]):
  groups = cfg["joint_groups"]
  kp = per_joint(cfg["stand_gains"]["kp"], joint_names, groups)
  kd = per_joint(cfg["stand_gains"]["kd"], joint_names, groups)
  return kp, kd


def joint_limits(cfg, joint_names: List[str]):
  table = cfg["joint_limits"]
  missing = [n for n in joint_names if n not in table]
  if missing:
    raise ValueError(f"joint_limits missing {missing}")
  lo = np.array([table[n][0] for n in joint_names], dtype=np.float64)
  hi = np.array([table[n][1] for n in joint_names], dtype=np.float64)
  return lo, hi


def button_map(cfg) -> Dict[str, str]:
  """button name -> controller event."""
  return {button: event for event, button in cfg["buttons"].items()}
