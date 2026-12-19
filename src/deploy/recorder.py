"""Per-tick deploy log -> ``runs/deploy/<timestamp>/log.npz`` + ``session.json``."""

from __future__ import annotations

import json
import os
import subprocess
from typing import Any, Dict, List

import numpy as np

from .robot_io import JointCommand, RobotState
from .state_machine import StepInfo


class Recorder:
  def __init__(self, out_dir: str, num_joints: int, obs_dim: int):
    self.out_dir = out_dir
    os.makedirs(out_dir, exist_ok=True)
    self.n = num_joints
    self.obs_dim = obs_dim
    self.rows: Dict[str, List[Any]] = {}
    self.events: List[Dict[str, Any]] = []

  def _add(self, key: str, value) -> None:
    self.rows.setdefault(key, []).append(value)

  def append(self, now: float, state: RobotState, cmd: JointCommand, info: StepInfo, timing: Dict[str, float]) -> None:
    nan_j = np.full(self.n, np.nan)
    self._add("time", now)
    self._add("mode", int(info.mode))
    self._add("clip", info.clip)
    self._add("frame", info.frame)
    self._add("state_tick", state.tick if state else -1)
    for key in ("imu_quat", "gyro", "acc"):
      self._add(key, getattr(state, key) if state else np.full(4 if key == "imu_quat" else 3, np.nan))
    for key in ("q", "dq", "tau", "temp"):
      self._add(key, getattr(state, key) if state else nan_j)
    self._add("q_cmd", cmd.q)
    self._add("kp_cmd", cmd.kp)
    self._add("kd_cmd", cmd.kd)
    self._add("action", info.action if info.action is not None else nan_j)
    self._add("obs", info.obs.astype(np.float32) if info.obs is not None else np.full(self.obs_dim, np.nan, np.float32))
    for key, value in timing.items():
      self._add(key, value)

  def event(self, now: float, text: str) -> None:
    self.events.append({"time": now, "text": text})
    print(f"[deploy] {text}", flush=True)

  def save(self, session: Dict[str, Any]) -> str:
    path = os.path.join(self.out_dir, "log.npz")
    arrays = {k: np.asarray(v) for k, v in self.rows.items()}
    np.savez_compressed(path, **arrays)
    session = dict(session, events=self.events, git=_git_head())
    with open(os.path.join(self.out_dir, "session.json"), "w", encoding="utf-8") as f:
      json.dump(session, f, indent=2, default=str)
    return path


def _git_head() -> str:
  try:
    root = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
      ["git", "-C", root, "describe", "--always", "--dirty"], capture_output=True, text=True, timeout=5
    )
    return out.stdout.strip()
  except Exception:
    return ""
