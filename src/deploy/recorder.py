"""Per-tick deploy log -> ``runs/deploy/<timestamp>/log.npz`` + ``session.json``.

A long run (the home menu: several clips and standing in between) is written in parts of
``part_ticks`` ticks, ``log-000.npz``, ``log-001.npz``, ..., by a background thread, so the control loop
never waits for the disk and only the link-health numbers of the whole run stay in memory (24 bytes a
tick, 4 MB an hour). A run shorter than one part is one ``log.npz``.

``obs`` rows are as wide as the widest actor input in the part (the stand policy's is shorter than a
dance's); the rest of a row is NaN, as are the rows of ticks without a policy.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from array import array
from typing import Any, Callable, Dict, List

import numpy as np

from .robot_io import JointCommand, RobotState
from .state_machine import StepInfo


def _write(path: str, rows: Dict[str, List[Any]]) -> None:
  try:
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))  # leave the loop's real-time class
  except (AttributeError, OSError):
    pass
  np.savez_compressed(path, **{k: _stack(k, v) for k, v in rows.items()})


def _stack(key: str, values: List[Any]) -> np.ndarray:
  if key != "obs":
    return np.asarray(values)
  out = np.full((len(values), max([len(v) for v in values] + [0])), np.nan, np.float32)
  for i, v in enumerate(values):
    out[i, : len(v)] = v
  return out


class Recorder:
  def __init__(self, out_dir: str, num_joints: int, part_ticks: int = 15000):
    self.out_dir = out_dir
    os.makedirs(out_dir, exist_ok=True)
    self.n = num_joints
    self.part_ticks = part_ticks  # 5 min at 50 Hz
    self.rows: Dict[str, List[Any]] = {}
    self.events: List[Dict[str, Any]] = []
    self.parts: List[str] = []
    self._writers: List[threading.Thread] = []
    self.report: Callable[[str], None] = lambda text: print(f"[deploy] {text}", flush=True)
    self.link_rows: Dict[str, array] = {}  # link health over the whole run, for the exit summary
    self.max_temp = float("nan")
    self.last_quat = None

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
    if state is not None:
      self.max_temp = float(np.nanmax([self.max_temp, *state.temp])) if np.isfinite(state.temp).any() else self.max_temp
      self.last_quat = state.imu_quat
    self._add("q_cmd", cmd.q)
    self._add("kp_cmd", cmd.kp)
    self._add("kd_cmd", cmd.kd)
    self._add("action", info.action if info.action is not None else nan_j)
    self._add("obs", info.obs.astype(np.float32) if info.obs is not None else np.zeros(0, np.float32))
    for key, value in timing.items():
      self._add(key, value)
      self.link_rows.setdefault(key, array("d")).append(value)
    if len(self.rows["time"]) >= self.part_ticks:
      self._flush()

  def _flush(self) -> None:
    path = os.path.join(self.out_dir, f"log-{len(self.parts):03d}.npz")
    self.parts.append(path)
    rows, self.rows = self.rows, {}
    writer = threading.Thread(target=_write, args=(path, rows), name="log-writer")
    writer.start()
    self._writers.append(writer)

  def event(self, now: float, text: str) -> None:
    self.events.append({"time": now, "text": text})
    self.report(text)

  def save(self, session: Dict[str, Any]) -> str:
    if self.parts and self.rows:
      self._flush()
    elif not self.parts:
      _write(os.path.join(self.out_dir, "log.npz"), self.rows)
    for writer in self._writers:
      writer.join()
    path = self.parts[0] if len(self.parts) == 1 else os.path.join(self.out_dir, "log*.npz") if self.parts else \
      os.path.join(self.out_dir, "log.npz")
    session = dict(session, events=self.events, git=_git_head(), parts=[os.path.basename(p) for p in self.parts])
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
