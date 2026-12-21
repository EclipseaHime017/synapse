"""Fault checks. Any returned reason sends the controller to DAMP; recover_problem gates leaving it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from . import rotations as rot
from .robot_io import RobotState


@dataclass
class SafetyConfig:
  max_tilt_deg: float = 45.0  # pelvis tilt from upright
  lowstate_timeout_s: float = 0.05
  limit_tolerance: float = 0.1  # measured q may exceed the joint range by this much (rad)
  max_target_error: float = 1.5  # |q_cmd - q| (rad) while powered
  max_motor_temp_c: float = 85.0
  warn_motor_temp_c: float = 70.0  # from here on: warned, and no new clip starts; standing goes on
  max_consecutive_overruns: int = 5
  # TRACK entry preconditions (checked in STAND before PRE_TRACK)
  entry_max_tilt_deg: float = 8.0
  entry_max_joint_error: float = 0.25
  entry_max_gyro: float = 0.5
  entry_max_first_frame_offset: float = 0.15
  # START in DAMP stands the robot up again from its current pose, only if
  recover_min_damp_s: float = 1.0     # it has been damped at least this long,
  recover_max_tilt_deg: float = 20.0  # and is roughly upright (on the gantry, not lying down)
  # Sanity bound on commanded targets: [low - overshoot, high + overshoot]. Training
  # never clips policy targets to the joint range (the PD target may sit past a
  # limit to press against it; 0.31 rad seen on amanda04), so neither may deploy.
  target_overshoot: float = 0.5


def tilt_deg(quat: np.ndarray) -> float:
  g = rot.projected_gravity(rot.normalize(quat))
  return float(np.degrees(np.arccos(np.clip(-g[2], -1.0, 1.0))))


class SafetyMonitor:
  def __init__(self, cfg: SafetyConfig, q_low: np.ndarray, q_high: np.ndarray):
    self.cfg = cfg
    self.q_low = q_low
    self.q_high = q_high
    self.overruns = 0

  def clip_target(self, q: np.ndarray) -> np.ndarray:
    o = self.cfg.target_overshoot
    return np.clip(q, self.q_low - o, self.q_high + o)

  def check_state(self, state: Optional[RobotState], now: float, powered: bool) -> Optional[str]:
    c = self.cfg
    if state is None:
      return "no lowstate"
    if now - state.stamp > c.lowstate_timeout_s:
      return f"lowstate stale {1e3 * (now - state.stamp):.0f} ms"
    for name in ("imu_quat", "gyro", "q", "dq"):
      if not np.all(np.isfinite(getattr(state, name))):
        return f"non-finite {name}"
    if not powered:
      return None
    t = tilt_deg(state.imu_quat)
    if t > c.max_tilt_deg:
      return f"tilt {t:.0f} deg"
    tol = c.limit_tolerance
    bad = np.where((state.q < self.q_low - tol) | (state.q > self.q_high + tol))[0]
    if bad.size:
      return f"joint {int(bad[0])} out of range ({state.q[bad[0]]:.2f} rad)"
    hot = np.where(state.temp > c.max_motor_temp_c)[0]
    if hot.size:
      return f"motor {int(hot[0])} at {state.temp[hot[0]]:.0f} C"
    return None

  def hottest(self, state: RobotState) -> Tuple[int, float]:
    j = int(np.argmax(state.temp))
    return j, float(state.temp[j])

  def check_command(self, q_cmd: np.ndarray, state: RobotState) -> Optional[str]:
    if not np.all(np.isfinite(q_cmd)):
      return "non-finite command"
    err = np.abs(q_cmd - state.q)
    if err.max() > self.cfg.max_target_error:
      j = int(err.argmax())
      return f"joint {j} target {err[j]:.2f} rad from measured"
    return None

  def note_timing(self, overrun: bool) -> Optional[str]:
    self.overruns = self.overruns + 1 if overrun else 0
    if self.overruns >= self.cfg.max_consecutive_overruns:
      return f"{self.overruns} consecutive control overruns"
    return None

  def recover_problem(self, state: RobotState, now: float, damped_s: float) -> Optional[str]:
    """Why START may not leave DAMP now (None = it may)."""
    c = self.cfg
    if damped_s < c.recover_min_damp_s:
      return f"damped only {damped_s:.1f} s < {c.recover_min_damp_s} s"
    fault = self.check_state(state, now, powered=True)
    if fault:
      return fault
    t = tilt_deg(state.imu_quat)
    if t > c.recover_max_tilt_deg:
      return f"tilt {t:.0f} deg > {c.recover_max_tilt_deg} (hang the robot upright on the gantry)"
    return None

  def entry_problem(self, state: RobotState, default_q: np.ndarray) -> Optional[str]:
    c = self.cfg
    t = tilt_deg(state.imu_quat)
    if t > c.entry_max_tilt_deg:
      return f"tilt {t:.1f} deg > {c.entry_max_tilt_deg}"
    err = np.abs(state.q - default_q).max()
    if err > c.entry_max_joint_error:
      return f"pose error {err:.2f} rad > {c.entry_max_joint_error}"
    w = float(np.linalg.norm(state.gyro))
    if w > c.entry_max_gyro:
      return f"angular velocity {w:.2f} rad/s > {c.entry_max_gyro}"
    return None
