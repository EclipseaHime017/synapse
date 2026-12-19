"""Deploy-layer state machine: the robot starts and ends every clip in the default stance.

    ZERO_TORQUE -stand_up-> STAND_UP -> STAND -play-> PRE_TRACK -> TRACK -> POST_TRACK -> STAND
    any state -fault / damp-> DAMP -stand_up-> STAND_UP   (only if SafetyMonitor.recover_problem
                                                          passes; never after shutdown)

* STAND holds ``default_joint_pos`` with stiffer stand gains (the policy's
  training gains are too soft for a pure-PD stance).
* PRE_TRACK ramps the gains to the policy's ONNX kp/kd (and, for clips with
  ``entry: first_frame``, the target to the clip's first frame) so the first
  TRACK tick sees the actuator the policy was trained with.
* TRACK runs the policy at the control rate, reference frame ``t = 0..T-1``;
  at ``T-1`` it hands the last target to POST_TRACK, which blends back to the
  stance and stand gains. ``abort`` takes the same path early.

Pure logic: no I/O, time counted in control ticks.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .observation import ObsBuilder
from .policy import OnnxMotionPolicy
from .robot_io import JointCommand, RobotState
from .safety import SafetyMonitor


class Mode(enum.IntEnum):
  ZERO_TORQUE = 0
  STAND_UP = 1
  STAND = 2
  PRE_TRACK = 3
  TRACK = 4
  POST_TRACK = 5
  DAMP = 6


POWERED = {Mode.STAND_UP, Mode.STAND, Mode.PRE_TRACK, Mode.TRACK, Mode.POST_TRACK}


@dataclass
class Timing:
  dt: float = 0.02
  stand_up_s: float = 2.5
  pre_track_s: float = 0.5
  first_frame_entry_s: float = 2.0
  post_track_s: float = 1.0
  damp_kd: float = 8.0


@dataclass
class Clip:
  name: str
  policy: OnnxMotionPolicy
  entry: str = "default"  # "default" | "first_frame"


def smoothstep(x: float) -> float:
  x = min(max(x, 0.0), 1.0)
  return x * x * (3.0 - 2.0 * x)


@dataclass
class StepInfo:
  mode: Mode
  clip: int
  frame: int  # reference frame in TRACK, else -1
  action: Optional[np.ndarray]
  obs: Optional[np.ndarray]
  message: str = ""


class Controller:
  def __init__(
    self,
    clips: List[Clip],
    stand_kp: np.ndarray,
    stand_kd: np.ndarray,
    safety: SafetyMonitor,
    timing: Timing,
  ):
    if not clips:
      raise ValueError("at least one clip is required")
    spec0 = clips[0].policy.spec
    for c in clips:
      s = c.policy.spec
      if s.joint_names != spec0.joint_names or not np.allclose(s.default_q, spec0.default_q):
        raise ValueError(f"clip {c.name} uses a different joint order or default pose")
      if abs(s.control_dt - timing.dt) > 1e-9:
        raise ValueError(f"clip {c.name} was trained at dt={s.control_dt}, controller runs {timing.dt}")
      if c.entry not in ("default", "first_frame"):
        raise ValueError(f"clip {c.name}: entry must be 'default' or 'first_frame'")
    self.clips = clips
    self.default_q = spec0.default_q.copy()
    self.num_joints = len(self.default_q)
    self.stand_kp = np.asarray(stand_kp, dtype=np.float64)
    self.stand_kd = np.asarray(stand_kd, dtype=np.float64)
    self.safety = safety
    self.timing = timing
    self.mode = Mode.ZERO_TORQUE
    self.clip_index = 0
    self.fault: Optional[str] = None
    self._k = 0  # ticks spent in the current mode
    self._from_q = self.default_q.copy()
    self._from_kp = self.stand_kp.copy()
    self._from_kd = self.stand_kd.copy()
    self._last_cmd: Optional[JointCommand] = None
    self._obs: Optional[ObsBuilder] = None
    self._last_action = np.zeros(self.num_joints)
    self._pending: List[str] = []
    self._shutdown = False  # Ctrl+C / end of run: DAMP is final
    self.messages: List[str] = []

  # -- requests (remote controller, Ctrl+C, later the interaction API) --------
  def request(self, event: str) -> None:
    self._pending.append(event)

  @property
  def clip(self) -> Clip:
    return self.clips[self.clip_index]

  def _ticks(self, seconds: float) -> int:
    return max(1, int(round(seconds / self.timing.dt)))

  def _enter(self, mode: Mode, message: str = "") -> None:
    """Switch now: the current tick is the new mode's first tick."""
    self.mode = mode
    self._k = 0
    if message:
      self.messages.append(message)

  def _enter_next(self, mode: Mode, message: str = "") -> None:
    """Switch after this tick's command: the next tick is the new mode's first tick."""
    self._enter(mode, message)
    self._k = -1  # step() advances it to 0

  def _damp(self, reason: str) -> None:
    if self.mode != Mode.DAMP:
      self.fault = reason
      self._enter(Mode.DAMP, f"DAMP: {reason}")

  def _recover(self, state: RobotState, now: float) -> None:
    """START in DAMP: stand up again from the current pose, if it is safe to."""
    problem = "shutting down" if self._shutdown else self.safety.recover_problem(
      state, now, self._k * self.timing.dt
    )
    if problem:
      self.messages.append(f"stand_up refused: {problem}")
      return
    reason, self.fault = self.fault, None
    self.safety.overruns = 0
    self._from_q = state.q.copy()
    self._enter(Mode.STAND_UP, f"STAND_UP (recovering from DAMP: {reason})")

  def _handle_events(self, state: RobotState, now: float) -> None:
    events, self._pending = self._pending, []
    for ev in events:
      if ev == "damp":
        self._damp("operator")
      elif ev == "shutdown":
        self._shutdown = True
        self._damp("shutdown")
      elif self.mode == Mode.DAMP:
        if ev == "stand_up":
          self._recover(state, now)
      elif ev == "stand_up" and self.mode == Mode.ZERO_TORQUE:
        self._from_q = state.q.copy()
        self._enter(Mode.STAND_UP, "STAND_UP")
      elif ev in ("next_clip", "prev_clip") and self.mode == Mode.STAND:
        step = 1 if ev == "next_clip" else -1
        self.clip_index = (self.clip_index + step) % len(self.clips)
        self.messages.append(f"clip -> {self.clip.name}")
      elif ev == "play" and self.mode == Mode.STAND:
        problem = self.safety.entry_problem(state, self.default_q)
        offset = np.abs(self.clip.policy.reference.joint_pos[0] - self.default_q).max()
        if problem is None and self.clip.entry == "default" and offset > self.safety.cfg.entry_max_first_frame_offset:
          problem = (
            f"clip starts {offset:.2f} rad from the stance; set entry: first_frame "
            "for this clip (gantry only)"
          )
        if problem:
          self.messages.append(f"play refused: {problem}")
        else:
          self._from_kp, self._from_kd = self.stand_kp.copy(), self.stand_kd.copy()
          self._enter(Mode.PRE_TRACK, f"PRE_TRACK {self.clip.name}")
      elif ev == "abort" and self.mode in (Mode.PRE_TRACK, Mode.TRACK):
        self._begin_post_track("aborted")

  def _begin_post_track(self, why: str) -> None:
    last = self._last_cmd
    self._from_q = last.q.copy() if last is not None else self.default_q.copy()
    self._from_kp = last.kp.copy() if last is not None else self.stand_kp.copy()
    self._from_kd = last.kd.copy() if last is not None else self.stand_kd.copy()
    self._enter(Mode.POST_TRACK, f"POST_TRACK ({why})")

  # -- one control tick ------------------------------------------------------
  def step(self, state: Optional[RobotState], now: float, events: Set[str] = frozenset()) -> Tuple[JointCommand, StepInfo]:
    for ev in events:
      self.request(ev)
    fault = self.safety.check_state(state, now, self.mode in POWERED)
    if fault:
      self._damp(fault)
    if state is not None:
      self._handle_events(state, now)
    else:
      self._pending = []
    cmd, info = self._command(state)
    if self.mode in POWERED and state is not None:
      fault = self.safety.check_command(cmd.q, state)
      if fault:
        self._damp(fault)
        cmd, info = self._command(state)
    self._last_cmd = cmd
    self._k += 1
    return cmd, info

  def _command(self, state: Optional[RobotState]) -> Tuple[JointCommand, StepInfo]:
    n = self.num_joints
    zeros = np.zeros(n)
    mode = self.mode
    info = StepInfo(mode=mode, clip=self.clip_index, frame=-1, action=None, obs=None)
    policy_kp = self.clip.policy.spec.kp
    policy_kd = self.clip.policy.spec.kd

    if mode == Mode.DAMP or state is None:
      return JointCommand(q=zeros, kp=zeros, kd=np.full(n, self.timing.damp_kd)), info

    if mode == Mode.ZERO_TORQUE:
      return JointCommand(q=zeros, kp=zeros, kd=zeros), info

    if mode == Mode.STAND_UP:
      a = min(1.0, (self._k + 1) / self._ticks(self.timing.stand_up_s))
      q = (1 - a) * self._from_q + a * self.default_q
      if a >= 1.0:
        self._enter_next(Mode.STAND, "STAND")
      return JointCommand(q=self.safety.clip_target(q), kp=self.stand_kp, kd=self.stand_kd), info

    if mode == Mode.STAND:
      return JointCommand(q=self.default_q, kp=self.stand_kp, kd=self.stand_kd), info

    if mode == Mode.PRE_TRACK:
      first = self.clip.entry == "first_frame"
      n_ticks = self._ticks(self.timing.first_frame_entry_s if first else self.timing.pre_track_s)
      a = smoothstep((self._k + 1) / n_ticks)
      kp = (1 - a) * self._from_kp + a * policy_kp
      kd = (1 - a) * self._from_kd + a * policy_kd
      target = self.clip.policy.reference.joint_pos[0] if first else self.default_q
      q = (1 - a) * self.default_q + a * target
      if self._k + 1 >= n_ticks:
        self._obs = ObsBuilder(self.clip.policy.spec, self.clip.policy.reference)
        self._obs.reset(state.imu_quat, start_frame=0)
        self._last_action = np.zeros(n)
        self._enter_next(Mode.TRACK, f"TRACK {self.clip.name} (yaw offset {np.degrees(self._obs.yaw_offset):.1f} deg)")
      return JointCommand(q=self.safety.clip_target(q), kp=kp, kd=kd), info

    if mode == Mode.TRACK:
      policy = self.clip.policy
      t = self._k
      if t >= policy.spec.num_frames - 1:
        self._begin_post_track("clip end")
        return self._command(state)
      obs = self._obs.build(t, state.imu_quat, state.gyro, state.q, state.dq, self._last_action)
      action = policy.act(obs, t)
      if not np.all(np.isfinite(action)):
        self._damp("non-finite policy action")
        return self._command(state)
      self._last_action = action
      q = self.safety.clip_target(policy.q_target(action))
      info.frame, info.action, info.obs = t, action, obs
      return JointCommand(q=q, kp=policy_kp, kd=policy_kd), info

    if mode == Mode.POST_TRACK:
      a = smoothstep((self._k + 1) / self._ticks(self.timing.post_track_s))
      q = (1 - a) * self._from_q + a * self.default_q
      kp = (1 - a) * self._from_kp + a * self.stand_kp
      kd = (1 - a) * self._from_kd + a * self.stand_kd
      if a >= 1.0:
        self._enter_next(Mode.STAND, "STAND")
      return JointCommand(q=self.safety.clip_target(q), kp=kp, kd=kd), info

    raise AssertionError(mode)

  def status(self) -> Dict[str, object]:
    return {"mode": self.mode.name, "clip": self.clip.name, "fault": self.fault}


@dataclass
class AutoTiming:
  start_delay_s: float = 3.0   # limp in ZERO_TORQUE before standing up (time to Ctrl+C)
  settle_s: float = 2.0        # in STAND before the clip starts
  play_timeout_s: float = 10.0 # keep retrying a refused play this long, then stay standing
  retry_s: float = 1.0         # between refused play attempts


class AutoRun:
  """Unattended run (run.sh): stand up, settle, play the current clip once, end standing.

  It only feeds the controller the same events the remote does, so the safety
  checks, entry checks and the remote (B abort, SELECT damp) all still apply.
  After the clip it leaves the robot in STAND until the operator damps.
  """

  def __init__(self, ctrl: Controller, timing: AutoTiming):
    self.ctrl = ctrl
    self.timing = timing
    self.stage = "wait"  # wait -> stand -> play -> playing -> done
    self._tick = 0       # calls to events() so far
    self._since = 0      # tick the current wait started
    ctrl.messages.append(f"auto: standing up in {timing.start_delay_s:.0f} s, then {ctrl.clip.name}")

  def _ticks(self, seconds: float) -> int:
    return max(1, int(round(seconds / self.ctrl.timing.dt)))

  def _go(self, stage: str, tick: int) -> None:
    self.stage = stage
    self._since = tick

  def _finish(self, message: str, tick: int) -> None:
    self._go("done", tick)
    self.ctrl.messages.append(f"auto: {message}")

  @property
  def done(self) -> bool:
    return self.stage == "done"

  def events(self) -> Set[str]:
    """Events for this tick, from the controller's mode after the previous one."""
    tick = self._tick
    self._tick += 1
    mode = self.ctrl.mode
    if self.stage != "done" and mode == Mode.DAMP:
      self._finish("stopped (damped)", tick)
    elapsed = tick - self._since
    if self.stage == "wait":
      if mode != Mode.ZERO_TORQUE:  # stood up from the remote already
        self._go("stand", tick)
      elif elapsed >= self._ticks(self.timing.start_delay_s):
        self._go("stand", tick)
        return {"stand_up"}
    elif self.stage == "stand":
      if mode != Mode.STAND:
        self._since = tick + 1  # settle time counts from the first STAND tick
      elif elapsed >= self._ticks(self.timing.settle_s):
        self._go("play", tick)
        return {"play"}
    elif self.stage == "play":
      if mode != Mode.STAND:
        self._go("playing", tick)
      elif elapsed >= self._ticks(self.timing.play_timeout_s):
        self._finish(f"play kept being refused for {self.timing.play_timeout_s:.0f} s; holding the stance", tick)
      elif elapsed % self._ticks(self.timing.retry_s) == 0:
        return {"play"}
    elif self.stage == "playing" and mode == Mode.STAND:
      self._finish("clip done, holding the stance (Ctrl+C or SELECT to damp)", tick)
    return set()
