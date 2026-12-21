"""Deploy-layer state machine: the robot stands between clips; a clip plays from that stance and back.

    ZERO_TORQUE -stand_up-> STAND_UP -> STAND -> PRE_TRACK -> BALANCE -play-> TRACK -> BALANCE
    with pd_after_clip, and for clips that do not end standing still:
                                                    BALANCE -play-> TRACK -> POST_TRACK -> STAND -> PRE_TRACK -> BALANCE
    without a stand policy, and for clips that do not start standing still:
                            STAND -play-> PRE_TRACK -> TRACK -> POST_TRACK -> STAND
    any state -fault / damp-> DAMP -stand_up-> STAND_UP   (only if SafetyMonitor.recover_problem
                                                          passes; never after shutdown)

* BALANCE runs the stand policy (PPO, ``src/train/stand.py``): proprio history
  in, action out, no reference and no clock, so it stands for as long as
  needed. Its input is the dance policies' proprio history, so ``play`` hands
  the running history and last action to the clip's policy and the clip's end
  hands them back: no PD step in between. A clip plays from the last frame of
  its still lead to the first frame of its still tail (``motion_span``).
  With ``pd_after_clip`` it plays to its last frame instead, and the stand
  policy takes over from the PD stance as after standing up: for clips whose
  end the robot has not caught up with (a squat it stands up from late).
* STAND holds ``default_joint_pos`` with stiffer stand gains (the policies'
  training gains are too soft for a pure-PD stance). It does not balance: it is
  the moment between standing up and the stand policy taking over (after
  ``balance_delay_s`` and the entry checks), the stance ``abort`` in BALANCE
  goes to, and the only stance without a stand policy. START in STAND hands it
  to the stand policy again.
* PRE_TRACK ramps the gains to the next policy's ONNX kp/kd (and, for clips with
  ``entry: first_frame``, the target to the clip's first frame) so its first
  tick sees the actuator it was trained with.
* TRACK runs the clip's policy at the control rate on its frames
  ``first..last``; then BALANCE takes over, or POST_TRACK blends back to the
  stance and stand gains. ``abort`` takes the POST_TRACK path early.

Pure logic: no I/O, time counted in control ticks.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np

from .observation import ObsBuilder
from .policy import OnnxMotionPolicy, OnnxStandPolicy, is_stand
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
  BALANCE = 7


POWERED = {Mode.STAND_UP, Mode.STAND, Mode.PRE_TRACK, Mode.TRACK, Mode.POST_TRACK, Mode.BALANCE}
STILL_JOINT_VEL = 0.05  # rad/s: a reference frame this slow counts as standing still
STATIC_JOINT = 1e-3     # rad: frames of a clip's still lead / tail differ from its first / last frame by less


@dataclass
class Timing:
  dt: float = 0.02
  stand_up_s: float = 2.5
  pre_track_s: float = 0.5
  first_frame_entry_s: float = 2.0
  post_track_s: float = 1.0
  damp_kd: float = 8.0
  balance_delay_s: float = 1.0  # PD stance this long after standing up before the stand policy takes it over


@dataclass
class Clip:
  name: str
  policy: Union[OnnxMotionPolicy, OnnxStandPolicy]
  entry: str = "default"  # "default" | "first_frame"


def still_frame(policy: OnnxMotionPolicy, frame: int, default_q: np.ndarray, tolerance: float) -> bool:
  """Reference ``frame`` is the default stance, standing still: the stand policy can take over there."""
  ref = policy.reference
  return bool(
    np.abs(ref.joint_pos[frame] - default_q).max() <= tolerance
    and np.abs(ref.joint_vel[frame]).max() <= STILL_JOINT_VEL
  )


def motion_span(policy: OnnxMotionPolicy, default_q: np.ndarray, tolerance: float) -> Tuple[int, int]:
  """(first, last) reference frames to play. Trained clips stand still in the default stance for ~1 s before
  and ~2 s after the motion (hold_in / hold_out of the stance buffer); standing is the stand policy's job,
  so play starts on the last frame of the still lead and ends on the first frame of the still tail. The
  blends between the stance and the motion stay: they are how the robot gets into and out of the dance.
  An end that does not stand still is played whole: (0, T - 1) for a clip without stance buffers."""
  ref = policy.reference
  jp, jv = ref.joint_pos, ref.joint_vel
  last_frame = len(jp) - 1
  first, last = 0, last_frame
  if still_frame(policy, 0, default_q, tolerance):
    moving = (np.abs(jp - jp[0]).max(axis=1) > STATIC_JOINT) | (np.abs(jv).max(axis=1) > STILL_JOINT_VEL)
    first = int(np.argmax(moving)) - 1 if moving.any() else last_frame
  if still_frame(policy, last_frame, default_q, tolerance):
    moving = (np.abs(jp - jp[-1]).max(axis=1) > STATIC_JOINT) | (np.abs(jv).max(axis=1) > STILL_JOINT_VEL)
    last = int(np.max(np.nonzero(moving)[0])) + 1 if moving.any() else 0
  return first, max(first, last)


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
    stander: Optional[Clip] = None,
    pd_after_clip: bool = False,
  ):
    """stander: the stand policy (OnnxStandPolicy) that keeps the robot standing before, between and after
    clips (BALANCE). Without it the robot stands in the PD stance (STAND), which does not balance.
    pd_after_clip: clips play to their last frame and end through POST_TRACK and the PD stance, which the stand
    policy takes over after balance_delay_s, instead of handing over to it at the first frame of their still tail."""
    if not clips and stander is None:
      raise ValueError("at least one clip or a stand policy is required")
    self.timing = timing
    base = (stander or clips[0]).policy.spec
    self.joint_names = list(base.joint_names)
    self.default_q = base.default_q.copy()
    self.clips: List[Clip] = []
    self.safety = safety
    self.messages: List[str] = []
    self.still_start: List[bool] = []  # the stand policy hands over to the clip's first frame
    self.still_end: List[bool] = []    # ... and takes over at its last frame
    self.spans: List[Tuple[int, int]] = []  # (first, last) frame played of each clip
    self.pd_after_clip = pd_after_clip
    if stander is not None:
      if not is_stand(stander.policy):
        raise ValueError(f"{stander.name} is not a stand policy (policy_stand.onnx)")
      self._check_clip(stander)
    self.stander = stander
    for c in clips:
      self.add_clip(c)
    self.num_joints = len(self.default_q)
    self.stand_kp = np.asarray(stand_kp, dtype=np.float64)
    self.stand_kd = np.asarray(stand_kd, dtype=np.float64)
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
    self._first = 0  # frame TRACK started on
    self._pre: Optional[Clip] = None  # the clip PRE_TRACK hands over to
    self._after_pre_track = Mode.TRACK
    self._pd_only = False  # B in BALANCE: stay in the PD stance until START
    self._wait_note = -1  # tick of the last "balance waiting" message
    self._temp_note = 0.0  # temperature of the last overheating warning

  def _check_clip(self, c: Clip) -> None:
    s = c.policy.spec
    if list(s.joint_names) != self.joint_names or not np.allclose(s.default_q, self.default_q):
      raise ValueError(f"clip {c.name} uses a different joint order or default pose")
    if abs(s.control_dt - self.timing.dt) > 1e-9:
      raise ValueError(f"clip {c.name} was trained at dt={s.control_dt}, controller runs {self.timing.dt}")
    if c.entry not in ("default", "first_frame"):
      raise ValueError(f"clip {c.name}: entry must be 'default' or 'first_frame'")

  def add_clip(self, clip: Clip) -> int:
    """Load another clip while running (the home menu); returns its index. Call from the control loop's thread."""
    self._check_clip(clip)
    if self.stander is not None and not (np.allclose(clip.policy.spec.kp, self.stander.policy.spec.kp, rtol=0.01)
                                         and np.allclose(clip.policy.spec.kd, self.stander.policy.spec.kd, rtol=0.01)):
      self.messages.append(f"clip {clip.name}: PD gains differ from the stand policy's; they switch at once at handover")
    tol = self.safety.cfg.entry_max_first_frame_offset
    hands_over = self.stander is not None and self._shares_history(clip)
    first, last = motion_span(clip.policy, self.default_q, tol) if hands_over else (0, clip.policy.spec.num_frames - 1)
    if self.pd_after_clip:
      last = clip.policy.spec.num_frames - 1  # its still tail too, then POST_TRACK
    self.clips.append(clip)
    self.spans.append((first, last))
    self.still_start.append(hands_over and still_frame(clip.policy, first, self.default_q, tol))
    self.still_end.append(hands_over and not self.pd_after_clip and still_frame(clip.policy, last, self.default_q, tol))
    return len(self.clips) - 1

  def _shares_history(self, clip: Clip) -> bool:
    """The stand policy and the clip's can hand the running history and last action to each other."""
    a, b = clip.policy.spec, self.stander.policy.spec
    if a.history_length == b.history_length and list(a.term_widths) == list(b.term_widths) \
        and np.allclose(a.action_scale, b.action_scale, atol=1e-3):
      return True
    self.messages.append(f"clip {clip.name}: proprio history or action scale differ from the stand policy's; "
                         "it starts and ends through the PD stance")
    return False

  @property
  def clip(self) -> Optional[Clip]:
    return self.clips[self.clip_index] if self.clips else None

  @property
  def pd_only(self) -> bool:
    """The operator left BALANCE with B: the PD stance until START."""
    return self._pd_only

  @property
  def busy(self) -> bool:
    """A clip, or a move into or out of one, is under way: no other clip may be picked."""
    return self.mode in (Mode.STAND_UP, Mode.PRE_TRACK, Mode.TRACK, Mode.POST_TRACK)

  def select(self, index: int) -> bool:
    """Make clip ``index`` the current one (the home menu; up/down step through them)."""
    if not 0 <= index < len(self.clips):
      raise IndexError(index)
    if index == self.clip_index:
      return True
    if self.busy:
      self.messages.append(f"clip {self.clips[index].name} not picked: wait until the robot stands")
      return False
    self.clip_index = index
    self.messages.append(f"clip -> {self.clip.name}")
    return True

  # -- requests (remote controller, Ctrl+C, the home menu) --------------------
  def request(self, event: str) -> None:
    self._pending.append(event)

  def _ticks(self, seconds: float) -> int:
    return max(1, int(round(seconds / self.timing.dt)))

  def _enter(self, mode: Mode, message: str = "") -> None:
    """Switch now: the current tick is the new mode's first tick."""
    self.mode = mode
    self._k = 0
    self._wait_note = -1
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
    self._pd_only = False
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
        self._pd_only = False
        self._enter(Mode.STAND_UP, "STAND_UP")
      elif ev == "stand_up" and self.mode == Mode.STAND and self._pd_only:
        self._pd_only = False
        self._enter(Mode.STAND, "STAND (the stand policy takes the stance over again)")
      elif ev in ("next_clip", "prev_clip") and self.mode in (Mode.STAND, Mode.BALANCE) and self.clips:
        self.select((self.clip_index + (1 if ev == "next_clip" else -1)) % len(self.clips))
      elif ev == "play" and not self.clips and self.mode in (Mode.STAND, Mode.BALANCE):
        self.messages.append("play refused: no clip loaded")
      elif ev == "play" and self.mode in (Mode.STAND, Mode.BALANCE) and self._too_hot(state):
        self.messages.append(f"play refused: {self._too_hot(state)}")
      elif ev == "play" and self.mode == Mode.BALANCE:
        self._play_from_balance(state)
      elif ev == "abort" and self.mode == Mode.BALANCE:
        self._pd_only = True
        self._begin_post_track("left BALANCE; START hands the stance to the stand policy again")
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
          self._begin_pre_track(self.clip, Mode.TRACK, f"PRE_TRACK {self.clip.name}")
      elif ev == "abort" and self.mode in (Mode.PRE_TRACK, Mode.TRACK):
        if self.mode == Mode.PRE_TRACK and self._after_pre_track == Mode.BALANCE:
          self._pd_only = True  # B while the stand policy was taking over: stay in the PD stance
        self._begin_post_track("aborted")
    if self.mode == Mode.STAND:
      self._maybe_balance(state)

  # -- BALANCE ---------------------------------------------------------------
  @property
  def balances_in_stand(self) -> bool:
    """STAND hands the stance to the stand policy by itself (once the entry checks pass)."""
    return self.stander is not None and not self._pd_only

  def _begin_pre_track(self, clip: Clip, after: Mode, message: str) -> None:
    self._from_kp, self._from_kd = self.stand_kp.copy(), self.stand_kd.copy()
    self._pre, self._after_pre_track = clip, after
    self._enter(Mode.PRE_TRACK, message)

  def _maybe_balance(self, state: RobotState) -> None:
    """In STAND: give the stance to the stand policy (via PRE_TRACK's gain ramp) when it is safe to."""
    if not self.balances_in_stand or self._k < self._ticks(self.timing.balance_delay_s):
      return
    problem = self.safety.entry_problem(state, self.default_q)
    if problem:
      if self._wait_note < 0 or self._k - self._wait_note >= self._ticks(2.0):
        self._wait_note = self._k
        self.messages.append(f"balance waiting: {problem}")
      return
    self._wait_note = -1
    self._begin_pre_track(self.stander, Mode.BALANCE,
                          f"PRE_TRACK {self.stander.name} (the stand policy takes the stance over)")

  def _play_from_balance(self, state: RobotState) -> None:
    """The clip's policy goes on from the stand policy's history and last action."""
    if not self.still_start[self.clip_index]:
      self.messages.append(f"play refused: {self.clip.name} does not start in the stance; B for the PD stance first")
      return
    problem = self.safety.entry_problem(state, self.default_q)
    if problem:
      self.messages.append(f"play refused: {problem}")
      return
    self._obs.use_reference(self.clip.policy.spec, self.clip.policy.reference)
    self._first = self.spans[self.clip_index][0]
    self._obs.reset(state.imu_quat, start_frame=self._first, keep_history=True)
    self._enter(Mode.TRACK, f"TRACK {self.clip.name} from frame {self._first} "
                f"(from BALANCE, yaw offset {np.degrees(self._obs.yaw_offset):.1f} deg)")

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
    try:
      fault = self.safety.check_state(state, now, self.mode in POWERED)
      if fault:
        self._damp(fault)
      if state is not None:
        self._watch_temperature(state)
        self._handle_events(state, now)
      else:
        self._pending = []
      cmd, info = self._command(state)
      if self.mode in POWERED and state is not None:
        fault = self.safety.check_command(cmd.q, state)
        if fault:
          self._damp(fault)
          cmd, info = self._command(state)
    except Exception as error:  # a bug must not leave the robot on its last command
      self._pending = []
      self._damp(f"internal error: {type(error).__name__}: {error}")
      cmd, info = self._command(None)
    self._last_cmd = cmd
    self._k += 1
    return cmd, info

  def _command(self, state: Optional[RobotState]) -> Tuple[JointCommand, StepInfo]:
    n = self.num_joints
    zeros = np.zeros(n)
    mode = self.mode
    info = StepInfo(mode=mode, clip=self.clip_index if self.clips else -1, frame=-1, action=None, obs=None)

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

    if mode == Mode.BALANCE:
      policy = self.stander.policy
      obs = self._obs.build_proprio(state.imu_quat, state.gyro, state.q, state.dq, self._last_action)
      action = policy.act(obs)
      if not np.all(np.isfinite(action)):
        self._damp("non-finite policy action")
        return self._command(state)
      self._last_action = action
      info.action, info.obs = action, obs
      return JointCommand(q=self.safety.clip_target(policy.q_target(action)), kp=policy.spec.kp, kd=policy.spec.kd), info

    if mode == Mode.PRE_TRACK:
      pre = self._pre
      first = self._after_pre_track == Mode.TRACK and pre.entry == "first_frame"
      n_ticks = self._ticks(self.timing.first_frame_entry_s if first else self.timing.pre_track_s)
      a = smoothstep((self._k + 1) / n_ticks)
      kp = (1 - a) * self._from_kp + a * pre.policy.spec.kp
      kd = (1 - a) * self._from_kd + a * pre.policy.spec.kd
      start = 0 if pre is self.stander else self.spans[self.clip_index][0]
      target = pre.policy.reference.joint_pos[start] if first else self.default_q
      q = (1 - a) * self.default_q + a * target
      if self._k + 1 >= n_ticks:
        self._obs = ObsBuilder(pre.policy.spec, pre.policy.reference)
        self._obs.reset(state.imu_quat, start_frame=start)
        self._last_action = np.zeros(n)
        if self._after_pre_track == Mode.BALANCE:
          self._enter_next(Mode.BALANCE, f"BALANCE {pre.name}: the stand policy holds the stance")
        else:
          self._first = start
          self._enter_next(Mode.TRACK, f"TRACK {pre.name} from frame {start} "
                           f"(yaw offset {np.degrees(self._obs.yaw_offset):.1f} deg)")
      return JointCommand(q=self.safety.clip_target(q), kp=kp, kd=kd), info

    if mode == Mode.TRACK:
      clip = self.clip
      policy = clip.policy
      t = self._first + self._k
      if t >= self.spans[self.clip_index][1]:
        if self.still_end[self.clip_index]:
          self._enter(Mode.BALANCE, f"BALANCE {self.stander.name}: {clip.name} done, the stand policy holds the stance")
        else:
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
      return JointCommand(q=q, kp=policy.spec.kp, kd=policy.spec.kd), info

    if mode == Mode.POST_TRACK:
      a = smoothstep((self._k + 1) / self._ticks(self.timing.post_track_s))
      q = (1 - a) * self._from_q + a * self.default_q
      kp = (1 - a) * self._from_kp + a * self.stand_kp
      kd = (1 - a) * self._from_kd + a * self.stand_kd
      if a >= 1.0:
        self._enter_next(Mode.STAND, "STAND")
      return JointCommand(q=self.safety.clip_target(q), kp=kp, kd=kd), info

    raise AssertionError(mode)

  def _too_hot(self, state: RobotState) -> Optional[str]:
    j, t = self.safety.hottest(state)
    if t < self.safety.cfg.warn_motor_temp_c:
      return None
    return f"{self.joint_names[j]} at {t:.0f} C (warning from {self.safety.cfg.warn_motor_temp_c:.0f} C); let the motors cool"

  def _watch_temperature(self, state: RobotState) -> None:
    """Warn once on crossing the warning temperature and again every 5 C on the way to the damping one."""
    j, t = self.safety.hottest(state)
    c = self.safety.cfg
    if t < c.warn_motor_temp_c - 3.0:
      self._temp_note = 0.0
    elif t >= c.warn_motor_temp_c and t >= self._temp_note + 5.0 and self.mode in POWERED:
      self._temp_note = t
      self.messages.append(f"motor temperature warning: {self.joint_names[j]} at {t:.0f} C, damps at "
                           f"{c.max_motor_temp_c:.0f} C; no new clip starts. Support the robot and let it cool")

  def status(self) -> Dict[str, object]:
    return {"mode": self.mode.name, "clip": self.clip.name if self.clip else None, "fault": self.fault,
            "stand_policy": self.stander.name if self.stander else None}


@dataclass
class AutoTiming:
  start_delay_s: float = 3.0   # limp in ZERO_TORQUE before standing up (time to Ctrl+C)
  settle_s: float = 2.0        # standing (BALANCE, or STAND without a stand policy) before the clip starts
  play_timeout_s: float = 10.0 # keep retrying a refused play this long, then stay standing
  retry_s: float = 1.0         # between refused play attempts


class AutoRun:
  """Unattended run (run.sh): stand up, settle, play the current clip once, end standing. Without a clip
  (test.sh stand) it only stands up and leaves the stance to the stand policy.

  It only feeds the controller the same events the remote does, so the safety
  checks, entry checks and the remote (B abort, SELECT damp) all still apply.
  Standing is BALANCE with a stand policy, else STAND; the settle time counts
  from the first tick of it. After the clip the robot stays standing until the
  operator damps.
  """

  def __init__(self, ctrl: Controller, timing: AutoTiming):
    self.ctrl = ctrl
    self.timing = timing
    self.stage = "wait"  # wait -> stand -> play -> playing -> done
    self._tick = 0       # calls to events() so far
    self._since = 0      # tick the current wait started
    self._stand_at = -1  # first STAND tick while waiting for BALANCE
    then = ctrl.clip.name if ctrl.clip is not None else "stand only, no clip"
    ctrl.messages.append(f"auto: standing up in {timing.start_delay_s:.0f} s, then {then}")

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

  def _standing(self) -> bool:
    mode = self.ctrl.mode
    return mode == Mode.BALANCE or (mode == Mode.STAND and self.ctrl.stander is None)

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
    elif self.stage in ("stand", "play") and self.ctrl.pd_only:
      self._finish("B: holding the PD stance, no clip (it does not balance: support the robot)", tick)
    elif self.stage == "stand" and self.ctrl.clip is None and self._standing():
      self._finish("stand only: " + ("the stand policy keeps the robot standing" if mode == Mode.BALANCE else
                                     "holding the PD stance (it does not balance: support the robot)")
                   + "; Ctrl+C or SELECT to damp", tick)
    elif self.stage == "stand":
      if not self._standing():
        self._since = tick + 1  # settle time counts from the first standing tick
        if mode == Mode.STAND:  # the stand policy has not taken the stance over yet
          self._stand_at = tick if self._stand_at < 0 else self._stand_at
          if tick - self._stand_at >= self._ticks(self.timing.play_timeout_s):
            self._finish(f"the stand policy could not take the stance over in {self.timing.play_timeout_s:.0f} s; "
                         "holding the PD stance (it does not balance: support the robot)", tick)
      elif elapsed >= self._ticks(self.timing.settle_s):
        self._go("play", tick)
        return {"play"}
    elif self.stage == "play":
      if mode not in (Mode.STAND, Mode.BALANCE):
        self._go("playing", tick)
        self._stand_at = -1
      elif elapsed >= self._ticks(self.timing.play_timeout_s):
        self._finish(f"play kept being refused for {self.timing.play_timeout_s:.0f} s; holding the stance", tick)
      elif elapsed % self._ticks(self.timing.retry_s) == 0:
        return {"play"}
    elif self.stage == "playing" and mode == Mode.BALANCE:
      self._finish("clip done, the stand policy keeps the robot standing (support it, then Ctrl+C or SELECT to damp)", tick)
    elif self.stage == "playing" and mode == Mode.STAND and self.ctrl.balances_in_stand:
      self._stand_at = tick if self._stand_at < 0 else self._stand_at  # the stand policy takes the stance over
      if tick - self._stand_at >= self._ticks(self.timing.play_timeout_s):
        self._finish(f"clip done; the stand policy could not take the stance over in {self.timing.play_timeout_s:.0f} s, "
                     "holding the PD stance (it does not balance: support the robot; Ctrl+C or SELECT to damp)", tick)
    elif self.stage == "playing" and mode == Mode.STAND:
      self._finish("clip done, holding the PD stance (it does not balance: support the robot; Ctrl+C or SELECT to damp)", tick)
    return set()
