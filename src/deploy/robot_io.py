"""Robot I/O: Unitree G1 low-level DDS (``rt/lowstate`` / ``rt/lowcmd``) and a fake.

Follows unitree_sdk2_python ``example/g1/low_level/g1_low_level_example.py``:
unitree_hg messages, PR ankle mode, ``mode_machine`` echoed from LowState, CRC
on every command. In the remote topology this runs on the PC that is cabled to
the robot's internal network; ``net`` is that PC's interface name.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .joint_map import NUM_MOTOR_SLOTS

MODE_PR = 0  # series pitch/roll ankle & waist control (matches training joints)
WATCH_S = 1.0  # s of rt/lowcmd watched before publishing; built-in motion control sends at hundreds of Hz
RELEASE_TRIES = 3  # MotionSwitcher ReleaseMode calls (robot.motion_mode: release) before giving up


def check_motion_control(count_foreign, mode_name, release, mode: str = "check", say=print, pause=time.sleep) -> None:
  """Raise RuntimeError unless nobody else commands the motors.

  Only rt/lowcmd traffic decides: G1 firmware keeps reporting its motion mode (e.g. 'ai') through
  MotionSwitcher CheckMode in debug mode too, so a mode name alone does not mean built-in control is on.
  count_foreign(): rt/lowcmd messages from others within WATCH_S; mode_name(): MotionSwitcher's mode
  name ('' if none or unknown); release(): MotionSwitcher ReleaseMode, used only with mode 'release'.
  """
  name = mode_name()
  for attempt in range(RELEASE_TRIES + 1):
    count = count_foreign()
    if count == 0:
      if name:
        say(f"MotionSwitcher reports mode '{name}', but nothing else sends rt/lowcmd: debug mode, going on")
      return
    who = f"built-in motion control (MotionSwitcher: '{name}')" if name else "another program"
    problem = f"{count} rt/lowcmd messages in {WATCH_S:g} s from someone else: {who} is commanding the motors"
    if mode != "release":
      raise RuntimeError(f"{problem}. Put the robot on the gantry and enter debug mode (L2+R2), "
                         "or set robot.motion_mode: release")
    if attempt == RELEASE_TRIES:
      raise RuntimeError(f"{problem}, still after {RELEASE_TRIES} ReleaseMode calls. Enter debug mode (L2+R2)")
    say(f"releasing built-in motion mode '{name}' (the robot goes limp)")
    release()
    pause(1.0)
    name = mode_name()


@dataclass
class RobotState:
  """One LowState sample, joints in POLICY order."""

  stamp: float  # time.monotonic() at reception
  tick: int
  imu_quat: np.ndarray  # (4,) wxyz, pelvis IMU
  gyro: np.ndarray  # (3,) rad/s, IMU frame
  acc: np.ndarray  # (3,)
  q: np.ndarray  # (J,)
  dq: np.ndarray  # (J,)
  tau: np.ndarray  # (J,) estimated
  temp: np.ndarray  # (J,) motor temperature, deg C
  mode_machine: int
  remote: bytes  # 40-byte wireless_remote


@dataclass
class JointCommand:
  """Per-joint PD command in POLICY order; ``enabled=False`` disables the motors."""

  q: np.ndarray
  kp: np.ndarray
  kd: np.ndarray
  dq: Optional[np.ndarray] = None
  tau: Optional[np.ndarray] = None
  enabled: bool = True


class G1Interface:
  def __init__(self, net: str, motor_idx: np.ndarray, domain_id: int = 0, motion_mode: str = "check"):
    self.net = net
    self.motor_idx = np.asarray(motor_idx)
    self.domain_id = domain_id
    self.motion_mode = motion_mode
    self.say = lambda text: print(f"[io] {text}", flush=True)  # run() puts its own (menu or terminal) here
    self._lock = threading.Lock()
    self._state: Optional[RobotState] = None
    self._mode_machine = 0
    self._started = False
    self.state_count = 0        # rt/lowstate messages received
    self.foreign_cmd_count = -1  # rt/lowcmd from other programs (listen-only; -1 = not watched)

  def start(self, publish: bool = True) -> None:
    from unitree_sdk2py.core.channel import (
      ChannelFactoryInitialize,
      ChannelPublisher,
      ChannelSubscriber,
    )
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    ChannelFactoryInitialize(self.domain_id, self.net)
    self._sub = ChannelSubscriber("rt/lowstate", LowState_)
    self._sub.Init(self._on_state, 10)
    # Before ours is up, anything on rt/lowcmd is someone else: watched all along when listening only,
    # and for WATCH_S before publishing.
    self.foreign_cmd_count = 0
    self._cmd_sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
    self._cmd_sub.Init(self._on_foreign_cmd, 10)
    if publish:
      try:
        self._handle_motion_mode()
      finally:
        with self._lock:
          self.foreign_cmd_count = -1  # from here on it would count our own commands
        try:
          self._cmd_sub.Close()
        except Exception as exc:  # a reader left open only costs a callback
          self.say(f"closing the rt/lowcmd watch failed ({exc})")
    self._crc = CRC()
    self._cmd = unitree_hg_msg_dds__LowCmd_()
    self._pub = None
    if publish:
      self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
      self._pub.Init()
    self._started = True

  def _on_foreign_cmd(self, msg) -> None:
    with self._lock:
      if self.foreign_cmd_count >= 0:
        self.foreign_cmd_count += 1

  def _handle_motion_mode(self) -> None:
    """Built-in motion control must be off before low-level commands are sent: see check_motion_control."""
    if self.motion_mode == "skip":
      return
    deadline = time.monotonic() + 5.0
    while self.state_count == 0:  # the robot is discovered once its lowstate flows
      if time.monotonic() > deadline:
        return  # run() reports the missing lowstate and stops before anything is sent
      time.sleep(0.01)
    time.sleep(0.2)  # its other topics are matched within milliseconds of that
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

    msc = MotionSwitcherClient()
    msc.SetTimeout(5.0)
    msc.Init()

    def mode_name() -> str:
      try:
        status, result = msc.CheckMode()
      except Exception as exc:  # service unavailable
        self.say(f"MotionSwitcher CheckMode failed ({exc})")
        return ""
      if status != 0:
        self.say(f"MotionSwitcher CheckMode returned code {status}")
        return ""
      return str((result or {}).get("name") or "")

    def count_foreign() -> int:
      with self._lock:
        self.foreign_cmd_count = 0
      time.sleep(WATCH_S)
      with self._lock:
        return self.foreign_cmd_count

    check_motion_control(count_foreign, mode_name, msc.ReleaseMode, self.motion_mode, say=self.say)

  def _on_state(self, msg) -> None:
    idx = self.motor_idx
    ms = msg.motor_state
    state = RobotState(
      stamp=time.monotonic(),
      tick=int(msg.tick),
      imu_quat=np.array(msg.imu_state.quaternion, dtype=np.float64),
      gyro=np.array(msg.imu_state.gyroscope, dtype=np.float64),
      acc=np.array(msg.imu_state.accelerometer, dtype=np.float64),
      q=np.array([ms[i].q for i in idx], dtype=np.float64),
      dq=np.array([ms[i].dq for i in idx], dtype=np.float64),
      tau=np.array([ms[i].tau_est for i in idx], dtype=np.float64),
      temp=np.array([max(ms[i].temperature) for i in idx], dtype=np.float64),
      mode_machine=int(msg.mode_machine),
      remote=bytes(msg.wireless_remote),
    )
    with self._lock:
      self._state = state
      self._mode_machine = state.mode_machine
      self.state_count += 1

  def latest(self) -> Optional[RobotState]:
    with self._lock:
      return self._state

  def send(self, cmd: JointCommand) -> None:
    if self._pub is None:
      return
    c = self._cmd
    c.mode_pr = MODE_PR
    with self._lock:
      c.mode_machine = self._mode_machine
    n = len(self.motor_idx)
    dq = np.zeros(n) if cmd.dq is None else cmd.dq
    tau = np.zeros(n) if cmd.tau is None else cmd.tau
    for slot in range(NUM_MOTOR_SLOTS):
      m = c.motor_cmd[slot]
      m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 0, 0.0, 0.0, 0.0, 0.0, 0.0
    for j, slot in enumerate(self.motor_idx):
      m = c.motor_cmd[int(slot)]
      m.mode = 1 if cmd.enabled else 0
      m.q = float(cmd.q[j])
      m.dq = float(dq[j])
      m.tau = float(tau[j])
      m.kp = float(cmd.kp[j])
      m.kd = float(cmd.kd[j])
    c.crc = self._crc.Crc(c)
    self._pub.Write(c)


class FakeG1Interface:
  """Desktop stand-in: joints follow PD targets with a first-order lag, IMU upright.

  Used by the unit tests and ``./run.sh --fake``; ``faults`` lets tests inject
  NaN, tilt or a stalled state stream.
  """

  def __init__(self, num_joints: int, q0: Optional[np.ndarray] = None, lag: float = 0.2, limits=None):
    self.q = np.zeros(num_joints) if q0 is None else np.array(q0, dtype=np.float64)
    self.limits = limits  # (low, high): hard stops, like the real joints
    self.dq = np.zeros(num_joints)
    self.quat = np.array([1.0, 0.0, 0.0, 0.0])
    self.lag = lag
    self.remote = bytearray(40)
    self.sent: List[JointCommand] = []
    self.frozen = False
    self.temp = np.full(num_joints, 40.0)
    self._tick = 0
    self._stamp = time.monotonic()

  def start(self, publish: bool = True) -> None:
    pass

  def latest(self) -> RobotState:
    if not self.frozen:
      self._tick += 1
      self._stamp = time.monotonic()
    n = len(self.q)
    return RobotState(
      stamp=self._stamp,
      tick=self._tick,
      imu_quat=self.quat.copy(),
      gyro=np.zeros(3),
      acc=np.array([0.0, 0.0, 9.81]),
      q=self.q.copy(),
      dq=self.dq.copy(),
      tau=np.zeros(n),
      temp=self.temp.copy(),
      mode_machine=0,
      remote=bytes(self.remote),
    )

  def send(self, cmd: JointCommand) -> None:
    self.sent.append(cmd)
    if cmd.enabled and np.any(cmd.kp > 0):
      new_q = self.q + self.lag * (cmd.q - self.q)
      if self.limits is not None:
        new_q = np.clip(new_q, self.limits[0], self.limits[1])
      self.dq = (new_q - self.q) / 0.02
      self.q = new_q
    else:
      self.dq = np.zeros_like(self.q)
