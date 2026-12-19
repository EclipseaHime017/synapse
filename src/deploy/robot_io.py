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
    if publish:
      self._handle_motion_mode()
    self._crc = CRC()
    self._cmd = unitree_hg_msg_dds__LowCmd_()
    self._pub = None
    if publish:
      self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
      self._pub.Init()
    self._sub = ChannelSubscriber("rt/lowstate", LowState_)
    self._sub.Init(self._on_state, 10)
    if not publish:  # nothing of ours is on rt/lowcmd, so anything there is someone else
      self.foreign_cmd_count = 0
      self._cmd_sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
      self._cmd_sub.Init(self._on_foreign_cmd, 10)
    self._started = True

  def _on_foreign_cmd(self, msg) -> None:
    with self._lock:
      self.foreign_cmd_count += 1

  def _handle_motion_mode(self) -> None:
    """Built-in motion control must be off before low-level commands are sent."""
    if self.motion_mode == "skip":
      return
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

    msc = MotionSwitcherClient()
    msc.SetTimeout(5.0)
    msc.Init()
    try:
      status, result = msc.CheckMode()
    except Exception as exc:  # service unavailable, e.g. already in debug mode
      print(f"[io] MotionSwitcher CheckMode failed ({exc}); assuming debug mode", flush=True)
      return
    if status != 0:
      print(
        f"[io] MotionSwitcher CheckMode returned code {status}; cannot confirm built-in "
        "control is off - the robot must be in debug mode (L2+R2)",
        flush=True,
      )
      return
    active = (result or {}).get("name")
    if not active:
      return
    if self.motion_mode != "release":
      raise RuntimeError(
        f"built-in motion mode '{active}' is active. Put the robot on the gantry and "
        "enter debug mode (L2+R2), or set robot.motion_mode: release"
      )
    while active:
      print(f"[io] releasing built-in motion mode '{active}'", flush=True)
      msc.ReleaseMode()
      time.sleep(1.0)
      status, result = msc.CheckMode()
      active = (result or {}).get("name")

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
