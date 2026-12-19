"""Unit tests for deploy (no robot, no ONNX file needed).

  envs/deploy/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

from deploy import rotations as rot
from deploy.joint_map import G1_29_MOTOR_JOINTS, motor_indices
from deploy.observation import ObsBuilder
from deploy.policy import PolicySpec, Reference
from deploy.remote import ButtonEdges, parse_buttons, set_button
from deploy.robot_io import FakeG1Interface
from deploy.safety import SafetyConfig, SafetyMonitor
from deploy.state_machine import AutoRun, AutoTiming, Clip, Controller, Mode, Timing

J = 29
DEFAULT_Q = np.zeros(J)
DEFAULT_Q[[0, 6]] = -0.312
DEFAULT_Q[[3, 9]] = 0.669
DEFAULT_Q[[4, 10]] = -0.363


def make_spec(num_frames: int = 60) -> PolicySpec:
  spec = PolicySpec(
    joint_names=list(G1_29_MOTOR_JOINTS),
    kp=np.full(J, 30.0),
    kd=np.full(J, 2.0),
    default_q=DEFAULT_Q.copy(),
    action_scale=np.full(J, 0.4),
    anchor_body="pelvis",
    body_names=["pelvis"],
    history_length=10,
    term_widths=[3, 3, J, J, J],
    goal_num_frames=10,
    goal_frame_stride=5,
    control_dt=0.02,
    num_frames=num_frames,
    obs_dim=0,
    run_path="stub",
  )
  spec.obs_dim = 10 * spec.proprio_dim + 10 * (2 * J + 6)
  return spec


def make_reference(num_frames: int, start_q=DEFAULT_Q, seed: int = 0) -> Reference:
  rng = np.random.default_rng(seed)
  jp = start_q[None] + 0.05 * np.sin(np.linspace(0, 3, num_frames))[:, None] * rng.standard_normal(J)[None]
  jp[0] = start_q
  yaws = np.linspace(0.3, 0.6, num_frames)
  quat = np.stack([rot.from_yaw(a) for a in yaws])
  return Reference(joint_pos=jp, joint_vel=np.gradient(jp, 0.02, axis=0), anchor_quat=quat)


class StubPolicy:
  """Same interface as OnnxMotionPolicy; action = small deterministic function of obs."""

  def __init__(self, num_frames: int = 60, start_q=DEFAULT_Q, nan_at: int = -1):
    self.spec = make_spec(num_frames)
    self.reference = make_reference(num_frames, start_q)
    self.nan_at = nan_at
    self.calls = []

  def act(self, obs, t):
    assert obs.shape == (self.spec.obs_dim,)
    self.calls.append(t)
    if t == self.nan_at:
      return np.full(J, np.nan)
    return 0.1 * np.tanh(obs[930 : 930 + J] - DEFAULT_Q)

  def q_target(self, action):
    return self.spec.default_q + action * self.spec.action_scale


def make_controller(policy=None, entry="default"):
  policy = policy or StubPolicy()
  safety = SafetyMonitor(SafetyConfig(), np.full(J, -3.0), np.full(J, 3.0))
  clip = Clip(name="stub", policy=policy, entry=entry)
  ctrl = Controller([clip], np.full(J, 100.0), np.full(J, 3.0), safety, Timing())
  return ctrl, policy


def run(ctrl, io, ticks, events_at=None):
  events_at = events_at or {}
  infos = []
  for k in range(ticks):
    state = io.latest()
    cmd, info = ctrl.step(state, state.stamp, set(events_at.get(k, ())))
    io.send(cmd)
    infos.append(info)
  return infos


class StateMachineTest(unittest.TestCase):
  def test_full_cycle(self):
    ctrl, policy = make_controller()
    io = FakeG1Interface(J, q0=np.zeros(J), lag=0.3)
    infos = run(ctrl, io, 400, {1: ["stand_up"], 200: ["play"]})
    modes = [i.mode for i in infos]
    self.assertEqual(modes[0], Mode.ZERO_TORQUE)
    self.assertIn(Mode.STAND, modes)
    frames = [i.frame for i in infos if i.mode == Mode.TRACK]
    self.assertEqual(frames, list(range(policy.spec.num_frames - 1)))
    self.assertEqual(policy.calls, frames)
    first_track = modes.index(Mode.TRACK)
    np.testing.assert_allclose(io.sent[first_track].kp, policy.spec.kp)  # policy gains from tick 0
    np.testing.assert_allclose(io.sent[first_track - 1].kp, policy.spec.kp)  # ramp finished
    self.assertEqual(modes[-1], Mode.STAND)
    np.testing.assert_allclose(io.sent[-1].q, DEFAULT_Q)
    np.testing.assert_allclose(io.sent[-1].kp, 100.0)

  def test_abort_returns_to_stance(self):
    ctrl, _ = make_controller(StubPolicy(num_frames=500))
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    infos = run(ctrl, io, 400, {0: ["stand_up"], 150: ["play"], 200: ["abort"]})
    modes = [i.mode for i in infos]
    self.assertEqual(modes[200], Mode.POST_TRACK)
    self.assertEqual(modes[-1], Mode.STAND)

  def test_play_refused_when_pose_is_off(self):
    ctrl, _ = make_controller()
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    run(ctrl, io, 150, {0: ["stand_up"]})
    io.q = DEFAULT_Q + 0.5  # robot sagged far from the stance
    infos = run(ctrl, io, 5, {0: ["play"]})
    self.assertTrue(all(i.mode == Mode.STAND for i in infos))
    self.assertTrue(any("play refused" in m for m in ctrl.messages))

  def test_far_first_frame_needs_first_frame_entry(self):
    far = DEFAULT_Q + 0.4
    ctrl, _ = make_controller(StubPolicy(start_q=far), entry="default")
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    run(ctrl, io, 150, {0: ["stand_up"], 140: ["play"]})
    self.assertEqual(ctrl.mode, Mode.STAND)
    ctrl, policy = make_controller(StubPolicy(start_q=far), entry="first_frame")
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    infos = run(ctrl, io, 300, {0: ["stand_up"], 140: ["play"]})
    first_track = [i.mode for i in infos].index(Mode.TRACK)
    np.testing.assert_allclose(io.sent[first_track - 1].q, far, atol=1e-9)


def run_auto(ctrl, io, ticks, timing=None, events_at=None):
  auto = AutoRun(ctrl, timing or AutoTiming(start_delay_s=0.2, settle_s=1.0, play_timeout_s=2.0, retry_s=0.5))
  events_at = events_at or {}
  infos = []
  for k in range(ticks):
    state = io.latest()
    cmd, info = ctrl.step(state, state.stamp, auto.events() | set(events_at.get(k, ())))
    io.send(cmd)
    infos.append(info)
  return auto, infos


class AutoRunTest(unittest.TestCase):
  def test_stand_play_once_and_hold(self):
    ctrl, policy = make_controller()
    io = FakeG1Interface(J, q0=np.zeros(J), lag=0.3)
    auto, infos = run_auto(ctrl, io, 600)
    modes = [i.mode for i in infos]
    order = [m for k, m in enumerate(modes) if k == 0 or m != modes[k - 1]]
    self.assertEqual(order, [Mode.ZERO_TORQUE, Mode.STAND_UP, Mode.STAND, Mode.PRE_TRACK,
                             Mode.TRACK, Mode.POST_TRACK, Mode.STAND])
    self.assertEqual(modes.index(Mode.STAND_UP), 10)  # start_delay_s 0.2 s
    stand = modes.index(Mode.STAND)
    self.assertEqual(modes.index(Mode.PRE_TRACK) - stand, 50)  # settle_s 1.0 s
    self.assertEqual(policy.calls, list(range(policy.spec.num_frames - 1)))  # whole clip, once
    self.assertTrue(auto.done)
    np.testing.assert_allclose(io.sent[-1].q, DEFAULT_Q)
    self.assertTrue(any("clip done" in m for m in ctrl.messages))

  def test_refused_play_times_out_standing(self):
    far = DEFAULT_Q + 0.4  # first frame too far from the stance for entry: default
    ctrl, policy = make_controller(StubPolicy(start_q=far))
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    auto, infos = run_auto(ctrl, io, 400)
    self.assertNotIn(Mode.PRE_TRACK, [i.mode for i in infos])
    self.assertEqual(ctrl.mode, Mode.STAND)
    self.assertTrue(auto.done)
    self.assertEqual(sum("play refused" in m for m in ctrl.messages), 4)  # 0, 0.5, 1, 1.5 s; gives up at 2 s
    self.assertEqual(policy.calls, [])

  def test_abort_does_not_replay(self):
    ctrl, policy = make_controller(StubPolicy(num_frames=500))
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    auto, infos = run_auto(ctrl, io, 600, events_at={250: ["abort"]})
    self.assertEqual(ctrl.mode, Mode.STAND)
    self.assertTrue(auto.done)
    self.assertEqual([i.mode for i in infos].count(Mode.PRE_TRACK), 25)  # one entry only

  def test_damp_stops_the_sequence(self):
    ctrl, _ = make_controller()
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    auto, infos = run_auto(ctrl, io, 300, events_at={5: ["damp"]})
    self.assertEqual(ctrl.mode, Mode.DAMP)
    self.assertTrue(auto.done)
    self.assertNotIn(Mode.STAND_UP, [i.mode for i in infos])


class FaultTest(unittest.TestCase):
  def _standing(self):
    ctrl, policy = make_controller(StubPolicy(num_frames=500))
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    run(ctrl, io, 175, {0: ["stand_up"], 140: ["play"]})  # PRE_TRACK is 25 ticks
    self.assertEqual(ctrl.mode, Mode.TRACK)
    return ctrl, io

  def _assert_damped(self, ctrl, io):
    self.assertEqual(ctrl.mode, Mode.DAMP)
    np.testing.assert_allclose(io.sent[-1].kp, 0.0)
    run(ctrl, io, 3, {0: ["stand_up"], 1: ["play"]})
    self.assertEqual(ctrl.mode, Mode.DAMP)  # START right after a fault is refused (recover_min_damp_s)

  def test_nan_state(self):
    ctrl, io = self._standing()
    io.q[3] = np.nan
    run(ctrl, io, 1)
    self._assert_damped(ctrl, io)

  def test_tilt(self):
    ctrl, io = self._standing()
    io.quat = np.array([np.cos(0.5), np.sin(0.5), 0.0, 0.0])  # 57 deg roll
    run(ctrl, io, 1)
    self._assert_damped(ctrl, io)

  def test_stale_state(self):
    ctrl, io = self._standing()
    io.frozen = True
    state = io.latest()
    ctrl.step(state, state.stamp + 0.2)
    self.assertEqual(ctrl.mode, Mode.DAMP)

  def test_joint_out_of_range(self):
    ctrl, io = self._standing()
    io.q[0] = 3.5
    run(ctrl, io, 1)
    self._assert_damped(ctrl, io)

  def test_nan_action(self):
    ctrl, _ = make_controller(StubPolicy(num_frames=500, nan_at=3))
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    run(ctrl, io, 180, {0: ["stand_up"], 140: ["play"]})
    self._assert_damped(ctrl, io)

  def test_operator_damp_from_zero_torque(self):
    ctrl, _ = make_controller()
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    run(ctrl, io, 2, {0: ["damp"]})
    self.assertEqual(ctrl.mode, Mode.DAMP)


class RecoveryTest(unittest.TestCase):
  """START in DAMP stands the robot up again, only when it is safe to."""

  def _damped_standing(self):
    ctrl, policy = make_controller()
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    run(ctrl, io, 150, {0: ["stand_up"], 140: ["damp"]})
    self.assertEqual(ctrl.mode, Mode.DAMP)
    return ctrl, io, policy

  def test_start_recovers_then_clip_plays(self):
    ctrl, io, policy = self._damped_standing()
    io.q = DEFAULT_Q - 0.2  # sagged a little while damped
    first = len(io.sent)
    infos = run(ctrl, io, 400, {60: ["stand_up"], 250: ["play"]})
    modes = [i.mode for i in infos]
    self.assertEqual(modes[60], Mode.STAND_UP)
    np.testing.assert_allclose(io.sent[first + 60].q, DEFAULT_Q - 0.2 + (0.2 / 125), atol=1e-9)  # starts from the current pose
    self.assertIsNone(ctrl.fault)
    self.assertIn(Mode.TRACK, modes)
    self.assertEqual(policy.calls, list(range(policy.spec.num_frames - 1)))
    self.assertEqual(modes[-1], Mode.STAND)
    self.assertTrue(any("recovering from DAMP: operator" in m for m in ctrl.messages))

  def _assert_refused(self, ctrl, io, text, at=60):
    run(ctrl, io, at + 5, {at: ["stand_up"]})
    self.assertEqual(ctrl.mode, Mode.DAMP)
    self.assertTrue(any("stand_up refused" in m and text in m for m in ctrl.messages), ctrl.messages[-3:])
    np.testing.assert_allclose(io.sent[-1].kp, 0.0)

  def test_refused_too_soon(self):
    ctrl, io, _ = self._damped_standing()
    self._assert_refused(ctrl, io, "damped only", at=10)

  def test_refused_when_tilted(self):
    ctrl, io, _ = self._damped_standing()
    io.quat = np.array([np.cos(0.26), np.sin(0.26), 0.0, 0.0])  # 30 deg roll: under the 45 deg fault, over 20
    self._assert_refused(ctrl, io, "tilt 30 deg")

  def test_refused_when_state_stale(self):
    ctrl, io, _ = self._damped_standing()
    run(ctrl, io, 60)
    io.frozen = True
    state = io.latest()
    ctrl.step(state, state.stamp + 0.2, {"stand_up"})
    self.assertEqual(ctrl.mode, Mode.DAMP)
    self.assertTrue(any("stand_up refused: lowstate stale" in m for m in ctrl.messages))

  def test_shutdown_is_final(self):
    ctrl, io, _ = self._damped_standing()
    ctrl.request("shutdown")
    self._assert_refused(ctrl, io, "shutting down")


class ObservationTest(unittest.TestCase):
  def setUp(self):
    self.spec = make_spec(60)
    self.ref = make_reference(60)

  def _rollout(self, yaw_shift: float):
    b = ObsBuilder(self.spec, self.ref)
    rng = np.random.default_rng(1)
    shift = rot.from_yaw(yaw_shift)
    base = rot.normalize(np.array([0.99, 0.05, -0.03, 0.4]))
    b.reset(rot.mul(shift, base))
    out = []
    for t in range(12):
      tilt = rot.normalize(base + 0.01 * rng.standard_normal(4))
      quat = rot.mul(shift, tilt)
      out.append(b.build(t, quat, rng.standard_normal(3), DEFAULT_Q, np.zeros(J), np.zeros(J)))
    return np.array(out)

  def test_yaw_invariance(self):
    np.testing.assert_allclose(self._rollout(0.0), self._rollout(2.1), atol=1e-12)

  def test_layout(self):
    b = ObsBuilder(self.spec, self.ref)
    b.reset(np.array([1.0, 0, 0, 0]))
    frames = []
    for t in range(3):
      q = DEFAULT_Q + 0.01 * (t + 1)
      o = b.build(t, [1, 0, 0, 0], [0.1 * t, 0, 0], q, np.zeros(J), np.full(J, float(t)))
      frames.append(b.proprio([1, 0, 0, 0], [0.1 * t, 0, 0], q, np.zeros(J), np.full(J, float(t))))
    hist = o[:930]
    # term-major: projected_gravity block (10 x 3) first, oldest frame first
    np.testing.assert_allclose(hist[:3], [0, 0, -1])
    gyro = hist[30:60].reshape(10, 3)
    np.testing.assert_allclose(gyro[:8, 0], 0.0)  # padded with the first frame
    np.testing.assert_allclose(gyro[8:, 0], [0.1, 0.2])
    last_action = hist[60 + 2 * 290 :].reshape(10, J)
    np.testing.assert_allclose(last_action[-1], 2.0)
    goal = o[930 : 930 + 580].reshape(10, 2 * J)
    np.testing.assert_allclose(goal[1, :J], self.ref.joint_pos[2 + 5])
    anchor = o[930 + 580 :].reshape(10, 6)
    self.assertEqual(anchor.shape, (10, 6))

  def test_goal_clamped_at_clip_end(self):
    b = ObsBuilder(self.spec, self.ref)
    idx = b.goal_indices(55)
    self.assertEqual(list(idx), [55, 59, 59, 59, 59, 59, 59, 59, 59, 59])

  def test_rot6d_order(self):
    q = rot.normalize(np.array([0.9, 0.1, 0.2, 0.3]))
    m = rot.matrix(q)
    np.testing.assert_allclose(rot.rot6d(q), [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[2, 0], m[2, 1]])
    np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)


class MiscTest(unittest.TestCase):
  def test_motor_indices(self):
    names = list(G1_29_MOTOR_JOINTS)
    np.testing.assert_array_equal(motor_indices(names), np.arange(29))
    np.testing.assert_array_equal(motor_indices(names[::-1]), np.arange(29)[::-1])
    with self.assertRaises(ValueError):
      motor_indices(names[:-1])

  def test_buttons(self):
    data = bytearray(40)
    set_button(data, "A", True)
    set_button(data, "start", True)
    pressed = parse_buttons(bytes(data))
    self.assertTrue(pressed["A"] and pressed["start"] and not pressed["B"])
    edges = ButtonEdges()
    self.assertEqual(edges.update(bytes(data)), {"A", "start"})
    self.assertEqual(edges.update(bytes(data)), set())


if __name__ == "__main__":
  unittest.main()
