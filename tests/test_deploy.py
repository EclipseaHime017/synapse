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


def make_reference(num_frames: int, start_q=DEFAULT_Q, seed: int = 0, still: int = 0) -> Reference:
  """still > 0: the clip stands still in start_q for its first and last `still` frames, like a trained clip."""
  rng = np.random.default_rng(seed)
  jp = start_q[None] + 0.05 * np.sin(np.linspace(0, 3, num_frames))[:, None] * rng.standard_normal(J)[None]
  jp[0] = start_q
  if still:
    ramp = np.zeros(num_frames)
    ramp[still:-still] = np.sin(np.linspace(0, np.pi, num_frames - 2 * still)) ** 2
    jp = start_q[None] + 0.1 * ramp[:, None] * rng.standard_normal(J)[None]
  yaws = np.linspace(0.3, 0.6, num_frames)
  quat = np.stack([rot.from_yaw(a) for a in yaws])
  return Reference(joint_pos=jp, joint_vel=np.gradient(jp, 0.02, axis=0), anchor_quat=quat)


class StubPolicy:
  """Same interface as OnnxMotionPolicy; action = small deterministic function of obs."""

  def __init__(self, num_frames: int = 60, start_q=DEFAULT_Q, nan_at: int = -1, still: int = 0, seed: int = 0):
    self.spec = make_spec(num_frames)
    self.reference = make_reference(num_frames, start_q, seed=seed, still=still)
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
  """No stand policy: the PD-stance flow, whatever the clip."""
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


def order(infos):
  modes = [i.mode for i in infos]
  return [m for k, m in enumerate(modes) if k == 0 or m != modes[k - 1]]


def counting(policy, start=1):
  """Make the policy's actions tell ticks apart (the stub's are zero on a still stance)."""
  count, act = iter(range(start, 10**6)), policy.act
  policy.act = lambda obs, t: act(obs, t) + 1e-3 * next(count)


class StubStandPolicy:
  """Same interface as OnnxStandPolicy: proprio history in, action out; no reference, no clock."""

  kind = "stand"
  reference = None

  def __init__(self):
    spec = make_spec(1)
    spec.kp = np.full(J, 40.0)  # not the clips' 30: the gains switch at handover
    spec.goal_num_frames, spec.num_frames, spec.obs_dim = 0, 1, 930
    self.spec = spec
    self.inputs = []

  def act(self, obs, time_step=0):
    assert obs.shape == (930,), obs.shape
    self.inputs.append(obs.copy())
    return np.full(J, 1e-4 * len(self.inputs))  # tells ticks apart

  def q_target(self, action):
    return self.spec.default_q + action * self.spec.action_scale


def standing(clips, stand=None, pd_after_clip=False):
  """Controller with the stand policy, stood up and handed to it."""
  stand = stand or StubStandPolicy()
  safety = SafetyMonitor(SafetyConfig(), np.full(J, -3.0), np.full(J, 3.0))
  ctrl = Controller([Clip(name=f"c{i}", policy=p) for i, p in enumerate(clips)], np.full(J, 100.0), np.full(J, 3.0),
                    safety, Timing(), stander=Clip(name="stand/ppo", policy=stand), pd_after_clip=pd_after_clip)
  io = FakeG1Interface(J, q0=DEFAULT_Q)
  infos = run(ctrl, io, 210, {0: ["stand_up"]})
  return ctrl, io, stand, infos


def actions(obs):
  return obs[60 + 2 * 290 : 930].reshape(10, J)


class StandPolicyTest(unittest.TestCase):
  """The PPO stand policy (proprio history only) keeps the robot standing before, between and after clips."""

  def test_stand_dance_stand(self):
    a = StubPolicy(num_frames=200, still=60)
    ctrl, io, stand, infos = standing([a])
    self.assertEqual(order(infos), [Mode.STAND_UP, Mode.STAND, Mode.PRE_TRACK, Mode.BALANCE])
    modes = [i.mode for i in infos]
    self.assertEqual(modes.index(Mode.PRE_TRACK) - modes.index(Mode.STAND), 50)  # balance_delay_s 1.0
    held = [i for i in infos if i.mode == Mode.BALANCE]
    self.assertEqual(len(stand.inputs), len(held))
    self.assertTrue(all(i.frame == -1 and i.obs.shape == (930,) for i in held))  # proprio history only
    np.testing.assert_allclose(io.sent[-1].kp, stand.spec.kp)
    self.assertEqual(a.calls, [])
    first, last = ctrl.spans[0]
    self.assertTrue(55 <= first < 75 and 125 < last <= 145)  # still lead / tail of 60 frames, minus the blend
    before = ctrl._last_action.copy()
    counting(a, start=500)
    n0 = len(io.sent)
    infos = run(ctrl, io, 260, {0: ["play"]})
    self.assertEqual(order(infos), [Mode.TRACK, Mode.BALANCE])  # no PD in between
    self.assertEqual(a.calls, list(range(first, last)))
    k = [i.mode for i in infos].index(Mode.BALANCE)
    np.testing.assert_allclose(io.sent[n0].kp, a.spec.kp)  # each policy with its own gains
    np.testing.assert_allclose(io.sent[n0 + k - 1].kp, a.spec.kp)
    np.testing.assert_allclose(io.sent[n0 + k].kp, stand.spec.kp)
    np.testing.assert_allclose(actions(infos[0].obs)[-1], before)  # the dance goes on from the stand history
    self.assertTrue(np.all(np.diff(actions(infos[0].obs)[:, 0]) > 0))  # not one frame repeated as at a fresh start
    back = [i for i in infos if i.mode == Mode.BALANCE][0]
    self.assertGreater(actions(back.obs)[-1, 0], 0.4)  # ... and the stand policy goes on with the dance's
    np.testing.assert_allclose(io.sent[-1].kp, stand.spec.kp)
    self.assertTrue(any("c0 done, the stand policy holds the stance" in m for m in ctrl.messages))

  def test_pd_stance_after_the_clip_then_the_stand_policy(self):
    a = StubPolicy(num_frames=200, still=60)
    ctrl, io, stand, _ = standing([a], pd_after_clip=True)
    first, last = ctrl.spans[0]
    self.assertTrue(55 <= first < 75 and last == 199)  # starts from the stand policy, plays its still tail
    self.assertEqual((ctrl.still_start, ctrl.still_end), ([True], [False]))
    counting(a, start=500)
    n0 = len(io.sent)
    infos = run(ctrl, io, 300, {0: ["play"]})
    self.assertEqual(order(infos), [Mode.TRACK, Mode.POST_TRACK, Mode.STAND, Mode.PRE_TRACK, Mode.BALANCE])
    self.assertEqual(a.calls, list(range(first, last)))
    modes = [i.mode for i in infos]
    self.assertEqual(modes.count(Mode.POST_TRACK), 50)  # post_track_s 1.0
    self.assertEqual(modes.index(Mode.PRE_TRACK) - modes.index(Mode.STAND), 50)  # balance_delay_s 1.0
    np.testing.assert_allclose(io.sent[n0 + modes.index(Mode.STAND)].q, DEFAULT_Q)  # the PD stance
    back = [i for i in infos if i.mode == Mode.BALANCE][0]
    np.testing.assert_allclose(actions(back.obs), 0.0)  # the stand policy starts afresh, as after standing up
    np.testing.assert_allclose(io.sent[-1].kp, stand.spec.kp)

  def test_stands_with_nothing_loaded_and_picks_up_a_clip(self):
    ctrl, io, stand, _ = standing([])
    self.assertEqual(ctrl.mode, Mode.BALANCE)
    run(ctrl, io, 3, {0: ["play"]})
    self.assertTrue(any("no clip loaded" in m for m in ctrl.messages))
    a = StubPolicy(num_frames=120, still=40)
    ctrl.select(ctrl.add_clip(Clip(name="a", policy=a)))
    infos = run(ctrl, io, 140, {0: ["play"]})
    self.assertEqual(order(infos), [Mode.TRACK, Mode.BALANCE])
    self.assertEqual(a.calls, list(range(*ctrl.spans[0])))
    self.assertTrue(any("PD gains differ" in m for m in ctrl.messages))

  def test_long_stand_has_no_clock(self):
    ctrl, io, stand, _ = standing([])
    n = len(stand.inputs)
    infos = run(ctrl, io, 3000)  # one minute
    self.assertTrue(all(i.mode == Mode.BALANCE for i in infos))
    self.assertEqual(len(stand.inputs) - n, 3000)

  def test_waits_for_the_entry_checks(self):
    safety = SafetyMonitor(SafetyConfig(), np.full(J, -3.0), np.full(J, 3.0))
    ctrl = Controller([], np.full(J, 100.0), np.full(J, 3.0), safety, Timing(),
                      stander=Clip(name="stand/ppo", policy=StubStandPolicy()))
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    run(ctrl, io, 130, {0: ["stand_up"]})
    io.lag = 0.0  # the robot does not follow: still sagging
    io.q = DEFAULT_Q + 0.5
    infos = run(ctrl, io, 200)
    self.assertTrue(all(i.mode == Mode.STAND for i in infos))
    self.assertEqual(sum("balance waiting: pose error" in m for m in ctrl.messages), 2)  # every 2 s
    io.q = DEFAULT_Q.copy()
    io.lag = 0.2
    infos = run(ctrl, io, 40)
    self.assertIn(Mode.BALANCE, [i.mode for i in infos])

  def test_b_leaves_to_the_pd_stance_until_start(self):
    ctrl, io, _, _ = standing([StubPolicy(num_frames=200, still=60)])
    infos = run(ctrl, io, 300, {0: ["abort"]})
    self.assertEqual(order(infos), [Mode.POST_TRACK, Mode.STAND])
    infos = run(ctrl, io, 100, {0: ["stand_up"]})
    self.assertEqual(order(infos), [Mode.STAND, Mode.PRE_TRACK, Mode.BALANCE])

  def test_abort_in_the_clip_rebalances(self):
    ctrl, io, _, _ = standing([StubPolicy(num_frames=200, still=60)])
    infos = run(ctrl, io, 200, {0: ["play"], 50: ["abort"]})
    self.assertEqual(order(infos), [Mode.TRACK, Mode.POST_TRACK, Mode.STAND, Mode.PRE_TRACK, Mode.BALANCE])

  def test_picking_a_clip_keeps_the_stand_policy(self):
    a, b = StubPolicy(num_frames=200, still=60, seed=1), StubPolicy(num_frames=150, still=60, seed=2)
    moving = StubPolicy(num_frames=60)  # does not start still
    ctrl, io, stand, _ = standing([a, b, moving])
    n = len(stand.inputs)
    infos = run(ctrl, io, 5, {0: ["next_clip"]})
    self.assertEqual(ctrl.clip_index, 1)
    self.assertTrue(all(i.mode == Mode.BALANCE for i in infos))
    self.assertEqual((a.calls, b.calls, len(stand.inputs) - n), ([], [], 5))
    infos = run(ctrl, io, 200, {0: ["play"]})
    self.assertEqual(order(infos), [Mode.TRACK, Mode.BALANCE])
    self.assertEqual([i.frame for i in infos if i.mode == Mode.TRACK], list(range(*ctrl.spans[1])))
    run(ctrl, io, 3, {0: ["next_clip"]})
    self.assertEqual((ctrl.clip_index, ctrl.spans[2]), (2, (0, 59)))  # no still ends: played whole
    infos = run(ctrl, io, 3, {0: ["play"]})
    self.assertTrue(all(i.mode == Mode.BALANCE for i in infos))
    self.assertTrue(any("c2 does not start in the stance" in m for m in ctrl.messages))

  def test_clip_that_ends_moving_goes_back_through_pd(self):
    moving_end = StubPolicy(num_frames=200, still=60)
    moving_end.reference.joint_pos[-1] += 0.3  # ends away from the stance
    ctrl, io, _, _ = standing([moving_end])
    infos = run(ctrl, io, 400, {0: ["play"]})
    self.assertEqual(order(infos), [Mode.TRACK, Mode.POST_TRACK, Mode.STAND, Mode.PRE_TRACK, Mode.BALANCE])
    self.assertEqual(ctrl.spans[0][1], 199)

  def test_hot_motor_keeps_standing_but_starts_no_clip(self):
    a = StubPolicy(num_frames=120, still=40)
    ctrl, io, _, _ = standing([a])
    io.temp[3] = 72.0
    infos = run(ctrl, io, 50, {5: ["play"]})
    self.assertTrue(all(i.mode == Mode.BALANCE for i in infos))
    self.assertEqual(a.calls, [])
    warnings = [m for m in ctrl.messages if "temperature warning" in m]
    self.assertEqual(len(warnings), 1)  # once, not every tick
    self.assertTrue(any("play refused" in m and "72 C" in m for m in ctrl.messages))
    io.temp[3] = 77.5
    run(ctrl, io, 5)
    self.assertEqual(len([m for m in ctrl.messages if "temperature warning" in m]), 2)  # again 5 C higher
    io.temp[3] = 60.0
    infos = run(ctrl, io, 150, {0: ["play"]})
    self.assertEqual(order(infos), [Mode.TRACK, Mode.BALANCE])  # cooled down: plays again
    io.temp[3] = 86.0
    run(ctrl, io, 2)
    self.assertEqual(ctrl.mode, Mode.DAMP)

  def test_play_from_balance_needs_the_entry_checks(self):
    a = StubPolicy(num_frames=200, still=60)
    ctrl, io, _, _ = standing([a])
    io.quat = np.array([np.cos(0.1), np.sin(0.1), 0.0, 0.0])  # 11 deg roll: over the 8 deg entry check
    infos = run(ctrl, io, 5, {0: ["play"]})
    self.assertTrue(all(i.mode == Mode.BALANCE for i in infos))
    self.assertTrue(any("play refused: tilt" in m for m in ctrl.messages))
    self.assertEqual(a.calls, [])

  def test_b_stops_the_unattended_play(self):
    a = StubPolicy(num_frames=200, still=60)
    safety = SafetyMonitor(SafetyConfig(), np.full(J, -3.0), np.full(J, 3.0))
    ctrl = Controller([Clip(name="c", policy=a)], np.full(J, 100.0), np.full(J, 3.0), safety, Timing(),
                      stander=Clip(name="stand/ppo", policy=StubStandPolicy()))
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    auto, infos = run_auto(ctrl, io, 500, events_at={250: ["abort"]})  # B while settling in BALANCE
    self.assertNotIn(Mode.TRACK, [i.mode for i in infos])
    self.assertEqual((ctrl.mode, a.calls), (Mode.STAND, []))
    self.assertTrue(auto.done)

  def test_clip_with_another_history_goes_through_pd(self):
    a = StubPolicy(num_frames=200, still=60)
    a.spec.history_length = 3
    ctrl, io, _, _ = standing([a])
    self.assertEqual((ctrl.spans[0], ctrl.still_start, ctrl.still_end), ((0, 199), [False], [False]))
    self.assertTrue(any("proprio history or action scale differ" in m for m in ctrl.messages))

  def test_internal_error_damps(self):
    a = StubPolicy(num_frames=200, still=60)
    ctrl, io, _, _ = standing([a])
    ctrl._obs = None  # a bug: play from BALANCE has no observation builder
    infos = run(ctrl, io, 2, {0: ["play"]})
    self.assertEqual(ctrl.mode, Mode.DAMP)
    self.assertIn("internal error", ctrl.fault)
    np.testing.assert_allclose(io.sent[-1].kp, 0.0)

  def test_stand_policy_must_be_one(self):
    safety = SafetyMonitor(SafetyConfig(), np.full(J, -3.0), np.full(J, 3.0))
    with self.assertRaises(ValueError):
      Controller([], np.full(J, 100.0), np.full(J, 3.0), safety, Timing(),
                 stander=Clip(name="dance", policy=StubPolicy(num_frames=100, still=40)))

  def test_without_it_clips_play_whole_through_pd(self):
    ctrl, policy = make_controller(StubPolicy(num_frames=200, still=60))
    self.assertEqual((ctrl.spans[0], ctrl.still_start, ctrl.still_end), ((0, 199), [False], [False]))
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    infos = run(ctrl, io, 500, {0: ["stand_up"], 200: ["play"]})
    self.assertEqual(order(infos), [Mode.STAND_UP, Mode.STAND, Mode.PRE_TRACK, Mode.TRACK, Mode.POST_TRACK, Mode.STAND])
    self.assertEqual(policy.calls, list(range(199)))

  def test_auto_run(self):
    a = StubPolicy(num_frames=200, still=60)
    safety = SafetyMonitor(SafetyConfig(), np.full(J, -3.0), np.full(J, 3.0))
    stand = StubStandPolicy()
    ctrl = Controller([Clip(name="c", policy=a)], np.full(J, 100.0), np.full(J, 3.0), safety, Timing(),
                      stander=Clip(name="stand/ppo", policy=stand))
    io = FakeG1Interface(J, q0=np.zeros(J), lag=0.3)
    auto, infos = run_auto(ctrl, io, 700)
    self.assertEqual(order(infos), [Mode.ZERO_TORQUE, Mode.STAND_UP, Mode.STAND, Mode.PRE_TRACK, Mode.BALANCE,
                                    Mode.TRACK, Mode.BALANCE])
    modes = [i.mode for i in infos]
    self.assertEqual(modes.index(Mode.TRACK) - modes.index(Mode.BALANCE), 50)  # settle_s 1.0 in BALANCE
    self.assertEqual(a.calls, list(range(*ctrl.spans[0])))
    self.assertTrue(auto.done)
    self.assertTrue(any("the stand policy keeps the robot standing" in m for m in ctrl.messages))

  def test_auto_run_ends_with_the_stand_policy_after_the_pd_stance(self):
    a = StubPolicy(num_frames=200, still=60)
    safety = SafetyMonitor(SafetyConfig(), np.full(J, -3.0), np.full(J, 3.0))
    ctrl = Controller([Clip(name="c", policy=a)], np.full(J, 100.0), np.full(J, 3.0), safety, Timing(),
                      stander=Clip(name="stand/ppo", policy=StubStandPolicy()), pd_after_clip=True)
    io = FakeG1Interface(J, q0=np.zeros(J), lag=0.3)
    auto, infos = run_auto(ctrl, io, 900)
    self.assertEqual(order(infos), [Mode.ZERO_TORQUE, Mode.STAND_UP, Mode.STAND, Mode.PRE_TRACK, Mode.BALANCE,
                                    Mode.TRACK, Mode.POST_TRACK, Mode.STAND, Mode.PRE_TRACK, Mode.BALANCE])
    self.assertTrue(auto.done)
    self.assertTrue(any("clip done, the stand policy keeps the robot standing" in m for m in ctrl.messages))
    self.assertFalse(any("holding the PD stance" in m for m in ctrl.messages))

  def test_auto_run_gives_up_when_the_stand_policy_cannot_take_over(self):
    a = StubPolicy(num_frames=200, still=60)
    stand = StubStandPolicy()
    safety = SafetyMonitor(SafetyConfig(), np.full(J, -3.0), np.full(J, 3.0))
    ctrl = Controller([Clip(name="c", policy=a)], np.full(J, 100.0), np.full(J, 3.0), safety, Timing(),
                      stander=Clip(name="stand/ppo", policy=stand))
    io = FakeG1Interface(J, q0=DEFAULT_Q)
    io.quat = np.array([np.cos(0.1), np.sin(0.1), 0.0, 0.0])  # 11 deg roll: over the 8 deg entry check
    auto, infos = run_auto(ctrl, io, 400)
    self.assertEqual(ctrl.mode, Mode.STAND)
    self.assertTrue(auto.done)
    self.assertTrue(any("could not take the stance over" in m for m in ctrl.messages))
    self.assertEqual((a.calls, stand.inputs), ([], []))

  def test_stand_only_run_without_a_clip(self):
    stand = StubStandPolicy()
    safety = SafetyMonitor(SafetyConfig(), np.full(J, -3.0), np.full(J, 3.0))
    ctrl = Controller([], np.full(J, 100.0), np.full(J, 3.0), safety, Timing(), stander=Clip(name="stand/ppo", policy=stand))
    io = FakeG1Interface(J, q0=np.zeros(J), lag=0.3)
    auto, infos = run_auto(ctrl, io, 500)
    self.assertEqual(order(infos), [Mode.ZERO_TORQUE, Mode.STAND_UP, Mode.STAND, Mode.PRE_TRACK, Mode.BALANCE])
    self.assertTrue(auto.done)
    self.assertEqual(ctrl.mode, Mode.BALANCE)
    self.assertTrue(any("stand only: the stand policy keeps the robot standing" in m for m in ctrl.messages))
    self.assertGreater(len(stand.inputs), 100)


class RecorderTest(unittest.TestCase):
  def test_mixed_actor_inputs_are_saved(self):
    import json
    import tempfile

    from deploy.recorder import Recorder
    from deploy.robot_io import JointCommand
    from deploy.state_machine import StepInfo

    with tempfile.TemporaryDirectory() as out:
      for part_ticks in (100, 4):  # one log.npz; several parts written by the background thread
        rec = Recorder(os.path.join(out, str(part_ticks)), J, part_ticks=part_ticks)
        cmd = JointCommand(q=np.zeros(J), kp=np.zeros(J), kd=np.zeros(J))
        for k, width in enumerate([0, 930, 930, 1570, 1570, 930, 0, 930]):
          obs = np.ones(width) if width else None
          info = StepInfo(mode=Mode.BALANCE, clip=0, frame=-1, action=None, obs=obs)
          rec.append(0.02 * k, None, cmd, info, {"state_age": 0.0, "compute_s": 0.001, "lateness_s": 0.0})
        rec.save({"x": 1})
        files = sorted(f for f in os.listdir(rec.out_dir) if f.endswith(".npz"))
        rows = np.concatenate([np.load(os.path.join(rec.out_dir, f))["obs"][:, :930] for f in files])
        self.assertEqual(len(rows), 8)
        self.assertTrue(np.isnan(rows[0]).all() and (rows[1] == 1).all())
        with open(os.path.join(rec.out_dir, "session.json"), encoding="utf-8") as f:
          self.assertEqual(json.load(f)["x"], 1)


class MenuTest(unittest.TestCase):
  """Home menu keys -> commands for the control loop (no terminal needed)."""

  def setUp(self):
    from deploy.menu import MenuModel, PolicyEntry, Project, Status

    self.Status = Status
    projects = [Project("chika", "千花", [PolicyEntry("chika/part1-lift", "part1-lift", "", True, 41.6, "4/40"),
                                          PolicyEntry("chika/part2-lift", "part2-lift", "", False, 48.8, "2/40")]),
                Project("reze", "Reze", [PolicyEntry("reze/stable", "stable", "", True, 25.6, "")])]
    self.model = MenuModel(lambda: projects)

  def keys(self, keys, **status):
    st = self.Status(**status)
    out = []
    for k in keys:
      out += self.model.key(k, st)
    return out

  def test_pick_project_and_policy_loads_it(self):
    self.assertEqual(self.keys(["l", "enter", "down", "enter"], started=True, mode="BALANCE"), [("load", "chika/part2-lift")])
    self.assertEqual(self.model.screen, "home")

  def test_loaded_policy_is_selected_not_loaded_again(self):
    st = dict(started=True, mode="BALANCE", clips=["reze/stable", "chika/part1-lift"], seconds=[20.0, 38.0],
              stands=[(True, True)] * 2)
    self.assertEqual(self.keys(["l", "enter", "enter"], **st), [("select", 1)])

  def test_back_out_of_the_lists(self):
    self.assertEqual(self.keys(["l", "enter", "back", "back"], started=True, mode="BALANCE"), [])
    self.assertEqual(self.model.screen, "home")

  def test_actions(self):
    self.assertEqual(self.keys(["s", "a", "b", "d"], started=True, mode="BALANCE"),
                     [("event", "stand_up"), ("event", "play"), ("event", "abort"), ("event", "damp")])

  def test_quit_needs_confirmation(self):
    self.assertEqual(self.keys(["q", "n"], started=True, mode="BALANCE"), [])
    self.assertEqual(self.keys(["q", "y"], started=True, mode="BALANCE"), [("quit",)])

  def test_no_loading_while_dancing(self):
    out = self.keys(["l"], started=True, mode="TRACK")
    self.assertEqual(out[0][0], "note")
    self.assertEqual(self.model.screen, "home")

  def test_before_the_robot_loop_runs_only_loading(self):
    self.assertEqual(self.keys(["s", "a"], started=False)[0][0], "note")

  def test_screen_fits_the_terminal(self):
    from deploy.menu import width

    st = self.Status(started=True, mode="TRACK", clips=["chika/part1-lift"], seconds=[38.4], stands=[(True, True)],
                     frame=600, stand="reze/stable", tilt=1.5)
    lines = self.model.lines(st, [f"message {i}" for i in range(50)], 60, 20)
    self.assertLessEqual(len(lines), 20)
    self.assertIn("12.0 / 38.4 s", lines[0][0])
    self.assertIn("reze/stable", lines[1][0])
    self.assertIn("1.5°", lines[1][0])
    hot = self.model.lines(self.Status(started=True, mode="BALANCE", temp=72.0, temp_warn=True), [], 80, 20)
    self.assertIn("电机过热 72°C", hot[0][0])
    self.assertNotIn("[a] 开始跳", "".join(text for text, _ in hot))
    self.assertTrue(all(width(text) <= 60 for text, _ in lines))
    self.assertEqual(lines[-1][0], " message 49")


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

  def test_proprio_is_the_history_alone(self):
    """The stand policy's input is the motion input's first 930 values: one history serves both."""
    args = ([1, 0, 0, 0], [0.1, 0.0, 0.0], DEFAULT_Q + 0.01, np.zeros(J), np.full(J, 0.2))
    a = ObsBuilder(self.spec, self.ref)
    a.reset(np.array([1.0, 0, 0, 0]))
    b = ObsBuilder(self.spec, None)
    b.reset(np.array([1.0, 0, 0, 0]))
    np.testing.assert_allclose(a.build(5, *args)[:930], b.build_proprio(*args), atol=1e-12)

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

  def test_motion_control_check_goes_by_lowcmd_traffic(self):
    from deploy.robot_io import RELEASE_TRIES, check_motion_control
    said, released = [], []

    def check(counts, name="ai", mode="check"):
      counts = iter(counts)
      check_motion_control(lambda: next(counts), lambda: name, lambda: released.append(1), mode,
                           say=said.append, pause=lambda s: None)

    check([0])  # debug mode: the firmware still says 'ai', but nobody else sends rt/lowcmd
    self.assertIn("debug mode", said[-1])
    check([0], name="")
    with self.assertRaisesRegex(RuntimeError, "'ai'.*L2\\+R2"):
      check([480])
    with self.assertRaisesRegex(RuntimeError, "another program"):
      check([120], name="")
    check([480, 0], mode="release")
    self.assertEqual(len(released), 1)
    with self.assertRaisesRegex(RuntimeError, "ReleaseMode"):  # no endless loop when 'ai' never goes
      check([480] * (RELEASE_TRIES + 1), mode="release")
    self.assertEqual(len(released), 1 + RELEASE_TRIES)

  def test_fastest_reference_step(self):
    from deploy.policy import Reference, fastest_step
    q = np.zeros((50, 3))
    q[30:, 1] = 2.0  # an IK branch jump of 2 rad in one 20 ms step
    ref = Reference(joint_pos=q, joint_vel=np.zeros_like(q), anchor_quat=np.tile([1.0, 0, 0, 0], (50, 1)))
    self.assertEqual(fastest_step(ref, 0.02), (100.0, 1, 29))
    self.assertEqual(fastest_step(ref, 0.02, 0, 29)[0], 0.0)  # frames not played do not count

  def test_fake_runs_skip_the_stand_policy_unless_named(self):
    from types import SimpleNamespace

    from deploy.run import load_stander
    said, cfg = [], {"control": {"stand_policy": "stand"}}
    self.assertIsNone(load_stander(cfg, SimpleNamespace(stand_policy=None, fake=True), 1, said.append))
    self.assertIn("fake", said[0])
    with self.assertRaises(SystemExit):  # named: loaded even on the fake robot (and missing here)
      load_stander(cfg, SimpleNamespace(stand_policy="stand/no-such-policy", fake=True), 1, said.append)


if __name__ == "__main__":
  unittest.main()
