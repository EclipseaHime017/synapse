"""Unit tests for the motion preparation (no GPU, no model files).

  PYTHONPATH=src envs/sim/bin/python -m unittest discover -s tests -p test_motion.py
"""

from __future__ import annotations

import unittest

import numpy as np

try:
  from motion import clip_motion, extract_hands, plant_feet, retarget_g1
except ModuleNotFoundError as error:  # the robot's environment has no scipy and mujoco
  raise unittest.SkipTest(f"needs envs/sim: {error}")


def walk(n, places, width=0.12):
  """Feet that stand still except for steps: places = per foot [(first, last, x, yaw)], moved to in that span."""
  p, yaw = np.zeros((n, 2, 3)), np.zeros((n, 2))
  for j, steps in enumerate(places):
    p[:, j, 1] = width * (1 if j == 0 else -1)
    for a, b, x, turn in steps:
      u = np.clip((np.arange(n) - a) / (b - a), 0, 1)
      p[:, j, 0] += (x - p[a, j, 0]) * u
      yaw[:, j] += turn * u
      p[:, j, 2] += 0.06 * np.sin(np.pi * u) ** 2
  return p, yaw


class StepPlan(unittest.TestCase):
  def test_steps_are_found_where_the_feet_move(self):
    p, yaw = walk(200, ([(40, 60, 0.3, 0)], [(80, 100, 0.3, 0)]))
    air = plant_feet.plan_steps(p, yaw, np.zeros(200, bool), p[..., 2])
    (left,), (right,) = (plant_feet.runs(air[:, j]) for j in range(2))
    for (a, b), (first, last) in ((left, (40, 60)), (right, (80, 100))):
      self.assertTrue(first - 6 <= a <= first + 8 and last - 8 <= b <= last + 6, (a, b))

  def test_standing_sway_is_no_step(self):
    p, yaw = walk(200, ([], []))
    p[:, :, 0] += 0.01 * np.sin(np.arange(200) / 9)[:, None]
    self.assertFalse(plant_feet.plan_steps(p, yaw, np.zeros(200, bool), p[..., 2]).any())

  def test_a_spin_becomes_alternating_steps(self):
    n = 200
    p, _ = walk(n, ([], []))
    yaw = np.repeat(np.radians(np.clip(np.arange(n) - 50, 0, 100) * 3.6)[:, None], 2, 1)  # 360 deg in 2 s
    air = plant_feet.plan_steps(p, yaw, np.zeros(n, bool), p[..., 2])
    self.assertFalse(air.all(1).any())
    self.assertGreaterEqual(min(len(plant_feet.runs(air[:, j])) for j in range(2)), 2)
    for j in range(2):
      for a, b in plant_feet.runs(~air[:, j]):
        self.assertLess(np.degrees(np.ptp(yaw[a:b, j])), 100)

  def test_no_foot_is_lifted_in_a_squat(self):
    p, yaw = walk(200, ([(90, 110, 0.0, 0)], []))
    both = np.zeros(200, bool)
    both[60:140] = True
    self.assertFalse(plant_feet.plan_steps(p, yaw, both, p[..., 2])[60:140].any())

  def test_a_kick_is_in_the_air_from_its_first_lifted_frame(self):
    n = 200
    p, yaw = walk(n, ([], []))
    p[:, 1, 2] = 0.4 * np.sin(np.pi * np.clip((np.arange(n) - 80) / 50, 0, 1)) ** 2  # a knee lift in place
    u = np.clip((np.arange(n) - 82) / 14, 0, 1)  # while the standing foot slides and pivots
    p[:, 0, 0], yaw[:, 0] = 0.1 * u, np.radians(25) * u
    air = plant_feet.plan_steps(p, yaw, np.zeros(n, bool), p[..., 2])
    lifted = p[:, 1, 2] > plant_feet.LIFT_M
    self.assertTrue(air[lifted, 1].all())
    self.assertFalse(air[lifted, 0].any())

  def test_squat_feet_stand_where_they_are_in_the_squat(self):
    n = 200
    p, yaw = walk(n, ([], []))
    p[:, 0, 1] = np.interp(np.arange(n), [40, 60], [0.25, 0.12])  # the left foot comes in, then the squat
    squat = np.arange(n) >= 60
    left = np.tile([0.0, 1.0, 0.0], (n, 1))
    stances = plant_feet.places(p, yaw, np.zeros((n, 2), bool), np.zeros((n, 3)), left, squat)
    self.assertAlmostEqual(stances[0][0][2][1], 0.12, places=3)


class StanceBlend(unittest.TestCase):
  def setUp(self):
    from robot import g1_model
    self.legs = plant_feet.Legs()
    self.q_def = clip_motion.default_stance(list(g1_model.G1_JOINT_NAMES))
    self.legs.set(np.zeros(3), [1.0, 0, 0, 0], self.q_def)
    self.legs.fk()
    self.height = -self.legs.foot(0)[0][2]  # pelvis over the soles in the stance

  def end(self, drop):
    """A motion frame on both feet, 3 cm wider each side than the stance and `drop` m lower."""
    feet = [self.legs.foot(j) for j in range(2)]
    foot_p = np.array([[f[0][0], f[0][1] + (0.03 if j == 0 else -0.03), 0.0] for j, f in enumerate(feet)])
    return dict(pelvis_p=np.array([0.0, 0.0, self.height - drop]), pelvis_r=np.eye(3), q=self.q_def,
                foot_p=foot_p, foot_r=np.array([f[1] for f in feet]), v_pelvis=np.zeros(3), w_pelvis=np.zeros(3),
                v_q=np.zeros_like(self.q_def))

  def test_a_squat_is_left_on_both_feet_and_the_step_taken_standing(self):
    _, blend, contact, notes = plant_feet.blend_targets(self.legs, self.q_def, self.end(0.3), 0, 100, 0.06, 50.0)
    n_rise = round(0.3 / plant_feet.RISE_SPEED * 50)
    self.assertEqual(len(blend["q"]), 100 + round(plant_feet.RISE_PAUSE * 50) + n_rise)
    self.assertEqual(len(contact), len(blend["q"]))
    lifted = ~contact.all(1)
    self.assertTrue(lifted.any())
    self.assertLess(np.abs(blend["pelvis_p"][lifted, 2] - self.height).max(), 1e-6)
    self.assertTrue(contact[-n_rise:].all())
    self.assertTrue((np.diff(blend["pelvis_p"][-n_rise:, 2]) < 0).all())
    self.assertAlmostEqual(notes["rise_m"], 0.3)

  def test_a_standing_end_keeps_its_one_step_blend(self):
    _, blend, contact, notes = plant_feet.blend_targets(self.legs, self.q_def, self.end(0.02), 0, 100, 0.06, 50.0)
    self.assertEqual(len(blend["q"]), 100)
    self.assertNotIn("rise_m", notes)


class ArmFlip(unittest.TestCase):
  def test_a_branch_change_becomes_a_slower_swing(self):
    fps, n = 30.0, 120
    t = np.arange(n) / fps
    q = np.stack([0.5 * np.sin(t), 0.2 * t, 0.3 * np.ones(n), np.ones(n)], 1)  # pitch, roll, yaw, elbow
    q[60:, 0] -= np.pi  # the other IK branch: pitch and yaw by pi within one frame
    q[60:, 2] += np.pi
    lo, hi = np.full(4, -4.0), np.full(4, 4.0)
    out, flips = retarget_g1.slow_flips(q, fps, {"L": np.arange(4)}, lo, hi, 20.0, 10.0)
    self.assertEqual(len(flips), 1)
    self.assertLessEqual(np.abs(np.diff(out, axis=0)).max() * fps, 10.0 + 1e-9)
    a, b = (round(x * fps) for x in flips[0]["swing_s"])
    np.testing.assert_array_equal(out[:a], q[:a])  # untouched outside the swing
    np.testing.assert_array_equal(out[b + 1:], q[b + 1:])
    self.assertLess(b - a, 40)


class Turns(unittest.TestCase):
  def test_only_the_spin_is_slowed(self):
    n = 300
    yaw = np.radians(np.clip(np.arange(n) - 100, 0, 50) * 7.2)  # 360 deg/s for a second
    pos, q = np.zeros((n, 3)), np.zeros((n, 29))
    _, rot, _, clock = plant_feet.slow_turns(pos, plant_feet.rot_z(yaw), q, 50.0, 180.0)
    rate = np.abs(np.degrees(np.gradient(np.unwrap(plant_feet.heading(rot))))) * 50
    self.assertLess(rate.max(), 185)
    self.assertAlmostEqual(clock[50], 1.0, places=2)  # unchanged before the spin
    self.assertAlmostEqual(float(clock[-1]), (n - 1) / 50, delta=0.05)  # and nothing is lost
    self.assertGreater(len(clock), n + 40)


class HandPath(unittest.TestCase):
  def test_the_path_goes_on_after_a_long_gap(self):
    t = np.r_[np.arange(0, 40), np.arange(80, 120)]  # hidden for 40 frames, longer than max_skip
    n = len(t)
    path = extract_hands.best_path(t, np.repeat(np.eye(3)[None], n, 0), np.full(n, 0.1), np.zeros((n, 5, 2)), 120)
    self.assertTrue((path[:40] >= 0).all() and (path[80:] >= 0).all())
    self.assertTrue((path[40:80] < 0).all())


class Cut(unittest.TestCase):
  def test_source_time_and_contacts_follow_the_cut(self):
    z = {"source_time": np.arange(100) / 50, "foot_contact": np.zeros((100, 2), bool)}
    clip_motion.cut_tracks(z, 10, 20, before=5, after=3)
    self.assertEqual((len(z["source_time"]), z["foot_contact"].shape), (18, (18, 2)))
    self.assertAlmostEqual(float(z["source_time"][5]), 0.2, places=5)
    self.assertTrue(z["foot_contact"][:5].all() and not z["foot_contact"][5:15].any())


class Span(unittest.TestCase):
  def motion(self):
    n = 400
    z = {"joint_pos": np.zeros((n, 29)), "joint_vel": np.zeros((n, 29)), "body_names": np.array(["pelvis"]),
         "foot_contact": np.ones((n, 2), bool), "source_time": np.arange(n) / 50, "buffer_layout_frames": np.array([50, 50, 250, 25, 25])}
    z.update({k: np.zeros((n, 1, 4 if "quat" in k else 3)) for k in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")})
    z["body_lin_vel_w"][:, 0, 0] = 1.0
    return z

  def test_cut_moves_to_a_calm_moment_with_both_feet_down(self):
    z = self.motion()
    z["body_lin_vel_w"][205, 0, 0] = 0.0
    z["foot_contact"][205, 0] = False  # calmest, but on one foot
    z["body_lin_vel_w"][195, 0, 0] = 0.1
    self.assertEqual(plant_feet.take_span(z, 0, 4.0, 50.0), (100, 196))  # the stance before the dance is left out
    self.assertEqual({len(z[k]) for k in ("joint_pos", "foot_contact", "source_time")}, {96})

  def test_no_cut_without_both_feet_down(self):
    z = self.motion()
    z["foot_contact"][150:250, 1] = False
    with self.assertRaises(SystemExit):
      plant_feet.take_span(z, 0, 4.0, 50.0)


if __name__ == "__main__":
  unittest.main()
