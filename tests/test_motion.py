"""Unit tests for the motion preparation (no GPU, no model files).

  PYTHONPATH=src envs/sim/bin/python -m unittest discover -s tests -p test_motion.py
"""

from __future__ import annotations

import unittest

import numpy as np

try:
  from motion import clip_motion, extract_hands, plant_feet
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
    air = plant_feet.plan_steps(p, yaw, np.zeros(200, bool))
    (left,), (right,) = (plant_feet.runs(air[:, j]) for j in range(2))
    for (a, b), (first, last) in ((left, (40, 60)), (right, (80, 100))):
      self.assertTrue(first - 6 <= a <= first + 8 and last - 8 <= b <= last + 6, (a, b))

  def test_standing_sway_is_no_step(self):
    p, yaw = walk(200, ([], []))
    p[:, :, 0] += 0.01 * np.sin(np.arange(200) / 9)[:, None]
    self.assertFalse(plant_feet.plan_steps(p, yaw, np.zeros(200, bool)).any())

  def test_a_spin_becomes_alternating_steps(self):
    n = 200
    p, _ = walk(n, ([], []))
    yaw = np.repeat(np.radians(np.clip(np.arange(n) - 50, 0, 100) * 3.6)[:, None], 2, 1)  # 360 deg in 2 s
    air = plant_feet.plan_steps(p, yaw, np.zeros(n, bool))
    self.assertFalse(air.all(1).any())
    self.assertGreaterEqual(min(len(plant_feet.runs(air[:, j])) for j in range(2)), 2)
    for j in range(2):
      for a, b in plant_feet.runs(~air[:, j]):
        self.assertLess(np.degrees(np.ptp(yaw[a:b, j])), 100)

  def test_no_foot_is_lifted_in_a_squat(self):
    p, yaw = walk(200, ([(90, 110, 0.0, 0)], []))
    both = np.zeros(200, bool)
    both[60:140] = True
    self.assertFalse(plant_feet.plan_steps(p, yaw, both)[60:140].any())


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
