"""Unit tests for the foot terms of the training reward (needs envs/sim; runs on the CPU).

  PYTHONPATH=src envs/sim/bin/python -m unittest discover -s tests -p test_reward.py
"""

from __future__ import annotations

import unittest

try:
  import torch
  from supermimic.utils.tracking_reward import foot_lift_shortfall, tracking_reward
except ModuleNotFoundError as error:  # the robot's environment has no torch
  raise unittest.SkipTest(f"needs envs/sim: {error}")

FEET, FLOOR = torch.tensor([1, 2]), torch.tensor([0.04, 0.04])


def bodies(left, right):
  """Pelvis and both ankles, the ankles this far above their height on the floor."""
  return torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.1, 0.04 + left], [0.0, -0.1, 0.04 + right]])


class FootLift(unittest.TestCase):
  def shortfall(self, robot, reference):
    return foot_lift_shortfall(bodies(*robot), bodies(*reference), FEET, FLOOR).tolist()

  def test_a_skipped_step_counts_as_much_as_a_skipped_kick(self):
    for height in (0.05, 0.5):
      left, right = self.shortfall((0, 0), (height, 0))
      self.assertAlmostEqual(left, 1.0, places=4)
      self.assertEqual(right, 0.0)

  def test_half_the_height_costs_a_quarter_and_more_height_nothing(self):
    self.assertAlmostEqual(self.shortfall((0.15, 0), (0.3, 0))[0], 0.25, places=4)
    self.assertEqual(self.shortfall((0.4, 0), (0.3, 0))[0], 0.0)

  def test_support_feet_are_left_alone(self):
    self.assertEqual(self.shortfall((-0.01, 0), (0.015, 0.0)), [0.0, 0.0])

  def test_only_the_weight_turns_it_on(self):
    def reward(weight):
      robot, reference = bodies(0, 0), bodies(0.3, 0)
      quat = torch.tensor([[1.0, 0, 0, 0]] * 3)
      still, rest = torch.zeros(3, 3), torch.zeros(2)
      state = torch.cat([robot[0], quat[0], torch.zeros(6)])
      return tracking_reward(state, robot, torch.eye(3).repeat(3, 1, 1), still, still, torch.zeros(4), rest, rest, reference, quat,
                             still, still, torch.tensor([[-1.0, 1.0]] * 2), 0.02, foot_ids=FEET, foot_floor_z=FLOOR, foot_lift_weight=weight)
    self.assertAlmostEqual(float(reward(0.0) - reward(2.0)), 0.02 * 2.0, places=5)


if __name__ == "__main__":
  unittest.main()
