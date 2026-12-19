"""Policy joint order <-> Unitree G1 motor slots.

The motor table follows ``G1JointIndex`` in unitree_sdk2_python
``example/g1/low_level/g1_low_level_example.py`` (29-DoF, waist unlocked,
PR ankle mode). Mapping is done by name so a policy exported with a different
joint order still lands on the right motors.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

NUM_MOTOR_SLOTS = 35  # unitree_hg LowCmd_/LowState_ motor arrays

G1_29_MOTOR_JOINTS = (
  "left_hip_pitch_joint",  # 0
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",  # 5
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",  # 10
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",  # 15
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",  # 20
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",  # 25
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",  # 28
)


def motor_indices(joint_names: Sequence[str]) -> np.ndarray:
  """Motor slot for each policy joint, in policy order. Requires all 29 joints."""
  names = list(joint_names)
  unknown = [n for n in names if n not in G1_29_MOTOR_JOINTS]
  missing = [n for n in G1_29_MOTOR_JOINTS if n not in names]
  if unknown or missing or len(set(names)) != len(names):
    raise ValueError(
      "policy joints do not match the G1 29-DoF motor table: "
      f"unknown={unknown} missing={missing}"
    )
  return np.array([G1_29_MOTOR_JOINTS.index(n) for n in names], dtype=np.int64)


def per_joint(values: dict, joint_names: Sequence[str], groups: dict) -> np.ndarray:
  """Expand ``{group: value}`` (``groups`` maps group -> name substrings) to a per-joint array."""
  out = np.full(len(joint_names), np.nan)
  for group, value in values.items():
    keys = groups[group]
    for i, name in enumerate(joint_names):
      if any(k in name for k in keys):
        out[i] = value
  if np.isnan(out).any():
    unset = [n for n, v in zip(joint_names, out) if np.isnan(v)]
    raise ValueError(f"no value for joints {unset}")
  return out
