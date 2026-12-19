"""Actor input for the motion ONNX, rebuilt from robot sensors.

Mirrors the training definitions term by term:

* proprio frame (``supermimic/tasks/env_cfgs.py::_sensor_actor_group``):
  ``[projected_gravity(3), base_ang_vel(3), q - default(J), dq(J), last_action(J)]``
  from the pelvis IMU quaternion and gyroscope;
* history: ``H`` frames oldest -> newest, sent TERM-MAJOR
  ``[term0_t0..tH-1, term1_t0..tH-1, ...]`` (inverse of
  ``representations.term_major_to_temporal``); on entry the window is filled
  with the first frame, as ``eval.rollout`` does;
* goal (``representations.motion_goal_window``): frames
  ``min(t + stride * k, T - 1)``, each ``[joint_pos(J), joint_vel(J)]``;
* anchor orientation (``representations.assemble_anchor_window``):
  ``rot6d(q_robot^-1 * q_ref[idx])``. The clip's world frame and the IMU's yaw
  zero are unrelated on the robot, so the reference is rotated about z once at
  entry so that the headings match at frame 0, as they do at a training reset.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import rotations as rot
from .policy import PolicySpec, Reference


class ObsBuilder:
  def __init__(self, spec: PolicySpec, reference: Reference):
    self.spec = spec
    self.ref = reference
    self.history: Optional[np.ndarray] = None  # (H, proprio_dim)
    self.yaw_offset = 0.0
    self._ref_quat_aligned: Optional[np.ndarray] = None

  # -- pieces ------------------------------------------------------------------
  def proprio(self, imu_quat, gyro, q, dq, last_action) -> np.ndarray:
    quat = rot.normalize(np.asarray(imu_quat, dtype=np.float64))
    return np.concatenate(
      [
        rot.projected_gravity(quat),
        np.asarray(gyro, dtype=np.float64),
        np.asarray(q, dtype=np.float64) - self.spec.default_q,
        np.asarray(dq, dtype=np.float64),
        np.asarray(last_action, dtype=np.float64),
      ]
    )

  def goal_indices(self, t: int) -> np.ndarray:
    offsets = np.arange(self.spec.goal_num_frames) * self.spec.goal_frame_stride
    return np.minimum(t + offsets, self.spec.num_frames - 1)

  def term_major(self) -> np.ndarray:
    assert self.history is not None
    parts, off = [], 0
    for w in self.spec.term_widths:
      parts.append(self.history[:, off : off + w].reshape(-1))
      off += w
    return np.concatenate(parts)

  # -- lifecycle ---------------------------------------------------------------
  def reset(self, imu_quat, start_frame: int = 0) -> None:
    """Call at TRACK entry: aligns the reference heading to the robot's."""
    quat = rot.normalize(np.asarray(imu_quat, dtype=np.float64))
    self.yaw_offset = float(rot.yaw(quat) - rot.yaw(self.ref.anchor_quat[start_frame]))
    self._ref_quat_aligned = rot.mul(rot.from_yaw(self.yaw_offset)[None], self.ref.anchor_quat)
    self.history = None

  def build(self, t: int, imu_quat, gyro, q, dq, last_action) -> np.ndarray:
    """Full actor input at reference frame ``t`` (call once per control tick)."""
    if self._ref_quat_aligned is None:
      raise RuntimeError("reset() must be called at TRACK entry")
    frame = self.proprio(imu_quat, gyro, q, dq, last_action)
    if self.history is None:
      self.history = np.repeat(frame[None], self.spec.history_length, axis=0)
    else:
      self.history = np.concatenate([self.history[1:], frame[None]], axis=0)
    idx = self.goal_indices(t)
    command = np.concatenate([self.ref.joint_pos[idx], self.ref.joint_vel[idx]], axis=-1)
    quat = rot.normalize(np.asarray(imu_quat, dtype=np.float64))
    rel = rot.mul(rot.conj(quat)[None], self._ref_quat_aligned[idx])
    return np.concatenate([self.term_major(), command.reshape(-1), rot.rot6d(rel).reshape(-1)])
