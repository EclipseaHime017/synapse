"""Gaussian-kernel tracking reward on world-frame bodies.

Mirrors ``mjlab.tasks.tracking.tracking_env_cfg.rewards``: each tracking term is
``weight * exp(-err_sq / std**2)``, plus the action-rate and joint-limit
penalties; body pos/ori targets are re-anchored
to the predicted root xy + yaw, matching
``MotionCommand.update_relative_body_poses``.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from supermimic.utils.helpers import rotation_error_magnitude, small_matmul


def stance_weight(
  target_pos: torch.Tensor, target_lin_vel: torch.Tensor, foot_ids: torch.Tensor, foot_floor_z: torch.Tensor
) -> torch.Tensor:
  """How much each reference foot is a support foot: low (within 2 cm of its lowest height in the clip, fading
  out over 2 cm more) and still (under 0.2 m/s, fading out by 0.4 m/s)."""
  height = target_pos[..., foot_ids, 2] - foot_floor_z
  speed = torch.linalg.norm(target_lin_vel[..., foot_ids, :], dim=-1)
  return ((0.04 - height) / 0.02).clamp(0, 1) * ((0.4 - speed) / 0.2).clamp(0, 1)


def foot_tilt_sq(pred_rot_mat: torch.Tensor, foot_ids: torch.Tensor) -> torch.Tensor:
  """2 (1 - cos tilt) of each foot: its sole normal against world up, about tilt^2 for small angles."""
  return 2.0 * (1.0 - pred_rot_mat[..., foot_ids, 2, 2])


def foot_lift_shortfall(
  pred_pos: torch.Tensor, target_pos: torch.Tensor, foot_ids: torch.Tensor, foot_floor_z: torch.Tensor
) -> torch.Tensor:
  """Squared share of the reference height that each lifted foot is missing: 0 at or above it, 1 for a foot left on
  the floor, whether the reference lifts it 5 cm or 50. Feet count as lifted where stance_weight's height fades out."""
  height = target_pos[..., foot_ids, 2] - foot_floor_z
  missing = (target_pos[..., foot_ids, 2] - pred_pos[..., foot_ids, 2]).clamp(min=0) / height.clamp(min=0.04)
  return ((height - 0.02) / 0.02).clamp(0, 1) * missing**2


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  pred_root_pos: torch.Tensor,
  pred_root_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Re-anchor target body poses to predicted root xy + yaw.

  Target bodies are expressed in a frame whose xy + yaw come from the
  predicted root and whose z + roll/pitch come from the target root.
  """
  anchor_pos = target_pos[..., 0:1, :]

  delta_pos = torch.cat([pred_root_pos[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(pred_root_quat, quat_inv(target_quat[..., 0, :])))
  ).unsqueeze(-3)

  rel_pos = target_pos - anchor_pos
  tgt_pos = (
    delta_pos.unsqueeze(-2) + small_matmul(delta_mat, rel_pos.unsqueeze(-1))[..., 0]
  )
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat


def tracking_reward(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  action_rate_weight: float = 0.1,
  foot_flat_weight: float = 0.0,
  foot_ids: torch.Tensor | None = None,
  foot_floor_z: torch.Tensor | None = None,
  foot_lift_weight: float = 0.0,
) -> torch.Tensor:
  """Gaussian-kernel reward matching the motion-tracking env.

  ``pred_*`` are the predicted bodies in the world frame and ``aux_state`` the
  predicted root pose the targets are re-anchored to.
  """
  tgt_pos, tgt_mat = _reanchor_targets(
    target_pos, target_quat, aux_state[..., :3], aux_state[..., 3:7]
  )

  terms: list[tuple[torch.Tensor, float, float]] = [
    (torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1), 0.5, 0.3),
    (
      rotation_error_magnitude(
        pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
      )
      ** 2,
      0.5,
      0.4,
    ),
    (torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1), 1.0, 0.3),
    ((rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1), 1.0, 0.4),
    (torch.sum((pred_lin_vel - target_lin_vel) ** 2, dim=-1).mean(-1), 1.0, 1.0),
    (torch.sum((pred_ang_vel - target_ang_vel) ** 2, dim=-1).mean(-1), 1.0, 3.14),
  ]
  reward = sum(w * torch.exp(-err / std**2) for err, w, std in terms)
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  penalty = action_rate_weight * action_rate + 2.0 * joint_limit
  if foot_flat_weight > 0.0:
    # A support foot of the reference should stay flat: rocking on its edge holds up in the
    # simulator but not on the real robot.
    stance = stance_weight(target_pos, target_lin_vel, foot_ids, foot_floor_z)
    penalty = penalty + foot_flat_weight * (stance * foot_tilt_sq(pred_rot_mat, foot_ids)).sum(-1)
  if foot_lift_weight > 0.0:
    # The position term averages over all bodies, so skipping a step or a leg lift costs almost nothing there.
    penalty = penalty + foot_lift_weight * foot_lift_shortfall(pred_pos, target_pos, foot_ids, foot_floor_z).sum(-1)
  return dt * (reward - penalty)
