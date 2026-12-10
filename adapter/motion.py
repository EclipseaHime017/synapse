"""Heading-independent G1 motion at 50 Hz, world-space conversion and losses."""

from collections.abc import Callable
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F


FPS = 50
PREFIX_FRAMES = 10
# From training/official-g1-task-v1/data/pick-place-wave.npz, field joint_names.
G1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
FIELD_WIDTHS = (len(G1_JOINT_NAMES), 6, 1, 2, 1)
MOTION_DIM = sum(FIELD_WIDTHS)
VELOCITY_WEIGHT = 1 / FPS**2


class MotionFields(NamedTuple):
    joints: Tensor
    root_tilt6d: Tensor
    yaw_delta: Tensor
    local_vel_xy: Tensor
    root_height: Tensor


def pack_motion(
    joints: Tensor, root_tilt6d: Tensor, yaw_delta: Tensor, local_vel_xy: Tensor, root_height: Tensor
) -> Tensor:
    """Pack fields in order 29, 6, 1, 2, 1. Scalar fields retain their last axis."""
    fields = MotionFields(joints, root_tilt6d, yaw_delta, local_vel_xy, root_height)
    for name, value, width in zip(fields._fields, fields, FIELD_WIDTHS):
        if value.shape != (*joints.shape[:-1], width):
            raise ValueError(f"{name} must have shape {(*joints.shape[:-1], width)}, got {value.shape}")
    return torch.cat(fields, dim=-1)


def unpack_motion(motion: Tensor) -> MotionFields:
    if motion.ndim == 0 or motion.shape[-1] != MOTION_DIM:
        raise ValueError(f"motion must end in {MOTION_DIM} channels, got {motion.shape}")
    return MotionFields(*motion.split(FIELD_WIDTHS, dim=-1))


def orthonormalize_rot6d(rotation: Tensor) -> Tensor:
    """Return the first two columns of a right-handed rotation (column-major 6D)."""
    a, b = rotation.split(3, dim=-1)
    eps = 1e-6
    # Zero and parallel head outputs also need a well-defined orientation.
    a = torch.where(a.norm(dim=-1, keepdim=True) > eps, a, a.new_tensor([1., 0., 0.]))
    x = F.normalize(a, dim=-1)
    b = b - (b * x).sum(dim=-1, keepdim=True) * x
    basis = F.one_hot(x.abs().argmin(dim=-1), num_classes=3).to(x.dtype)
    fallback = basis - (basis * x).sum(dim=-1, keepdim=True) * x
    y = F.normalize(torch.where(b.norm(dim=-1, keepdim=True) > eps, b, fallback), dim=-1)
    return torch.cat((x, y), dim=-1)


class RootPose(NamedTuple):
    position: Tensor  # [..., 3], metres, world Z up
    rotation: Tensor  # [..., 3, 3], root to world, column-vector convention


class WorldTrajectory(NamedTuple):
    joints: Tensor          # [..., T, 29]
    root_position: Tensor   # [..., T, 3]
    root_rotation: Tensor   # [..., T, 3, 3]


def wrap_angle(angle: Tensor) -> Tensor:
    return torch.atan2(angle.sin(), angle.cos())


def _heading(rotation: Tensor, *, dtype: torch.dtype | None = None) -> Tensor:
    forward = rotation[..., :2, 0]
    # At vertical pitch use the projected lateral axis. Select before atan2 so
    # its unused branch never differentiates atan2(0, 0).
    lateral_heading = torch.stack((rotation[..., 1, 1], -rotation[..., 0, 1]), dim=-1)
    usable = forward.norm(dim=-1, keepdim=True) > 8 * torch.finfo(rotation.dtype).eps
    xy = torch.where(usable, forward, lateral_heading)
    if dtype is not None:
        xy = xy.to(dtype)
    return torch.atan2(xy[..., 1], xy[..., 0])


def _rotate_xy(xy: Tensor, yaw: Tensor) -> Tensor:
    c, s = yaw.cos(), yaw.sin()
    x, y = xy.unbind(dim=-1)
    return torch.stack((c * x - s * y, s * x + c * y), dim=-1)


def _yaw_rotation(yaw: Tensor) -> Tensor:
    c, s = yaw.cos(), yaw.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), dim=-1).unflatten(-1, (3, 3))


def _rotation_from_6d(rotation: Tensor) -> Tensor:
    x, y = orthonormalize_rot6d(rotation).split(3, dim=-1)
    return torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)


def _tilt6d(rotation: Tensor, heading: Tensor) -> Tensor:
    tilt = _yaw_rotation(-heading) @ rotation
    return tilt[..., :, :2].transpose(-1, -2).flatten(-2)


def yaw_free_rot6d(raw_rotation: Tensor) -> Tensor:
    """Project the regression head onto a yaw-free orientation."""
    rotation = _rotation_from_6d(raw_rotation)
    return _tilt6d(rotation, _heading(rotation))


def _check_pose(pose: RootPose, batch_shape: tuple[int, ...]) -> None:
    if pose.position.shape != (*batch_shape, 3) or pose.rotation.shape != (*batch_shape, 3, 3):
        raise ValueError("initial_pose must have one XYZ position and 3x3 rotation per trajectory")


def world_to_motion(
    joints: Tensor, root_position: Tensor, root_rotation: Tensor, initial_pose: RootPose | None = None
) -> Tensor:
    """Encode [...,T] world poses. An explicit anchor is the pose immediately before frame 0."""
    if joints.ndim < 2 or joints.shape[-2] == 0 or joints.shape[-1] != len(G1_JOINT_NAMES):
        raise ValueError("joints must have shape [...,T,29] with at least one frame")
    if root_position.shape != (*joints.shape[:-1], 3) or root_rotation.shape != (*joints.shape[:-1], 3, 3):
        raise ValueError("root positions and rotations must share the joint batch and time axes")
    if initial_pose is None:
        initial_pose = RootPose(root_position[..., 0, :], root_rotation[..., 0, :, :])
    _check_pose(initial_pose, joints.shape[:-2])
    # Form small increments before rounding to the storage dtype. Subtracting
    # two rounded absolute headings at every frame otherwise accumulates drift.
    yaw = _heading(root_rotation, dtype=torch.float64)
    prev_yaw = _heading(initial_pose.rotation, dtype=torch.float64).unsqueeze(-1)
    yaw_delta = wrap_angle(yaw.diff(dim=-1, prepend=prev_yaw)).unsqueeze(-1)
    xy = root_position[..., :2].double()
    displacements = xy.diff(dim=-2, prepend=initial_pose.position[..., None, :2].double())
    local_vel = _rotate_xy(displacements * FPS, -yaw)
    tilt = _tilt6d(root_rotation.double(), yaw).to(root_rotation.dtype)
    return pack_motion(joints, tilt, yaw_delta.to(root_rotation.dtype), local_vel.to(root_position.dtype),
                       root_position[..., 2:3])


def heading_and_world_velocity(fields: MotionFields, initial_yaw: Tensor) -> tuple[Tensor, Tensor]:
    """Integrate yaw first, then rotate each interval's velocity by its end-frame heading."""
    yaw = initial_yaw.unsqueeze(-1) + fields.yaw_delta.squeeze(-1).cumsum(dim=-1, dtype=initial_yaw.dtype)
    return yaw, _rotate_xy(fields.local_vel_xy, yaw)


def motion_to_world(motion: Tensor, initial_pose: RootPose) -> WorldTrajectory:
    """Reconstruct [...,T] absolute poses from the previous pose (or frame 0 for a zero first delta)."""
    if motion.ndim < 2:
        raise ValueError("motion must have a time axis")
    _check_pose(initial_pose, motion.shape[:-2])
    fields = unpack_motion(motion)
    yaw, velocity = heading_and_world_velocity(fields, _heading(initial_pose.rotation, dtype=torch.float64))
    xy = initial_pose.position[..., None, :2] + (velocity / FPS).cumsum(dim=-2)
    position = torch.cat((xy.to(motion.dtype), fields.root_height), dim=-1)
    rotation = _yaw_rotation(yaw) @ _rotation_from_6d(fields.root_tilt6d.double())
    return WorldTrajectory(fields.joints, position, rotation.to(motion.dtype))


class MotionLoss(NamedTuple):
    total: Tensor
    joints: Tensor
    root: Tensor
    velocity: Tensor
    foot: Tensor


FootPositions = Callable[[Tensor], Tensor]


def _pose_velocity(sequence: Tensor) -> Tensor:
    fields = unpack_motion(sequence)
    # Yaw increment and planar velocity are already rate-like outputs.
    pose = torch.cat((fields.joints, fields.root_tilt6d, fields.root_height), dim=-1)
    return pose.diff(dim=1) * FPS


def acceleration_smoothness(prediction: Tensor, action_prefix: Tensor) -> Tensor:
    """Mean squared predicted pose acceleration, including the two observed boundary poses."""
    history = action_prefix[..., -2:, :]
    sequence = torch.cat((history, prediction), dim=-2)
    if sequence.ndim == 2:
        sequence = sequence.unsqueeze(0)
    acceleration = _pose_velocity(sequence).diff(dim=1) * FPS
    return acceleration.square().mean()


def integrated_planar_track(motion: Tensor) -> tuple[Tensor, Tensor]:
    """Unwrapped heading and XY displacement in the window's initial heading frame."""
    fields = unpack_motion(motion)
    initial_heading = torch.zeros_like(fields.yaw_delta[..., 0, 0])
    heading, world_velocity = heading_and_world_velocity(fields, initial_heading)
    return heading, world_velocity.cumsum(dim=-2) / FPS


def motion_loss(
    prediction: Tensor,
    target: Tensor,
    action_prefix: Tensor,
    *,
    velocity_weight: float = VELOCITY_WEIGHT,
    acceleration_weight: float = 0.0,
    heading_weight: float = 0.0,
    displacement_weight: float = 0.0,
    foot_weight: float = 0.0,
    foot_contacts: Tensor | None = None,
    foot_positions: FootPositions | None = None,
) -> MotionLoss:
    """foot_positions maps [B,T+1,39] to differentiable world XYZ [B,T+1,2,3]."""
    if prediction.ndim == target.ndim == action_prefix.ndim == 2:
        prediction, target, action_prefix = (x.unsqueeze(0) for x in (prediction, target, action_prefix))
        if foot_contacts is not None:
            foot_contacts = foot_contacts.unsqueeze(0)
    if prediction.ndim != 3 or prediction.shape != target.shape:
        raise ValueError(f"prediction and target must have the same [B,T,{MOTION_DIM}] shape")
    batch, frames, channels = prediction.shape
    if min(batch, frames) < 1 or channels != MOTION_DIM:
        raise ValueError(f"prediction must contain at least one batch element and one {MOTION_DIM}-channel frame")
    if action_prefix.shape != (batch, PREFIX_FRAMES, MOTION_DIM):
        raise ValueError(f"action_prefix must have shape [{batch},{PREFIX_FRAMES},{MOTION_DIM}]")
    if min(velocity_weight, acceleration_weight, foot_weight, heading_weight, displacement_weight) < 0:
        raise ValueError("loss weights must be nonnegative")

    predicted, expected = unpack_motion(prediction), unpack_motion(target)
    joints = F.mse_loss(predicted.joints, expected.joints)
    root_error = torch.cat((predicted.root_tilt6d - expected.root_tilt6d,
                            wrap_angle(predicted.yaw_delta - expected.yaw_delta),
                            predicted.local_vel_xy - expected.local_vel_xy,
                            predicted.root_height - expected.root_height), dim=-1)
    root = root_error.square().mean()
    previous = action_prefix[:, -1:]
    pred_sequence = torch.cat((previous, prediction), dim=1)
    target_sequence = torch.cat((previous, target), dim=1)
    velocity = F.mse_loss(_pose_velocity(pred_sequence), _pose_velocity(target_sequence))

    foot = prediction.new_zeros(())
    if foot_weight > 0:
        if foot_positions is None or foot_contacts is None:
            raise ValueError("positive foot_weight requires foot_contacts and differentiable foot_positions")
        if foot_contacts.shape != (batch, frames, 2) or foot_contacts.dtype != torch.bool:
            raise ValueError("foot_contacts must be a bool [B,T,2] mask for intervals ending at t")
        xyz = foot_positions(pred_sequence)
        if xyz.shape != (batch, frames + 1, 2, 3):
            raise ValueError("foot_positions must return [B,T+1,2,3] world coordinates in metres")
        speed_squared = (xyz.diff(dim=1) * FPS).square().sum(dim=-1)
        foot = speed_squared.masked_fill(~foot_contacts, 0).sum() / foot_contacts.sum().clamp_min(1)
    total = joints + root + velocity_weight * velocity + foot_weight * foot
    if acceleration_weight:
        total = total + acceleration_weight * acceleration_smoothness(prediction, action_prefix)
    if heading_weight or displacement_weight:
        yp, xp = integrated_planar_track(prediction)
        yt, xt = integrated_planar_track(target)
        total = total + heading_weight * (yp-yt).square().mean()
        total = total + displacement_weight * (xp-xt).square().sum(dim=-1).mean()
    return MotionLoss(total, joints, root, velocity, foot)
