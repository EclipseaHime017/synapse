import math
import unittest

import torch

from .motion import (
    FIELD_WIDTHS, FPS, MOTION_DIM, PREFIX_FRAMES, RootPose,
    motion_loss, motion_to_world, pack_motion, unpack_motion, world_to_motion,
)


def euler_matrix(yaw, pitch, roll):
    """Independent reference: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    c, s = yaw.cos(), yaw.sin()
    cp, sp, cr, sr = pitch.cos(), pitch.sin(), roll.cos(), roll.sin()
    return torch.stack((
        c * cp, c * sp * sr - s * cr, c * sp * cr + s * sr,
        s * cp, s * sp * sr + c * cr, s * sp * cr - c * sr,
        -sp, cp * sr, cp * cr,
    ), dim=-1).unflatten(-1, (3, 3))


def turning_trajectories(dtype):
    # Frame -1 supplies a distinct anchor. Both 750-frame tracks cross the yaw branch cut repeatedly.
    t = torch.arange(-1, 750, dtype=dtype)
    yaw = torch.stack((2.9 + 0.044 * t, -2.3 - 0.038 * t)) + 0.3 * (0.08 * t).sin()
    pitch = torch.stack((0.38 * (0.07 * t).sin(), -0.45 * (0.04 * t).cos()))
    roll = torch.stack((0.26 * (0.045 * t).cos(), 0.35 * (0.055 * t).sin()))
    position = torch.stack((
        3 + 0.004 * t + 1.8 * yaw.cos(), -4 + 0.012 * t + 1.3 * yaw.sin(), 0.76 + 0.03 * pitch,
    ), dim=-1)
    joints = (pitch.unsqueeze(-1) + torch.arange(29, dtype=dtype) * 0.09).sin()
    return joints, position, euler_matrix(yaw, pitch, roll), yaw, pitch, roll


class TrajectoryTests(unittest.TestCase):
    def test_long_batched_roundtrip_and_layout(self):
        self.assertEqual(FIELD_WIDTHS, (29, 6, 1, 2, 1))
        for dtype, tolerance in ((torch.float64, 5e-14), (torch.float32, 1e-6)):
            with self.subTest(dtype=dtype):
                q, pos, rot, yaw, pitch, roll = turning_trajectories(dtype)
                anchor = RootPose(pos[:, 0], rot[:, 0])
                packed = world_to_motion(q[:, 1:], pos[:, 1:], rot[:, 1:], anchor)
                self.assertEqual(packed.shape, (2, 750, 39))
                fields = unpack_motion(packed)
                torch.testing.assert_close(fields.joints, q[:, 1:], rtol=0, atol=0)
                torch.testing.assert_close(fields.root_height, pos[:, 1:, 2:], rtol=0, atol=0)
                torch.testing.assert_close(fields.yaw_delta[..., 0], yaw.diff(), rtol=0, atol=tolerance)
                tilt = euler_matrix(torch.zeros_like(yaw), pitch, roll)[:, 1:]
                expected_tilt = torch.cat((tilt[..., 0], tilt[..., 1]), dim=-1)
                torch.testing.assert_close(fields.root_tilt6d, expected_tilt, rtol=0, atol=tolerance)
                recovered = motion_to_world(packed, anchor)
                torch.testing.assert_close(recovered.joints, q[:, 1:], rtol=0, atol=0)
                torch.testing.assert_close(recovered.root_position, pos[:, 1:], rtol=0, atol=tolerance)
                torch.testing.assert_close(recovered.root_rotation, rot[:, 1:], rtol=0, atol=tolerance)

    def test_motion_to_world_and_back_from_an_arbitrary_pose(self):
        t = torch.arange(121, dtype=torch.float64)
        tilt_matrix = euler_matrix(torch.zeros_like(t), 0.2 * t.cos(), 0.3 * t.sin())
        tilt = torch.cat((tilt_matrix[..., 0], tilt_matrix[..., 1]), dim=-1)
        dyaw = (0.09 + 0.1 * (0.04 * t).sin())[:, None]
        dyaw[50], dyaw[80] = 3.05, -3.10
        velocity = torch.stack((t.sin(), 0.7 + 0.4 * t.cos()), dim=-1)
        joints = (0.05 * t[:, None] + torch.arange(29, dtype=t.dtype)).sin()
        motion = pack_motion(joints, tilt, dyaw, velocity, 0.75 + 0.04 * t[:, None].cos())
        anchor = RootPose(t.new_tensor([2.6, -4.3, 0.74]), euler_matrix(*t.new_tensor([2.95, 0.3, -0.2])))
        world = motion_to_world(motion, anchor)
        encoded = world_to_motion(*world, initial_pose=anchor)
        torch.testing.assert_close(encoded, motion, rtol=0, atol=1e-13)

    def test_invariance_to_world_heading_and_horizontal_origin(self):
        q, pos, rot, *_ = turning_trajectories(torch.float64)
        offset = torch.tensor([1.23, -2.06], dtype=pos.dtype)
        zeros = torch.zeros_like(offset)
        frame = euler_matrix(offset, zeros, zeros)[:, None]
        rotated = (frame @ pos.unsqueeze(-1)).squeeze(-1) + pos.new_tensor([8., -3., 0.])
        reoriented = frame @ rot
        features = world_to_motion(q[:, 1:], pos[:, 1:], rot[:, 1:], RootPose(pos[:, 0], rot[:, 0]))
        changed = world_to_motion(q[:, 1:], rotated[:, 1:], reoriented[:, 1:],
                                  RootPose(rotated[:, 0], reoriented[:, 0]))
        torch.testing.assert_close(changed, features, rtol=0, atol=3e-13)

    def test_local_velocity_uses_current_heading_and_previous_pose(self):
        # 4 cm north in one 20 ms interval while turning to face north.
        yaw = torch.tensor([math.pi / 2], dtype=torch.float64)
        zeros = torch.zeros_like(yaw)
        pos = yaw.new_tensor([[8., 3.04, 0.79]])
        rot = euler_matrix(yaw, zeros, zeros)
        q = yaw.new_zeros(1, 29)
        anchor = RootPose(yaw.new_tensor([8., 3., 0.70]), torch.eye(3, dtype=yaw.dtype))
        packed = world_to_motion(q, pos, rot, anchor)
        f = unpack_motion(packed)
        torch.testing.assert_close(f.local_vel_xy, yaw.new_tensor([[2., 0.]]), rtol=0, atol=5e-15)
        torch.testing.assert_close(f.yaw_delta[..., 0], yaw)
        torch.testing.assert_close(motion_to_world(packed, anchor).root_position, pos)
        first = world_to_motion(q, pos, rot)
        self.assertEqual(first[0, 35:38].abs().max().item(), 0)
        recovered = motion_to_world(first, RootPose(pos[0], rot[0]))
        torch.testing.assert_close(recovered.root_position, pos)
        torch.testing.assert_close(recovered.root_rotation, rot)

    def test_encoding_a_cut_preserves_the_first_interval(self):
        q, pos, rot, *_ = turning_trajectories(torch.float64)
        q, pos, rot = q[0], pos[0], rot[0]
        full = world_to_motion(q, pos, rot)
        start = 317
        anchor = RootPose(pos[start - 1], rot[start - 1])
        cut = world_to_motion(q[start:], pos[start:], rot[start:], anchor)
        torch.testing.assert_close(cut, full[start:], rtol=0, atol=1e-14)
        recovered = motion_to_world(cut, anchor)
        torch.testing.assert_close(recovered.root_rotation, rot[start:], rtol=0, atol=1e-13)
        torch.testing.assert_close(recovered.root_position, pos[start:], rtol=0, atol=1e-13)

    def test_vertical_forward_axis_is_reconstructible(self):
        pitch = torch.tensor([0.2, math.pi / 2, -math.pi / 2, 0.4], dtype=torch.float64)
        yaw = pitch.new_tensor([-2.8, 1.6, -1.3, -2.9])
        roll = pitch.new_tensor([0.1, 0.3, -0.2, 0.4])
        rot = euler_matrix(yaw, pitch, roll)
        pos = torch.stack((roll, pitch, 0.8 + roll / FPS), dim=-1)
        q = pitch.new_zeros(4, 29)
        packed = world_to_motion(q, pos, rot)
        result = motion_to_world(packed, RootPose(pos[0], rot[0]))
        tolerance = 32 * torch.finfo(pitch.dtype).eps
        torch.testing.assert_close(result.root_rotation, rot, rtol=0, atol=tolerance)
        torch.testing.assert_close(result.root_position, pos, rtol=0, atol=tolerance)

    def test_root_loss_uses_shortest_yaw_difference(self):
        truth = torch.zeros(1, MOTION_DIM, dtype=torch.float64)
        pred = truth.clone()
        truth[:, 35], pred[:, 35] = math.pi - 0.01, -math.pi + 0.01
        losses = motion_loss(pred, truth, truth.expand(PREFIX_FRAMES, -1))
        self.assertAlmostEqual(losses.root.item(), 0.02**2 / 10, places=15)
        self.assertEqual(losses.velocity.item(), 0)


if __name__ == "__main__":
    unittest.main()
