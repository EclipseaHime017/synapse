import math
import unittest
from dataclasses import replace

import torch
from torch import nn

from .data import ClipShape, MotionClip, synthetic_clip
from .model import MotionAdapter, TALKER_DIM, THINKER_DIM
from .motion import MOTION_DIM, PREFIX_FRAMES, unpack_motion
from .rollout import evaluate_tail, rollout, score_rollout


class RecordingPlanner(nn.Module):
    """Mark each plan differently so that committing an old lookahead is detectable."""
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, thinker, talker, prefix, *, num_frames, available_text, is_speaking=None):
        self.calls.append((thinker, talker, prefix.clone(), num_frames, available_text,
                           self.training, torch.is_grad_enabled()))
        labels = 1000 * len(self.calls) + torch.arange(num_frames, dtype=prefix.dtype)
        return labels[:, None].expand(*prefix.shape[:-2], num_frames, MOTION_DIM)


class WindowTests(unittest.TestCase):
    def test_random_windows_use_aligned_rows_and_true_history(self):
        frames, train_stop = 530, 340
        ids = torch.arange(frames)
        motion = ids.float()[:, None].expand(-1, MOTION_DIM)
        talker = (ids + 5000).float()[:, None].expand(-1, TALKER_DIM)
        thinker = torch.rand(8, THINKER_DIM)
        counts = (ids // 80).clamp_max(8)
        contacts = torch.stack((ids % 3 == 0, ids % 4 == 2), dim=-1)
        clip = MotionClip(thinker, talker, motion, counts, contacts)
        random = torch.Generator().manual_seed(7)
        lengths, starts = set(), set()
        for _ in range(48):
            window = clip.sample_window(train_stop, generator=random)
            length = len(window.target)
            start = int(window.target[0, 0])
            stop = start + length
            lengths.add(length)
            starts.add(start)
            self.assertTrue(100 <= length <= 200)
            self.assertTrue(PREFIX_FRAMES <= start and stop <= train_stop)
            self.assertIs(window.thinker_reply, thinker)
            torch.testing.assert_close(window.action_prefix, motion[start-10:start])
            torch.testing.assert_close(window.target, motion[start:stop])
            torch.testing.assert_close(window.talker_hidden, talker[start:stop])
            torch.testing.assert_close(window.available_text, counts[start:stop])
            torch.testing.assert_close(window.foot_contacts, contacts[start:stop])
        self.assertGreater(len(lengths), 1)
        self.assertGreater(len(starts), 1)
        only_fit = clip.sample_window(37, 27, 60, generator=random)
        torch.testing.assert_close(only_fit.target, motion[10:37])
        with self.assertRaises(ValueError):
            clip.sample_window(36, 27, 60)
        with self.assertRaises(ValueError):
            clip.window(9, 10)
        with self.assertRaises(ValueError):
            clip.window(frames - 2, 3)
        with self.assertRaises(ValueError):
            replace(clip, talker_hidden=talker[1:])


class RolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_only_committed_frames_become_history(self):
        for frames, horizon, commit, batched in ((113, 50, 15, True), (23, 11, 3, False),
                                                (7, 30, 15, False), (16, 4, 4, True)):
            with self.subTest(frames=frames, horizon=horizon, commit=commit, batched=batched):
                batch = (2,) if batched else ()
                model = RecordingPlanner().train()
                prefix = torch.randn(*batch, PREFIX_FRAMES, MOTION_DIM)
                text = torch.randn(*batch, 7, THINKER_DIM)
                timing = torch.randn(*batch, frames, TALKER_DIM)
                counts = torch.arange(frames).clamp_max(7).expand(*batch, frames)
                output = rollout(model, text, timing, prefix, chunk=horizon, commit=commit, available_text=counts)
                self.assertEqual(output.shape, (*batch, frames, MOTION_DIM))
                self.assertEqual(len(model.calls), math.ceil(frames / commit))
                self.assertTrue(model.training)
                for index, call in enumerate(model.calls):
                    start = index * commit
                    stop = min(start + horizon, frames)
                    real_text, real_timing, history, length, active, training, gradients = call
                    self.assertIs(real_text, text)
                    self.assertFalse(training)
                    self.assertFalse(gradients)
                    self.assertEqual(length, stop - start)
                    torch.testing.assert_close(real_timing, timing[..., start:stop, :])
                    torch.testing.assert_close(active, counts[..., start:stop])
                    executed = torch.cat((prefix, output[..., :start, :]), dim=-2)
                    torch.testing.assert_close(history, executed[..., -10:, :])
                    step = output[..., start:start+commit, :]
                    labels = 1000 * (index + 1) + torch.arange(step.shape[-2], dtype=step.dtype)
                    torch.testing.assert_close(step, labels[:, None].expand_as(step))

    def test_empty_rollout_missing_modality_and_invalid_parameters(self):
        model = RecordingPlanner().eval()
        prefix = torch.zeros(PREFIX_FRAMES, MOTION_DIM)
        timing = torch.zeros(12, TALKER_DIM)
        self.assertEqual(rollout(model, None, timing[:0], prefix).shape, (0, MOTION_DIM))
        self.assertEqual(len(model.calls), 0)
        output = rollout(model, None, None, prefix, num_frames=17)
        self.assertEqual(output.shape, (17, MOTION_DIM))
        self.assertEqual([call[3] for call in model.calls], [17, 2])
        self.assertFalse(model.training)
        for horizon, commit in ((0, 0), (8, 0), (8, 9)):
            with self.assertRaises(ValueError):
                rollout(model, None, timing, prefix, chunk=horizon, commit=commit)
        with self.assertRaises(ValueError):
            rollout(model, None, timing, prefix, num_frames=11)
        with self.assertRaises(ValueError):
            rollout(model, None, None, prefix)

    def test_tail_truth_only_affects_scoring(self):
        torch.manual_seed(3)
        clip = synthetic_clip(ClipShape(1, 5, 90), seed=11)
        model = MotionAdapter(width=32, layers=1)
        tail = evaluate_tail(model, clip, tail_frames=31, chunk=11, commit=3)
        self.assertEqual(tail.start, 59)
        self.assertEqual(tail.metrics.seams_per_clip, 10)
        manual = rollout(model, clip.thinker_reply, clip.talker_hidden[:, 59:], clip.motion[:, 49:59],
                         chunk=11, commit=3)
        torch.testing.assert_close(tail.prediction, manual, rtol=0, atol=0)
        changed = clip.motion.clone()
        truth = unpack_motion(changed[:, 59:])
        truth.joints.add_(5)
        truth.local_vel_xy.add_(3)
        other = evaluate_tail(model, replace(clip, motion=changed), tail_frames=31, chunk=11, commit=3)
        torch.testing.assert_close(tail.prediction, other.prediction, rtol=0, atol=0)
        self.assertGreater(other.metrics.joint_rmse_rad, tail.metrics.joint_rmse_rad)
        self.assertGreater(other.metrics.root_world_velocity_rmse_m_s, tail.metrics.root_world_velocity_rmse_m_s)
        self.assertEqual(clip.tail_start(750), PREFIX_FRAMES)

    def test_metrics_compare_world_velocity_and_true_seam_changes(self):
        truth = torch.zeros(8, MOTION_DIM, dtype=torch.float64)
        fields = unpack_motion(truth)
        fields.joints.copy_(0.01 * torch.arange(8, dtype=truth.dtype)[:, None])
        fields.local_vel_xy[:, 0] = 1
        prediction = truth.clone()
        out = unpack_motion(prediction)
        out.joints[3:6] += 0.2
        out.joints[6:] += 0.1
        out.yaw_delta[0] = math.pi / 2
        scores = score_rollout(prediction, truth, commit=3)
        self.assertAlmostEqual(scores.joint_rmse_rad, math.sqrt((3 * 0.2**2 + 2 * 0.1**2) / 8))
        self.assertAlmostEqual(scores.root_world_velocity_rmse_m_s, math.sqrt(2))
        self.assertEqual(scores.root_local_velocity_rmse_m_s, 0)
        self.assertEqual(scores.seams_per_clip, 2)
        self.assertAlmostEqual(scores.seam_jump_rms_rad, math.sqrt((0.21**2 + 0.09**2) / 2))
        self.assertAlmostEqual(scores.seam_truth_rms_rad, 0.01)
        self.assertAlmostEqual(scores.seam_jump_error_rmse_rad, math.sqrt((0.2**2 + 0.1**2) / 2))
        perfect = score_rollout(truth, truth, commit=3)
        self.assertEqual(perfect.seam_jump_error_rmse_rad, 0)
        self.assertAlmostEqual(perfect.seam_jump_rms_rad, 0.01)
        short = score_rollout(truth[:3], truth[:3], commit=3)
        self.assertEqual(short.seams_per_clip, 0)
        self.assertIsNone(short.seam_jump_rms_rad)
        self.assertIsNone(short.seam_truth_rms_rad)
        self.assertIsNone(short.seam_jump_error_rmse_rad)


if __name__ == "__main__":
    unittest.main()
