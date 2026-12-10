import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .data import ClipShape, probe_shape, synthetic_batch
from .model import TALKER_DIM, THINKER_DIM, MotionAdapter
from .motion import (
    FPS, MOTION_DIM, PREFIX_FRAMES, motion_loss, orthonormalize_rot6d, pack_motion, unpack_motion,
)


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(19)
        self.clip = synthetic_batch(ClipShape(2, 6, 8), seed=23)

    @torch.no_grad()
    def test_frame_causality_and_text_availability(self):
        model = MotionAdapter(width=32, heads=4, layers=2).eval()
        text, timing, prefix = self.clip.thinker_reply, self.clip.talker_hidden, self.clip.action_prefix
        counts = torch.tensor([[0, 0, 1, 1, 3, 4, 5, 6], [1, 1, 1, 2, 2, 4, 4, 5]])
        output = model(text, timing, prefix, available_text=counts)
        self.assertTrue(torch.isfinite(output).all())
        tilt = unpack_motion(output).root_tilt6d
        torch.testing.assert_close(tilt[..., 1], torch.zeros_like(tilt[..., 1]), rtol=0, atol=2e-6)
        self.assertTrue((tilt[..., 0] >= -2e-6).all())
        repeated = model(text, timing, prefix, available_text=counts)
        torch.testing.assert_close(repeated, output, atol=0, rtol=0)
        cut = 4
        shorter = model(text, timing[:, :cut], prefix, available_text=counts[:, :cut])
        torch.testing.assert_close(shorter, output[:, :cut], atol=2e-6, rtol=1e-5)
        changed_timing = timing.clone()
        changed_timing[:, cut:] = -timing[:, cut:]
        changed = model(text, changed_timing, prefix, available_text=counts)
        torch.testing.assert_close(changed[:, :cut], output[:, :cut])
        self.assertGreater((changed[:, cut] - output[:, cut]).abs().max().item(), 1e-4)

        changed_text = text.clone()
        for b, ready in enumerate(counts[:, cut - 1]):
            changed_text[b, ready:] = -text[b, ready:]
        changed = model(changed_text, timing, prefix, available_text=counts)
        torch.testing.assert_close(changed[:, :cut], output[:, :cut])
        self.assertGreater((changed[:, -1] - output[:, -1]).abs().max().item(), 1e-4)
        empty = model(text[:, :0], timing, prefix)
        no_tokens_yet = model(text, timing, prefix, available_text=torch.zeros_like(counts))
        torch.testing.assert_close(no_tokens_yet, empty)

    def test_four_ablations_and_prefix_gradients(self):
        for semantic in (True, False):
            for timing in (True, False):
                with self.subTest(semantic=semantic, timing=timing):
                    model = MotionAdapter(width=32, layers=1, use_semantic=semantic, use_timing=timing)
                    text = self.clip.thinker_reply.clone().requires_grad_()
                    codec = self.clip.talker_hidden.clone().requires_grad_()
                    prefix = self.clip.action_prefix.clone().requires_grad_()
                    output = model(text, codec, prefix)
                    self.assertEqual(output.shape, (2, 8, MOTION_DIM))
                    without_unused = model(
                        text if semantic else None, codec if timing else None, prefix, num_frames=8
                    )
                    torch.testing.assert_close(without_unused, output)
                    losses = motion_loss(output, self.clip.target, prefix)
                    losses.total.backward()
                    for features, active in ((text, semantic), (codec, timing), (prefix, True)):
                        if active:
                            self.assertTrue(torch.isfinite(features.grad).all())
                            self.assertGreater(features.grad.abs().sum().item(), 0)
                        else:
                            self.assertIsNone(features.grad)
                    # The other nine executed frames contribute through temporal attention.
                    self.assertGreater(prefix.grad[:, :-1].abs().sum().item(), 0)

    def test_unbatched_clip_matches_batch_and_trains(self):
        model = MotionAdapter(width=32, layers=1)
        text = self.clip.thinker_reply[:1]
        timing = self.clip.talker_hidden[:1]
        prefix = self.clip.action_prefix[:1]
        target = self.clip.target[:1]
        ready = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 6]])
        batched = model(text, timing, prefix, available_text=ready)
        single = model(text[0], timing[0], prefix[0], available_text=ready[0])
        self.assertEqual(single.shape, (8, MOTION_DIM))
        torch.testing.assert_close(single, batched[0])
        loss = motion_loss(single, target[0], prefix[0]).total
        torch.testing.assert_close(loss, motion_loss(batched, target, prefix).total)
        loss.backward()
        self.assertTrue(torch.isfinite(model.prefix_proj.weight.grad).all())

    def test_rotation_and_packed_layout(self):
        motion = self.clip.target
        torch.testing.assert_close(pack_motion(*unpack_motion(motion)), motion)
        bad = torch.tensor([[0., 0., 0., 0., 0., 0.], [0., 2., 0., 0., 4., 0.]])
        rotations = torch.cat((bad, torch.randn(10, 6)))
        x, y = orthonormalize_rot6d(rotations).split(3, dim=-1)
        matrix = torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)
        torch.testing.assert_close(matrix.mT @ matrix, torch.eye(3).expand_as(matrix), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(torch.linalg.det(matrix), torch.ones(len(rotations)))
        with self.assertRaises(ValueError):
            pack_motion(*unpack_motion(motion)[:-1], motion[..., :2])

    def test_velocity_boundary_and_contact_penalty(self):
        # Two frames share a joint error of .02 rad. Only the first interval has velocity error.
        prefix = torch.zeros(1, PREFIX_FRAMES, MOTION_DIM)
        truth = torch.zeros(1, 2, MOTION_DIM)
        predicted = truth.clone()
        predicted[..., 0] = 1.0 / FPS
        predicted[..., 36] = 1.0  # A supervised planar velocity, not a pose to differentiate.
        predicted.requires_grad_()
        base = motion_loss(predicted, truth, prefix)
        self.assertAlmostEqual(base.velocity.item(), 1 / (2 * 36), places=6)
        single = motion_loss(predicted[:, :1], truth[:, :1], prefix)
        self.assertAlmostEqual(single.velocity.item(), 1 / 36, places=6)
        self.assertEqual(base.foot.item(), 0)

        def toy_foot_positions(sequence):
            # Distinct test joints directly set the world X position of the two feet.
            q = sequence[..., :2]
            return torch.stack((q, torch.zeros_like(q), torch.zeros_like(q)), dim=-1)

        contact = torch.tensor([[[True, False], [False, False]]])
        weighted = motion_loss(predicted, truth, prefix, foot_weight=0.5,
                               foot_contacts=contact, foot_positions=toy_foot_positions)
        self.assertAlmostEqual(weighted.foot.item(), 1.0, places=6)
        self.assertAlmostEqual((weighted.total - base.total).item(), 0.5, places=6)
        weighted.foot.backward()
        self.assertGreater(predicted.grad[0, 0, 0].item(), 0)
        self.assertEqual(predicted.grad[:, 1:].abs().sum().item(), 0)
        self.assertEqual(predicted.grad[..., 1:].abs().sum().item(), 0)
        inactive = motion_loss(predicted, truth, prefix, foot_weight=1,
                               foot_contacts=torch.zeros_like(contact), foot_positions=toy_foot_positions)
        self.assertEqual(inactive.foot.item(), 0)
        with self.assertRaises(ValueError):
            motion_loss(predicted, truth, prefix, foot_weight=1)

    def test_probe_shape_with_or_without_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.npz"
            for leading in ((), (1,), (2,)):
                np.savez(path, thinker_reply=np.zeros((*leading, 7, THINKER_DIM), np.float32),
                         talker_hidden=np.zeros((*leading, 9, TALKER_DIM), np.float32))
                self.assertEqual(probe_shape(path), ClipShape(leading[0] if leading else 1, 7, 9))


if __name__ == "__main__":
    unittest.main()
