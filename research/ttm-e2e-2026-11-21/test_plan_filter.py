"""CPU regression tests for the 50/15 rollout path used by run_pipeline.py."""
import unittest

import numpy as np
import torch

from adapter.motion import PREFIX_FRAMES, unpack_motion, wrap_angle, yaw_free_rot6d
from adapter.plan_filter import PlanFilter
from adapter.rollout import rollout


class PlannedModel(torch.nn.Module):
    """Expose the committed history; change only plans computed on/after a chosen call."""
    def __init__(self, change_after=None):
        super().__init__()
        self.change_after = change_after
        self.histories = []

    def forward(self, text, timing, history, *, num_frames, **kwargs):
        i = len(self.histories)
        self.histories.append(history.clone())
        t = torch.arange(num_frames, dtype=history.dtype)
        motion = history.new_zeros((*history.shape[:-2], num_frames, 39))
        motion[..., :29] = (i + (1.25 * t).sin())[:, None]
        motion[..., 29] = motion[..., 33] = 1
        motion[..., 35:] = .2 * (1.25 * t).sin()[:, None]
        if self.change_after is not None and i >= self.change_after:
            motion[..., 0] += 10
        return motion


def run(frames, hz, *, model=None, batch=False):
    prefix = torch.zeros((2, PREFIX_FRAMES, 39) if batch else (PREFIX_FRAMES, 39))
    return rollout(model if model is not None else PlannedModel(), None, None, prefix,
                   num_frames=frames, lowpass_hz=hz)


class TestPlanFilter(unittest.TestCase):
    def test_frame_count_including_short_final_blocks_and_batch(self):
        for n in (0, 1, 4, 14, 15, 16, 45, 49, 50, 51, 3041, 3089):
            for batched in (False, True):
                with self.subTest(n=n, batched=batched):
                    smooth = run(n, 3, batch=batched)
                    self.assertEqual(smooth.shape, run(n, 0, batch=batched).shape)
                    self.assertEqual(smooth.shape, ((2,) if batched else ()) + (n, 39))
                    self.assertTrue(torch.isfinite(smooth).all())

    def test_later_replans_cannot_change_earlier_commits(self):
        reference = run(100, 3)
        for cutoff_block in (1, 2, 3, 5):
            changed = run(100, 3, model=PlannedModel(change_after=cutoff_block))
            split = 15 * cutoff_block
            self.assertTrue(torch.equal(reference[:split], changed[:split]))
            self.assertGreater(float((reference[split:] - changed[split:]).abs().max()), 5.)

    def test_next_prefix_exactly_matches_emitted_frames(self):
        model = PlannedModel().train()
        motion = run(78, 3, model=model)
        for k, history in enumerate(model.histories[1:], 1):
            self.assertTrue(torch.equal(history, motion[15*k-PREFIX_FRAMES:15*k]))
        self.assertTrue(model.training)

    def test_audio_beyond_first_horizon_cannot_change_first_commit(self):
        class TimingModel(torch.nn.Module):
            def forward(self, text, timing, history, **kwargs):
                plan = timing[..., :39].clone()
                plan[..., 29] = plan[..., 33] = 1
                return plan
        prefix = torch.zeros(PREFIX_FRAMES,39)
        timing = torch.zeros(95,896)
        def generate():
            return rollout(TimingModel(),None,timing,prefix,lowpass_hz=3)
        base = generate()
        timing[50:,0] = 5
        changed = generate()
        self.assertTrue(torch.equal(base[:15],changed[:15]))
        self.assertGreater(float((changed[50:,0]-base[50:,0]).max()),4.)
        timing[16,0] = 5
        self.assertGreater(float((generate()[:15,0]-base[:15,0]).abs().max()),.1)

    def test_raw_commit_bit_exact(self):
        model = PlannedModel()
        prefix = torch.zeros(PREFIX_FRAMES, 39)
        expected = []
        for start in range(0, 73, 15):
            step = model(None, None, prefix, num_frames=min(50, 73-start))[:15]
            expected.append(step)
            prefix = torch.cat((prefix, step))[-PREFIX_FRAMES:]
        self.assertTrue(torch.equal(run(73, 0), torch.cat(expected)))

    def test_linear_overlap_same_timestamps_and_circular_yaw(self):
        t = torch.arange(50, dtype=torch.float64)
        plan = torch.zeros(50, 39, dtype=torch.float64)
        plan[:, 29] = plan[:, 33] = 1
        plan[:, 0] = t
        plan[:, 35] = np.pi - .02
        next_plan = plan.clone()
        next_plan[:, 0] = t + 15 + 10
        next_plan[:, 35] = -np.pi + .02
        proc = PlanFilter(3, 15, 5)
        proc.commit_plan(plan)
        old_overlap = proc.overlap.clone()
        new_plain = PlanFilter(3, 15, 0).commit_plan(next_plan)
        result = proc.commit_plan(next_plan)
        w = torch.arange(1, 6, dtype=plan.dtype) / 5
        torch.testing.assert_close(result[:5, 0], torch.lerp(old_overlap[:, 0],new_plain[:5, 0],w))
        torch.testing.assert_close(wrap_angle(result[:5,35]-old_overlap[:,35]), .04*w)
        torch.testing.assert_close(result[5:],new_plain[5:])

    def test_all_fields_and_rotation_projection(self):
        t = torch.arange(50, dtype=torch.float64)
        high = .15 * torch.sin(2*np.pi*12*t/50)
        tilt = torch.stack((high.cos(), 0*high, -high.sin(), 0*high, high*0+1, 0*high), -1)
        plan = high[:, None].repeat(1, 39)
        plan[:, 29:35] = tilt
        result = PlanFilter(3, 50, 0).commit_plan(plan)
        a, b = unpack_motion(plan[8:-8]), unpack_motion(result[8:-8])
        for raw, smooth in zip(a,b):
            self.assertLess(float(smooth.std(0).max()), float(raw.std(0).max())*.12)
        torch.testing.assert_close(result[:,29:35],yaw_free_rot6d(result[:,29:35]))
        torch.testing.assert_close((result[:,29:32]*result[:,32:35]).sum(-1), torch.zeros_like(t))

    def test_effective_cutoff_and_zero_phase(self):
        proc = PlanFilter(3, 15, 5)
        from scipy.signal import sosfreqz
        _, response = sosfreqz(proc.sos, worN=[3.], fs=50)
        self.assertAlmostEqual(abs(response[0])**2, 2**-.5, places=9)
        step = torch.zeros(50,39,dtype=torch.float64)
        step[:,29] = step[:,33] = 1
        step[25,0] = 1
        response = PlanFilter(3,50,0).commit_plan(step)[:,0]
        self.assertEqual(int(torch.argmax(response)), 25)


if __name__ == "__main__":
    unittest.main()
