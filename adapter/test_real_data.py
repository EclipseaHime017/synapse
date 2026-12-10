import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .model import MotionAdapter, TALKER_DIM, THINKER_DIM
from .motion import FPS, G1_JOINT_NAMES, unpack_motion
from .real_data import BODY_NAMES, G1Recording, load_g1, quaternion_matrix
from .rollout import rollout
from .timewarp import SentenceTake, assemble_paired_clip, build_time_warp, frame_times, load_paired_manifest, speaking_mask
from .train import batch_loss


def recording(frames=150):
    t = torch.arange(frames, dtype=torch.float32) / FPS
    pos = torch.zeros(frames, 3, 3)
    pos[:, 0, 0], pos[:, 0, 2] = 0.25 * t, 0.78
    pos[:, 1:, 2] = 0.035
    pos[:, 2, 0] = t * 0.16
    quat = torch.zeros(frames, 3, 4)
    quat[..., 0] = 1
    quat[:, 0, 0], quat[:, 0, 3] = (0.3*t).cos(), (0.3*t).sin()
    return G1Recording(t[:, None] * 0.1 + torch.arange(29)*0.02, pos, quat)


def write_archive(path, rec):
    # Scramble joint and body orders independently. Store quaternions in Task C's wxyz order.
    ids = [2, 0, 1]
    np.savez(path, fps=[50], joint_names=list(reversed(G1_JOINT_NAMES)), joint_pos=rec.joints.numpy()[:, ::-1],
             body_names=np.array(BODY_NAMES)[ids], body_pos_w=rec.positions[:, ids], body_quat_w=rec.quaternions[:, ids])


def word(text, start, end):
    return dict(word=text, start=start, end=end)


def sentence(key, words):
    return dict(id=key, words=words, start=words[0]["start"], end=words[-1]["end"])


class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_archive_reorders_names_and_uses_pelvis_wxyz(self):
        rec = recording()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "motion.npz"
            write_archive(path, rec)
            read = load_g1(path)
        torch.testing.assert_close(read.joints, rec.joints, atol=0, rtol=0)
        torch.testing.assert_close(read.positions, rec.positions, atol=0, rtol=0)
        fields = unpack_motion(read.to_clip().motion)
        torch.testing.assert_close(fields.root_height, rec.positions[:, 0, 2:])
        torch.testing.assert_close(fields.yaw_delta[1:], torch.full_like(fields.yaw_delta[1:], 0.6/FPS))
        expected = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        torch.testing.assert_close(quaternion_matrix(torch.tensor([2**-.5, 0, 0, 2**-.5])), expected)

    def test_contact_requires_low_and_slow_for_the_whole_interval(self):
        rec = recording(8)
        rec.positions[3:5, 1, 2] += 0.05
        labels = rec.to_clip().foot_contacts
        self.assertEqual(labels.dtype, torch.bool)
        self.assertEqual(labels[:, 0].tolist(), [False, True, True, False, False, False, True, True])
        self.assertFalse(labels[:, 1].any())
        self.assertTrue(rec.to_clip(speed_limit=0.17).foot_contacts[1:, 1].all())

    def test_word_anchors_preserve_all_exterior_pauses_and_partial_frames(self):
        src = dict(duration=3., sentences=[
            sentence("a", [word("One", .12, .40), word("two.", .48, .80)]),
            sentence("b", [word("Three!", 1.31, 2.36)])])
        target = {"a": [word("one", .21, .62), word("two", .78, 1.41)], "b": [word("Three", .30, .825)]}
        warp = build_time_warp(src, target)
        a, b = warp.sentences
        self.assertAlmostEqual(a["start"], .12)
        self.assertAlmostEqual(b["start"] - a["end"], .51)
        self.assertAlmostEqual(warp.duration - b["end"], .64)
        for original, new in zip(src["sentences"], warp.sentences):
            for wa, wb in zip(original["words"], new["words"]):
                got = warp.source_times(torch.tensor([wb["start"], wb["end"]], dtype=torch.float64))
                torch.testing.assert_close(got, torch.tensor([wa["start"], wa["end"]], dtype=torch.float64))
        self.assertEqual(len(frame_times(warp.duration)), math.ceil(warp.duration * FPS))
        mask = speaking_mask(src["sentences"], frame_times(3.))
        self.assertFalse(mask[20:24].any())  # [.40,.48) is also a pause inside sentence a.
        self.assertTrue(mask[24])
        self.assertFalse(mask[40])
        bad = dict(target, b=[word("Four!", .1, .4)])
        with self.assertRaisesRegex(ValueError, "differ"):
            build_time_warp(src, bad)
        contraction = dict(duration=1., sentences=[sentence("s", [word("We’re", .1, .9)])])
        build_time_warp(contraction, {"s": [word("we're!", .2, .8)]})
        with self.assertRaisesRegex(ValueError, "differ"):
            build_time_warp(contraction, {"s": [word("were", .2, .8)]})
        for left_gap, right_gap in ((0., .1), (.1, 0.)):
            source = dict(duration=2., sentences=[sentence("s", [word("a", 0, .4), word("b", .4+left_gap, 1.)])])
            new = {"s": [word("A", .1, .8), word("B", .8+right_gap, 1.3)]}
            continuous = build_time_warp(source, new)
            self.assertTrue((np.diff(continuous.source_knots) > 0).all())
            self.assertTrue((np.diff(continuous.target_knots) > 0).all())

    def test_retime_world_poses_and_recompute_rates_and_contacts(self):
        rec = recording(100)
        rec.quaternions[::2].neg_()  # q and -q are the same orientation.
        source = dict(duration=2., sentences=[sentence("line", [word("Here", 0., 2.)])])
        warp = build_time_warp(source, {"line": [word("here.", .2, 4.2)]})
        slow = warp.resample(rec).to_clip()
        self.assertEqual(slow.frames, 200)
        fields = unpack_motion(slow.motion)
        torch.testing.assert_close(fields.yaw_delta[1:-1], torch.full_like(fields.yaw_delta[1:-1], .3/FPS),
                                   atol=2e-6, rtol=0)
        speed = fields.local_vel_xy[1:-1].norm(dim=-1)
        torch.testing.assert_close(speed, torch.full_like(speed, .125), atol=2e-6, rtol=0)
        self.assertFalse(rec.to_clip().foot_contacts[:, 1].any())
        self.assertTrue(slow.foot_contacts[1:-1, 1].all())
        torch.testing.assert_close(fields.joints[::2], rec.joints)
        torch.testing.assert_close(fields.joints[-1], rec.joints[-1])

    def test_three_takes_keep_seed_features_and_trim_synthesis_padding(self):
        rec = recording(150)
        source = dict(duration=3., sentences=[sentence("s01", [word("Blue.", .2, .8)]),
                                              sentence("s02", [word("Green!", 1.2, 2.2)])])
        durations = []
        for seed, stretch in enumerate((.8, 1., 1.4), 1):
            takes = {}
            for i, s in enumerate(source["sentences"]):
                w = s["words"][0]
                times = [word(w["word"], .10, .10 + (w["end"]-w["start"])*stretch)]
                count = 130
                features = (torch.arange(count) + seed*1000 + i*100).float()[:, None].expand(-1, TALKER_DIM)
                takes[s["id"]] = SentenceTake(times, torch.full((2, THINKER_DIM), float(seed+i)), features)
            clip, warp = assemble_paired_clip(rec, source, takes)
            durations.append(warp.duration)
            self.assertEqual(clip.thinker_reply.shape, (4, THINKER_DIM))
            self.assertTrue((clip.talker_hidden[~clip.is_speaking] == 0).all())
            self.assertEqual(clip.talker_hidden[10, 0], seed*1000+5)
            onset = math.ceil((warp.sentences[1]["start"]-1e-9)*FPS)
            self.assertEqual(clip.talker_hidden[onset, 0], seed*1000+105)
            torch.testing.assert_close(clip.window(10, 24).is_speaking, clip.is_speaking[10:34])
        self.assertTrue(durations[0] < durations[1] < durations[2])

    def test_manifest_and_cpu_training_use_pause_flag_in_windows_and_rollout(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            write_archive(base/"motion.npz", recording())
            words = [word("A", .2, .6), word("test.", 1., 2.)]
            (base/"script.json").write_text(json.dumps(dict(duration=3., sentences=[sentence("s01", words)])))
            (base/"aligned.json").write_text(json.dumps(dict(words=words)))
            features = np.random.default_rng(4).standard_normal((1, 150, TALKER_DIM)).astype(np.float32)
            np.savez(base/"take.npz", thinker_reply=np.ones((1, 2, THINKER_DIM), np.float32), talker_hidden=features)
            manifest = dict(motion="motion.npz", transcript="script.json",
                            sentences={"s01": dict(alignment="aligned.json", hidden_states="take.npz")})
            (base/"manifest.json").write_text(json.dumps(manifest))
            clip, _ = load_paired_manifest(base/"manifest.json")
        self.assertFalse(clip.is_speaking[40])  # Inside the utterance, between its two words.
        torch.testing.assert_close(clip.talker_hidden[40], torch.from_numpy(features[0, 40]))
        model = MotionAdapter(width=32, layers=1)
        window = clip.window(10, 50)
        window.talker_hidden = window.talker_hidden.clone().requires_grad_()
        loss = batch_loss(model, window).total
        loss.backward()
        self.assertGreater(model.silence_hidden.grad.abs().sum().item(), 0)
        self.assertGreater(model.talker_proj.weight.grad[:, -1].abs().sum().item(), 0)
        self.assertEqual(window.talker_hidden.grad[~window.is_speaking].abs().sum().item(), 0)
        args = (window.thinker_reply, window.talker_hidden.detach(), window.action_prefix)
        actual = rollout(model, *args, chunk=13, commit=7, is_speaking=window.is_speaking)
        modified = args[1].clone()
        modified[~window.is_speaking] = 500
        again = rollout(model, args[0], modified, args[2], chunk=13, commit=7, is_speaking=window.is_speaking)
        torch.testing.assert_close(actual, again, rtol=0, atol=0)
        all_speaking = rollout(model, args[0], modified, args[2], chunk=13, commit=7)
        self.assertGreater((actual - all_speaking).abs().max(), 1e-3)
        ablated = MotionAdapter(width=32, layers=1, use_timing=False)
        ignored = ablated(args[0], None, args[2], num_frames=50, is_speaking=window.is_speaking)
        torch.testing.assert_close(ignored, ablated(args[0], None, args[2], num_frames=50))
        legacy = model.state_dict()
        legacy["talker_proj.weight"] = legacy["talker_proj.weight"][:, :-1]
        del legacy["silence_hidden"]
        model.load_state_dict(legacy, strict=True)
        self.assertTrue((model.talker_proj.weight[:, -1] == 0).all())


if __name__ == "__main__":
    unittest.main()
