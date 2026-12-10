from importlib.util import find_spec
import unittest

import torch

from .data import MotionClip
from .fit_convergence import plateau
from .motion import pack_motion


class PlateauTest(unittest.TestCase):
    def test_three_stable_train_medians_only_after_final_rate(self):
        def series(first, values):
            return [dict(step=first+250*i,train=dict(loss=x,joint_rmse=x**.5),
                         test=dict(loss=1+x*i,joint_rmse=2+x*i)) for i,x in enumerate(values)]
        self.assertTrue(plateau(series(8250,[.10]*4+[.099]*4+[.10]*4))[0])
        self.assertFalse(plateau(series(8250,[.10]*4+[.092]*4+[.082]*4))[0])
        self.assertFalse(plateau(series(8250,[.10]*4+[.111]*4+[.122]*4))[0])
        self.assertFalse(plateau(series(8000,[.1]*12))[0])
        self.assertFalse(plateau(series(48500,[.1]*12))[0])
        self.assertTrue(plateau(series(50250,[.1]*12))[0])


@unittest.skipUnless(find_spec("mujoco"),"one-block FK metrics use MuJoCo")
class BlockMetricsTest(unittest.TestCase):
    def setUp(self):
        from .real_data import G1Recording
        self.n = 133
        q = torch.zeros(self.n,29)
        tilt = q.new_tensor([1.,0.,0.,0.,1.,0.]).expand(self.n,6)
        motion = pack_motion(q,tilt,q[:,:1],q[:,:2],q[:,:1]+.8)
        pos = torch.zeros(self.n,3,3)
        pos[:,0,2] = .8
        quat=torch.zeros(self.n,3,4)
        quat[:,:,0] = 1.
        self.roots = G1Recording(q,pos,quat)
        self.clip = MotionClip(torch.zeros(2,2048),torch.zeros(self.n,896),motion,
                  foot_contacts=torch.ones(self.n,2,dtype=torch.bool),is_speaking=torch.ones(self.n,dtype=torch.bool))

    def test_fifty_frame_prefixes_and_short_tail(self):
        from .evaluate_convergence import predict_blocks
        clip = self.clip
        clip.motion[:,0] = torch.arange(self.n)
        class RepeatLast(torch.nn.Module):
            def forward(self, text, timing, prefix, is_speaking):
                assert timing.shape[1] == 50
                return prefix[:,-1:].expand(-1,50,-1)
        preds = predict_blocks(RepeatLast(),clip,clip.thinker_reply,10,self.n)
        self.assertEqual([len(p) for p in preds],[50,50,23])
        self.assertEqual([float(p[0,0]) for p in preds],[9.,59.,109.])

    def test_skid_and_yaw_reset_at_each_reference_prefix(self):
        from .evaluate_convergence import SegmentScorer
        from .experiment_metrics import FootEvaluator
        scorer = SegmentScorer(self.clip,self.roots,FootEvaluator())
        pred = self.clip.motion[10:].clone()
        pred[:,35] = torch.pi/180
        # All joints jump together at the first forecast frame of each block.
        pred[:,:29] = .2
        result = scorer.score(list(pred.split(50)),10,"one_block")
        open_result = scorer.score([pred],10,"rollout")
        self.assertEqual(result["frames"],123)
        self.assertEqual(result["yaw_endpoint_count"],2)
        self.assertAlmostEqual(result["metrics"]["yaw_end_abs_deg"],50,places=4)
        self.assertAlmostEqual(open_result["metrics"]["yaw_end_abs_deg"],123,places=4)
        self.assertEqual(result["metrics"]["frames_over_8"],3)
        self.assertEqual(open_result["metrics"]["frames_over_8"],1)
        self.assertAlmostEqual(result["truth"]["skid_mean"],0.)
        self.assertEqual(result["contact_intervals_lr"],[123,123])


if __name__ == "__main__":
    unittest.main()
