from importlib.util import find_spec
import unittest

import numpy as np
import torch

from .bounded_pair import block_ratios, bounded_anchors, feasible, spike_stats, word_blocks
from .motion import pack_motion


class BoundedWarpTests(unittest.TestCase):
    def test_original_pause_threshold_and_native_block_endpoints(self):
        words = [dict(word="one",start=.1,end=.5),dict(word="two",start=.8,end=1.0),
                 dict(word="three",start=1.2999,end=1.6)]
        synth = [dict(word="one",start=.04,end=.24),dict(word="two",start=.7,end=1.1),
                 dict(word="three",start=1.2,end=2.3)]
        self.assertEqual(word_blocks(words), [(0,1),(1,3)])
        ratios = block_ratios(dict(id="s",words=words), synth)
        np.testing.assert_allclose(ratios, [.5,2.])
        self.assertTrue(feasible(ratios))

    def test_fixed_endpoints_and_neighbouring_compensation(self):
        x = np.arange(6.)
        wanted = [0.,.1,3.5,3.6,4.,5.]
        actual = bounded_anchors(x,wanted)
        np.testing.assert_allclose(actual, [0.,.5,2.5,3.6,4.1,5.])
        self.assertTrue(feasible(np.diff(actual)))
        np.testing.assert_allclose(bounded_anchors(x,x+3.), x+3.)
        for end in (2.4,10.01):
            with self.assertRaises(ValueError):
                bounded_anchors([0.,5.], [2.,2.+end])

    def test_spikes_count_frames_and_include_prefix(self):
        q = np.zeros((3,29))
        q[0,:2] = .20
        self.assertEqual(spike_stats(q)["frames_over_8"],1)
        result = spike_stats(q,np.zeros(29))
        self.assertEqual((result["frames_over_8"],result["intervals"],result["peak_frame"]), (2,3,0))
        self.assertAlmostEqual(result["max_rad_s"],10.)


@unittest.skipUnless(find_spec("mujoco"), "MuJoCo is required for the real experiment metrics")
class ExperimentMetricsTests(unittest.TestCase):
    def test_unwrapped_yaw_and_velocity_distribution(self):
        from .experiment_metrics import compare, speed_distribution
        n = 401
        j = torch.zeros(n,29,dtype=torch.float64)
        tilt = j.new_tensor([1.,0.,0.,0.,1.,0.]).expand(n,6)
        vel = torch.stack((torch.linspace(0,1,n,dtype=j.dtype), j[:,0]),dim=1)
        true = pack_motion(j,tilt,j[:,:1],vel,j[:,:1]+.8)
        pred = pack_motion(j,tilt,j[:,:1]+2*np.pi/n,vel*0,j[:,:1]+.8)
        error = compare(pred,true,15)
        self.assertAlmostEqual(error["yaw_end_signed_deg"],360.,places=8)
        self.assertAlmostEqual(error["local_vel_rmse"],float(vel.square().sum(1).mean().sqrt()))
        self.assertAlmostEqual(speed_distribution(true)["speed_p95"],.95)
        self.assertAlmostEqual(speed_distribution(pred)["stationary_pct"],100.)

    def test_sole_point_moves_with_world_translation(self):
        from .experiment_metrics import FootEvaluator
        feet = FootEvaluator()
        j = torch.zeros(4,29,dtype=torch.float64)
        tilt = j.new_tensor([1.,0.,0.,0.,1.,0.]).expand(4,6)
        vel = j.new_tensor([.3,.4]).expand(4,2)
        motion = pack_motion(j,tilt,j[:,:1],vel,j[:,:1]+.8)
        skid = feet.horizontal_speed(motion,j.new_tensor([0.,0.,.8]),j.new_tensor([1.,0.,0.,0.]),j[0])
        torch.testing.assert_close(skid,torch.full_like(skid,.5),rtol=1e-9,atol=1e-9)


if __name__ == "__main__":
    unittest.main()
