from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import wave

import numpy as np
import torch

from .data import MotionClip
from .motion import FPS, VELOCITY_WEIGHT, acceleration_smoothness, motion_loss, pack_motion


def poses(joints):
    n=len(joints)
    q=torch.tensor(joints,dtype=torch.float64).reshape(n,1).expand(-1,29)
    tilt=q.new_tensor([1.,0.,0.,0.,1.,0.]).expand(n,-1)
    return pack_motion(q,tilt,q[:,:1]*0,q[:,:2]*0,q[:,:1]*0+.8)


class SmoothingLossTests(unittest.TestCase):
    def test_acceleration_uses_two_real_prefix_frames_and_accepts_constant_velocity(self):
        trajectory=poses(np.arange(16)/50)
        history,pred=trajectory[:10],trajectory[10:]
        self.assertLess(acceleration_smoothness(pred,history).item(),1e-22)
        history=history.clone()
        history[-2,0]+=.02
        accel=acceleration_smoothness(pred,history)
        self.assertAlmostEqual(float(accel),(.02*FPS**2)**2/(6*36))
        output=pred.clone().requires_grad_()
        base=motion_loss(output,pred,history)
        weighted=motion_loss(output,pred,history,velocity_weight=4*VELOCITY_WEIGHT,acceleration_weight=4/FPS**4)
        torch.testing.assert_close(weighted.total-base.total,3*VELOCITY_WEIGHT*base.velocity+4/FPS**4*accel)
        weighted.total.backward()
        self.assertTrue(output.grad.isfinite().all())
        self.assertNotEqual(output.grad[0,0],0.)


@unittest.skipUnless(find_spec("scipy"),"offline diagnostics require SciPy")
class DiagnosticTests(unittest.TestCase):
    def test_filter_effective_cutoff_and_zero_phase(self):
        from .motion_diagnostics import lowpass
        t=np.arange(1000)/FPS
        for hz in (3,6):
            wave_=np.sin(2*np.pi*hz*t)
            p=poses(wave_)
            filtered=lowpass(p,hz)
            interior=slice(150,-150)
            np.testing.assert_allclose(filtered[interior,0],wave_[interior]/np.sqrt(2),atol=3e-7)
            torch.testing.assert_close(filtered[:,29:],p[:,29:],rtol=1e-8,atol=1e-8)
            self.assertTrue(torch.isfinite(lowpass(p[:3],hz)).all())

    def test_baseline_boundaries_and_training_only_mean(self):
        from .motion_diagnostics import baseline_blocks,mean_training_motion
        motion=poses(np.arange(130))
        motion[:,35:38]=torch.tensor([.2,.4,-.5])
        v=SimpleNamespace(clip=MotionClip(None,None,motion),split=100)
        mean_pose=mean_training_motion([v])
        self.assertAlmostEqual(float(mean_pose[0]),49.5)
        freeze=baseline_blocks("hold",v,100,130,10,mean_pose)
        for i,b in enumerate(freeze):
            self.assertTrue((b[:,:29]==99+10*i).all())
            self.assertTrue((b[:,35:38]==0.).all())
        same=torch.cat(baseline_blocks("random",v,100,130,10,mean_pose,70))
        torch.testing.assert_close(same,motion[70:100])
        with self.assertRaises(ValueError):
            baseline_blocks("random",v,100,130,30,mean_pose,71)
        motion[100:,:29]=-999
        torch.testing.assert_close(mean_training_motion([v]),mean_pose)

    def test_wasserstein_and_one_to_one_alignment(self):
        from .motion_diagnostics import alignment,distribution_metrics,match_events
        truth=poses(-np.arange(20)/FPS)
        clip=MotionClip(None,None,truth)
        n=10
        start=5
        pred=poses(-((start-1)-np.arange(1,n+1))/FPS)
        metrics,_=distribution_metrics([pred],clip,start,np.array([]),.05)
        self.assertAlmostEqual(metrics["joint_velocity_w1"],2.)
        self.assertAlmostEqual(metrics["joint_speed_w1"],0.)
        a=np.array([.25,.30,1.2]);m=np.array([.29,1.2])
        self.assertEqual(match_events(a,m,.12),[(1,0),(2,1)])
        self.assertAlmostEqual(alignment(a,m,5.)["onset_f1_pct"],80.)
        self.assertIsNone(alignment(a,np.array([]),5.)["mean_abs_lag_ms"])

    def test_acoustic_onsets_use_real_audio_and_keep_split_seconds(self):
        from .motion_diagnostics import acoustic_onsets
        sr=24000
        x=np.zeros(4*sr)
        for at in (.4,1.1,2.35,3.2):
            t=np.arange(round(sr*.12))/sr
            x[round(at*sr):round(at*sr)+len(t)]=.4*np.sin(2*np.pi*880*t)
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/"audio.wav"
            with wave.open(str(file),"wb") as w:
                w.setparams((1,2,sr,0,"NONE","not compressed"))
                w.writeframes(np.rint(x*32767).astype("<i2").tobytes())
            seen,_=acoustic_onsets(file,100)
        for split,wanted in (("train",[.4,1.1]),("test",[.35,1.2])):
            for onset in wanted:
                self.assertLess(float(min(abs(seen[split]-onset))),.04)

    def test_lexical_and_pause_onsets_preserve_the_first_test_sentence(self):
        from .motion_diagnostics import aligned_test_onsets
        timeline=dict(sentences=[dict(id="train",words=[dict(start=.5)]),
                                 dict(id="test",words=[dict(start=.991),dict(start=1.3)])],
                      pauses=[dict(kind="between_sentences",source_start=.51,source_end=.991,end=.991),
                              dict(kind="trailing",source_start=1.5,source_end=2.,end=2.)])
        onsets=aligned_test_onsets(timeline,dict(test_sentences=["test"],paired_boundary_s=.991,first_test_frame=50))
        np.testing.assert_allclose(onsets["words"],[0.,.3])
        np.testing.assert_allclose(onsets["restarts"],[0.])


if __name__=="__main__":
    unittest.main()
