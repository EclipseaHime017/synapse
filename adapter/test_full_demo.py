import unittest

import numpy as np
from scipy.interpolate import BSpline
import torch

from .data import ClipShape, synthetic_clip
from .full_demo import above_5hz_pct, smoothness
from .model import MotionAdapter
from .paired_experiment import make_model
from .rollout import rollout
from .temporal import (ARCHITECTURES, STRIDE, committed_controls, cubic_basis, render_controls,
                       seed_control_history, smooth_talker)


class SplineTest(unittest.TestCase):
    def test_stream_matches_independent_cubic_and_discards_uncommitted_controls(self):
        torch.manual_seed(11)
        cp = torch.randn(2,17,39,dtype=torch.float64)
        frames = (cp.shape[1]-3)*STRIDE
        t = 3+np.arange(1,frames+1)/STRIDE
        ref = BSpline(np.arange(cp.shape[1]+4), cp.numpy(), k=3, axis=1)(t)
        hist, phase, start = cp[:,:3], 0, 0
        basis = cubic_basis().double()
        for count in (1,4,3,15,17,19,11):
            remaining = min(23,frames-start)
            next_idx = 3+(start+STRIDE-1)//STRIDE
            last_idx = 3+(start+remaining+STRIDE-1)//STRIDE
            new = cp[:,next_idx:last_idx].clone()
            # Future proposals after the commit may change arbitrarily on replan.
            discard_from = 3+(start+count+STRIDE-1)//STRIDE-next_idx
            new[:,discard_from:] += 20
            y,tape = render_controls(hist,new,phase,remaining,basis)
            np.testing.assert_allclose(y[:,:count].numpy(),ref[:,start:start+count],atol=2e-7)
            hist,phase = committed_controls(tape,phase,count)
            start += count
        self.assertEqual(start,frames)

    def test_linear_seed_boundary_and_short_tail(self):
        z = torch.linspace(0,.9,10)[:,None].expand(-1,39).clone()
        z[:,29:35] = torch.tensor([1,0,0,0,1,0])
        z[:,35] = 0
        hist = seed_control_history(z)
        torch.testing.assert_close(hist[:,0],torch.tensor([.4,.9,1.4]))
        cp = hist[-1:]+(hist[-1]-hist[-2])
        y,tape = render_controls(hist,cp,0,2,cubic_basis())
        torch.testing.assert_close(y[:,0],torch.tensor([1.,1.1]))
        carried,phase = committed_controls(tape,0,2)
        tail,_ = render_controls(carried,cp[:0],phase,1,cubic_basis())
        torch.testing.assert_close(tail[:,0],torch.tensor([1.2]))


class TimingAndSpectrumTest(unittest.TestCase):
    def test_variants_share_the_control_initialization_and_keep_silence_masked(self):
        shared = make_model("full",29).state_dict()
        c = synthetic_clip(ClipShape(1,5,39),29)
        w = c.window(10,29,talker_context=True)
        speaking = (torch.arange(29)%4 != 2).unsqueeze(0)
        for opts in ARCHITECTURES.values():
            m = make_model("full",29,**opts).eval()
            for key,value in shared.items():
                torch.testing.assert_close(m.state_dict()[key],value,atol=0,rtol=0)
            if "talker_filter" in opts:
                altered = w.talker_hidden.clone()
                altered[~speaking] += 1e4
                cond = dict(is_speaking=speaking,talker_history=w.talker_history,history_speaking=w.history_speaking)
                y = m(w.thinker_reply,w.talker_hidden,w.action_prefix,**cond)
                torch.testing.assert_close(m(w.thinker_reply,altered,w.action_prefix,**cond),y)
                y.square().mean().backward()
                if opts["talker_filter"] == "conv5":
                    self.assertGreater(float(m.talker_kernel_logits.grad.abs().sum()),0)

    def test_both_firs_match_explicit_causal_convolution_across_chunk_edges(self):
        torch.manual_seed(7)
        x = torch.randn(2,34,9)
        for logits in (None,torch.randn(9,5)):
            kernel = torch.full((9,5),.2) if logits is None else logits.softmax(-1)
            ref = torch.stack([(x[:,i:i+5].transpose(1,2)*kernel).sum(-1) for i in range(30)],1)
            out = torch.cat([smooth_talker(x[:,i+4:j+4],x[:,i:i+4],logits) for i,j in ((0,3),(3,16),(16,30))],1)
            torch.testing.assert_close(ref,out)

    def test_filter_rollout_passes_true_talker_context_and_never_reads_a_future_frame(self):
        c = synthetic_clip(ClipShape(1,8,70),17)
        w = c.window(10,51,talker_context=True)
        history = dict(talker_history=w.talker_history,history_speaking=w.history_speaking)
        for arch,opts in ARCHITECTURES.items():
            m = MotionAdapter(width=16,layers=1,**opts).eval()
            contexts = history if "talker_filter" in opts else {}
            seen = []
            def record(_module,_args,kw):
                if contexts:
                    seen.append(kw["talker_history"].clone())
            hook = m.register_forward_pre_hook(record,with_kwargs=True)
            y = rollout(m,w.thinker_reply,w.talker_hidden,w.action_prefix,chunk=17,commit=7,**contexts)
            for i,prior in enumerate(seen):
                t=10+i*7
                torch.testing.assert_close(prior,c.talker_hidden[:,t-4:t])
            hook.remove()
            changed = w.talker_hidden.clone()
            changed[:,22:] += 15
            other = rollout(m,w.thinker_reply,changed,w.action_prefix,chunk=17,commit=7,**contexts)
            torch.testing.assert_close(other[:,:22],y[:,:22],atol=2e-6,rtol=2e-6,msg=arch)

    def test_acceleration_units_and_frequency_band(self):
        t = np.arange(1024)/50
        slow,fast = np.sin(2*np.pi*t),np.sin(2*np.pi*10*t)
        self.assertLess(above_5hz_pct(slow[:,None]),.01)
        self.assertGreater(above_5hz_pct(fast[:,None]),99.99)
        self.assertAlmostEqual(above_5hz_pct(np.stack((slow,2*fast),axis=1)),80.,delta=.2)
        self.assertEqual(above_5hz_pct(np.zeros((512,29))),0)
        q = torch.from_numpy(.5*3*t[:150]**2)[:,None].expand(-1,39)
        self.assertAlmostEqual(smoothness(q[10:],q[:10])["acceleration_p95"],3.,places=8)


if __name__ == "__main__":
    unittest.main()
