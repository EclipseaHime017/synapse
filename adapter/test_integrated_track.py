import unittest

import torch

from .motion import integrated_planar_track, motion_loss


class WindowTrajectoryTest(unittest.TestCase):
    def test_end_heading_rotates_velocity_and_preserves_turns(self):
        x = torch.zeros(1, 4, 39, dtype=torch.float64)
        x[...,35] = torch.pi / 2
        x[...,36] = 50
        heading, xy = integrated_planar_track(x)
        torch.testing.assert_close(heading[0],torch.arange(1,5,dtype=x.dtype)*torch.pi/2)
        torch.testing.assert_close(xy[0],x.new_tensor([[0,1],[-1,1],[-1,0],[0,0]]))

    def test_all_frames_scaled_loss_and_gradients(self):
        ref = torch.zeros(2,50,39,dtype=torch.float64)
        p = ref.clone()
        p[...,35] = .01
        p[...,36] = .2
        p.requires_grad_()
        prefix=ref[:,:10]
        unweighted=motion_loss(p,ref,prefix)
        total=motion_loss(p,ref,prefix,heading_weight=.1,displacement_weight=1.).total
        heading,xy=integrated_planar_track(p)
        extra=total-unweighted.total
        torch.testing.assert_close(extra,.1*heading.square().mean()+xy.square().sum(-1).mean())
        extra.backward()
        self.assertTrue(p.grad.isfinite().all())
        self.assertTrue((p.grad[...,35:37].abs()>0).all())

    def test_displacement_supervision_alone_backpropagates_through_yaw(self):
        ref=torch.zeros(1,60,39,dtype=torch.float64)
        ref[...,36]=1.
        p=ref.clone()
        p[...,35]=.02
        p.requires_grad_()
        prefix=ref[:,:10]
        xyz_term=(motion_loss(p,ref,prefix,displacement_weight=1.).total
                  - motion_loss(p,ref,prefix).total)
        grad,=torch.autograd.grad(xyz_term,p)
        self.assertTrue((grad[...,35]>0).all())
