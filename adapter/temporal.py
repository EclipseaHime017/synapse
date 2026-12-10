"""Five-frame causal timing filters and streamed uniform cubic B-spline synthesis."""

import torch
from torch.nn import functional as F

from .motion import FPS, pack_motion, unpack_motion


STRIDE = 5
ARCHITECTURES = {
    "full": {},
    "spline5": {"control_stride": STRIDE},
    "talker-mean5": {"talker_filter": "mean5"},
    "talker-conv5": {"talker_filter": "conv5"},
    "spline-conv5": {"control_stride": STRIDE, "talker_filter": "conv5"},
}


def cubic_basis():
    # The last executed sample is at u=0. The five new 50 Hz samples are at u=.2,...,1.
    u = torch.arange(1, STRIDE+1, dtype=torch.float64)/STRIDE
    return torch.stack(((1-u)**3, 3*u**3-6*u**2+4, -3*u**3+3*u**2+3*u+1, u**3)).div(6).float()


def seed_control_history(prefix):
    """Match the last executed pose and its five-frame secant with zero initial curvature."""
    f = unpack_motion(prefix)
    up = prefix.new_tensor([1,0,0,0,1,0])
    raw = pack_motion(f.joints, f.root_tilt6d-up, f.yaw_delta*FPS, f.local_vel_xy, f.root_height)
    last = raw[..., -1, :]
    slope = last - raw[..., -1-STRIDE, :]
    return torch.stack((last-slope, last, last+slope), dim=-2)


def render_controls(history, new_controls, phase, frames, basis):
    """Combine carried and newly proposed knots. Return the raw control tape for the next commit."""
    if not 0 <= phase < STRIDE or history.shape[-2] != 3+int(phase != 0):
        raise ValueError("control history and knot phase disagree")
    tape = torch.cat((history,new_controls), dim=-2)
    # [B, groups, channels, 4] @ [4, 5] -> one polynomial segment per group.
    y = (tape.unfold(-2,4,1) @ basis).transpose(-2,-1).flatten(-3,-2)
    return y[...,phase:phase+frames,:], tape


def committed_controls(tape, phase, committed):
    """Keep exactly the controls whose knots have already been observed at the next replan."""
    groups, next_phase = divmod(phase+committed, STRIDE)
    return tape[...,groups:groups+3+int(next_phase != 0),:], next_phase


def smooth_talker(timing, history, logits):
    """Filter the hidden channels before projection; use a normalized depthwise FIR for conv5."""
    x = torch.cat((history,timing), dim=1).transpose(1,2)
    if logits is None:
        return F.avg_pool1d(x, kernel_size=STRIDE, stride=1).transpose(1,2)
    weight = logits.softmax(dim=-1).unsqueeze(1)
    return F.conv1d(x, weight, groups=x.shape[1]).transpose(1,2)
