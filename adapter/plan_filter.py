"""Smooth one forecast at a time and carry only its uncommitted overlap into the next plan."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch

from .motion import FPS, pack_motion, unpack_motion, wrap_angle, yaw_free_rot6d


class PlanFilter:
    def __init__(self, cutoff_hz, commit, blend_frames):
        if not 0 < cutoff_hz < FPS / 2:
            raise ValueError(f"Cutoff must be between 0 and {FPS / 2:g} Hz")
        self.commit = commit
        self.blend_frames = blend_frames
        self.overlap = None
        # Match WP4's lowpass design. The specified frequency is -3 dB after both passes.
        order = 4
        design = FPS / np.pi * np.arctan(
            np.tan(np.pi * cutoff_hz / FPS) / (np.sqrt(2) - 1) ** (1 / (2 * order))
        )
        self.sos = butter(order, design, fs=FPS, output="sos")
        self.padlen = 3 * (2 * len(self.sos) + 1)

    def commit_plan(self, plan):
        fields = unpack_motion(plan)
        if plan.shape[-2] > 1:
            values = plan.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
            yaw_index = fields.joints.shape[-1] + fields.root_tilt6d.shape[-1]
            values[..., yaw_index] = np.unwrap(values[..., yaw_index], axis=-1)
            values = sosfiltfilt(
                self.sos, values, axis=-2, padtype="odd",
                padlen=min(self.padlen, plan.shape[-2] - 1),
            )
            fields = unpack_motion(torch.from_numpy(values.copy()).to(plan))
        filtered = pack_motion(fields.joints, yaw_free_rot6d(fields.root_tilt6d),
                               wrap_angle(fields.yaw_delta), fields.local_vel_xy, fields.root_height)
        step = filtered[..., :self.commit, :]
        if self.overlap is not None:
            count = min(self.overlap.shape[-2], step.shape[-2])
            if count:
                old = self.overlap[..., :count, :]
                new = step[..., :count, :]
                weight = (torch.arange(1, count + 1, device=plan.device, dtype=plan.dtype)
                          / self.blend_frames).unsqueeze(-1)
                mixed = unpack_motion(torch.lerp(old, new, weight))
                yaw0, yaw1 = unpack_motion(old).yaw_delta, unpack_motion(new).yaw_delta
                yaw = wrap_angle(yaw0 + weight * wrap_angle(yaw1 - yaw0))
                mixed = pack_motion(mixed.joints, yaw_free_rot6d(mixed.root_tilt6d),
                                    yaw, mixed.local_vel_xy, mixed.root_height)
                step = torch.cat((mixed, step[..., count:, :]), dim=-2)
        # These are predictions for times AFTER this commit. Published frames never get rewritten.
        self.overlap = filtered[..., self.commit:self.commit + self.blend_frames, :].clone()
        return step
