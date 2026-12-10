"""The handoff for an aligned clip. The WP4 smoke run supplies synthetic clips."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from .model import TALKER_DIM, THINKER_DIM
from .motion import FPS, G1_JOINT_NAMES, MOTION_DIM, PREFIX_FRAMES, pack_motion
from .temporal import STRIDE


class ClipShape(NamedTuple):
    batch: int
    text_tokens: int
    frames: int


def frame_times(duration: float) -> Tensor:
    """Sample t=i/50 < duration; round only the full clip boundary."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    return torch.arange(max(1, math.ceil(duration * FPS - 1e-9)), dtype=torch.float64) / FPS


def speaking_mask(sentences: Sequence[dict], times: Tensor) -> Tensor:
    """Union of half-open aligned word intervals on the specified clock."""
    mask = torch.zeros_like(times, dtype=torch.bool)
    for s in sentences:
        for w in s["words"]:
            mask |= (times >= w["start"] - 1e-10) & (times < w["end"] - 1e-10)
    return mask


@dataclass
class MotionBatch:
    thinker_reply: Tensor | None
    talker_hidden: Tensor | None
    action_prefix: Tensor
    target: Tensor
    available_text: Tensor | None = None
    foot_contacts: Tensor | None = None
    is_speaking: Tensor | None = None
    talker_history: Tensor | None = None
    history_speaking: Tensor | None = None


@dataclass
class MotionClip:
    """One aligned recording, optionally with a leading batch axis of equal-length recordings."""
    thinker_reply: Tensor | None
    talker_hidden: Tensor | None
    motion: Tensor
    available_text: Tensor | None = None
    foot_contacts: Tensor | None = None
    is_speaking: Tensor | None = None

    def __post_init__(self):
        if self.motion.ndim not in (2, 3) or self.motion.shape[-1] != MOTION_DIM:
            raise ValueError(f"motion must be [T,{MOTION_DIM}] or [B,T,{MOTION_DIM}]")
        time_axes = self.motion.shape[:-1]
        if self.talker_hidden is not None and self.talker_hidden.shape != (*time_axes, TALKER_DIM):
            raise ValueError("Talker and motion must have the same batch and time axes")
        if self.thinker_reply is not None and (
            self.thinker_reply.ndim != self.motion.ndim or self.thinker_reply.shape[:-2] != time_axes[:-1]
            or self.thinker_reply.shape[-1] != THINKER_DIM
        ):
            raise ValueError("Thinker needs the same batch axis as motion and its own text length")
        if self.available_text is not None and self.available_text.shape != time_axes:
            raise ValueError("available_text must have one count per frame")
        if self.foot_contacts is not None and self.foot_contacts.shape != (*time_axes, 2):
            raise ValueError("foot_contacts must have two interval labels per frame")
        if self.is_speaking is not None and (self.is_speaking.shape != time_axes or self.is_speaking.dtype != torch.bool):
            raise ValueError("is_speaking must have one boolean per motion frame")

    @property
    def frames(self) -> int:
        return self.motion.shape[-2]

    def window(self, start: int, length: int, *, talker_context: bool = False) -> MotionBatch:
        """start is a zero-based frame in the full recording, including its initial history."""
        stop = start + length
        if start < PREFIX_FRAMES or length < 1 or stop > self.frames:
            raise ValueError(f"window [{start},{stop}) needs {PREFIX_FRAMES} preceding frames in this clip")
        past = slice(start-STRIDE+1,start)
        if talker_context and self.talker_hidden is None:
            raise ValueError("Talker context requested without a timing track")
        history_flags = None
        if talker_context:
            history_flags = (self.is_speaking[...,past] if self.is_speaking is not None else
                             torch.ones(self.talker_hidden[...,past,:].shape[:-1],
                                        device=self.talker_hidden.device,dtype=torch.bool))
        return MotionBatch(
            self.thinker_reply,
            None if self.talker_hidden is None else self.talker_hidden[..., start:stop, :],
            self.motion[..., start - PREFIX_FRAMES:start, :],
            self.motion[..., start:stop, :],
            None if self.available_text is None else self.available_text[..., start:stop],
            None if self.foot_contacts is None else self.foot_contacts[..., start:stop, :],
            None if self.is_speaking is None else self.is_speaking[..., start:stop],
            self.talker_hidden[...,past,:] if talker_context else None, history_flags,
        )

    def sample_window(
        self, train_stop: int, min_frames: int = 2 * FPS, max_frames: int = 4 * FPS,
        *, generator: torch.Generator | None = None,
    ) -> MotionBatch:
        """Sample length, then start, uniformly within the training part [0,train_stop)."""
        if not 1 <= min_frames <= max_frames or not PREFIX_FRAMES + min_frames <= train_stop <= self.frames:
            raise ValueError("training split must fit the true prefix and at least the minimum window")
        longest = min(max_frames, train_stop - PREFIX_FRAMES)
        length = int(torch.randint(min_frames, longest + 1, (), generator=generator))
        start = int(torch.randint(PREFIX_FRAMES, train_stop - length + 1, (), generator=generator))
        return self.window(start, length)

    def tail_start(self, tail_frames: int = 15 * FPS) -> int:
        if tail_frames < 1 or self.frames <= PREFIX_FRAMES:
            raise ValueError("evaluation needs a positive tail and ten preceding reference frames")
        return max(PREFIX_FRAMES, self.frames - tail_frames)


def probe_shape(path: Path) -> ClipShape:
    """Accept either [L,D] or the probe's [B,L,D]. No hidden values enter the trainer."""
    def dimensions(shape: tuple[int, ...], width: int, name: str) -> tuple[int, int]:
        if len(shape) == 2:
            shape = (1, *shape)
        if len(shape) != 3 or shape[-1] != width or min(shape) < 1:
            raise ValueError(f"{name}: expected [L,{width}] or [B,L,{width}], got {shape}")
        return shape[0], shape[1]

    with np.load(path, allow_pickle=False) as arrays:
        b_text, tokens = dimensions(arrays["thinker_reply"].shape, THINKER_DIM, "thinker_reply")
        b_timing, frames = dimensions(arrays["talker_hidden"].shape, TALKER_DIM, "talker_hidden")
    if b_text != b_timing:
        raise ValueError("Thinker and Talker batch sizes must match")
    return ClipShape(b_text, tokens, frames)


def synthetic_clip(shape: ClipShape, seed: int) -> MotionClip:
    """One continuous recording. Hidden features and motion share smooth synthetic driving signals."""
    batch, tokens, frames = shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    thinker = torch.randn(batch, tokens, THINKER_DIM, generator=gen)
    signals = 8
    phase = torch.rand(batch, 1, signals, generator=gen) * (2 * math.pi)
    frequency = 0.15 + torch.rand(batch, 1, signals, generator=gen) * 1.1
    time = torch.arange(frames, dtype=torch.float32).view(1, -1, 1) / FPS
    waves = torch.sin(phase + 2 * math.pi * frequency * time)
    feature_map = torch.randn(signals, TALKER_DIM, generator=gen) / math.sqrt(signals)
    joint_map = torch.randn(signals, len(G1_JOINT_NAMES), generator=gen) / math.sqrt(signals)
    talker = waves @ feature_map + 0.02 * torch.randn(batch, frames, TALKER_DIM, generator=gen)
    joints = 0.45 * torch.tanh(waves @ joint_map)
    pitch, roll = 0.25 * waves[..., 0], 0.18 * waves[..., 1]
    cp, sp, cr, sr = pitch.cos(), pitch.sin(), roll.cos(), roll.sin()
    tilt = torch.stack((cp, torch.zeros_like(cp), -sp, sp * sr, cr, cp * sr), dim=-1)
    yaw_delta = (0.35 + 0.55 * waves[..., 2:3]) / FPS
    velocity = torch.stack((0.6 + 0.2 * waves[..., 3], 0.17 * waves[..., 4]), dim=-1)
    height = 0.76 + 0.04 * waves[..., 5:6]
    return MotionClip(thinker, talker, pack_motion(joints, tilt, yaw_delta, velocity, height))


def synthetic_batch(shape: ClipShape, seed: int) -> MotionBatch:
    """One fixed batch of the requested shape for the probe-sized overfit check."""
    clip = synthetic_clip(shape._replace(frames=shape.frames + PREFIX_FRAMES), seed)
    return clip.window(PREFIX_FRAMES, shape.frames)
