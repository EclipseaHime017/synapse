"""Commit-and-replan inference and held-out tail metrics for one recording."""

from typing import NamedTuple

import torch
from torch import Tensor

from .data import MotionClip
from .model import MotionAdapter, TALKER_DIM
from .motion import FPS, MOTION_DIM, PREFIX_FRAMES, heading_and_world_velocity, unpack_motion
from .temporal import STRIDE, committed_controls


DEFAULT_CHUNK = 50
DEFAULT_COMMIT = 15


@torch.no_grad()
def rollout(
    model: MotionAdapter, thinker_reply: Tensor | None, talker_hidden: Tensor | None, action_prefix: Tensor,
    *, chunk: int = DEFAULT_CHUNK, commit: int = DEFAULT_COMMIT, num_frames: int | None = None,
    available_text: Tensor | None = None, is_speaking: Tensor | None = None,
    talker_history: Tensor | None = None, history_speaking: Tensor | None = None,
    lowpass_hz: float = 0.0, blend_frames: int = 5,
) -> Tensor:
    """Cover every Talker frame exactly once in the returned [T,D] or [B,T,D] committed sequence."""
    if not 1 <= commit <= chunk:
        raise ValueError("rollout requires 1 <= commit <= chunk")
    plan_filter = None
    if lowpass_hz != 0:
        if not 0 <= blend_frames <= min(commit, chunk - commit):
            raise ValueError("blend_frames must fit the commit and the planned overlap")
        from .plan_filter import PlanFilter
        plan_filter = PlanFilter(lowpass_hz, commit, blend_frames)
    if action_prefix.ndim not in (2, 3) or action_prefix.shape[-2:] != (PREFIX_FRAMES, MOTION_DIM):
        raise ValueError(f"expected {PREFIX_FRAMES} executed frames of width {MOTION_DIM}")
    if talker_hidden is not None:
        if (talker_hidden.ndim != action_prefix.ndim or talker_hidden.shape[:-2] != action_prefix.shape[:-2]
                or talker_hidden.shape[-1] != TALKER_DIM):
            raise ValueError("Talker needs the same batch axis as the prefix and 896 features")
        if num_frames is not None and num_frames != talker_hidden.shape[-2]:
            raise ValueError("num_frames must match the complete Talker time axis")
        num_frames = talker_hidden.shape[-2]
    if num_frames is None or num_frames < 0:
        raise ValueError("supply num_frames without Talker features")
    if available_text is not None and available_text.shape != (*action_prefix.shape[:-2], num_frames):
        raise ValueError("available_text must have one count per frame of the whole rollout")
    if is_speaking is not None and (is_speaking.shape != (*action_prefix.shape[:-2], num_frames)
                                    or is_speaking.dtype != torch.bool):
        raise ValueError("is_speaking must have one boolean per rollout frame")
    if num_frames == 0:
        return action_prefix[..., :0, :].clone()

    filtered_talker = getattr(model, "talker_filter", "none") != "none"
    spline = getattr(model, "control_stride", 1) == STRIDE
    if filtered_talker:
        if talker_hidden is None:
            raise ValueError("timing filter requires Talker frames")
        if talker_history is None and history_speaking is None:
            shape = (*action_prefix.shape[:-2], STRIDE-1)
            talker_history = talker_hidden.new_zeros((*shape,TALKER_DIM))
            history_speaking = torch.zeros(shape,device=talker_hidden.device,dtype=torch.bool)
        if (talker_history is None or history_speaking is None
                or talker_history.shape != (*action_prefix.shape[:-2],STRIDE-1,TALKER_DIM)
                or history_speaking.shape != talker_history.shape[:-1] or history_speaking.dtype != torch.bool):
            raise ValueError("invalid initial Talker context")
        if is_speaking is None:
            is_speaking = torch.ones(talker_hidden.shape[:-1],device=talker_hidden.device,dtype=torch.bool)
        timing_stream = torch.cat((talker_history,talker_hidden),dim=-2)
        speaking_stream = torch.cat((history_speaking,is_speaking),dim=-1)
    control_history, phase = None, 0
    history = action_prefix
    committed = []
    was_training = model.training
    model.eval()
    try:
        for start in range(0, num_frames, commit):
            stop = min(start + chunk, num_frames)
            timing = None if talker_hidden is None else talker_hidden[..., start:stop, :]
            text_counts = None if available_text is None else available_text[..., start:stop]
            flags = None if is_speaking is None else is_speaking[..., start:stop]
            options = {}
            if filtered_talker:
                options.update(talker_history=timing_stream[...,start:start+STRIDE-1,:],
                               history_speaking=speaking_stream[...,start:start+STRIDE-1])
            if spline:
                options.update(spline_history=control_history, spline_phase=phase, return_controls=True)
            plan = model(thinker_reply, timing, history, num_frames=stop-start, available_text=text_counts,
                         is_speaking=flags, **options)
            if spline:
                plan, tape = plan
                control_history, phase = committed_controls(tape,phase,min(commit,stop-start))
            step = plan[..., :commit, :] if plan_filter is None else plan_filter.commit_plan(plan)
            committed.append(step)
            history = torch.cat((history, step), dim=-2)[..., -PREFIX_FRAMES:, :]
    finally:
        model.train(was_training)
    return torch.cat(committed, dim=-2)


def rollout_to_supermimic(model, thinker_reply, talker_hidden, action_prefix, initial_pose, output,
                        *, xml=None, **rollout_options):
    """Commit one adapter rollout and export it through the shared 39-channel G1 converter."""
    from .export_reference import export_supermimic_reference
    from .real_data import G1_XML

    prediction = rollout(model, thinker_reply, talker_hidden, action_prefix, **rollout_options)
    return export_supermimic_reference(prediction, initial_pose, output,
                                      xml=G1_XML if xml is None else xml, source="adapter.rollout")


class RolloutMetrics(NamedTuple):
    joint_rmse_rad: float
    root_world_velocity_rmse_m_s: float
    root_local_velocity_rmse_m_s: float
    seams_per_clip: int
    seam_jump_rms_rad: float | None
    seam_truth_rms_rad: float | None
    seam_jump_error_rmse_rad: float | None


@torch.no_grad()
def score_rollout(prediction: Tensor, target: Tensor, *, commit: int = DEFAULT_COMMIT) -> RolloutMetrics:
    """Joint RMS across scalars, planar velocity RMS across vector lengths, seams at C,2C,..."""
    if (prediction.shape != target.shape or target.ndim not in (2, 3)
            or target.shape[-2] == 0 or commit < 1):
        raise ValueError("scores need matching nonempty trajectories and a positive commit size")
    # Accumulate headings and report small residuals in float64 even for float32 model outputs.
    predicted, truth = unpack_motion(prediction.double()), unpack_motion(target.double())

    def rms(x: Tensor) -> float:
        return x.square().mean().sqrt().item()

    def planar_rmse(error: Tensor) -> float:
        return error.square().sum(dim=-1).mean().sqrt().item()

    # Changing the shared initial heading only rotates both velocities and preserves the error norm.
    start_yaw = predicted.yaw_delta.new_zeros(target.shape[:-2])
    _, pred_v = heading_and_world_velocity(predicted, start_yaw)
    _, true_v = heading_and_world_velocity(truth, start_yaw)
    pred_jumps = predicted.joints.diff(dim=-2)[..., commit - 1::commit, :]
    true_jumps = truth.joints.diff(dim=-2)[..., commit - 1::commit, :]
    seams = pred_jumps.shape[-2]
    return RolloutMetrics(
        rms(predicted.joints - truth.joints), planar_rmse(pred_v - true_v),
        planar_rmse(predicted.local_vel_xy - truth.local_vel_xy), seams,
        rms(pred_jumps) if seams else None, rms(true_jumps) if seams else None,
        rms(pred_jumps - true_jumps) if seams else None,
    )


class TailEvaluation(NamedTuple):
    start: int
    prediction: Tensor
    metrics: RolloutMetrics


def evaluate_tail(
    model: MotionAdapter, clip: MotionClip, *, tail_frames: int = 15 * FPS,
    chunk: int = DEFAULT_CHUNK, commit: int = DEFAULT_COMMIT,
) -> TailEvaluation:
    start = clip.tail_start(tail_frames)
    tail = clip.window(start, clip.frames - start)
    prediction = rollout(
        model, tail.thinker_reply, tail.talker_hidden, tail.action_prefix, chunk=chunk, commit=commit,
        num_frames=clip.frames - start, available_text=tail.available_text, is_speaking=tail.is_speaking,
    )
    return TailEvaluation(start, prediction, score_rollout(prediction, tail.target, commit=commit))
