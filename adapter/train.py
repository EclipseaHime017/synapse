"""Run with python -m adapter.train from the Supermimic project root."""

import argparse
import json
import math
from pathlib import Path

import torch

from .data import MotionBatch, probe_shape, synthetic_batch, synthetic_clip
from .model import MotionAdapter
from .motion import FIELD_WIDTHS, FPS, G1_JOINT_NAMES, PREFIX_FRAMES, VELOCITY_WEIGHT, FootPositions, MotionFields, MotionLoss, motion_loss
from .rollout import DEFAULT_CHUNK, DEFAULT_COMMIT, evaluate_tail
from .timewarp import load_paired_manifest


DEFAULT_PROBE = (Path(__file__).resolve().parents[1] / "research"
                 / "qwen-omni-3b-probe-2026-11-21" / "hidden_states.npz")


def batch_loss(
    model: MotionAdapter,
    batch: MotionBatch,
    *,
    velocity_weight: float = VELOCITY_WEIGHT,
    acceleration_weight: float = 0.0,
    heading_weight: float = 0.0,
    displacement_weight: float = 0.0,
    foot_weight: float = 0.0,
    foot_positions: FootPositions | None = None,
) -> MotionLoss:
    context = (dict(talker_history=batch.talker_history, history_speaking=batch.history_speaking)
               if batch.talker_history is not None else {})
    prediction = model(
        batch.thinker_reply, batch.talker_hidden, batch.action_prefix,
        num_frames=batch.target.shape[-2], available_text=batch.available_text, is_speaking=batch.is_speaking, **context,
    )
    return motion_loss(prediction, batch.target, batch.action_prefix, velocity_weight=velocity_weight,
                       acceleration_weight=acceleration_weight, foot_weight=foot_weight,
                       heading_weight=heading_weight, displacement_weight=displacement_weight,
                       foot_contacts=batch.foot_contacts, foot_positions=foot_positions)


def train_step(
    model: MotionAdapter,
    optimizer: torch.optim.Optimizer,
    batch: MotionBatch,
    *,
    velocity_weight: float = VELOCITY_WEIGHT,
    acceleration_weight: float = 0.0,
    heading_weight: float = 0.0,
    displacement_weight: float = 0.0,
    foot_weight: float = 0.0,
    foot_positions: FootPositions | None = None,
) -> MotionLoss:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = batch_loss(model, batch, velocity_weight=velocity_weight, acceleration_weight=acceleration_weight,
                        heading_weight=heading_weight, displacement_weight=displacement_weight,
                        foot_weight=foot_weight, foot_positions=foot_positions)
    if not torch.isfinite(losses.total):
        raise FloatingPointError("nonfinite training loss")
    losses.total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
    optimizer.step()
    return MotionLoss(*(value.detach() for value in losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the G1 motion adapter on CPU.")
    parser.add_argument("--mode", choices=("windows", "overfit"), default="windows")
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE, help="NPZ used only for dimensions")
    parser.add_argument("--paired-manifest", type=Path, help="one real recording with per-sentence word times and features")
    parser.add_argument("--clip-seconds", type=float, default=60, help="duration of the synthetic long clip")
    parser.add_argument("--window-seconds", type=float, nargs=2, default=(2, 4), metavar=("MIN", "MAX"))
    parser.add_argument("--eval-seconds", type=float, default=15, help="held-out duration at the end")
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK, help="rollout prediction horizon in frames")
    parser.add_argument("--commit", type=int, default=DEFAULT_COMMIT, help="frames executed per rollout step")
    parser.add_argument("--no-semantic", action="store_true", help="omit Thinker cross-attention")
    parser.add_argument("--no-timing", action="store_true", help="omit the framewise Talker features")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-loss-ratio", type=float, help="fail if final / initial exceeds this value")
    parser.add_argument("--save", type=Path, help="optional destination for trained weights")
    args = parser.parse_args()
    if min(args.steps, args.threads) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("steps, threads and learning rate must be positive")
    if args.max_loss_ratio is not None and not 0 < args.max_loss_ratio <= 1:
        parser.error("max-loss-ratio must be in (0,1]")
    if not 1 <= args.commit <= args.chunk:
        parser.error("require 1 <= commit <= chunk")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.paired_manifest and args.mode != "windows":
        parser.error("paired recordings use window training")
    if args.paired_manifest:
        clip, _ = load_paired_manifest(args.paired_manifest)
        source = f"paired_manifest={args.paired_manifest}"
    else:
        shape = probe_shape(args.probe)
        clip = None
        source = f"probe_shape={shape}"
    if args.mode == "windows":
        durations = (clip.frames / FPS if clip is not None else args.clip_seconds, args.eval_seconds, *args.window_seconds)
        if not all(math.isfinite(s) and s > 0 for s in durations):
            parser.error("clip, evaluation and window durations must be finite and positive")
        frames, tail_frames, min_frames, max_frames = (round(s * FPS) for s in durations)
        train_stop = frames - tail_frames
        if tail_frames < 1 or not 1 <= min_frames <= max_frames or train_stop < PREFIX_FRAMES + min_frames:
            parser.error("the clip must fit the held-out tail, ten history frames and a minimum training window")
        if clip is None:
            clip = synthetic_clip(shape._replace(frames=frames), args.seed)
        generator = torch.Generator().manual_seed(args.seed)
        # Use a fixed training window to make initial/final loss comparable across random draws.
        sample = clip.window(PREFIX_FRAMES, min(max_frames, train_stop - PREFIX_FRAMES))
        print(f"clip_frames={frames} train=[0,{train_stop}) holdout=[{train_stop},{frames}) "
              f"window_frames=[{min_frames},{min(max_frames, train_stop - PREFIX_FRAMES)}]", flush=True)
    else:
        sample = synthetic_batch(shape, args.seed)
    config = dict(use_semantic=not args.no_semantic, use_timing=not args.no_timing)
    model = MotionAdapter(**config).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    print(f"mode={args.mode} device=cpu seed={args.seed} {source} monitor={tuple(sample.target.shape)} "
          f"params={sum(p.numel() for p in model.parameters())} {config}", flush=True)

    model.eval()
    with torch.no_grad():
        initial = batch_loss(model, sample)
        hold = sample.action_prefix[..., -1:, :].expand_as(sample.target)
        hold_loss = motion_loss(hold, sample.target, sample.action_prefix).total.item()
    for _ in range(args.steps):
        window = sample if clip is None else clip.sample_window(train_stop, min_frames, max_frames, generator=generator)
        train_step(model, optimizer, window)
    model.eval()
    with torch.no_grad():
        final = batch_loss(model, sample)
    for name, before, after in zip(MotionLoss._fields, initial, final):
        print(f"{name:>8} {before.item():.7f} -> {after.item():.7f}")
    ratio = final.total.item() / initial.total.item()
    print(f"steps={args.steps} loss_ratio={ratio:.6f} hold_last_loss={hold_loss:.7f} "
          f"joint_rmse_rad={final.joints.item()**0.5:.6f}")
    if not math.isfinite(ratio) or (args.max_loss_ratio is not None and ratio > args.max_loss_ratio):
        raise SystemExit("training loss check failed")
    if clip is not None:
        result = evaluate_tail(model, clip, tail_frames=tail_frames, chunk=args.chunk, commit=args.commit)
        print(f"rollout=[{result.start},{frames}) frames={result.prediction.shape[-2]} "
              f"chunk={args.chunk} commit={args.commit}")
        print(json.dumps(result.metrics._asdict(), allow_nan=False))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": config, "fps": FPS,
                    "motion_layout": dict(zip(MotionFields._fields, FIELD_WIDTHS)),
                    "joint_names": G1_JOINT_NAMES, "steps": args.steps, "synthetic": args.paired_manifest is None,
                    "paired_manifest": str(args.paired_manifest) if args.paired_manifest else None}, args.save)


if __name__ == "__main__":
    main()
