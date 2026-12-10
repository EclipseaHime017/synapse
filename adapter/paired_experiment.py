"""Train the nine sentence-disjoint Amanda adapters and score continuous train/test rollouts."""

import argparse
from dataclasses import dataclass, replace
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .bounded_pair import MOTION_SOURCES, ORIGINAL_SEEDS
from .data import MotionBatch, MotionClip
from .model import MotionAdapter
from .motion import FIELD_WIDTHS, FPS, G1_JOINT_NAMES, PREFIX_FRAMES, MotionFields
from .pair_recording import digest, read_json, save_json
from .real_data import load_g1
from .rollout import DEFAULT_CHUNK, DEFAULT_COMMIT, rollout
from .timewarp import load_paired_manifest
from .train import train_step


CONFIGS = {"full": (True, True), "no_semantic": (False, True), "no_timing": (True, False)}
TRAIN_SEEDS = (17, 29, 43)
EXPERIMENT = "adapter/experiment-bounded-v2"


@dataclass
class Version:
    seed: int
    clip: MotionClip
    split: int
    token_split: int
    source_times: np.ndarray
    anchors: dict
    split_info: dict
    pair_sha256: str


def load_versions(root, version="v2"):
    pair = root/f"adapter/paired-bounded-{version}"
    validated = read_json(pair/"validation.json")
    source = read_json(root/"transcript/transcript.json")
    first = min(source["sentences"][1:], key=lambda s: abs(s["start"]-45.))
    source_path = root/MOTION_SOURCES[version]
    if version == "v3" and validated["source_motion_sha256"] != digest(source_path):
        raise ValueError("source motion differs from validated v3 reference")
    recording = load_g1(source_path)
    versions = []
    for seed, check in zip(ORIGINAL_SEEDS, validated["versions"], strict=True):
        folder = pair/f"seed-{seed}"
        if check["seed"] != seed or check["sha256"]["clip"] != digest(folder/"clip.npz"):
            raise ValueError("paired clip does not match its validation")
        clip, warp = load_paired_manifest(folder/"manifest.json")
        with np.load(folder/"clip.npz", allow_pickle=False) as z:
            source_times = z["source_time_s"]
        onset = next(s for s in warp.sentences if s["id"] == first["id"])
        split = math.ceil(onset["start"]*FPS-1e-9)
        if split != np.searchsorted(source_times, first["start"]-1e-9):
            raise ValueError("paired and source sentence boundaries disagree")
        anchors = {}
        for start in (PREFIX_FRAMES, split):
            pose = recording.resample(torch.tensor(source_times[start-1:start]))
            anchors[start] = (pose.positions[0,0], pose.quaternions[0,0])
        info = dict(first_test_sentence=first["id"], source_boundary_s=first["start"], source_end_s=source["duration"],
                    train_sentences=[s["id"] for s in source["sentences"] if s["start"] < first["start"]],
                    test_sentences=[s["id"] for s in source["sentences"] if s["start"] >= first["start"]],
                    paired_boundary_s=onset["start"], first_test_frame=split, first_test_grid_s=split/FPS,
                    paired_end_s=warp.duration, test_frames=clip.frames-split, train_frames_scored=split-PREFIX_FRAMES)
        versions.append(Version(seed, clip, split, onset["token_start"], source_times, anchors, info, check["sha256"]["clip"]))
    return versions


def random_batch(versions, memory, generator, *, talker_context=False):
    length = int(torch.randint(100, 201, (), generator=generator))
    windows = []
    for version in versions:
        start = int(torch.randint(PREFIX_FRAMES, version.split-length+1, (), generator=generator))
        windows.append(version.clip.window(start, length, talker_context=talker_context))
    def stack(field):
        return torch.stack([getattr(w, field) for w in windows])
    return MotionBatch(memory, stack("talker_hidden"), stack("action_prefix"), stack("target"),
                       foot_contacts=stack("foot_contacts"), is_speaking=stack("is_speaking"),
                       talker_history=stack("talker_history") if talker_context else None,
                       history_speaking=stack("history_speaking") if talker_context else None)


def full_recording_versions(root):
    """Use each entire validated Amanda v3 pair for training, including all text and pauses."""
    versions = []
    for v in load_versions(root, "v3"):
        sentences = v.split_info["train_sentences"] + v.split_info["test_sentences"]
        if sentences != [f"s{i:02d}" for i in range(1, 16)]:
            raise ValueError("expected s01 through s15 in recording order")
        n = v.clip.frames
        tokens = len(v.clip.thinker_reply)
        info = dict(sentences=sentences, frames=n, first_predicted_frame=PREFIX_FRAMES,
                    last_predicted_frame=n-1, tokens=tokens, paired_end_s=v.split_info["paired_end_s"])
        versions.append(replace(v, split=n, token_split=tokens, split_info=info))
    return versions


def make_model(config, seed, **options):
    # Initialize every shared parameter identically across the three ablations for this seed.
    torch.manual_seed(seed)
    full = MotionAdapter(**options)
    if config == "full":
        return full
    sem, timing = CONFIGS[config]
    model = MotionAdapter(use_semantic=sem, use_timing=timing, **options)
    state = full.state_dict()
    model.load_state_dict({key:state[key] for key in model.state_dict()})
    return model


def export_prediction(path, result, version, start, stop, seed):
    position, quat = version.anchors[start]
    np.savez_compressed(path, motion=result.cpu().numpy(), joint_names=G1_JOINT_NAMES, field_names=MotionFields._fields,
                        field_widths=FIELD_WIDTHS, fps=FPS, initial_root_position=position.numpy(),
                        initial_root_quat_wxyz=quat.numpy(), preceding_joints=version.clip.motion[start-1,:29].numpy(),
                        preceding_source_time_s=version.source_times[start-1], source_time_s=version.source_times[start:stop],
                        paired_start_frame=start, paired_stop_frame=stop, audio_seed=version.seed, training_seed=seed,
                        paired_clip_sha256=version.pair_sha256, chunk=DEFAULT_CHUNK, commit=DEFAULT_COMMIT)


@torch.inference_mode()
def evaluate(model, versions, folder, config, seed):
    from .experiment_metrics import FootEvaluator, compare, trajectory_metrics

    feet = FootEvaluator()
    rows = []
    for version in versions:
        c = version.clip
        for split, start, stop, text in (
            ("train", PREFIX_FRAMES, version.split, c.thinker_reply[:version.token_split]),
            ("test", version.split, c.frames, c.thinker_reply[version.token_split:]),
        ):
            w = c.window(start, stop-start)
            pred = rollout(model, text, w.talker_hidden, w.action_prefix, is_speaking=w.is_speaking)
            if not torch.isfinite(pred).all():
                raise ValueError("non-finite prediction")
            args = (w.action_prefix[-1,:29], *version.anchors[start], w.foot_contacts, feet)
            truth_metrics = trajectory_metrics(w.target, *args)
            metrics = {**compare(pred, w.target, DEFAULT_COMMIT), **trajectory_metrics(pred, *args)}
            record = dict(config=config, training_seed=seed, audio_seed=version.seed, split=split, frames=len(pred),
                          contact_intervals_lr=w.foot_contacts.sum(0).tolist(), metrics=metrics, truth=truth_metrics)
            if split == "test" and config == "full":
                file = f"test-audio-{version.seed}.npz"
                export_prediction(folder/file, pred, version, start, stop, seed)
                record.update(prediction=file, prediction_sha256=digest(folder/file))
            rows.append(record)
    return rows


def run(root, versions, config, seed, steps):
    folder = root/EXPERIMENT/config/f"train-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    model = make_model(config, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=0.)
    generator = torch.Generator().manual_seed(seed)
    memory = torch.stack([v.clip.thinker_reply[:v.token_split] for v in versions])
    audit = []
    start_time = time.monotonic()
    for step in range(1, steps+1):
        loss = train_step(model, optimizer, random_batch(versions, memory, generator))
        if step in (1, steps) or step % 100 == 0:
            audit.append(dict(step=step, **{k:float(x) for k,x in zip(loss._fields, loss)}))
            print(f"{config}/{seed} step {step}/{steps} batch loss {loss.total.item():.6f}", flush=True)
    sem, timing = CONFIGS[config]
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        tmp = Path(staging)
        torch.save(dict(model=model.state_dict(), config=dict(use_semantic=sem, use_timing=timing),
                        training_seed=seed, steps=steps, fps=FPS, joint_names=G1_JOINT_NAMES,
                        motion_layout=dict(zip(MotionFields._fields, FIELD_WIDTHS))), tmp/"weights.pt")
        metrics = evaluate(model, versions, tmp, config, seed)
        save_json(tmp/"run.json", dict(config=config, training_seed=seed, steps=steps, device="cpu",
                  torch_version=str(torch.__version__), wall_seconds=time.monotonic()-start_time,
                  settings=dict(width=64, heads=4, layers=2, adamw_lr=.002, weight_decay=0, grad_clip=5,
                                batch_size=3, window_frames=[100,200], prefix=10, chunk=50, commit=15,
                                foot_loss_weight=0, velocity_loss_weight=1/FPS**2),
                  versions={v.seed:v.pair_sha256 for v in versions}, split={v.seed:v.split_info for v in versions},
                  loss_samples=audit, results=metrics))
        for artifact in sorted(tmp.iterdir(), key=lambda f:f.name == "run.json"):
            artifact.replace(folder/artifact.name)
    print(f"{config}/{seed} complete in {time.monotonic()-start_time:.1f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--config", choices=list(CONFIGS), required=True)
    p.add_argument("--seed", choices=TRAIN_SEEDS, type=int, action="append", help="default all three")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if min(args.steps, args.threads) < 1:
        p.error("steps and CPU threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    versions = load_versions(args.root)
    for seed in args.seed or TRAIN_SEEDS:
        run(args.root, versions, args.config, seed, args.steps)


if __name__ == "__main__":
    main()
