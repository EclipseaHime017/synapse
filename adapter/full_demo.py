"""Evaluate the Amanda all-sentence fits on the complete paired clock and publish demo motions."""

import argparse
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.signal import welch
import torch

from .experiment_metrics import FootEvaluator, compare, trajectory_metrics
from .fit_convergence import ALL_SENTENCES
from .model import MotionAdapter
from .motion import FIELD_WIDTHS, FPS, G1_JOINT_NAMES, PREFIX_FRAMES, MotionFields
from .motion_diagnostics import lowpass
from .pair_recording import digest, read_json, save_json
from .paired_experiment import TRAIN_SEEDS, full_recording_versions
from .rollout import DEFAULT_CHUNK, DEFAULT_COMMIT, rollout


def above_5hz_pct(values):
    """Share of total non-DC joint power; pool power over all 29 axes before division."""
    n = min(256, len(values))
    if n < 2:
        return 0.
    freq, psd = welch(values, fs=FPS, axis=0, window="hann", nperseg=n, noverlap=n//2,
                      detrend="constant", scaling="density")
    total = psd[freq > 0].sum()
    return float(100*psd[freq > 5].sum()/total) if total > 0 else 0.


def smoothness(motion, prefix):
    q = torch.cat((prefix[-2:, :29], motion[:, :29])).double()
    velocity = q.diff(dim=0)*FPS
    accel = velocity.diff(dim=0)*FPS
    return dict(acceleration_p95=float(accel.abs().quantile(.95)),
                angle_above_5hz_pct=above_5hz_pct(q[2:].numpy()),
                velocity_above_5hz_pct=above_5hz_pct(velocity[1:].numpy()))


def checkpoint_index(root, architecture):
    folder = root/ALL_SENTENCES/architecture
    training = read_json(folder/"training.json")
    if (training["status"] != "complete" or training["steps"] != 53_000 or not training["all_sentences"]
            or training["architecture"] != architecture or training["training_seeds"] != list(TRAIN_SEEDS)):
        raise ValueError("expected completed 53,000-step full-recording training for all three seeds")
    paths = []
    for seed in TRAIN_SEEDS:
        path = folder/f"train-{seed}/weights.pt"
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if (weights["training_seed"] != seed or weights["steps"] != training["steps"]
                or weights["recording"] != "Amanda s01-s15" or weights["input_version"] != "v3"):
            raise ValueError(f"wrong checkpoint at {path}")
        model = MotionAdapter(**weights["config"])
        model.load_state_dict(weights["model"])
        if not all(p.isfinite().all() for p in model.parameters()):
            raise ValueError(f"non-finite checkpoint at {path}")
        paths.append(dict(training_seed=seed, file=path.relative_to(folder).as_posix(), sha256=digest(path)))
    save_json(folder/"checkpoints.json", dict(architecture=architecture, steps=training["steps"], voices=training["split"],
              pair_sha256=training["pair_hashes"], prefix=PREFIX_FRAMES, chunk=DEFAULT_CHUNK, commit=DEFAULT_COMMIT,
              checkpoints=paths))
    return paths


def save_demo(path, predicted, version, pair, seed, hz):
    """Preserve the 10-frame seed so frame 0 lines up with paired.wav and the source root anchor."""
    values = torch.cat((version.clip.motion[:PREFIX_FRAMES], predicted))
    if values.shape != (version.clip.frames, 39) or not values.isfinite().all():
        raise ValueError("invalid demo motion")
    with np.load(pair/"clip.npz", allow_pickle=False) as z:
        anchor = {k:z[k] for k in ("initial_root_position","initial_root_quat_wxyz")}
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        temp = Path(f.name)
    try:
        np.savez_compressed(temp, motion=values.numpy(), joint_names=G1_JOINT_NAMES, field_names=MotionFields._fields,
            field_widths=FIELD_WIDTHS, fps=FPS, source_time_s=version.source_times, audio_seed=version.seed,
            training_seed=seed, measured_prefix_frames=PREFIX_FRAMES, first_predicted_frame=PREFIX_FRAMES,
            filter_hz=hz, paired_clip_sha256=version.pair_sha256, chunk=DEFAULT_CHUNK, commit=DEFAULT_COMMIT, **anchor)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def aggregate(rows):
    seeds = sorted({r["training_seed"] for r in rows})
    voices = sorted({r["audio_seed"] for r in rows})
    if (len(voices) != 3 or len(rows) != len(seeds)*3
            or len({(r["training_seed"],r["audio_seed"]) for r in rows}) != len(rows)):
        raise ValueError("missing or duplicate seed/voice evaluations")
    keys = rows[0]["metrics"].keys()
    by_seed = {s:{k:mean(r["metrics"][k] for r in rows if r["training_seed"] == s) for k in keys} for s in seeds}
    return dict(by_seed=by_seed, summary={k:dict(mean=mean(v[k] for v in by_seed.values()),
                min=min(v[k] for v in by_seed.values()), max=max(v[k] for v in by_seed.values())) for k in keys})


@torch.inference_mode()
def evaluate(root, architecture):
    paths = checkpoint_index(root, architecture)
    folder = root/ALL_SENTENCES/architecture
    versions = full_recording_versions(root)
    training = read_json(folder/"training.json")
    if (training["pair_hashes"] != {str(v.seed):v.pair_sha256 for v in versions}
            or training["split"] != {str(v.seed):v.split_info for v in versions}):
        raise ValueError("training and scoring must use the same full clips and frame ranges")
    feet = FootEvaluator()
    rows, exports = [], []
    for v in versions:
        c = v.clip
        prefix, truth = c.motion[:PREFIX_FRAMES], c.motion[PREFIX_FRAMES:]
        args = (prefix[-1,:29], *v.anchors[PREFIX_FRAMES], c.foot_contacts[PREFIX_FRAMES:], feet)
        def score(values):
            if truth.shape != values.shape or not values.isfinite().all():
                raise ValueError("non-finite or incomplete rollout")
            return {**compare(values, truth, DEFAULT_COMMIT), **trajectory_metrics(values, *args), **smoothness(values, prefix)}
        rows.append(dict(method="truth", training_seed=0, audio_seed=v.seed, frames=len(truth), metrics=score(truth)))
        for ckpt in paths:
            weights = torch.load(folder/ckpt["file"], weights_only=True, map_location="cpu")
            model = MotionAdapter(**weights["config"]).eval()
            model.load_state_dict(weights["model"])
            options = {}
            if getattr(model, "talker_filter", "none") != "none":
                options.update(talker_history=c.talker_hidden[PREFIX_FRAMES-4:PREFIX_FRAMES],
                               history_speaking=c.is_speaking[PREFIX_FRAMES-4:PREFIX_FRAMES])
            raw = rollout(model, c.thinker_reply, c.talker_hidden[PREFIX_FRAMES:], prefix,
                          is_speaking=c.is_speaking[PREFIX_FRAMES:], **options)
            for hz, result in ((0,raw),(3,lowpass(raw,3))):
                seed = ckpt["training_seed"]
                treatment = "raw" if hz == 0 else "lowpass3"
                row = dict(method=treatment, training_seed=seed, audio_seed=v.seed, frames=len(truth),
                           checkpoint_sha256=ckpt["sha256"], metrics=score(result))
                if architecture == "full":
                    pair = root/"adapter/paired-bounded-v3"/f"seed-{v.seed}"
                    path = folder/f"train-{seed}"/f"demo-{v.seed}-{treatment}.npz"
                    save_demo(path, result, v, pair, seed, hz)
                    exports.append(dict(training_seed=seed, audio_seed=v.seed, treatment=treatment, frames=c.frames,
                        file=path.relative_to(folder).as_posix(), sha256=digest(path), wav=f"../../paired-bounded-v3/seed-{v.seed}/paired.wav"))
                rows.append(row)
        print(architecture, v.seed, len(truth), "predicted frames scored", flush=True)
    if exports:
        save_json(folder/"predictions.json", dict(fps=FPS, measured_prefix_frames=PREFIX_FRAMES, chunk=DEFAULT_CHUNK,
                  commit=DEFAULT_COMMIT, predictions=exports))
    save_json(folder/"evaluation.json", dict(architecture=architecture, steps=53_000, training_seeds=TRAIN_SEEDS,
        rows=rows, by_method={m:aggregate([r for r in rows if r["method"] == m]) for m in ("truth","raw","lowpass3")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("architecture")
    p.add_argument("--index-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.index_only:
        checkpoint_index(args.root,args.architecture)
    else:
        evaluate(args.root,args.architecture)
