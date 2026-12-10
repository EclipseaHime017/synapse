"""Replay every full checkpoint, validate 39-channel exports and index them for Window 1."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch

from .export_reference import export_packed_motion
from .model import MotionAdapter
from .motion import FPS, PREFIX_FRAMES, RootPose, world_to_motion
from .pair_recording import digest, read_json, save_json
from .paired_experiment import EXPERIMENT, TRAIN_SEEDS, load_versions
from .real_data import load_g1, quaternion_matrix
from .rollout import rollout


@torch.inference_mode()
def check(root):
    exp = root / EXPERIMENT
    versions = load_versions(root)
    entries = []
    for seed in TRAIN_SEEDS:
        folder = exp/"full"/f"train-{seed}"
        checkpoint = torch.load(folder/"weights.pt", map_location="cpu", weights_only=True)
        model = MotionAdapter(**checkpoint["config"]).eval()
        model.load_state_dict(checkpoint["model"])
        run = read_json(folder/"run.json")
        for v in versions:
            row = next(r for r in run["results"] if r["audio_seed"] == v.seed and r["split"] == "test")
            path = folder/row["prediction"]
            assert digest(path) == row["prediction_sha256"]
            clip, start = v.clip, v.split
            result = rollout(model, clip.thinker_reply[v.token_split:], clip.talker_hidden[start:],
                             clip.motion[start-PREFIX_FRAMES:start], is_speaking=clip.is_speaking[start:])
            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(result, z["motion"])
                np.testing.assert_array_equal(v.anchors[start][0], z["initial_root_position"])
                np.testing.assert_array_equal(v.anchors[start][1], z["initial_root_quat_wxyz"])
                np.testing.assert_array_equal(v.source_times[start:], z["source_time_s"])
            with tempfile.TemporaryDirectory() as tmp:
                reference = export_packed_motion(path, Path(tmp)/"reference.npz")
                rr = load_g1(reference)
                xyz, quat = v.anchors[start]
                motion = world_to_motion(rr.joints.double(), rr.positions[:,0].double(), quaternion_matrix(rr.quaternions[:,0].double()),
                                         RootPose(xyz.double(), quaternion_matrix(quat.double())))
                err = (motion - result.double()).abs().amax(0)
                if float(err.max()) > 4e-5:
                    raise ValueError(f"re-encoding the exported FK reference gave {float(err.max())}")
            entries.append(dict(training_seed=seed, audio_seed=v.seed, frames=len(result), fps=FPS,
                                source_split_s=v.split_info["source_boundary_s"], paired_start_frame=start,
                                paired_start_s=start/FPS, paired_stop_frame=clip.frames,
                                file=path.relative_to(exp).as_posix(), sha256=row["prediction_sha256"],
                                checkpoint_replay_exact=True, max_reference_reencode_error=float(err.max())))
    save_json(exp/"predictions.json", dict(layout=[29,6,1,2,1], anchor="world pelvis xyz and wxyz immediately before frame 0",
              representative=dict(training_seed=TRAIN_SEEDS[0], audio_seed=versions[0].seed), predictions=entries))
    print(f"{len(entries)} predictions match checkpoint replay and pass the reference converter", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    check(p.parse_args().root)
