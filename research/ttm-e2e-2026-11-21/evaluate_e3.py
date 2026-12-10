"""Canonical E3 evaluation. Reset at source frame 100 and score from that initial state."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import time
import tempfile

import numpy as np
from runtime import DEFAULT_CONFIG, HERE, configuration, gpu, read, save, sha
from scoring.trajectory_metrics import score
from scoring.measure_tracking import measure

START = 100
FPS = 50
STATE = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
ACTOR = "0f2a5f7bb77e0e5dc5ca2bbfd73708d60b1d1e269f701d991144ed6980b1afcc"
WORLD = "9cab115b2af971d8287c3b03067e95d6e0bdc3ebc160137e2e186912b2532951"
TRAIN = "d3e601eb2b21e774d5d6ce2c55a76885ac590118560752b996c0673b21df42f3"


def crop_or_verify(source, output, reuse):
    with np.load(source, allow_pickle=False) as z:
        n = len(z["joint_pos"])
        assert int(z["fps"].item()) == FPS
        if n < START+2:
            return n
        if reuse:
            with np.load(reuse/"reference.npz", allow_pickle=False) as old:
                for field in (*STATE, "joint_names", "body_names", "fps"):
                    target = z[field][START:] if field in STATE else z[field]
                    np.testing.assert_array_equal(old[field], target)
            shutil.copyfile(reuse/"reference.npz", output)
        else:
            values = {k: z[k][START:] if k in STATE else z[k] for k in z.files}
            values["source"] = np.array(f"{source.name} from original frame {START}")
            np.savez_compressed(output, **values)
    return n


def _evaluate(cfg, source, out, reuse, simulation_seed):
    source = source.resolve(strict=True)
    ref, roll = out/"reference.npz", out/"tracking-rollout.npz"
    t0 = time.perf_counter()
    frames = crop_or_verify(source, ref, reuse)
    base = dict(protocol="E3-source-frame-100-v1", fps=FPS, first_source_frame=START,
                source_frames=frames, source_sha256=sha(source), checkpoint_iteration=6001,
                simulation_seed=simulation_seed, training_reference_sha256=TRAIN, actor_sha256=ACTOR, world_model_sha256=WORLD)
    if frames < START+2:
        result = dict(**base,status="too_short_to_score", scored_frames=0, falls=None, final_source_frame=None,
                      elapsed_s={"total":time.perf_counter()-t0})
        save(out/"metrics.json", result)
        return result
    if (sha(cfg["training_motion"]), sha(cfg["tracker"]/"actor.pt"), sha(cfg["tracker"]/"world_model.pt")) != (TRAIN, ACTOR, WORLD):
        raise ValueError("Configured E3 checkpoint or training reference differs from iteration 6001")
    base["cropped_reference_sha256"] = sha(ref)
    ready = time.perf_counter()
    if reuse:
        shutil.copyfile(reuse/"tracking-rollout.npz", roll)
        shutil.copyfile(reuse/"gpu-at-start.json", out/"gpu-at-start.json")
    else:
        save(out/"gpu-at-start.json", gpu())
        args = [cfg["sim_python"], "-u", HERE/"scoring/rollout.py", "--trainer", cfg["trainer"],
                "--checkpoint", cfg["tracker"], "--training-reference", cfg["training_motion"],
                "--motion", ref, "--all-frames", "--out", roll, "--simulation-seed", str(simulation_seed)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", MUJOCO_GL="egl", OMP_NUM_THREADS="2", WANDB_MODE="offline")
        with (out/"rollout.log").open("w") as log:
            subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    tracked = time.perf_counter()
    with np.load(ref, allow_pickle=False) as target, np.load(roll, allow_pickle=False) as obs:
        n = len(obs["reference_frame"])
        np.testing.assert_array_equal(obs["reference_frame"], np.arange(n))
        assert int(obs["checkpoint_iteration"]) == 6001 and int(obs["simulator_seed"]) == simulation_seed
        assert str(obs["training_reference_sha256"].item()) == TRAIN
        assert str(obs["evaluation_reference_sha256"].item()) == base["cropped_reference_sha256"]
        assert str(obs["actor_sha256"].item()) == ACTOR and str(obs["world_model_sha256"].item()) == WORLD
        assert n == frames-START or bool(obs["physical_fall"])
        for field in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w"):
            x,y = obs[field][0],target[field][0]
            if field.startswith("body"):
                x,y=x[0],y[0]
            if field=="body_quat_w" and x@y < 0:
                x=-x
            np.testing.assert_allclose(x,y,atol=1e-5,rtol=0)
        local, contacts = score(target,obs), measure(target,obs)
    for values, filename in ((local,"local-metrics.json"),(contacts,"contact-metrics.json")):
        for axis in ("onset","confirmation"):
            val=values.get(f"physical_fall_{axis}_s")
            if val is not None:
                values[f"physical_fall_{axis}_source_s"] = START/FPS+val
        save(out/filename, values)
    stop = time.perf_counter()
    result = dict(**base, status="tracked", reused_accepted_rollout=bool(reuse), scored_frames=n,
            final_source_frame=START+n-1, scored_intervals=n-1, falls=local["physical_falls"],
            pelvis_relative_mpjpe_m=local["pelvis_relative_mpjpe_m"], joint_rmse_rad=local["joint_rmse_rad"],
            joint_rmse_deg=local["joint_rmse_deg"], heading_local_rmse_vx_vy_yawrate=local["local_velocity_rmse_vx_vy_yawrate"],
            se2_path_rmse_m=local["whole_path_se2_m"]["rms"], se2_path_p95_m=local["whole_path_se2_m"]["p95"],
            five_second_mean_endpoint_m=local["five_second_drift"]["mean_endpoint_m"],
            five_second_pooled_rmse_m=local["five_second_drift"]["pooled"]["rms"],
            world_body_mpjpe_m=local["world_mpjpe_m"], world_root_xy_rmse_m=local["world_root_xy"]["rms"],
            world_final_xy_m=local["world_root_endpoint_m"], stance_foot_speed_m_s={
            side: contacts["foot_slip"][side]["speed_m_s"] for side in ("left","right")},
            rollout_sha256=sha(roll), elapsed_s=dict(crop_and_validate=ready-t0, simulation_or_copy=tracked-ready,
                                                     scoring=stop-tracked, total=stop-t0))
    save(out/"metrics.json", result)
    return result


def evaluate(cfg, source, out, reuse=None, simulation_seed=42):
    if out.exists():
        raise FileExistsError(f"Choose a new evaluation directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix="."+out.name+"-", dir=out.parent))
    try:
        result=_evaluate(cfg,source,staging,reuse,simulation_seed)
        staging.rename(out)
        return result
    except BaseException:
        print(f"Partial evaluation and logs: {staging}",flush=True)
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--motion", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reuse-accepted", type=Path, help="Verify and reuse a previous frame-100 initialization")
    p.add_argument("--simulation-seed",type=int,default=42)
    args=p.parse_args()
    data=evaluate(configuration(args.config), args.motion, args.out, args.reuse_accepted, args.simulation_seed)
    print(data["status"], data["scored_frames"], data.get("se2_path_rmse_m"), flush=True)
