"""Train the official SuperMimic MaxCoord policy on public mjlab 1.5.0."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from contextlib import chdir
from dataclasses import asdict, dataclass, fields
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

from supermimic.runners import supermimic_runner
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.train_utils import create_env


TASK_ID = "SuperMimic-MaxCoord-G1"


class SingleClipMotion:
    """Give mjlab's motion loader the single-clip interface SuperMimic's world model expects."""

    def __init__(self, motion, anchor_index: int):
        self._motion = motion
        self.motion_ends = torch.tensor(
            [motion.time_step_total], dtype=torch.long, device=motion.joint_pos.device
        )
        self.root_pos_w = motion.body_pos_w[:, anchor_index]
        self.root_quat_w = motion.body_quat_w[:, anchor_index]
        self.root_lin_vel_w = motion.body_lin_vel_w[:, anchor_index]
        self.root_ang_vel_w = motion.body_ang_vel_w[:, anchor_index]

    def __getattr__(self, name):
        return getattr(self._motion, name)

    def body_state(self, frames: torch.Tensor):
        return (
            self.body_pos_w[frames],
            self.body_quat_w[frames],
            self.body_lin_vel_w[frames],
            self.body_ang_vel_w[frames],
        )


class PublicMotionCommand(MotionCommand):
    def __init__(self, cfg: MotionCommandCfg, env):
        super().__init__(cfg, env)
        self.motion = SingleClipMotion(self.motion, self.motion_anchor_body_index)

    def _update_command(self):
        # Match the official world model's clip-end clamp so real transitions
        # never include an unmarked teleport from the end back into the clip.
        self.time_steps.add_(1).clamp_max_(self.motion.time_step_total - 1)
        self.update_relative_body_poses()


@dataclass(kw_only=True)
class PublicMotionCommandCfg(MotionCommandCfg):
    def build(self, env) -> PublicMotionCommand:
        return PublicMotionCommand(self, env)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def validate_motion(path: Path):
    with np.load(path, allow_pickle=False) as data:
        joint_positions = data["joint_pos"]
        if joint_positions.ndim != 2 or joint_positions.shape[1] != 29:
            raise ValueError("joint_pos must be [frames, 29] in mjlab G1 joint order")
        frame_count = len(joint_positions)
        body_positions = data["body_pos_w"]
        if body_positions.ndim != 3 or body_positions.shape[:1] != (frame_count,):
            raise ValueError("body_pos_w must be [frames, bodies, 3]")
        body_count = body_positions.shape[1]
        expected_shapes = {
            "joint_pos": (frame_count, 29),
            "joint_vel": (frame_count, 29),
            "body_pos_w": (frame_count, body_count, 3),
            "body_quat_w": (frame_count, body_count, 4),
            "body_lin_vel_w": (frame_count, body_count, 3),
            "body_ang_vel_w": (frame_count, body_count, 3),
        }
        for key, shape in expected_shapes.items():
            if data[key].shape != shape or not np.isfinite(data[key]).all():
                raise ValueError(f"{key} must contain finite values with shape {shape}")
        if frame_count < 2:
            raise ValueError("motion must have at least two frames")
        if "fps" in data and not np.isclose(float(data["fps"].item()), 50):
            raise ValueError("the G1 task expects motion sampled at 50 Hz")
    return frame_count


def validate_motion_order(path: Path, env):
    robot = env.unwrapped.scene["robot"]
    with np.load(path, allow_pickle=False) as data:
        if data["body_pos_w"].shape[1] != len(robot.body_names):
            raise ValueError("motion must include all bodies in the public mjlab G1 asset")
        for key, names in (
            ("joint_names", robot.joint_names),
            ("body_names", robot.body_names),
        ):
            if key in data and data[key].tolist() != list(names):
                raise ValueError(f"{key} does not match the public mjlab G1 model")


def local_checkpoint_writer(interval: int, training_config: dict):
    checkpoint_index = 0

    def archive(files: list[str]):
        nonlocal checkpoint_index
        iteration = 1 + checkpoint_index * interval
        checkpoint_index += 1
        paths = [Path(file) for file in files]
        run_dir = paths[0].parent
        checkpoint = run_dir / f"checkpoint-{iteration:06d}"
        # The upstream writer waits for this callback before overwriting its
        # latest weights. Publish the numbered copy after all files arrive.
        with TemporaryDirectory(dir=run_dir, prefix=".checkpoint-") as staging:
            staged = Path(staging) / "weights"
            staged.mkdir()
            for path in paths:
                shutil.copy2(path, staged / path.name)
            config = {**training_config, "saved_after_iterations": iteration}
            (staged / "training-config.json").write_text(
                json.dumps(config, indent=2) + "\n", encoding="utf-8"
            )
            staged.rename(checkpoint)
        print(f"[LOCAL] Saved iteration {iteration} to {checkpoint.resolve()}", flush=True)

    return archive


def support_foot_tilted(env, command_name: str, limit_deg: float) -> torch.Tensor:
    """Termination: a foot that supports in the reference is tilted beyond limit_deg (the same rule the world
    model applies, see supermimic.utils.tracking_reward.stance_weight)."""
    from supermimic.utils.tracking_reward import stance_weight
    command = env.command_manager.get_term(command_name)
    names = list(command.cfg.body_names)
    feet = torch.tensor([i for i, n in enumerate(names) if "ankle_roll" in n], device=env.device)
    floor = command.motion.body_pos_w[:, feet, 2].min(0).values
    stance = stance_weight(command.body_pos_w, command.body_lin_vel_w, feet, floor)
    quat = command.robot_body_quat_w[:, feet]  # wxyz
    up = 1.0 - 2.0 * (quat[..., 1] ** 2 + quat[..., 2] ** 2)
    tilt = torch.arccos(up.clamp(-1.0, 1.0))
    return ((stance > 0.5) & (tilt > np.radians(limit_deg))).any(-1)


def shrunk_feet(spec_fn, margin: float):
    """spec_fn whose G1 sole capsules sit margin closer to the sole centre at every edge."""
    def build():
        spec = spec_fn()
        for side in ("left", "right"):
            geoms = [spec.geom(f"{side}_foot{k}_collision") for k in range(1, 8)]
            ends = np.array([g.fromto for g in geoms]).reshape(-1, 2, 3)
            x0, x1 = ends[..., 0].min(), ends[..., 0].max()
            y0, y1 = ends[..., 1].min(), ends[..., 1].max()
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            sx = max((x1 - x0) / 2 - margin, 0.0) / ((x1 - x0) / 2)
            sy = max((y1 - y0) / 2 - margin, 0.0) / ((y1 - y0) / 2)
            for g, e in zip(geoms, ends):
                e = e.copy()
                e[:, 0] = cx + (e[:, 0] - cx) * sx
                e[:, 1] = cy + (e[:, 1] - cy) * sy
                g.fromto = e.reshape(-1)
        return spec
    return build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run-name", default="official-maxcoord-local")
    parser.add_argument("--num-envs", type=positive_int, default=512)
    parser.add_argument("--iterations", type=positive_int, default=501)
    parser.add_argument("--wm-batch-size", type=positive_int, default=512)
    parser.add_argument("--wm-batches", type=positive_int, default=4)
    parser.add_argument("--policy-batch-size", type=positive_int, default=512)
    parser.add_argument("--history-length", type=positive_int, default=3)
    parser.add_argument("--buffer-size", type=positive_int, default=1000)
    parser.add_argument("--replay-ratio", type=positive_int, default=16)
    parser.add_argument("--save-interval", type=positive_int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--robust", action="store_true",
                        help="add the randomization a sim stress test showed this setup lacks: per-env PD "
                             "gains x0.75-1.25 and mjlab's standard tracking pushes every 1-3 s")
    parser.add_argument("--robust-scale", type=float, default=1.0,
                        help="scale the --robust ranges: 0.5 gives PD gains x0.875-1.125 and half-speed pushes")
    parser.add_argument("--action-rate-weight", type=float, default=0.1,
                        help="penalty on squared action change per step (the task's default is 0.1); higher "
                             "gives smoother joint targets, usually at some cost in tracking")
    parser.add_argument("--foot-flat-weight", type=float, default=0.0,
                        help="penalty on the tilt^2 of a reference support foot (rad^2) in the reward the policy "
                             "trains on: keeps it from balancing on the edge of its foot. 0 disables")
    parser.add_argument("--foot-lift-weight", type=float, default=0.0,
                        help="penalty on a foot that stays lower than the reference lifts it, as the squared share of "
                             "that height (1 = left on the floor): keeps steps and leg lifts from being skipped. "
                             "0 disables")
    parser.add_argument("--foot-tilt-limit", type=float, default=0.0, metavar="DEG",
                        help="a reference support foot tilted beyond this ends the episode, in the simulator and "
                             "in the world model. 0 disables")
    parser.add_argument("--foot-shrink", type=float, default=0.0, metavar="M",
                        help="train on soles this much smaller at every edge (the sole capsules moved inward), so "
                             "the real foot has that much margin left. Evaluation uses the real feet")
    args = parser.parse_args()

    motion_file = args.motion_file.resolve(strict=True)
    frame_count = validate_motion(motion_file)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig.from_task(TASK_ID)
    command = cfg.env.commands["motion"]
    options = {field.name: getattr(command, field.name) for field in fields(command)}
    options.update(motion_file=str(motion_file), sampling_mode="uniform")
    cfg.env.commands["motion"] = PublicMotionCommandCfg(**options)
    cfg.env.seed = args.seed
    robust_dr = None
    if args.robust:
        from mjlab.envs.mdp import dr
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        from mjlab.tasks.tracking import mdp as tracking_mdp
        from mjlab.tasks.tracking.tracking_env_cfg import VELOCITY_RANGE
        # Not in SimContext: the world model sees these as unexplained variation.
        k = args.robust_scale
        robust_dr = {"pd_gain_scale": (1 - 0.25 * k, 1 + 0.25 * k), "push_interval_s": (1.0, 3.0),
                     "push_velocity": {axis: (lo * k, hi * k) for axis, (lo, hi) in VELOCITY_RANGE.items()}}
        cfg.env.events["pd_gains"] = EventTermCfg(
            mode="startup", func=dr.pd_gains,
            params={"asset_cfg": SceneEntityCfg("robot"), "kp_range": robust_dr["pd_gain_scale"],
                    "kd_range": robust_dr["pd_gain_scale"]})
        cfg.env.events["push_robot"] = EventTermCfg(
            func=tracking_mdp.push_by_setting_velocity, mode="interval",
            interval_range_s=robust_dr["push_interval_s"], params={"velocity_range": robust_dr["push_velocity"]})
    cfg.env.rewards["action_rate_l2"].weight = -args.action_rate_weight  # logged env reward
    if args.foot_tilt_limit > 0:
        from mjlab.managers.termination_manager import TerminationTermCfg
        cfg.env.terminations["foot_tilt"] = TerminationTermCfg(
            func=support_foot_tilted, params={"command_name": "motion", "limit_deg": args.foot_tilt_limit})
    if args.foot_shrink > 0:
        robot = cfg.env.scene.entities["robot"]
        robot.spec_fn = shrunk_feet(robot.spec_fn, args.foot_shrink)
    cfg.env.episode_length_s = max(cfg.env.episode_length_s, frame_count / 50 + 0.5)
    torch.manual_seed(args.seed)

    runner_cfg = cfg.runner
    runner_cfg.representation = "maxcoord"
    runner_cfg.actor_obs = "proprio"
    runner_cfg.sampling_mode = "uniform"
    runner_cfg.action_rate_weight = args.action_rate_weight  # the reward the policy trains on
    runner_cfg.foot_flat_weight = args.foot_flat_weight
    runner_cfg.foot_lift_weight = args.foot_lift_weight
    runner_cfg.foot_tilt_limit_deg = args.foot_tilt_limit
    runner_cfg.run_name = args.run_name
    runner_cfg.max_iterations = args.iterations
    runner_cfg.save_interval = args.save_interval or max(1, args.iterations - 1)
    runner_cfg.buffer_size = args.buffer_size
    runner_cfg.history_length = args.history_length
    runner_cfg.replay_ratio = args.replay_ratio
    runner_cfg.wm.batch_size = args.wm_batch_size
    runner_cfg.wm.num_batches = args.wm_batches
    runner_cfg.policy.batch_size = args.policy_batch_size
    if args.buffer_size < max(runner_cfg.wm.horizon, args.history_length):
        parser.error("buffer-size must cover the world-model horizon and actor history")

    # The official runner writes local checkpoints before calling the uploader.
    os.environ["WANDB_MODE"] = "offline"
    # Torch 2.10 Inductor still reads the legacy TF32 flag at compile time.
    # Use one API consistently for this run while keeping TF32 enabled.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = args.device
    print(f"[LOCAL] {TASK_ID}, {frame_count} reference frames, output {output_dir}", flush=True)
    if frame_count > 15_000:
        print("[LOCAL] Official exporter skips ONNX for more than 15,000 frames", flush=True)
    with motion_file.open("rb") as file:
        motion_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    training_config = {
        "task_id": TASK_ID,
        "motion_file": str(motion_file),
        "motion_sha256": motion_sha256,
        "motion_frames": frame_count,
        "motion_fps": 50,
        "num_envs": args.num_envs,
        "episode_length_s": cfg.env.episode_length_s,
        "seed": args.seed,
        "device": device,
        "mjlab": version("mjlab"),
        "torch": torch.__version__,
        "runner": asdict(runner_cfg),
        "robust_dr": robust_dr,
        "foot_shrink_m": args.foot_shrink,
    }
    archive_checkpoint = local_checkpoint_writer(runner_cfg.save_interval, training_config)
    with chdir(output_dir), patch.object(
        supermimic_runner, "log_model_artifact", archive_checkpoint
    ):
        env = create_env(cfg.env, args.num_envs, device)
        validate_motion_order(motion_file, env)
        runner = supermimic_runner.SuperMimicRunner(
            env=env,
            cfg=runner_cfg,
            task_id=TASK_ID,
            registry_name=None,
            device=device,
        )
        runner.run()


if __name__ == "__main__":
    main()

