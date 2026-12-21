"""PPO stand policy for the G1: mjlab's flat velocity task with the command pinned at zero.

Deployment runs it before, between and after dances (BALANCE). It is an infinite-horizon state: no
clock and no reference, episode time-outs are bootstrapped, so standing for an hour is the same task as
standing for a minute.

The actor sees exactly the proprio history the dance (SuperMimic) policies see -- projected gravity,
IMU angular velocity, joint positions (with encoder bias), joint velocities, last action; 10 frames,
term-major -- so control passes between them without touching the history. Gains, action scale and
default pose are mjlab's G1 ones, the same as the dances'. Resets start away from the stance and with
velocity, like a robot that has just finished a dance; pushes every 1-3 s, PD gains x0.75-1.25. The
posture reward holds the default stance, where the dances start and end.

  envs/sim/bin/python -m train.stand --log-root DIR [--iterations N] [--num-envs N] [--seed S]
  envs/sim/bin/python -m train.stand --log-root DIR --resume DIR/g1_stand/<run>/model_1500.pt   # go on to --iterations
  envs/sim/bin/python -m train.stand --stamp policy_stand.onnx   # add what deploy checks (./train.sh stand does)
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

TASK_ID = "Synapse-Stand-G1"
HISTORY = 10
# Proprio noise (uniform half-widths), as SuperMimic's PROPRIO_NOISE_HALF_WIDTHS.
NOISE = {"projected_gravity": 0.05, "base_ang_vel": 0.2, "joint_pos": 0.01, "joint_vel": 0.5}


def stand_env_cfg(play: bool = False):
  import mjlab.envs.mdp as mdp
  from mjlab.envs.mdp import dr
  from mjlab.managers.event_manager import EventTermCfg
  from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg
  from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
  from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
  from mjlab.utils.noise import UniformNoiseCfg as Unoise

  cfg = unitree_g1_flat_env_cfg(play=play)

  def term(name, func, **params):
    noise = NOISE.get(name, 0.0)
    return ObservationTermCfg(func=func, params=params or {},
                              noise=Unoise(n_min=-noise, n_max=noise) if noise else None)

  cfg.observations["actor"] = ObservationGroupCfg(
    terms={
      "projected_gravity": term("projected_gravity", mdp.projected_gravity),
      "base_ang_vel": term("base_ang_vel", mdp.builtin_sensor, sensor_name="robot/imu_ang_vel"),
      "joint_pos": term("joint_pos", mdp.joint_pos_rel, biased=True),
      "joint_vel": term("joint_vel", mdp.joint_vel_rel),
      "actions": term("actions", mdp.last_action),
    },
    concatenate_terms=True,
    enable_corruption=not play,
    history_length=HISTORY,
  )

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges = replace(twist.ranges, lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0), heading=None)
  twist.rel_standing_envs = 1.0
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0
  twist.heading_command = False  # no heading to turn back to
  cfg.curriculum.pop("command_vel", None)

  # Hold the dances' stance. mjlab's standing tolerance (0.05 rad on every joint) is meant for the few
  # standing envs of a walking task: off the stance by a little, exp(-mean(err^2 / std^2)) is already ~0,
  # so with every env standing the policy got no posture signal at all and sat back into a crouch with the
  # waist at its limit. Use the walking tolerances, which still give a gradient there, and weigh it more.
  pose = cfg.rewards["pose"]
  pose.params["std_standing"] = dict(pose.params["std_walking"])
  pose.weight = 2.0

  # Start like a robot that has just finished a dance: off the stance and moving.
  cfg.events["reset_robot_joints"].params.update(position_range=(-0.1, 0.1), velocity_range=(-0.5, 0.5))
  cfg.events["reset_base"].params["velocity_range"] = {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-0.3, 0.3)}
  cfg.events["pd_gains"] = EventTermCfg(
    mode="startup", func=dr.pd_gains,
    params={"asset_cfg": SceneEntityCfg("robot"), "kp_range": (0.75, 1.25), "kd_range": (0.75, 1.25)})
  return cfg


def register() -> None:
  from mjlab.tasks.registry import list_tasks, register_mjlab_task
  from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
  from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

  import mjlab.tasks  # noqa: F401  (the built-in tasks first)

  if TASK_ID in list_tasks():
    return
  rl = unitree_g1_ppo_runner_cfg()
  rl.experiment_name = "g1_stand"
  register_mjlab_task(task_id=TASK_ID, env_cfg=stand_env_cfg(), play_env_cfg=stand_env_cfg(play=True),
                      rl_cfg=rl, runner_cls=VelocityOnPolicyRunner)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--log-root", type=Path)
  p.add_argument("--iterations", type=int, default=3000)
  p.add_argument("--num-envs", type=int, default=4096)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--save-interval", type=int, default=250)
  p.add_argument("--check", action="store_true", help="build the env, step it once and print the actor input layout")
  p.add_argument("--stamp", type=Path, metavar="ONNX", help="add the history length and control dt to an exported ONNX")
  p.add_argument("--resume", type=Path, metavar="MODEL", help="go on from model_N.pt of a run under --log-root up to "
                 "--iterations (a new run folder next to it)")
  args = p.parse_args()
  if args.stamp:
    stamp(args.stamp)
    return
  if args.log_root is None:
    p.error("--log-root is required")

  register()
  from mjlab.scripts.train import TrainConfig, launch_training

  train = TrainConfig.from_task(TASK_ID)
  env = replace(train.env, scene=replace(train.env.scene, num_envs=args.num_envs if not args.check else 4))
  agent = replace(train.agent, max_iterations=args.iterations, seed=args.seed, save_interval=args.save_interval,
                  run_name="stand", logger="tensorboard")
  if args.resume:
    import re

    done = int(args.resume.stem.split("_")[-1])
    if args.resume.parent.parent.resolve() != (args.log_root / agent.experiment_name).resolve() or done >= args.iterations:
      p.error(f"--resume takes model_N.pt (N < --iterations) of a run in {args.log_root / agent.experiment_name}")
    agent = replace(agent, resume=True, load_run=re.escape(args.resume.parent.name) + "$",
                    load_checkpoint=re.escape(args.resume.name) + "$", max_iterations=args.iterations - done)
  train = replace(train, env=env, agent=agent, log_root=str(args.log_root.resolve()))
  if args.check:
    check(train)
    return
  launch_training(TASK_ID, train)


def stamp(path: Path) -> None:
  """mjlab's velocity export leaves out what deploy.policy.OnnxStandPolicy checks: the actor's history
  lengths and the control period. Add them from this task's config."""
  import onnx

  cfg = stand_env_cfg(play=True)
  actor = cfg.observations["actor"]
  meta = {"observation_history_lengths": ",".join(str(actor.history_length) for _ in actor.terms),
          "control_dt": f"{cfg.sim.mujoco.timestep * cfg.decimation:g}"}
  model = onnx.load(str(path))
  have = {e.key for e in model.metadata_props}
  for key, value in meta.items():
    if key not in have:
      model.metadata_props.append(onnx.StringStringEntryProto(key=key, value=value))
  onnx.save(model, str(path))
  print(f"{path}: {meta}")


def check(train) -> None:
  """Build the env on the GPU, take one step, and show what the actor sees."""
  import torch
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(cfg=train.env, device="cuda:0" if torch.cuda.is_available() else "cpu")
  obs, _ = env.reset()
  manager = env.observation_manager
  print("actor terms:", manager.active_terms["actor"], "dims:", manager.group_obs_term_dim["actor"])
  print("actor obs", tuple(obs["actor"].shape), "critic obs", tuple(obs["critic"].shape))
  action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
  obs, reward, *_ = env.step(action)
  print("one step ok, reward", reward.tolist())
  print("command", env.command_manager.get_command("twist").tolist())
  env.close()


if __name__ == "__main__":
  main()
