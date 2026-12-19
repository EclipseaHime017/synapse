"""Track a reference motion with a trained actor in the training simulator, from frame 0, and record the states."""
import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_env_cfg
from supermimic.representations import extract_actor_goal
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.train_utils import create_env
from supermimic.tasks.task_spec import build_actor_obs_td

from train.train import TASK_ID, PublicMotionCommandCfg, shrunk_feet, validate_motion_order


def ground_sensors():
    # Each capsule gets its strongest foot-to-floor contact, in world coordinates.
    return tuple(ContactSensorCfg(
        name=f"sole_{side}", primary=ContactMatch(mode="geom", pattern=f"{side}_foot[1-7]_collision", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force", "pos", "normal", "tangent"), reduce="maxforce", num_slots=1,
        global_frame=True,
    ) for side in ("left","right"))


def record_frame(robot, origin, sensors, feet, out):
    state = robot.data
    out["joint_pos"].append(state.joint_pos[0].cpu().numpy().copy())
    out["joint_vel"].append(state.joint_vel[0].cpu().numpy().copy())
    out["body_pos_w"].append((state.body_link_pos_w[0]-origin).cpu().numpy().copy())
    out["body_quat_w"].append(state.body_link_quat_w[0].cpu().numpy().copy())
    out["foot_lin_w"].append(state.body_link_lin_vel_w[0,feet].cpu().numpy().copy())
    out["foot_ang_w"].append(state.body_link_ang_vel_w[0,feet].cpu().numpy().copy())
    values = [s.data for s in sensors]
    for key in ("found", "pos", "force"):
        value = torch.stack([getattr(v,key)[0] for v in values])
        if key == "pos":
            value = value - origin
        out[f"contact_{key}"].append(value.cpu().numpy().copy())


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("motion","checkpoint","out"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--training-reference", type=Path,
                   help="Original reference used to train this checkpoint, for evaluation on a different motion")
    p.add_argument("--simulation-seed", type=int, help="Seed for play-mode startup randomization")
    p.add_argument("--open-loop", action="store_true",
                   help="Baseline without the policy: each step commands the next reference frame's joint "
                        "angles as PD targets (same environment, gains and start state)")
    p.add_argument("--fall-height-margin", type=float,
                   help="Count a fall when the pelvis is this far below the reference pelvis height "
                        "(default: below an absolute 0.42 m, which flags deliberate deep squats)")
    stress = p.add_argument_group("stress test: perturb the training simulator (all off by default)")
    stress.add_argument("--stress-delay", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="actuator command delay in physics steps (5 ms each), sampled by mjlab")
    stress.add_argument("--stress-gain", type=float, help="scale every actuator's PD stiffness and damping")
    stress.add_argument("--stress-push", type=float,
                        help="every 1-3 s offset the base xy velocity by up to this much (m/s)")
    stress.add_argument("--stress-wrist-mass", type=float, help="add this mass (kg) to each wrist_yaw_link")
    stress.add_argument("--stress-foot-shrink", type=float, metavar="M",
                        help="soles this much smaller at every edge: a policy that stands on its foot's edge falls")
    duration = p.add_mutually_exclusive_group()
    duration.add_argument("--frames", type=int, default=3000)
    duration.add_argument("--all-frames", action="store_true", help="Evaluate the entire supplied reference")
    args = p.parse_args()
    saved = json.loads((args.checkpoint/"training-config.json").read_text())
    training_motion = args.training_reference or args.motion
    training_hash = hashlib.sha256(training_motion.read_bytes()).hexdigest()
    evaluation_hash = hashlib.sha256(args.motion.read_bytes()).hexdigest()
    if saved["motion_sha256"] != training_hash:
        raise ValueError("Training reference SHA-256 differs from the checkpoint's training configuration")
    with (args.checkpoint / "actor.pt").open("rb") as actor_file:
        actor_hash = hashlib.file_digest(actor_file, "sha256").hexdigest()
    with (args.checkpoint / "world_model.pt").open("rb") as world_file:
        world_model_hash = hashlib.file_digest(world_file, "sha256").hexdigest()
    cfg = load_env_cfg(TASK_ID, play=True)
    assert "push_robot" not in cfg.events
    assert all(cfg.events[k].mode=="startup" for k in ("foot_friction","base_com","encoder_bias"))
    cmd = cfg.commands["motion"]
    opts = {f.name:getattr(cmd,f.name) for f in fields(cmd)}
    opts.update(motion_file=str(args.motion.resolve()), sampling_mode="start",
                pose_range={}, velocity_range={}, joint_position_range=(0.,0.))
    cfg.commands["motion"] = PublicMotionCommandCfg(**opts)
    cfg.terminations = {}
    cfg.auto_reset = False
    simulation_seed = saved["seed"] if args.simulation_seed is None else args.simulation_seed
    cfg.seed = simulation_seed
    cfg.scene.sensors = (*cfg.scene.sensors, *ground_sensors())
    cfg.observations["actor"].enable_corruption = False
    stress = {k: v for k, v in vars(args).items() if k.startswith("stress_") and v is not None}
    if args.stress_delay or args.stress_gain:
        import dataclasses
        robot_cfg = cfg.scene.entities["robot"]
        actuators = []
        for a in robot_cfg.articulation.actuators:
            kw = {}
            if args.stress_delay:
                kw.update(delay_min_lag=args.stress_delay[0], delay_max_lag=args.stress_delay[1])
            if args.stress_gain:
                kw.update(stiffness=a.stiffness * args.stress_gain, damping=a.damping * args.stress_gain)
            actuators.append(dataclasses.replace(a, **kw))
        robot_cfg.articulation = dataclasses.replace(robot_cfg.articulation, actuators=tuple(actuators))
    if args.stress_foot_shrink:
        robot_cfg = cfg.scene.entities["robot"]
        robot_cfg.spec_fn = shrunk_feet(robot_cfg.spec_fn, args.stress_foot_shrink)
    pushes = []  # (recorded frame that first shows the push, world-frame velocity offset)
    actions = []
    if args.stress_push or args.stress_wrist_mass:
        import mjlab.envs.mdp as env_mdp
        from mjlab.envs.mdp import dr
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        if args.stress_push:
            v = args.stress_push

            def recorded_push(env, env_ids, velocity_range):
                # Read qvel: root_link_vel_w is derived and stale until the next forward pass.
                qvel = env.sim.data.qvel
                adr = env.scene["robot"].indexing.free_joint_v_adr[:2]
                before = qvel[0, adr].clone()
                env_mdp.push_by_setting_velocity(env, env_ids, velocity_range)
                pushes.append((len(actions), *(qvel[0, adr] - before).tolist()))

            cfg.events["push_robot"] = EventTermCfg(
                func=recorded_push, mode="interval", interval_range_s=(1.0, 3.0),
                params={"velocity_range": {"x": (-v, v), "y": (-v, v)}})
        if args.stress_wrist_mass:
            m = args.stress_wrist_mass
            cfg.events["wrist_mass"] = EventTermCfg(
                mode="startup", func=dr.body_mass,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("left_wrist_yaw_link", "right_wrist_yaw_link")),
                        "operation": "add", "ranges": (m, m)})
    device = "cuda:0"
    torch.manual_seed(simulation_seed)
    env = create_env(cfg, 1, device)
    try:
        validate_motion_order(args.motion, env)
        raw = env.unwrapped
        # build_world_model resets the wrapper to inspect observation dimensions.
        # Complete that setup before writing the one measured initial state.
        cfg_runner = load_runner_cfg({"runner_cfg":saved["runner"]})
        wm = build_world_model(cfg_runner,env,device)
        wm.load_bundle(torch.load(args.checkpoint/"world_model.pt",map_location=device))
        wm.dynamics.eval()
        actor = build_actor(cfg_runner,wm,device)
        actor.load_state_dict(torch.load(args.checkpoint/"actor.pt",map_location=device))
        actor.set_slot_mix({"motion":1.0})
        actor.eval()
        command = raw.command_manager.get_term("motion")
        robot = raw.scene["robot"]
        origin = raw.scene.env_origins[0]
        assert abs(raw.step_dt-0.02)<1e-9
        sensors = [raw.scene[f"sole_{side}"] for side in ("left","right")]
        assert all(len(s.primary_names)==7 for s in sensors)
        feet = [robot.body_names.index(f"{side}_ankle_roll_link") for side in ("left","right")]
        with np.load(args.motion) as data:
            reference_frames = len(data["joint_pos"])
            n = reference_frames if args.all_frames else min(args.frames, reference_frames)
            assert n>=2 and robot.body_names[0]=="pelvis"
            def first(key):
                return torch.as_tensor(data[key][0:1],device=device)
            root = torch.cat([first("body_pos_w")[:,0]+origin, first("body_quat_w")[:,0],
                              first("body_lin_vel_w")[:,0], first("body_ang_vel_w")[:,0]],dim=-1)
            initial_q = first("joint_pos")
            robot.write_root_state_to_sim(root)
            robot.write_joint_state_to_sim(initial_q, first("joint_vel"))
        # The standard wrapper has initialized this one environment. Align that initial
        # state and the command clock to exactly frame zero before any control action.
        robot.reset()
        raw.scene.write_data_to_sim()
        raw.sim.forward()
        command.time_steps.zero_()
        command.update_relative_body_poses()
        raw.sim.sense()
        obs = raw.observation_manager.compute(update_history=True)
        torch.testing.assert_close(robot.data.joint_pos,initial_q,atol=1e-5,rtol=0)
        torch.testing.assert_close(robot.data.root_link_pos_w,root[:,:3],atol=1e-5,rtol=0)
        sim_context = wm.sim_context.read(raw)
        keys = ("joint_pos","joint_vel","body_pos_w","body_quat_w","foot_lin_w","foot_ang_w",
                "contact_found","contact_pos","contact_force")
        state = {k:[] for k in keys}
        frames, history = [], None
        bad_streak = 0
        if args.open_loop:
            term = raw.action_manager.get_term(raw.action_manager.active_terms[0])
            assert list(term.target_names) == list(robot.joint_names)
            with np.load(args.motion) as ref_file:
                ref_q = torch.as_tensor(ref_file["joint_pos"], dtype=torch.float32, device=device)
        if args.fall_height_margin is not None:
            with np.load(args.motion, allow_pickle=False) as ref_file:
                pelvis = ref_file["body_names"].tolist().index("pelvis")
                min_height = ref_file["body_pos_w"][:, pelvis, 2] - args.fall_height_margin
        else:
            min_height = np.full(n, 0.42)
        for i in range(n):
            current = int(command.time_steps.item())
            assert current == i, (current,i)
            frames.append(current)
            record_frame(robot, origin, sensors, feet, state)
            height = state["body_pos_w"][-1][0,2]
            w,x,y,z = state["body_quat_w"][-1][0]
            upright = 1-2*(x*x+y*y)
            bad_streak = bad_streak+1 if height<min_height[i] or upright<0.5 else 0
            if bad_streak >= 5 or i == n-1:
                break
            rep = wm.representation.represent(obs["full_state"])
            sensor = wm.representation.compute_actor_sensor(rep,sim_context,sim_actor_obs=obs["actor"])
            history = sensor.unsqueeze(1).repeat(1,cfg_runner.history_length,1) if history is None else torch.cat((history[:,1:],sensor[:,None]),dim=1)
            if args.open_loop:
                act = (ref_q[i+1:i+2] - term.offset) / term.scale
            else:
                act = actor(build_actor_obs_td({"motion":extract_actor_goal(obs["goal"])},history))
            if not torch.isfinite(act).all():
                raise RuntimeError(f"Non-finite motion actor output at frame {i}")
            actions.append(act[0].cpu().numpy().copy())
            obs, _, dones, _ = env.step(act)
            assert not dones.item(), "Unexpected reset"
        data = {k:np.stack(v) for k,v in state.items()}
        data.update(actions=np.stack(actions), reference_frame=np.array(frames), fps=np.array(50),
                    joint_names=np.array(robot.joint_names), body_names=np.array(robot.body_names),
                    contact_geom_names=np.array([s.primary_names for s in sensors]),
                    physical_fall=np.array(bad_streak>=5), open_loop=np.array(args.open_loop),
                    fall_height_margin=np.array(np.nan if args.fall_height_margin is None else args.fall_height_margin), checkpoint_iteration=np.array(saved["saved_after_iterations"]),
                    training_reference_sha256=training_hash, evaluation_reference_sha256=evaluation_hash,
                    actor_sha256=actor_hash, world_model_sha256=world_model_hash, simulator_seed=simulation_seed,
                    normalized_startup_context=sim_context.detach().cpu().numpy().copy(),
                    requested_reference_frames=np.array(n), stress=np.array(json.dumps(stress)),
                    pushes=np.array(pushes, dtype=np.float32).reshape(-1, 3))
        assert all(np.isfinite(data[k]).all() for k in (*keys,"actions"))
        tmp = args.out.with_suffix(".partial.npz")
        np.savez_compressed(tmp,**data)
        tmp.replace(args.out)
        print(f"Recorded {len(frames)} states, {len(actions)} actions, fall={bad_streak>=5}",flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
