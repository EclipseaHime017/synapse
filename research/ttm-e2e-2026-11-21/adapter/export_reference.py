"""Export a 50 Hz adapter motion and its initial root pose to a SuperMimic G1 reference."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .motion import (
    FIELD_WIDTHS, FPS, G1_JOINT_NAMES, MOTION_DIM, MotionFields, RootPose, motion_to_world,
)
from .real_data import G1_XML, quaternion_matrix


def _held_velocity(series):
    # Task C differentiates through a held sample at the exclusive end, then drops that sample.
    padded = np.concatenate((series, series[-1:]), axis=0)
    return np.gradient(padded, 1 / FPS, axis=0)[:-1]


def _root_angular_velocity(mj, rotations, quaternions):
    frames = len(quaternions)
    world = np.zeros((frames, 3))
    rotation_vector = np.empty(3)
    for t in range(1, frames):
        # mju_subQuat expresses the rotation increment in the earlier root frame.
        mj.mju_subQuat(rotation_vector, quaternions[min(t + 1, frames - 1)], quaternions[t - 1])
        world[t] = rotations[t - 1] @ rotation_vector * (FPS / 2)
    if frames > 1:
        world[0] = world[1]
    return np.einsum("tji,tj->ti", rotations, world)


def _read_anchor(mj, initial_pose):
    position, orientation = (torch.as_tensor(x).detach().to(device="cpu", dtype=torch.float64)
                             for x in initial_pose)
    position = position.reshape(3) if position.shape == (1, 3) else position
    if position.shape != (3,) or not torch.isfinite(position).all():
        raise ValueError("Expected one finite initial root position")
    if orientation.ndim >= 2 and orientation.shape[0] == 1:
        orientation = orientation[0]
    if orientation.shape == (4,):
        norm = orientation.norm().item()
        if not np.isfinite(norm) or abs(norm - 1) > 0.01:
            raise ValueError("Expected a unit initial root quaternion in wxyz order")
        quat = (orientation / norm).numpy()
        rotation = quaternion_matrix(orientation)
    elif orientation.shape == (3, 3):
        rotation = orientation
        identity = torch.eye(3, dtype=rotation.dtype)
        if not (torch.allclose(rotation.T @ rotation, identity, atol=2e-4)
                and abs(torch.linalg.det(rotation).item() - 1) < 2e-4):
            raise ValueError("The initial root rotation must be a proper orthonormal matrix")
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, np.ascontiguousarray(rotation).ravel())
    else:
        raise ValueError("Expected a single 3x3 rotation matrix or a wxyz quaternion")
    return RootPose(position, rotation), quat


@torch.inference_mode()
def export_supermimic_reference(motion, initial_pose, output, *, xml=G1_XML, source="adapter"):
    """Export [T,39] or [1,T,39]. Anchor is RootPose or (xyz, wxyz) immediately before frame 0."""
    import mujoco as mj

    clip = torch.as_tensor(motion).detach().to(device="cpu", dtype=torch.float64)
    if clip.ndim == 3 and clip.shape[0] == 1:
        clip = clip[0]
    if clip.ndim != 2 or clip.shape[1] != MOTION_DIM or len(clip) < 2 or not torch.isfinite(clip).all():
        raise ValueError("A SuperMimic reference requires at least two finite 39-channel frames")
    anchor, previous_quat = _read_anchor(mj, initial_pose)
    world = motion_to_world(clip, anchor)
    root_pos, root_rot = world.root_position.numpy(), world.root_rotation.numpy()

    model = mj.MjModel.from_xml_path(str(Path(xml).resolve()))
    joint_names = [model.joint(i).name for i in range(1, model.njnt)]
    body_names = [model.body(i).name for i in range(1, model.nbody)]
    if (model.nq != 36 or model.nv != 35 or model.nbody != 31 or model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
            or set(joint_names) != set(G1_JOINT_NAMES) or body_names[0] != "pelvis"):
        raise ValueError("Expected a free-base G1 with the named 29 joints and 30 rigid bodies")

    joint = world.joints.numpy()[:, [G1_JOINT_NAMES.index(name) for name in joint_names]]
    joint_vel = _held_velocity(joint)
    root_vel = _held_velocity(root_pos)
    quat = np.empty((len(clip), 4))
    for t, rotation in enumerate(root_rot):
        mj.mju_mat2Quat(quat[t], np.ascontiguousarray(rotation).ravel())
        if np.dot(previous_quat, quat[t]) < 0:
            quat[t] *= -1
        previous_quat = quat[t]
    local_omega = _root_angular_velocity(mj, root_rot, quat)

    body_pos = np.empty((len(clip), len(body_names), 3), np.float32)
    body_quat = np.empty((*body_pos.shape[:2], 4), np.float32)
    body_lin_vel, body_ang_vel = np.empty_like(body_pos), np.empty_like(body_pos)
    data = mj.MjData(model)
    root_id = model.jnt_bodyid[0]
    for t in range(len(clip)):
        data.qpos[:3], data.qpos[3:7] = root_pos[t], quat[t]
        data.qpos[model.jnt_qposadr[1:]] = joint[t]
        data.qvel[:3], data.qvel[3:6] = root_vel[t], local_omega[t]
        data.qvel[model.jnt_dofadr[1:]] = joint_vel[t]
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_comVel(model, data)
        body_pos[t], body_quat[t] = data.xpos[1:], data.xquat[1:]
        # Shift spatial velocities from the subtree COM to each link origin in world axes.
        omega = data.cvel[1:, :3]
        body_ang_vel[t] = omega
        body_lin_vel[t] = data.cvel[1:, 3:] + np.cross(omega, data.xpos[1:] - data.subtree_com[root_id])

    arrays = dict(joint_pos=joint.astype(np.float32), joint_vel=joint_vel.astype(np.float32),
                  body_pos_w=body_pos, body_quat_w=body_quat, body_lin_vel_w=body_lin_vel,
                  body_ang_vel_w=body_ang_vel)
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("The reconstructed trajectory or its velocities overflow the NPZ format")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays, fps=np.array([FPS], np.float32), input_fps=np.array([FPS], np.float32),
                            source=np.array(str(source)), joint_names=np.asarray(joint_names), body_names=np.asarray(body_names))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def export_packed_motion(input_path, output_path, *, initial_path=None, xml=G1_XML):
    """Accept a published paired clip or a saved prediction with the same motion field."""
    input_path, output_path = Path(input_path), Path(output_path)
    anchor_path = Path(initial_path) if initial_path is not None else input_path
    if output_path.resolve() in (input_path.resolve(), anchor_path.resolve()):
        raise ValueError("Choose an output path distinct from the motion and anchor inputs")
    with np.load(input_path, allow_pickle=False) as data:
        if "fps" in data and float(data["fps"].item()) != FPS:
            raise ValueError("Adapter reference export requires a 50 Hz input")
        if "field_widths" in data and tuple(data["field_widths"]) != FIELD_WIDTHS:
            raise ValueError("Unexpected 39-channel field widths")
        if "field_names" in data and tuple(data["field_names"]) != MotionFields._fields:
            raise ValueError("Unexpected 39-channel field order")
        motion = data["motion"]
        if "joint_names" in data:
            names = data["joint_names"].tolist()
            if len(names) != len(G1_JOINT_NAMES) or set(names) != set(G1_JOINT_NAMES):
                raise ValueError("Incomplete or ambiguous G1 joint names")
            order = [names.index(name) for name in G1_JOINT_NAMES]
            motion = np.concatenate((motion[..., order], motion[..., len(order):]), axis=-1)
    with np.load(anchor_path, allow_pickle=False) as data:
        anchor = data["initial_root_position"], data["initial_root_quat_wxyz"]
    return export_supermimic_reference(motion, anchor, output_path, xml=xml, source=input_path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--initial-pose", type=Path, help="NPZ with initial_root_position and initial_root_quat_wxyz")
    parser.add_argument("--xml", type=Path, default=G1_XML)
    args = parser.parse_args()
    print(export_packed_motion(args.motion, args.output, initial_path=args.initial_pose, xml=args.xml))
