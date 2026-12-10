"""G1 rollout metrics on the paired clock. Stance masks always come from held reference motion."""

import mujoco as mj
import numpy as np
import torch

from .bounded_pair import spike_stats
from .motion import G1_JOINT_NAMES, RootPose, motion_to_world, unpack_motion
from .real_data import BODY_NAMES, G1_XML, quaternion_matrix, sole_kinematics
from .rollout import score_rollout


def speed_distribution(motion):
    speeds = unpack_motion(motion.double()).local_vel_xy.norm(dim=-1)
    return dict(speed_mean=float(speeds.mean()), speed_sd=float(speeds.std(unbiased=False)),
                speed_p50=float(speeds.quantile(.50)), speed_p90=float(speeds.quantile(.90)),
                speed_p95=float(speeds.quantile(.95)), stationary_pct=100*float((speeds < .1).double().mean()),
                moving_pct=100*float((speeds > .3).double().mean()))


class FootEvaluator:
    def __init__(self, xml=G1_XML):
        self.xml = xml
        self.model = mj.MjModel.from_xml_path(str(xml))
        self.data = mj.MjData(self.model)
        self.address = [self.model.joint(j).qposadr.item() for j in G1_JOINT_NAMES]
        self.feet = [self.model.body(b).id for b in BODY_NAMES[1:]]

    def horizontal_speed(self, motion, anchor_xyz, anchor_quat, previous_joints):
        xyz, quat = (torch.as_tensor(x).double() for x in (anchor_xyz, anchor_quat))
        world = motion_to_world(motion.double(), RootPose(xyz, quaternion_matrix(quat)))
        n = len(motion)+1
        positions = np.empty((n, 2, 3))
        rotations = np.empty((n, 2, 3, 3))
        poses = np.empty((n, self.model.nq))
        poses[0, :3], poses[0, 3:7], poses[0, self.address] = xyz, quat, previous_joints
        poses[1:, :3], poses[1:, self.address] = world.root_position, world.joints
        for i, rot in enumerate(world.root_rotation.numpy(), start=1):
            mj.mju_mat2Quat(poses[i, 3:7], np.ascontiguousarray(rot).ravel())
        for i, pose in enumerate(poses):
            self.data.qpos[:] = pose
            mj.mj_kinematics(self.model, self.data)
            positions[i] = self.data.xpos[self.feet]
            rotations[i] = self.data.xmat[self.feet].reshape(2, 3, 3)
        _, velocity = sole_kinematics(torch.from_numpy(positions), torch.from_numpy(rotations), xml=self.xml)
        return velocity[..., :2].norm(dim=-1)


def trajectory_metrics(motion, previous, xyz, quat, contact, feet):
    slip = feet.horizontal_speed(motion, xyz, quat, previous)
    if not contact.any(0).all():
        raise ValueError("each foot needs labeled stance intervals for its skid metric")
    spikes = spike_stats(motion[:, :29], previous)
    return dict(**speed_distribution(motion), skid_mean=float(slip[contact].mean()),
                skid_left=float(slip[:,0][contact[:,0]].mean()), skid_right=float(slip[:,1][contact[:,1]].mean()),
                skid_p95=float(slip[contact].quantile(.95)),
                frames_over_8=spikes["frames_over_8"], max_joint_speed=spikes["max_rad_s"])


def compare(pred, truth, commit):
    scores = score_rollout(pred, truth, commit=commit)
    delta = (unpack_motion(pred.double()).yaw_delta-unpack_motion(truth.double()).yaw_delta).flatten()
    yaw_deg = torch.rad2deg(delta.cumsum(0))
    return dict(joint_rmse=scores.joint_rmse_rad, local_vel_rmse=scores.root_local_velocity_rmse_m_s,
                world_vel_rmse=scores.root_world_velocity_rmse_m_s, yaw_end_signed_deg=float(yaw_deg[-1]),
                yaw_end_abs_deg=float(yaw_deg[-1].abs()), yaw_rmse_deg=float(yaw_deg.square().mean().sqrt()),
                seam_joint_rms=scores.seam_jump_rms_rad, seam_truth_rms=scores.seam_truth_rms_rad,
                seam_error_rmse=scores.seam_jump_error_rmse_rad)
