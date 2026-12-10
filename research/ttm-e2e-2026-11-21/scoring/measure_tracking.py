"""Measure uninterrupted world-frame tracking and load-bearing sole slip."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def stats(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), rms=float(np.sqrt(np.mean(x*x))),
                p50=float(np.median(x)), p95=float(np.percentile(x,95)), maximum=float(x.max()))


def first_true(x, rate):
    hits = np.flatnonzero(x)
    return float(hits[0] / rate) if len(hits) else None


def measure(reference, rollout):
    b = rollout
    rate = float(b["fps"].item())
    frames = b["reference_frame"]
    assert rate==50 and np.array_equal(frames,np.arange(len(frames)))
    assert len(b["actions"]) == len(frames)-1
    for key in ("joint_names","body_names"):
        np.testing.assert_array_equal(b[key],reference[key])
    ref = reference["body_pos_w"][frames].astype(float)
    obs = b["body_pos_w"].astype(float)
    q = b["joint_pos"].astype(float) - reference["joint_pos"][frames]
    err = obs-ref
    root = b["body_names"].tolist().index("pelvis")
    root_error = err[:,root]
    rel_error = err - root_error[:,None,:]
    rr = Rotation.from_quat(reference["body_quat_w"][frames,root][:,[1,2,3,0]])
    pr = Rotation.from_quat(b["body_quat_w"][:,root][:,[1,2,3,0]])
    tilt = np.degrees(np.arccos(np.clip(pr.as_matrix()[:,2,2],-1,1)))
    cond = (obs[:,root,2]<0.42) | (tilt>60)
    confirmed = np.convolve(cond.astype(int), np.ones(5,dtype=int), "valid")>=5 if len(cond)>=5 else np.array([],bool)
    fall = bool(b["physical_fall"].item())
    assert fall == bool(confirmed.any())
    native_z = abs(root_error[:,2])>0.25
    native_ori = abs(rr.as_matrix()[:,2,2]-pr.as_matrix()[:,2,2])>0.8
    native = native_z|native_ori
    slips = {}
    for side_i, side in enumerate(("left","right")):
        body = b["body_names"].tolist().index(f"{side}_ankle_roll_link")
        offset = b["contact_pos"][:,side_i]-obs[:,body,None,:]
        omega = b["foot_ang_w"][:,side_i,None,:]
        velocity = b["foot_lin_w"][:,side_i,None,:]+np.cross(omega,offset)
        found = b["contact_found"][:,side_i]>0
        weights = np.where(found,abs(b["contact_force"][:,side_i,:,2]),0)
        force = weights.sum(-1)
        stance = force>10
        planar_speed = np.linalg.norm(velocity[:,:,:2],axis=-1)
        speed = (planar_speed*weights).sum(1) / np.maximum(force,1e-12)
        active = speed[stance]
        integrated = float(np.sum(active)/rate)
        slips[side] = dict(contact_frames=int(stance.sum()), contact_s=float(stance.sum()/rate),
                           vertical_force_peak_N=float(force.max()), speed_m_s=stats(active) if len(active) else None,
                           fraction_over_10cm_s=float(np.mean(active>0.1)) if len(active) else None,
                           integrated_contact_slip_m=integrated)
    ref_range = np.ptp(ref[:,root,:2],axis=0)
    tracked_names = ["pelvis","left_hip_roll_link","left_knee_link","left_ankle_roll_link",
                     "right_hip_roll_link","right_knee_link","right_ankle_roll_link","torso_link",
                     "left_shoulder_roll_link","left_elbow_link","left_wrist_yaw_link",
                     "right_shoulder_roll_link","right_elbow_link","right_wrist_yaw_link"]
    ids = [b["body_names"].tolist().index(name) for name in tracked_names]
    return dict(fps=rate, frames=len(frames), reference_frames=len(reference["joint_pos"]),
                coverage_s=float(len(frames)/rate), last_frame_s=float(frames[-1]/rate),
                actor_steps=len(b["actions"]), resets_during_tracking=0, physical_falls=int(fall),
                physical_fall_onset_s=first_true(confirmed,rate), physical_fall_confirmation_s=first_true(confirmed,rate)+4/rate if fall else None,
                native_termination_frames=int(native.sum()), first_native_termination_s=first_true(native,rate),
                native_height_violation_frames=int(native_z.sum()),native_orientation_violation_frames=int(native_ori.sum()),
                min_pelvis_z_m=float(obs[:,root,2].min()), max_pelvis_tilt_deg=float(tilt.max()),
                world_body_error_m=stats(np.linalg.norm(err,axis=-1)),
                root_relative_body_error_m=stats(np.linalg.norm(rel_error,axis=-1)),
                world_tracked_14_error_m=stats(np.linalg.norm(err[:,ids],axis=-1)),
                joint_abs_error_rad=stats(abs(q)), joint_rms_deg=float(np.rad2deg(np.sqrt(np.mean(q*q)))),
                pelvis_xy_error_m=stats(np.linalg.norm(root_error[:,:2],axis=-1)),
                pelvis_final_xy_offset_m=root_error[-1,:2].tolist(),pelvis_final_xy_error_m=float(np.linalg.norm(root_error[-1,:2])),
                pelvis_angular_error_deg=stats(np.rad2deg((rr.inv()*pr).magnitude())),
                reference_xy_span_m=ref_range.tolist(),observed_xy_span_m=np.ptp(obs[:,root,:2],axis=0).tolist(),
                per_body_world_mpjpe_m={str(name):float(np.linalg.norm(err[:,i],axis=1).mean()) for i,name in enumerate(b["body_names"])},
                foot_slip=slips)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("motion","rollout","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    with np.load(args.motion) as ref, np.load(args.rollout) as obs:
        out=measure(ref,obs)
    out["motion_sha256"]=hashlib.sha256(args.motion.read_bytes()).hexdigest()
    out["rollout_sha256"]=hashlib.sha256(args.rollout.read_bytes()).hexdigest()
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:out[k] for k in ("frames","physical_falls","world_body_error_m","joint_rms_deg","foot_slip")},indent=2))
