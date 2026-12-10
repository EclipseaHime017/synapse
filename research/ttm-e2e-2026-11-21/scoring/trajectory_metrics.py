"""Re-score matched G1 poses on the recorded 50 Hz clock without replaying physics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def distances(vectors):
    return np.linalg.norm(vectors, axis=-1)


def distribution(values):
    return dict(mean=float(np.mean(values)), rms=rms(values), p95=float(np.percentile(values, 95)),
                maximum=float(np.max(values)))


def yaw_from_wxyz(quat):
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    w, x, y, z = quat.T
    forward_x, forward_y = 1-2*(y*y+z*z), 2*(x*y+w*z)
    side_x, side_y = 1-2*(x*x+z*z), 2*(w*z-x*y)
    return np.unwrap(np.where(np.hypot(forward_x,forward_y)>1e-7,
                              np.arctan2(forward_y,forward_x), np.arctan2(side_y,side_x)))


def rotate_xy(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c*xy[...,0]-s*xy[...,1], s*xy[...,0]+c*xy[...,1]), axis=-1)


def twist(xy, yaw, fps):
    # Same convention as adapter.world_to_motion: the heading at the end of each interval.
    return np.column_stack((rotate_xy(np.diff(xy, axis=0)*fps, -yaw[1:]), np.diff(yaw)*fps))


def local_points(points, quats):
    q = quats / np.linalg.norm(quats, axis=-1, keepdims=True)
    u, w = q[:,None,1:], q[:,None,:1]
    cross = np.cross(u,points)
    return points - 2*w*cross + 2*np.cross(u,cross)


def align_se2(actual, ref):
    a, b = actual.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((actual-a).T @ (ref-b))
    flip = np.eye(2)
    flip[-1,-1] = np.sign(np.linalg.det(u @ vt))
    rot = u @ flip @ vt  # row vectors, proper rotation, unit scale
    translation = b-a@rot
    residual = distances(actual@rot+translation-ref)
    return dict(**distribution(residual), endpoint=float(residual[-1]),
                rotation_deg=float(np.degrees(np.arctan2(rot[0,1],rot[0,0]))),
                rotation_row_matrix=rot.tolist(), translation_m=translation.tolist(),scale=1.0)


def window_drift(ref_xy, act_xy, ref_yaw, act_yaw, fps):
    stride = int(5*fps)
    segments, errors, translation_errors = [], [], []
    for start in range(0,len(ref_xy)-1,stride):
        end = min(start+stride,len(ref_xy)-1)
        a = act_xy[start:end+1]-act_xy[start]
        b = ref_xy[start:end+1]-ref_xy[start]
        mismatch = distances(rotate_xy(a,ref_yaw[start]-act_yaw[start])-b)
        translation = distances(a-b)
        segments.append(dict(start_s=start/fps,end_s=end/fps,
                             endpoint_m=float(mismatch[-1]),rms_m=rms(mismatch),
                             translation_only_endpoint_m=float(translation[-1]),translation_only_rms_m=rms(translation)))
        # Adjacent windows share a boundary. Count all frames once in the pooled RMS.
        unique = slice(None) if end==len(ref_xy)-1 else slice(None,-1)
        errors.extend(mismatch[unique])
        translation_errors.extend(translation[unique])
    return dict(intervals=segments,pooled=distribution(errors),translation_only_pooled=distribution(translation_errors),
                mean_endpoint_m=float(np.mean([s["endpoint_m"] for s in segments])),
                max_endpoint_m=float(max(s["endpoint_m"] for s in segments)),
                translation_only_mean_endpoint_m=float(np.mean([s["translation_only_endpoint_m"] for s in segments])))


def onset_motion(xyz, fps, vertical_axis):
    planar = np.delete(xyz,vertical_axis,axis=1)
    cut = min(int(2*fps),len(xyz)-1)
    steps = distances(np.diff(planar,axis=0))
    first, later = steps[:cut], steps[cut:]
    k = int(first.argmax())
    return dict(seconds=cut/fps,hz=fps,net_xy_m=float(distances(planar[cut]-planar[0])),
                travelled_xy_m=float(first.sum()),max_xy_step_m=float(first[k]),
                max_xy_step_interval_s=[k/fps,(k+1)/fps],max_xy_speed_m_s=float(fps*first[k]),
                max_z_step_m=float(np.max(abs(np.diff(xyz[:cut+1,vertical_axis])))),
                rest_p99_step_m=float(np.percentile(later,99)) if len(later) else None,
                rest_max_step_m=float(later.max()) if len(later) else None,
                peak_neighborhood_m=[float(s) for s in steps[max(0,k-3):k+4]])


def score(reference, observed):
    fps=float(reference["fps"].item())
    idx=observed["reference_frame"]
    np.testing.assert_array_equal(idx,np.arange(len(idx)))
    if fps!=50 or observed["fps"].item()!=fps or len(idx)>len(reference["joint_pos"]) or len(idx)<2:
        raise ValueError("Expected a continuous 50 Hz rollout of the reference")
    for field in ("joint_names","body_names"):
        np.testing.assert_array_equal(reference[field],observed[field])
    k=reference["body_names"].tolist().index("pelvis")
    ref=reference["body_pos_w"][idx].astype(np.float64)
    act=observed["body_pos_w"].astype(np.float64)
    rq=reference["body_quat_w"][idx,k].astype(np.float64)
    aq=observed["body_quat_w"][:,k].astype(np.float64)
    rxy, axy = ref[:,k,:2], act[:,k,:2]
    ryaw, ayaw = yaw_from_wxyz(rq), yaw_from_wxyz(aq)
    rt, at = twist(rxy,ryaw,fps), twist(axy,ayaw,fps)
    diff=at-rt
    local_ref,local_act = ref-ref[:,k:k+1],act-act[:,k:k+1]
    pose_err=distances(local_act-local_ref)
    qerr=observed["joint_pos"].astype(float)-reference["joint_pos"][idx]
    chunks=[]
    for start in range(0,min(150,len(rt)),25):
        stop=min(start+25,len(rt));sl=slice(start,stop)
        chunks.append(dict(start_s=start/fps,end_s=stop/fps,n=stop-start,
                           ref_vx_vy_yawrate=rt[sl].mean(0).tolist(),actor_vx_vy_yawrate=at[sl].mean(0).tolist(),
                           rmse_vx_vy_yawrate=np.sqrt((diff[sl]**2).mean(0)).tolist()))
    onset=dict(reference=onset_motion(ref[:,k],fps,2), actor=onset_motion(act[:,k],fps,2))
    count=min(len(rt),100)
    for d,y,t in [(onset["reference"],ryaw,rt),(onset["actor"],ayaw,at)]:
        d["net_yaw_rad"]=float(y[count]-y[0])
        d["max_yaw_step_rad"]=float(abs(t[:count,2]).max()/fps)
    return dict(frames=len(idx),reference_frames=len(reference["joint_pos"]),physical_falls=int(observed["physical_fall"].item()),
                joint_rmse_rad=rms(qerr),joint_rmse_deg=float(np.rad2deg(rms(qerr))),
                pelvis_relative_mpjpe_m=float(pose_err.mean()),
                pelvis_frame_mpjpe_m=float(distances(local_points(local_ref,rq)-local_points(local_act,aq)).mean()),
                world_mpjpe_m=float(distances(act-ref).mean()),world_root_xy=distribution(distances(axy-rxy)),
                world_root_endpoint_m=float(distances(axy[-1]-rxy[-1])),
                local_velocity_rmse_vx_vy_yawrate=np.sqrt(np.mean(diff*diff,axis=0)).tolist(),
                local_velocity_bias_vx_vy_yawrate=diff.mean(0).tolist(),
                five_second_drift=window_drift(rxy,axy,ryaw,ayaw,fps),whole_path_se2_m=align_se2(axy,rxy),
                first_three_seconds=chunks,first_two_seconds=onset)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("motion","rollout","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--human",type=Path,help="original GVHMR world-joint archive (Y up)")
    args=p.parse_args()
    with np.load(args.motion,allow_pickle=False) as target,np.load(args.rollout,allow_pickle=False) as rollout:
        result=score(target,rollout)
    if args.human:
        with np.load(args.human,allow_pickle=False) as human:
            result["first_two_seconds"]["gvhmr"]=onset_motion(human["joints"][:,0].astype(float),float(human["fps"].item()),1)
    for key,path in (("motion_sha256",args.motion),("rollout_sha256",args.rollout)):
        result[key]=hashlib.sha256(path.read_bytes()).hexdigest()
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"{result['frames']} frames; root-relative MPJPE {100*result['pelvis_relative_mpjpe_m']:.3f} cm; SE(2) path RMSE {result['whole_path_se2_m']['rms']:.4f} m")
