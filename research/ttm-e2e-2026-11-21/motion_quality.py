"""Score the reference and measured motion on exactly the E3 frames that were tracked."""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import welch

from runtime import read, save, sha
from scoring.trajectory_metrics import yaw_from_wxyz

FPS = 50
METHOD = {
    "joint_accel_p95": "p95 of absolute second differences times 50^2 pooled over time and 29 joints, rad/s^2",
    "pelvis_accel_p95": "p95 of world XYZ second-difference acceleration norms, m/s^2",
    "high_band": "Welch summed channel power strictly above 5 Hz divided by all positive-frequency power. Uses a Hann window of up to 250 samples, 50% overlap and constant detrending.",
    "command_rate": "RMS over control intervals and 29 normalized E3 commands of first differences times 50, units/s",
    "slip": "Horizontal speed of sole contact points weighted by vertical force. Pools foot samples with >10 N by contact frame.",
}


def high_band_fraction(signal):
    length = min(250, len(signal))
    if length < 4:
        return None
    freq, power = welch(signal, fs=FPS, window="hann", nperseg=length,
                        noverlap=length//2, detrend="constant", axis=0)
    total = power[freq > 0].sum()
    return float(power[freq > 5].sum() / total) if total > 0 else None


def motion_stats(joints, pelvis):
    q = np.asarray(joints, dtype=np.float64)
    p = np.asarray(pelvis, dtype=np.float64)
    vq = FPS * np.diff(q, axis=0)
    aq = FPS * np.diff(vq, axis=0)
    ap = FPS**2 * np.diff(p, n=2, axis=0)
    return dict(joint_accel_p95_rad_s2=float(np.percentile(np.abs(aq),95)) if aq.size else None,
                pelvis_accel_p95_m_s2=float(np.percentile(np.linalg.norm(ap,axis=1),95)) if len(ap) else None,
                joint_angle_power_fraction_gt5hz=high_band_fraction(q),
                joint_velocity_power_fraction_gt5hz=high_band_fraction(vq),
                joint_accel_power_fraction_gt5hz=high_band_fraction(aq),
                pelvis_position_power_fraction_gt5hz=high_band_fraction(p),
                pelvis_accel_power_fraction_gt5hz=high_band_fraction(ap))


def score_quality(reference, measured, tracker, contact):
    frames = measured["reference_frame"]
    n = len(frames)
    if (tracker["first_source_frame"] != 100 or tracker["scored_frames"] != n
            or int(reference["fps"].item()) != FPS or int(measured["fps"].item()) != FPS):
        raise ValueError("Expected the 50 Hz source-frame-100 protocol")
    np.testing.assert_array_equal(frames, np.arange(n))
    for key in ("joint_names", "body_names"):
        np.testing.assert_array_equal(reference[key], measured[key])
    root = measured["body_names"].tolist().index("pelvis")
    if contact["frames"] != n or contact["physical_falls"] != tracker["falls"]:
        raise ValueError("The contact and trajectory scores refer to different rollouts")
    ref_q, ref_p = reference["joint_pos"], reference["body_pos_w"][:, root]
    target_yaw = yaw_from_wxyz(reference["body_quat_w"][frames, root].astype(float))
    actual_yaw = yaw_from_wxyz(measured["body_quat_w"][:, root].astype(float))
    yaw_delta = np.rad2deg((actual_yaw[-1]-actual_yaw[0])-(target_yaw[-1]-target_yaw[0]))
    scored_ref = motion_stats(ref_q[frames], ref_p[frames])
    actions = measured["actions"].astype(np.float64)
    if actions.shape != (n-1, 29):
        raise ValueError("One 29-channel control vector is required per tracked interval")
    command_rate = FPS * np.diff(actions, axis=0)
    feet = contact["foot_slip"]
    contact_frames = sum(foot["contact_frames"] for foot in feet.values())
    mean_slip = sum(foot["speed_m_s"]["mean"] * foot["contact_frames"] for foot in feet.values()
                    if foot["contact_frames"]) / contact_frames if contact_frames else None
    return dict(
        first_source_frame=100, last_source_frame=100+n-1, scored_frames=n,
        source_frames=tracker["source_frames"], falls=tracker["falls"],
        end_yaw_drift_deg=float(yaw_delta), end_yaw_drift_abs_deg=float(abs(yaw_delta)),
        pelvis_relative_mpjpe_m=tracker["pelvis_relative_mpjpe_m"], joint_rmse_rad=tracker["joint_rmse_rad"],
        reference=scored_ref,
        reference_full_from_frame100=scored_ref if n==len(ref_q) else motion_stats(ref_q,ref_p),
        measured=motion_stats(measured["joint_pos"], measured["body_pos_w"][:, root]),
        command_rate_rms_per_s=float(np.sqrt(np.mean(command_rate**2))) if command_rate.size else None,
        command_rate_abs_p95_per_s=float(np.percentile(np.abs(command_rate),95)) if command_rate.size else None,
        stance_slip_mean_m_s=mean_slip, stance_slip_per_foot=feet,
        reference_sha256=tracker["cropped_reference_sha256"], rollout_sha256=tracker["rollout_sha256"],
        checkpoint_iteration=tracker["checkpoint_iteration"], simulation_seed=tracker["simulation_seed"],
        definitions=METHOD,
    )


def from_archive(folder):
    tracker = read(folder/"metrics.json")
    if (sha(folder/"reference.npz") != tracker["cropped_reference_sha256"] or
            sha(folder/"tracking-rollout.npz") != tracker["rollout_sha256"]):
        raise ValueError("Inputs do not match the accepted E3 record")
    contacts = read(folder/"contact-metrics.json")
    with np.load(folder/"reference.npz",allow_pickle=False) as ref, np.load(folder/"tracking-rollout.npz",allow_pickle=False) as obs:
        return score_quality(ref,obs,tracker,contacts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("e3",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    save(args.out,from_archive(args.e3))
