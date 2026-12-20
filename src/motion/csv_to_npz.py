"""G1 motion CSV (36 columns: root pos, root quat xyzw, 29 joints) -> mjlab tracking NPZ, written locally.

Same conversion as mjlab's scripts/csv_to_npz.py (lerp/slerp resampling over [0, duration) at the output
rate, central-difference velocities, SO(3) derivative for the root angular velocity, body states from
MuJoCo kinematics), without the simulator loop and the wandb upload.

  envs/sim/bin/python -m motion.csv_to_npz motion.csv --input-fps 30 --out motion.npz
"""

import argparse
from pathlib import Path

import numpy as np

from motion.clip_motion import Kinematics, axis_angle, continuous, quat_conj, quat_mul, slerp
from robot import g1_model


def resample(rows, input_fps, output_fps):
    """rows (N,36) with quat xyzw -> (pos, quat wxyz, joints) at output_fps, as mjlab's MotionLoader."""
    if input_fps == output_fps:
        return rows[:, :3], rows[:, [6, 3, 4, 5]], rows[:, 7:]
    pos_in, quat_in, q_in = rows[:, :3], rows[:, [6, 3, 4, 5]], rows[:, 7:]
    n = len(rows)
    duration = (n - 1) / input_fps
    times = np.arange(0, duration, 1.0 / output_fps)
    phase = times / duration
    i0 = np.floor(phase * (n - 1)).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    w = phase * (n - 1) - i0
    pos = pos_in[i0] * (1 - w[:, None]) + pos_in[i1] * w[:, None]
    q = q_in[i0] * (1 - w[:, None]) + q_in[i1] * w[:, None]
    quat = np.array([slerp(quat_in[a], quat_in[b], t) for a, b, t in zip(i0, i1, w)])
    return pos, quat, q


def convert(rows, input_fps, output_fps=50.0, source=""):
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != g1_model.CSV_COLS:
        raise ValueError(f"expected (N, {g1_model.CSV_COLS}) rows, got {rows.shape}")
    pos, quat, q = resample(rows, input_fps, output_fps)
    quat = continuous(quat / np.linalg.norm(quat, axis=1, keepdims=True))
    dt = 1.0 / output_fps
    lin, qd = np.gradient(pos, dt, axis=0), np.gradient(q, dt, axis=0)
    ang = axis_angle(quat_mul(quat[2:], quat_conj(quat[:-2]))) / (2 * dt)
    ang = np.concatenate((ang[:1], ang, ang[-1:]))
    joint_names = list(g1_model.G1_JOINT_NAMES)
    m = g1_model.load_g1()
    body_names = [m.body(i).name for i in range(1, m.nbody)]
    kin = Kinematics(body_names, joint_names)
    out = {"joint_pos": q, "joint_vel": qd, **kin.body_states(pos, quat, q, lin, ang, qd)}
    out = {k: v.astype(np.float32) for k, v in out.items()}
    out.update(fps=np.array([output_fps], np.float32), input_fps=np.array([input_fps], np.float32),
               source=np.array(source), joint_names=np.array(joint_names), body_names=np.array(body_names))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", type=Path)
    p.add_argument("--input-fps", type=float, default=g1_model.FPS)
    p.add_argument("--output-fps", type=float, default=50.0)
    p.add_argument("--out", type=Path, help="default: next to the CSV")
    args = p.parse_args()
    rows = np.loadtxt(args.csv, delimiter=",", ndmin=2)
    out = convert(rows, args.input_fps, args.output_fps, source=args.csv.name)
    path = args.out or args.csv.with_suffix(".npz")
    np.savez(path, **out)
    n = len(out["joint_pos"])
    print(f"{path}: {len(rows)} frames @ {args.input_fps:g} -> {n} frames @ {args.output_fps:g} Hz ({n / args.output_fps:.2f} s)")


if __name__ == "__main__":
    main()
