"""Cut a time window out of a G1 motion NPZ (mjlab tracking format) for training.

Plain cut, frames [start_s * fps, end_s * fps):
  envs/sim/bin/python -m motion.clip_motion resources/amanda/versions/raw.npz 5 15

Deployable cut that starts and ends in the default stance (mjlab KNEES_BENT_KEYFRAME):
  envs/sim/bin/python -m motion.clip_motion resources/amanda/versions/raw.npz 5 15 \
      --snap --buffer
  --snap moves each cut to the quietest double-support frame within +-1 s.
  --buffer lays out  stance hold -> blend in -> motion -> blend out -> stance hold.
  Blends interpolate joints with smoothstep (zero velocity at both ends), slerp the
  root tilt to upright at the motion's heading, keep the midpoint between the feet
  fixed and put the lower sole on the floor. Body states and velocities are then
  recomputed for the whole clip the way mjlab's csv_to_npz does (central
  differences, SO(3) derivative, MuJoCo kinematics), and checked against the source
  on the untouched motion frames.
"""

import argparse
import re
from pathlib import Path

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import KNEES_BENT_KEYFRAME

from robot import g1_model

PER_FRAME = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
DOUBLE_SUPPORT_M = 0.02  # both soles within this height of the floor


# ---- quaternions, wxyz ----------------------------------------------------------

def quat_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack((w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2), axis=-1)


def quat_conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def slerp(a, b, t):
    if a @ b < 0:
        b = -b
    dot = min(a @ b, 1.0)
    if dot > 0.9995:
        q = a + t * (b - a)
        return q / np.linalg.norm(q)
    theta = np.arccos(dot)
    return (np.sin((1 - t) * theta) * a + np.sin(t * theta) * b) / np.sin(theta)


def axis_angle(q):
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2 * np.arctan2(n, q[..., :1])
    return np.where(n > 1e-9, v / np.maximum(n, 1e-12) * angle, 2 * v)


def continuous(q):
    q = q.copy()
    for t in range(1, len(q)):
        if q[t] @ q[t - 1] < 0:
            q[t] = -q[t]
    return q


def smoothstep(t):
    return t * t * (3 - 2 * t)


# ---- kinematics ------------------------------------------------------------------

class Kinematics:
    def __init__(self, body_names, joint_names):
        self.m = g1_model.load_g1()
        if joint_names != list(g1_model.G1_JOINT_NAMES):
            raise ValueError("motion joint order differs from the G1 model")
        self.d = mujoco.MjData(self.m)
        self.ids = [self.m.body(n).id for n in body_names]
        self.soles = g1_model.foot_contact_points(self.m)
        self.ankles = [self.m.body(n).id for n in g1_model.FOOT_BODIES]

    def pose(self, pos, quat, q):
        self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[7:] = pos, quat, q
        mujoco.mj_kinematics(self.m, self.d)

    def feet(self, pos, quat, q):
        """(midpoint between the ankles in xy, per-foot lowest sole z)."""
        self.pose(pos, quat, q)
        return self.d.xpos[self.ankles, :2].mean(0), np.array(g1_model.sole_z(self.d, self.soles))

    def body_states(self, pos, quat, q, lin, ang_w, qd):
        """World body pose and link-frame velocity, as mjlab's body_link_*_w."""
        n, nb = len(pos), len(self.ids)
        out = {k: np.zeros((n, nb, w)) for k, w in
               (("body_pos_w", 3), ("body_quat_w", 4), ("body_lin_vel_w", 3), ("body_ang_vel_w", 3))}
        vel = np.zeros(6)
        rot = np.zeros(9)
        for t in range(n):
            self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[7:] = pos[t], quat[t], q[t]
            mujoco.mju_quat2Mat(rot, quat[t])
            self.d.qvel[:3] = lin[t]
            self.d.qvel[3:6] = rot.reshape(3, 3).T @ ang_w[t]  # free joint: local angular velocity
            self.d.qvel[6:] = qd[t]
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_comVel(self.m, self.d)
            out["body_pos_w"][t] = self.d.xpos[self.ids]
            out["body_quat_w"][t] = self.d.xquat[self.ids]
            for j, b in enumerate(self.ids):
                mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_XBODY, b, vel, 0)
                out["body_ang_vel_w"][t, j], out["body_lin_vel_w"][t, j] = vel[:3], vel[3:]
        return out


# ---- buffered clip ---------------------------------------------------------------

def default_stance(joint_names):
    q = np.zeros(len(joint_names))
    for pattern, value in KNEES_BENT_KEYFRAME.joint_pos.items():
        for i, name in enumerate(joint_names):
            if re.fullmatch(pattern, name):
                q[i] = value
    return q


def quiet_frame(center, window, speed, support):
    lo, hi = max(center - window, 0), min(center + window + 1, len(speed))
    idx = np.arange(lo, hi)
    idx = idx[support[idx]]
    if not len(idx):
        raise SystemExit(f"no double-support frame within {window} frames of frame {center}")
    return int(idx[np.argmin(speed[idx])])


def stance_and_blend(kin, q_def, pos_s, quat_s, q_s, floor, frames):
    """Stance pose at the motion frame's heading, plus `frames` blend frames stance -> motion frame.
    The midpoint between the feet stays where it is in the motion frame; the lower sole
    goes from the floor to its height in the motion frame."""
    mid_s, sole_s = kin.feet(pos_s, quat_s, q_s)
    upright = yaw_quat(yaw_of(quat_s))

    def place(quat, q, sole_target):
        mid, sole = kin.feet(np.zeros(3), quat, q)
        return np.array([*(mid_s - mid), sole_target - sole.min()])

    stance = (place(upright, q_def, floor), upright, q_def)
    blend = []
    for k in range(1, frames + 1):
        w = smoothstep(k / (frames + 1))
        quat, q = slerp(upright, quat_s, w), (1 - w) * q_def + w * q_s
        blend.append((place(quat, q, (1 - w) * floor + w * sole_s.min()), quat, q))
    return stance, blend


def buffered(z, kin, s, e, fps, floor, hold_in, blend_in, blend_out, hold_out):
    root = z["body_names"].tolist().index("pelvis")
    pos, quat, q = z["body_pos_w"][:, root], z["body_quat_w"][:, root], z["joint_pos"]
    q_def = default_stance(z["joint_names"].tolist())
    n_in, n_bi, n_bo, n_out = (round(x * fps) for x in (hold_in, blend_in, blend_out, hold_out))
    st_in, bl_in = stance_and_blend(kin, q_def, pos[s], quat[s], q[s], floor, n_bi)
    st_out, bl_out = stance_and_blend(kin, q_def, pos[e], quat[e], q[e], floor, n_bo)
    frames = [st_in] * n_in + bl_in + list(zip(pos[s:e + 1], quat[s:e + 1], q[s:e + 1])) \
        + bl_out[::-1] + [st_out] * n_out
    P = np.array([f[0] for f in frames])
    Q = continuous(np.array([f[1] for f in frames]))
    J = np.array([f[2] for f in frames])
    dt = 1.0 / fps
    lin, qd = np.gradient(P, dt, axis=0), np.gradient(J, dt, axis=0)
    ang = axis_angle(quat_mul(Q[2:], quat_conj(Q[:-2]))) / (2 * dt)  # world frame, as csv_to_npz
    ang = np.concatenate((ang[:1], ang, ang[-1:]))
    out = {"joint_pos": J, "joint_vel": qd, **kin.body_states(P, Q, J, lin, ang, qd)}
    layout = np.array([n_in, n_bi, e + 1 - s, n_bo, n_out])
    return {k: v.astype(np.float32) for k, v in out.items()}, layout


def check_against_source(out, z, s, e, offset):
    """Recomputed states on the untouched motion frames must match the source NPZ."""
    a, b = slice(offset + 2, offset + e - s - 1), slice(s + 2, e - 1)  # skip gradient edges
    report = {}
    for k in PER_FRAME:
        x, y = out[k][a], z[k][b]
        if k == "body_quat_w":
            x = np.where((x * y).sum(-1, keepdims=True) < 0, -x, x)
        report[k] = float(np.abs(x - y).max())
    return report


def cut_tracks(z, start, end, before=0, after=0, fps=50.0):
    """Frames [start, end) of the tracks plant_feet adds, for a clip with that many stance frames around it."""
    if "source_time" in z:
        t = z["source_time"][start:end]
        z["source_time"] = np.r_[t[0] - np.arange(before, 0, -1) / fps, t, t[-1] + np.arange(1, after + 1) / fps].astype(np.float32)
    if "foot_contact" in z:
        z["foot_contact"] = np.pad(z["foot_contact"][start:end], ((before, after), (0, 0)), constant_values=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("motion", type=Path)
    p.add_argument("start_s", type=float)
    p.add_argument("end_s", type=float)
    p.add_argument("--out", type=Path, help="default: next to the input, named after the window")
    p.add_argument("--snap", type=float, nargs="?", const=1.0, default=None, metavar="WINDOW_S",
                   help="move each cut to the quietest double-support frame within WINDOW_S (default 1)")
    p.add_argument("--buffer", action="store_true", help="add stance holds and blends at both ends")
    p.add_argument("--hold-in", type=float, default=1.0)
    p.add_argument("--blend-in", type=float, default=1.5)
    p.add_argument("--blend-out", type=float, default=1.5)
    p.add_argument("--hold-out", type=float, default=2.0)
    args = p.parse_args()

    with np.load(args.motion, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    fps = float(z["fps"].item())
    total = len(z["joint_pos"])
    start, end = round(args.start_s * fps), round(args.end_s * fps)
    if not 0 <= start < end <= total:
        p.error(f"window [{args.start_s}, {args.end_s}) s is outside the clip (0 to {total / fps:g} s)")

    if not (args.snap or args.buffer):
        for k in PER_FRAME:
            z[k] = z[k][start:end]
        cut_tracks(z, start, end)
        z["clip_of"], z["clip_frames"] = np.array(args.motion.name), np.array([start, end])
        out = args.out or args.motion.with_name(f"{args.motion.stem}_{args.start_s:g}-{args.end_s:g}s.npz")
        np.savez(out, **z)
        print(f"{out}: frames [{start}, {end}) of {total} at {fps:g} Hz = {(end - start) / fps:g} s")
        return

    kin = Kinematics(z["body_names"].tolist(), z["joint_names"].tolist())
    root = z["body_names"].tolist().index("pelvis")
    soles = np.array([kin.feet(*r)[1] for r in zip(z["body_pos_w"][:, root], z["body_quat_w"][:, root],
                                                     z["joint_pos"])])
    floor = float(np.percentile(soles.min(1), 1))
    support = (soles < floor + DOUBLE_SUPPORT_M).all(1)
    s, e = start, end - 1  # e is the last motion frame, inclusive
    if args.snap:
        speed = (np.linalg.norm(z["body_lin_vel_w"][:, root, :2], axis=1)
                 + 0.3 * np.abs(z["body_ang_vel_w"][:, root, 2]) + 0.1 * np.abs(z["joint_vel"]).max(1))
        window = round(args.snap * fps)
        s, e = quiet_frame(s, window, speed, support), quiet_frame(e, window, speed, support)
    print(f"floor z {floor:+.4f} m; motion frames {s}..{e} ({s / fps:.2f}-{e / fps:.2f} s), "
          f"double support at cuts: {bool(support[s])}/{bool(support[e])}")

    if args.buffer:
        states, layout = buffered(z, kin, s, e, fps, floor, args.hold_in, args.blend_in,
                                  args.blend_out, args.hold_out)
        report = check_against_source(states, z, s, e, int(layout[:2].sum()))
        print("max |recomputed - source| on motion frames: "
              + ", ".join(f"{k} {v:.1e}" for k, v in report.items()))
        if max(report.values()) > 1e-3:
            raise SystemExit("recomputed body states disagree with the source; conventions differ")
        z.update(states)
        z["buffer_layout_frames"] = layout
        z["buffer_layout_names"] = np.array(["hold_in", "blend_in", "motion", "blend_out", "hold_out"])
        z["stance_joint_pos"] = default_stance(z["joint_names"].tolist()).astype(np.float32)
        cut_tracks(z, s, e + 1, int(layout[:2].sum()), int(layout[3:].sum()), fps)
    else:
        for k in PER_FRAME:
            z[k] = z[k][s:e + 1]
        cut_tracks(z, s, e + 1)
    z["clip_of"], z["clip_frames"] = np.array(args.motion.name), np.array([s, e + 1])
    tag = f"{args.start_s:g}-{args.end_s:g}s" + ("_snap" if args.snap else "") + ("_buffered" if args.buffer else "")
    out = args.out or args.motion.with_name(f"{args.motion.stem}_{tag}.npz")
    np.savez(out, **z)
    n = len(z["joint_pos"])
    print(f"{out}: {n} frames = {n / fps:g} s" + (f", layout {dict(zip(z['buffer_layout_names'].tolist(), z['buffer_layout_frames'].tolist()))}" if args.buffer else ""))


if __name__ == "__main__":
    main()
