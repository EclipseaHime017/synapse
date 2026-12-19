"""Finger landmarks (extract_hands.py) -> joints of a dexterous hand (robot_hands.py), for simulation. Runs in envs/sim.

Each hand is solved on its own in the palm frame, so this does not touch the body motion; the result plays next to
it on the same clock:
  * the direction of every finger segment is copied, so the robot hand keeps its own proportions. The Revo2 has two
    segments per finger (knuckle -> middle joint -> tip) on one motor, so it gets the bend that fits both best and
    no spreading; the Wuji Hand has all three segments and their spread;
  * when the thumb comes close to a fingertip, their distance is copied too, scaled to the robot's palm, so rings and
    pinches close;
  * MediaPipe flattens strongly bent fingers: frames that show a fist read about 160 deg of total bend per finger
    instead of about 250, while open hands read right. --curl-gain stretches the bend accordingly (nothing below
    CURL_FROM, the full gain from CURL_TO), and the thumb is then solved again for the moved fingertips;
  * joint limits are hard. Frames without a usable hand get no target;
  * the joint angles are then smoothed with the detection confidence as weight, frames far off the smooth curve count
    less (single bad detections), gaps are bridged, and no joint moves faster than --speed;
  * fingers that then overlap are pushed apart by the smallest joint change, alternating with light smoothing.

Output: <motion stem>_<hand>.npz with joint_pos at the motion's 50 Hz clock and joint_pos_src at the video frames.

  envs/sim/bin/python -m motion.retarget_fingers resources/reze/work/hands.npz resources/reze/versions/retarget \
      [--hand wuji]
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.linalg import solveh_banded

from motion import robot_hands
from motion.retarget_g1 import limit_speed

W = dict(direction=1.0, pinch=2.0, rest=0.03, couple=0.15, damping=1e-3)
PINCH_NEAR, PINCH_FAR = 0.25, 0.6  # thumb-fingertip distance in palm lengths: copied fully below, ignored above
CURL_FROM, CURL_TO = np.radians(60.0), np.radians(150.0)  # total bend of a finger
JUMP_DEG = 25.0  # distance from the smooth curve at which a frame's weight is halved


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Hand:
    """One robot hand. Angles are those of the driven joints; `drive` turns them into all joints of the model."""

    def __init__(self, hand, side):
        self.m = robot_hands.load_hand(hand, side)
        self.d = mujoco.MjData(self.m)
        self.axes = robot_hands.AXES[side]  # hand axes <- model axes
        n = self.m.njnt
        assert tuple(self.m.joint(j).name for j in range(n)) == hand.joints[side]
        driven = [j for j in range(n) if j not in hand.follow]
        self.drive = np.zeros((n, len(driven)))
        self.lo, self.hi = self.m.jnt_range[driven, 0] + 1e-3, self.m.jnt_range[driven, 1] - 1e-3
        for k, j in enumerate(driven):
            self.drive[j, k] = 1
        for j, (i, ratio) in hand.follow.items():  # both joints have to stay within their limits
            k = driven.index(i)
            self.drive[j, k] = ratio
            self.hi[k] = min(self.hi[k], self.m.jnt_range[j, 1] / ratio - 1e-3)
        self.nu = len(driven)
        self.chains = hand.landmarks
        self.points = {f: [self.m.body(b).id for b in names] for f, names in hand.points(side).items()}
        self.bend = {f: [j for j in joints if j in driven] for f, joints in hand.bend.items()}
        self.bend = {f: [driven.index(j) for j in joints] for f, joints in self.bend.items()}
        self.bend_fit = hand.bend_fit
        self.tendon = [(driven.index(a), driven.index(b)) for a, b in hand.tendon.items()]
        thumb = [j for j in driven if self._finger(j) == 1]
        self.thumb = np.isin(driven, thumb)
        self.start = np.clip(np.full(self.nu, 0.3), self.lo, self.hi)
        mujoco.mj_forward(self.m, self.d)
        self.palm = float(np.mean([self.pos(self.points[f][0])[0] for f in (2, 3, 4, 5)]))
        self._collide_fingers_only(hand)

    def _finger(self, joint):
        """Number of the finger a joint belongs to."""
        for f, bodies in self.points.items():
            b = bodies[-1]
            while b > 0:
                if b == self.m.jnt_bodyid[joint]:
                    return f
                b = self.m.body_parentid[b]
        raise ValueError(self.m.joint(joint).name)

    def _collide_fingers_only(self, hand):
        """For hands whose palm is one convex collision mesh: a curled finger would touch the filled-in palm."""
        if hand.palm_collides:
            return
        for g in range(self.m.ngeom):
            b = self.m.geom_bodyid[g]
            while b > 0 and self.m.body_jntnum[b] == 0:
                b = self.m.body_parentid[b]
            if b == 0:
                self.m.geom_contype[g] = self.m.geom_conaffinity[g] = 0

    def set(self, u):
        self.d.qpos[:] = self.drive @ u

    def pos(self, b):
        return self.axes @ self.d.xpos[b]

    def jac(self, b):
        j = np.zeros((3, self.m.nv))
        mujoco.mj_jacBody(self.m, self.d, j, None, b)
        return self.axes @ j @ self.drive

    def stretch(self, u, gain):
        """Bend of the four fingers scaled up the more the human finger is bent."""
        u = u.copy()
        slope, offset = self.bend_fit
        for i in self.bend.values():
            total = (self.drive[:, i] @ np.clip(u[i], 0, None)).sum()
            if total <= 0:  # straight or bent backwards
                continue
            human = (total - offset) / slope
            wanted = human * (1 + (gain - 1) * np.clip((human - CURL_FROM) / (CURL_TO - CURL_FROM), 0, 1))
            u[i] = np.clip(u[i] * (slope * wanted + offset) / total, self.lo[i], self.hi[i])
        return u

    def solve(self, x, u0, iters=40, thumb_only=False):
        """x (21,3): landmarks in the palm frame, palm lengths. Returns driven angles and the mean direction error."""
        u, eye = u0.copy(), np.eye(self.nu)
        want = {f: unit(np.diff(x[list(c)], axis=0)) for f, c in self.chains.items()}
        tips = {f: x[c[-1]] for f, c in self.chains.items()}
        for _ in range(iters):
            self.set(u)
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            rows, errs = [], []
            for f, pts in self.points.items():
                P, J = [self.pos(p) for p in pts], [self.jac(p) for p in pts]
                for k in range(len(pts) - 1):
                    v = P[k + 1] - P[k]
                    n = np.linalg.norm(v)
                    rows.append(W["direction"] * (J[k + 1] - J[k]) / n)
                    errs.append(W["direction"] * (want[f][k] - v / n))
                if f == 1:
                    thumb = P[-1], J[-1]
                else:
                    gap = tips[f] - tips[1]
                    near = W["pinch"] * np.clip((PINCH_FAR - np.linalg.norm(gap)) / (PINCH_FAR - PINCH_NEAR), 0, 1)
                    if near > 0:
                        rows.append(near * (J[-1] - thumb[1]) / self.palm)
                        errs.append(near * (gap - (P[-1] - thumb[0]) / self.palm))
            rows.append(W["rest"] * eye)
            errs.append(-W["rest"] * u)
            for a, b in self.tendon:
                rows.append(W["couple"] * (eye[b] - 0.7 * eye[a])[None])
                errs.append(np.array([-W["couple"] * (u[b] - 0.7 * u[a])]))
            A, e = np.vstack(rows), np.concatenate(errs)
            if thumb_only:
                A = A * self.thumb
            du = np.linalg.solve(A.T @ A + W["damping"] * eye, A.T @ e)
            u = np.clip(u + np.clip(du, -0.5, 0.5), self.lo, self.hi)
            if np.abs(du).max() < 1e-4:
                break
        self.set(u)
        mujoco.mj_kinematics(self.m, self.d)
        return u, self.direction_error(x)

    def separate(self, u, iters=25):
        """Closest pose without finger overlaps (contacts of the collision meshes), joint limits kept."""
        d, nv = self.d, self.m.nv
        for _ in range(iters):
            self.set(u)
            mujoco.mj_forward(self.m, d)
            hits = [c for c in d.contact[:d.ncon] if c.dist < 0]
            if not hits:
                break
            rows, errs = [], []
            for c in hits:
                j1, j2 = np.zeros((3, nv)), np.zeros((3, nv))
                mujoco.mj_jac(self.m, d, j1, None, c.pos, self.m.geom_bodyid[c.geom1])
                mujoco.mj_jac(self.m, d, j2, None, c.pos, self.m.geom_bodyid[c.geom2])
                rows.append(c.frame[:3] @ (j2 - j1) @ self.drive)  # the normal points from geom1 to geom2
                errs.append(0.0005 - c.dist)
            A, e = np.array(rows), np.array(errs)
            du = A.T @ np.linalg.solve(A @ A.T + 2e-5 * np.eye(len(A)), e)
            u = np.clip(u + np.clip(du, -0.1, 0.1), self.lo, self.hi)
        return u

    def penetration(self, u):
        self.set(u)
        mujoco.mj_forward(self.m, self.d)
        return max([-c.dist for c in self.d.contact[:self.d.ncon]], default=0.0)

    def direction_error(self, x):
        """Mean angle (deg) between robot and measured segments in the current pose."""
        e = [np.arccos(np.clip((unit(np.diff([self.pos(p) for p in self.points[f]], axis=0))
                                * unit(np.diff(x[list(c)], axis=0))) @ np.ones(3), -1, 1)) for f, c in self.chains.items()]
        return float(np.degrees(np.mean(e)))


def smooth(q, w, stiffness):
    """Confidence-weighted smoothing of (T,n) angles; frames that stick out are trusted less."""
    T = len(q)
    d1, d2 = np.diff(np.eye(T), axis=0), np.diff(np.eye(T), n=2, axis=0)
    penalty = stiffness * d2.T @ d2 + 0.02 * d1.T @ d1
    bands = np.stack([np.r_[np.zeros(k), np.diag(penalty, k)] for k in (2, 1, 0)])
    robust = np.ones(T)
    for _ in range(6):
        system = bands.copy()
        system[2] += w * robust + 1e-6
        x = solveh_banded(system, (w * robust)[:, None] * q)
        off = np.degrees(np.sqrt(((x - q) ** 2).mean(1)))
        robust = 1 / (1 + (off / JUMP_DEG) ** 2)
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hands", type=Path)
    p.add_argument("motion", type=Path, help="retarget_g1.py output stem the fingers belong to (.json/.npz)")
    p.add_argument("--hand", choices=list(robot_hands.HANDS), default="revo2")
    p.add_argument("--curl-gain", type=float, default=1.6, help="bend correction for strongly bent fingers (1 = off)")
    p.add_argument("--stiffness", type=float, default=1.0, help="smoothing of the finger joints")
    p.add_argument("--speed", type=float, default=15.0, help="fastest finger joint speed, rad/s")
    args = p.parse_args()

    report = json.loads(args.motion.with_suffix(".json").read_text())
    f0, f1 = report["video_frames"]
    with np.load(args.hands, allow_pickle=False) as z:
        k0, fps = f0 - int(z["frame_range"][0]), float(z["fps"])
        X, weight = z["fingers"][k0:k0 + f1 - f0], z["finger_weight"][k0:k0 + f1 - f0]
    T = len(X)
    out, stats = [], {}
    model = robot_hands.HANDS[args.hand]
    for s, side in enumerate(robot_hands.SIDES):
        hand = Hand(model, side)
        q, err = np.zeros((T, hand.nu)), np.full(T, np.nan)
        for t in np.flatnonzero(weight[:, s] > 0):
            q[t], err[t] = hand.solve(X[t, s], hand.start)
            if args.curl_gain != 1:
                q[t], _ = hand.solve(X[t, s], hand.stretch(q[t], args.curl_gain), thumb_only=True)
        w = weight[:, s]
        speed_limit = args.speed / hand.drive.max()  # a following joint is faster than its driver
        x = np.clip(limit_speed(smooth(q, w, args.stiffness), fps, speed_limit), hand.lo, hand.hi)
        before = np.array([hand.penetration(v) for v in x])
        for _ in range(4):
            x = np.array([hand.separate(v) for v in x])
            x = np.clip(limit_speed(smooth(x, np.ones(T), 0.05), fps, speed_limit), hand.lo, hand.hi)
        depth = np.array([hand.penetration(v) for v in x])
        x, q = x @ hand.drive.T, q @ hand.drive.T
        speed = np.abs(np.diff(x, axis=0)) * fps
        stats[side] = {"frames_with_fingers": round(float((w > 0).mean()), 3),
                       "segment_dir_err_deg_median_per_frame_fit": round(float(np.nanmedian(err)), 1),
                       "smoothing_change_deg_median": round(float(np.degrees(np.median(np.abs(x - q)[w > 0.3]))), 1),
                       "self_penetration_mm_p95_max": np.round([1e3 * np.percentile(depth, 95), 1e3 * depth.max()], 1).tolist(),
                       "frames_overlapping_over_3mm_before_after": [int((v > 0.003).sum()) for v in (before, depth)],
                       "joint_speed_rad_s_p99_max": np.round([np.percentile(speed, 99), speed.max()], 1).tolist()}
        out.append(x)
    q = np.hstack(out)
    with np.load(args.motion.with_suffix(".npz")) as m:
        n, rate = len(m["joint_pos"]), float(np.ravel(m["fps"])[0])
    clock = np.minimum(np.arange(n) / rate * fps, T - 1)
    q50 = np.stack([np.interp(clock, np.arange(T), q[:, j]) for j in range(q.shape[1])], 1)
    path = args.motion.with_name(f"{args.motion.name}_{model.name}.npz")
    np.savez(path, joint_pos=q50.astype(np.float32), fps=rate, joint_pos_src=q.astype(np.float32), src_fps=fps,
             joint_names=np.array(model.joints["left"] + model.joints["right"]), hand=model.name, motion=str(args.motion))
    print(json.dumps(stats, indent=1))
    print(f"{path}: {q50.shape[1]} joints, {n} frames @ {rate:g} Hz")


if __name__ == "__main__":
    main()
