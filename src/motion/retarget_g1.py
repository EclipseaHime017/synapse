"""Human pose (extract_hmr.py NPZ) -> Unitree G1 29-DoF motion by whole-body IK. Runs in envs/sim.

The robot keeps its own proportions; what is copied from the human is orientation and direction:
  * world frame (--up): by default up = the performer's mean trunk line (mid-hip -> neck base), unless
    the support ankles span a plane wide enough to trust (>0.3 m, within 10 deg of the trunk line);
    "camera" assumes a level camera instead. x = the performer's initial facing, origin = the support-ankle
    level under the feet at the first frame;
  * pelvis and trunk orientations go to the G1 pelvis and torso_link (Anny rest pose <-> G1 zero pose, both
    upright and facing forward). Both are built from joint positions relative to the same construction in
    the performer's rest pose, not from bone rotations: Multi-HMR 2's root rotation is not anatomical (it
    can sit ~100 deg off, compensated by the child bones) and its upper-spine bone carries head-forward
    posture that G1's single torso link should not copy. Pelvis = hip joints + lower spine (spine04 head),
    with a low weight on its pitch (a 10 cm segment, noisy front-to-back); trunk = clavicle heads (left-right)
    + spine04 -> neck base (up);
  * thigh, shin, upper arm, forearm and hand directions are copied with the robot's segment lengths;
  * ankle positions follow the human ankles scaled by the leg-length ratio, widened to the robot's hip
    width in the pelvis heading frame; the root follows the scaled pelvis;
  * steady root (default on): while a foot stands still in the picture, the whole body is shifted horizontally
    so that this foot also stands still in 3D; one camera measures the distance poorly, and the estimate sways;
  * foot lock (default on): each stance phase of a foot (human ankle low and slow, short gaps filled,
    short blips dropped) gets one ankle position and one heading, the phase average; swing phases blend
    the offset from one lock to the next so nothing jumps at lift-off or touch-down, and the IK weights
    the ankle more while locked. Monocular estimates make planted feet creep, which a tracking policy
    turns into world drift (it observes no world position);
  * Multi-HMR 2 does not estimate foot rotation (the Anny foot bones are rigid with the shin), so feet are
    held flat at the human foot heading, firmly while the human ankle is on the ground, weakly in the air;
  * hands (--hands, from extract_hands.py): the measured palm orientation becomes the target of the G1 hand link
    (wrist_yaw_link: x along the hand, z to the thumb side), weighted by its confidence; where no hand was seen
    the body model's hand direction is used as without --hands;
  * damped least squares per frame, warm-started from the previous frame, joint limits enforced;
  * light temporal smoothing, then the root height is corrected so support soles touch z=0 and no sole
    goes below it;
  * an arm that has to change IK branch near the shoulder-roll limit (shoulder pitch and yaw by about pi
    within a few frames, over 30 rad/s) is slowed into a swing no faster than --arm-speed (slow_flips).

Outputs next to --out (a path stem): <stem>.csv (G1 CSV, source fps), <stem>.npz (mjlab tracking NPZ,
50 Hz), <stem>.json (report: residuals, foot skate, world frame for the preview).

  envs/sim/bin/python -m motion.retarget_g1 resources/reze/work/hmr.npz --out resources/reze/versions/footlock
  # with wrists
  envs/sim/bin/python -m motion.retarget_g1 resources/reze/work/hmr.npz \
      --hands resources/reze/work/hands.npz --out resources/reze/versions/retarget
"""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu

from motion.csv_to_npz import convert
from robot import g1_model

C = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # Anny model axes -> robot (x fwd, y left)
ANNY_UP, ANNY_FWD = np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])
SIDES = {"L": "left", "R": "right"}
BONES = {"root": "root", "lowspine": "spine04", "chest": "spine01", "neck": "neck01", "clavicle": "clavicle.{}",
         "hip": "upperleg01.{}", "knee": "lowerleg01.{}", "ankle": "foot.{}", "shoulder": "upperarm01.{}",
         "elbow": "lowerarm01.{}", "wrist": "wrist.{}", "hand": "finger3-1.{}"}
# human segment (from, to) -> robot points (from, to), weight key
SEGMENTS = (("hip", "knee", "body:{}_hip_roll_link", "body:{}_knee_link", "leg"),
            ("knee", "ankle", "body:{}_knee_link", "body:{}_ankle_pitch_link", "leg"),
            ("shoulder", "elbow", "body:{}_shoulder_roll_link", "body:{}_elbow_link", "arm"),
            ("elbow", "wrist", "body:{}_elbow_link", "body:{}_wrist_pitch_link", "arm"),
            ("wrist", "hand", "body:{}_wrist_pitch_link", "site:{}_palm", "hand"))
WEIGHTS = dict(root_xy=2.0, root_z=0.5, pelvis=1.0, pelvis_pitch=0.3, torso=1.0, ankle=3.0, ankle_locked=10.0, leg=3.0, arm=3.0, hand=1.0,
               foot_air=0.2, foot_contact=1.5, temporal=0.1, prior=0.01, prior_distal=0.05, damping=1e-4,
               hand_rot=0.3, temporal_wrist=0.02, prior_wrist=0.015)  # the last three only with --hands
DISTAL = ("wrist", "ankle")  # joints with weak or no direct target: pulled toward zero a bit more
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
# Restart poses for an arm stuck in a wrong IK basin (shoulder pitch, outward roll, yaw, elbow); the
# roll sign is flipped for the right arm.
ARM_SEEDS = [(p, r, y, e) for p in (-2.6, -1.5, -0.5, 0.5) for r in (0.1, 1.2) for y in (-1.0, 1.0)
             for e in (0.2, 1.4)]
ARM_RESEED_DEG = 12.0  # mean arm segment error that triggers restarts


# ---- rotations ---------------------------------------------------------------------

def orthonormalize(m):
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    bad = np.linalg.det(r) < 0
    if np.any(bad):
        u[bad, ..., -1] *= -1
        r = u @ vt
    return r


def log_so3(r):
    """Rotation vector of a 3x3 rotation matrix."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, r.reshape(-1))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_of_matrix(r):
    return np.arctan2(r[..., 1, 0], r[..., 0, 0])


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ---- human side --------------------------------------------------------------------

class Human:
    """Selected Anny bones from the extract_hmr.py NPZ, gap-filled and smoothed, in the camera frame."""

    def __init__(self, path, start_s, end_s, sigma_pos, sigma_root, sigma_rot):
        z = np.load(path, allow_pickle=False)
        self.fps = float(z["fps"])
        labels = z["bone_labels"].tolist()
        valid = z["valid"]
        lo = max(round(start_s * self.fps), 0)
        hi = len(valid) if end_s is None else min(round(end_s * self.fps), len(valid))
        idx = np.flatnonzero(valid[lo:hi]) + lo
        if len(idx) < 10:
            raise SystemExit("fewer than 10 frames with the performer detected")
        a, b = int(idx[0]), int(idx[-1]) + 1
        self.video_frames = (int(z["frame_range"][0]) + a, int(z["frame_range"][0]) + b)
        self.names, ids = [], []
        for key, pat in BONES.items():
            for s in SIDES if "{}" in pat else ("",):
                self.names.append(f"{key}_{s}" if s else key)
                ids.append(labels.index(pat.format(s)))
        self.ids = ids
        jo = z["joints"][a:b][:, ids].astype(np.float64)
        rot = z["bone_rot"][a:b][:, ids].astype(np.float64)
        rest = z["rest_rot"][a:b][:, ids].astype(np.float64)
        d = rot @ np.swapaxes(rest, -1, -2)  # rest-pose (model frame) -> posed, camera frame
        v = valid[a:b]
        self.filled = int((~v).sum())
        if self.filled:
            t = np.arange(len(v))
            for arr in (jo, d):
                flat = arr.reshape(len(v), -1)
                for c in range(flat.shape[1]):
                    flat[:, c] = np.interp(t, t[v], flat[v, c])
        root = jo[:, :1]
        self.joints = (gaussian_filter1d(root, sigma_root, axis=0, mode="nearest")
                       + gaussian_filter1d(jo - root, sigma_pos, axis=0, mode="nearest"))
        self.delta = orthonormalize(gaussian_filter1d(d, sigma_rot, axis=0, mode="nearest"))
        rest = np.median(z["rest_joints"][a:b][:, ids], axis=0)
        for bone, (l_, r_, lo_, hi_) in (("root", ("hip_L", "hip_R", None, "lowspine")),
                                         ("chest", ("clavicle_L", "clavicle_R", "lowspine", "neck"))):
            def frame(x):
                left, right = x[..., self.i(l_), :], x[..., self.i(r_), :]
                base = 0.5 * (left + right) if lo_ is None else x[..., self.i(lo_), :]
                return geo_frame(left, right, base, x[..., self.i(hi_), :])
            self.delta[:, self.i(bone)] = frame(self.joints) @ frame(rest).T
        self.conf = z["conf"][a:b]
        self.K = z["K"]

    def i(self, name):
        return self.names.index(name)

    def p(self, name):
        return self.joints[:, self.i(name)]

    def d(self, name):
        return self.delta[:, self.i(name)]


def geo_frame(left, right, base, top):
    """Columns: forward, left, up. Left from right->left, up from base->top made orthogonal to it."""
    y = normalize(left - right)
    up = top - base
    up = normalize(up - (up * y).sum(-1, keepdims=True) * y)
    return np.stack([np.cross(y, up), y, up], -1)


def world_frame(h, mode="auto", ankle_speed_max=0.4):
    """Camera -> world rotation (rows = world axes in camera coordinates) and origin (camera coordinates)."""
    mid_hip = 0.5 * (h.p("hip_L") + h.p("hip_R"))
    up0 = normalize(normalize(h.p("neck") - mid_hip).mean(0))
    if mode == "camera":
        up0 = np.array([0.0, -1.0, 0.0])

    ank = np.stack([h.p("ankle_L"), h.p("ankle_R")], 1)  # (T,2,3)
    speed = np.linalg.norm(np.gradient(ank, axis=0), axis=-1) * h.fps
    low = np.argmin(ank @ up0, axis=1)
    t = np.arange(len(ank))
    keep = speed[t, low] < ankle_speed_max
    pts = ank[t, low][keep]
    info = {"up_trunk_cam": up0.tolist(), "support_points": int(len(pts))}
    up = up0
    if len(pts) >= 10 and mode != "camera":
        centre = pts.mean(0)
        _, sv, vt = np.linalg.svd(pts - centre, full_matrices=False)
        n = vt[2] * np.sign(vt[2] @ up0)
        spread = float(sv[1] / np.sqrt(len(pts)))
        angle = float(np.degrees(np.arccos(np.clip(n @ up0, -1, 1))))
        info.update(plane_spread_m=spread, plane_vs_trunk_deg=angle)
        if mode == "plane" or (spread > 0.2 and angle < 10.0):
            up = n
    info["up_source"] = "ankle plane" if up is not up0 else ("level camera" if mode == "camera" else "trunk line")
    level = np.median(pts @ up) if len(pts) else np.min(ank @ up)

    fwd = h.d("root")[: max(int(0.5 * h.fps), 1)] @ ANNY_FWD
    fwd = fwd.mean(0)
    x = normalize(fwd - (fwd @ up) * up)
    y = np.cross(up, x)
    r_wc = np.stack([x, y, up])
    mid0 = ank[0].mean(0)
    origin = mid0 + (level - mid0 @ up) * up
    info["camera_height_m"] = float(-(origin @ up))
    return r_wc, origin, info


def steady_root(h, r_wc, origin, still=(0.12, 0.22), low=(0.08, 0.12)):
    """Horizontal shift (T,3) in world axes that keeps a standing foot where it is.

    One camera gives the distance to the performer poorly: the whole body drifts back and forth by several cm
    while a foot that stands does not move in the picture. Minimises the motion of feet that are low and still
    in the image (m/s at their depth, still = fully / not at all), with a weak pull to the estimate that is
    weaker along the view than across it, and a smooth shift where no foot stands."""
    n = len(h.joints)
    view = r_wc @ np.array([0.0, 0.0, 1.0])
    view = normalize(np.array([view[0], view[1], 0.0]))
    axes = np.stack([view, np.cross([0.0, 0.0, 1.0], view)])  # along the view, across it
    feet, weight = [], []
    for s in SIDES:
        a = h.p(f"ankle_{s}")
        uv = gaussian_filter1d(a[:, :2] / a[:, 2:], 1.0, axis=0, mode="nearest")
        v = np.linalg.norm(np.gradient(uv, axis=0), axis=1) * h.fps * a[:, 2]
        w = (a - origin) @ r_wc.T
        c = np.clip((still[1] - v) / (still[1] - still[0]), 0, 1) * np.clip((low[1] - w[:, 2]) / (low[1] - low[0]), 0, 1)
        feet.append(w @ axes.T)
        weight.append(np.minimum(c[1:], c[:-1]))
    d1 = diags([-1.0, 1.0], [0, 1], shape=(n - 1, n))
    d2 = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    shift = np.zeros((n, 2))
    for k, pull in enumerate((0.01, 0.03)):
        a = pull ** 2 * identity(n) + 0.3 ** 2 * d2.T @ d2
        b = np.zeros(n)
        for f, w in zip(feet, weight):
            a = a + d1.T @ diags(w) @ d1
            b -= d1.T @ (w * np.diff(f[:, k]))
        shift[:, k] = splu(a.tocsc()).solve(b)
    info = {"standing_fraction": float((np.max(weight, axis=0) > 0.5).mean()),
            "shift_cm_rms_max": [float(100 * np.sqrt((shift ** 2).sum(1).mean())), float(100 * np.linalg.norm(shift, axis=1).max())]}
    return shift @ axes, info


# ---- robot side --------------------------------------------------------------------

class Point:
    def __init__(self, m, spec):
        kind, name = spec.split(":")
        self.site = kind == "site"
        self.id = m.site(name).id if self.site else m.body(name).id

    def pos(self, d):
        return d.site_xpos[self.id] if self.site else d.xpos[self.id]

    def jac(self, m, d, out):
        if self.site:
            mujoco.mj_jacSite(m, d, out, None, self.id)
        else:
            mujoco.mj_jacBody(m, d, out, None, self.id)


class Robot:
    def __init__(self):
        self.m = g1_model.load_g1()
        self.d = mujoco.MjData(self.m)
        self.lo, self.hi = g1_model.joint_limits(self.m)
        self.feet = g1_model.foot_contact_points(self.m)
        self.body = {n: self.m.body(n).id for n in ("pelvis", "torso_link")}
        for s in SIDES.values():
            self.body[f"foot_{s}"] = self.m.body(f"{s}_ankle_roll_link").id
            self.body[f"hand_{s}"] = self.m.body(f"{s}_wrist_yaw_link").id
        self.ankle = {s: Point(self.m, f"body:{s}_ankle_pitch_link") for s in SIDES.values()}
        self.segments = []
        for a, b, pa, pb, w in SEGMENTS:
            for k, s in SIDES.items():
                self.segments.append((f"{a}_{k}", f"{b}_{k}", Point(self.m, pa.format(s)),
                                      Point(self.m, pb.format(s)), w))
        self.zero()
        self.seg_len = [float(np.linalg.norm(pb.pos(self.d) - pa.pos(self.d))) for _, _, pa, pb, _ in self.segments]
        self.stand_pelvis_z = float(self.d.qpos[2] - min(g1_model.sole_z(self.d, self.feet)))
        self.ankle_above_sole = float(self.ankle["left"].pos(self.d)[2] - min(g1_model.sole_z(self.d, self.feet)))
        self.ankle_half_width = float(abs(self.ankle["left"].pos(self.d)[1]))
        leg = [self.seg_len[i] for i, s in enumerate(self.segments) if s[0].startswith(("hip_L", "knee_L"))]
        self.leg_length = float(sum(leg))
        names = list(g1_model.G1_JOINT_NAMES)
        self.prior_w = np.array([WEIGHTS["prior_distal"] if any(k in n for k in DISTAL) else WEIGHTS["prior"]
                                 for n in names])
        self.temporal_w = np.full(len(names), WEIGHTS["temporal"])
        self.wrist_joints = [i for i, n in enumerate(names) if "wrist" in n]
        self.nv = self.m.nv
        self.arm_joints = {k: [names.index(f"{s}_{j}_joint") for j in ARM_JOINTS] for k, s in SIDES.items()}
        self.arm_segments = {k: [i for i, seg in enumerate(self.segments) if seg[0].endswith(f"_{k}")
                                 and seg[4] in ("arm", "hand")] for k in SIDES}

    def follow_hands(self):
        """The wrists now have a direct target: pull them less towards zero and towards the previous frame."""
        self.prior_w[self.wrist_joints] = WEIGHTS["prior_wrist"]
        self.temporal_w[self.wrist_joints] = WEIGHTS["temporal_wrist"]

    def zero(self):
        self.d.qpos[:] = 0
        self.d.qpos[2], self.d.qpos[3] = 0.793, 1.0
        self.fk()

    def fk(self):
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def rot(self, name):
        return self.d.xmat[self.body[name]].reshape(3, 3)

    def jac_body(self, name, jp, jr):
        mujoco.mj_jacBody(self.m, self.d, jp, jr, self.body[name])


def arm_error(rb, tgt, side):
    """Mean direction error (deg) of one arm's segments in the current pose. With a measured hand, the hand's
    share is its rotation error instead of its direction error."""
    d = rb.d
    e = [np.arccos(np.clip(normalize(rb.segments[k][3].pos(d) - rb.segments[k][2].pos(d)) @ tgt["dirs"][k], -1, 1))
         for k in rb.arm_segments[side]]
    if "hand_left" in tgt:
        s = SIDES[side]
        w = tgt[f"hand_w_{s}"]
        e[-1] = (1 - w) * e[-1] + w * np.linalg.norm(log_so3(tgt[f"hand_{s}"] @ rb.rot(f"hand_{s}").T))
    return float(np.degrees(np.mean(e)))


def solve_with_restarts(rb, tgt, q_prev, iters):
    """Warm-started solve; an arm that ends far from its targets is re-solved from ARM_SEEDS and the
    restart is kept if it lowers that arm's error by more than 5 deg."""
    solve_frame(rb, tgt, q_prev, iters)
    restarts = 0
    for side in SIDES:
        err = arm_error(rb, tgt, side)
        if err < ARM_RESEED_DEG:
            continue
        best, best_err = rb.d.qpos.copy(), err
        sign = 1.0 if side == "L" else -1.0
        idx = 7 + np.array(rb.arm_joints[side])
        for p_, r_, y_, e_ in ARM_SEEDS:
            rb.d.qpos[:] = best
            rb.d.qpos[idx] = [p_, sign * r_, sign * y_, e_, 0.0, 0.0, 0.0]
            solve_frame(rb, tgt, rb.d.qpos[7:].copy(), iters)
            e = arm_error(rb, tgt, side)
            if e < best_err - 5.0:
                best, best_err = rb.d.qpos.copy(), e
        restarts += best_err < err - 5.0
        rb.d.qpos[:] = best
        rb.fk()
    return restarts


def ik_pass(rb, tg, order, iters, init):
    """Solve frames in the given order, each warm-started from the previous one solved."""
    rb.d.qpos[:] = init
    rb.fk()
    q, err, restarts = np.zeros((len(tg), rb.m.nq)), np.zeros((len(tg), len(SIDES))), 0
    for t in order:
        restarts += solve_with_restarts(rb, tg[t], rb.d.qpos[7:].copy(), iters)
        q[t] = rb.d.qpos
        err[t] = [arm_error(rb, tg[t], side) for side in SIDES]
    return q, err, restarts


def splice_arms(rb, cands, errs, jump_cost):
    """Per arm, pick one candidate solution per frame (dynamic programming) minimising the arm's direction
    error (deg) plus jump_cost (deg per rad) times the largest arm-joint change between frames. Forward
    and backward passes can sit in different IK basins for the same arm direction; this switches between
    them where they agree instead of jumping. Non-arm joints come from the first candidate."""
    out = cands[0].copy()
    switches = {}
    T, n = len(out), len(cands)
    for si, side in enumerate(SIDES):
        idx = 7 + np.array(rb.arm_joints[side])
        arm = np.stack([c[:, idx] for c in cands])  # (n,T,k)
        err = np.stack([e[:, si] for e in errs])  # (n,T)
        cost, back = err[:, 0].copy(), np.zeros((T, n), int)
        for t in range(1, T):
            jump = np.abs(arm[:, None, t] - arm[None, :, t - 1]).max(-1)  # (now, before)
            total = cost[None, :] + jump_cost * jump
            back[t] = total.argmin(1)
            cost = total.min(1) + err[:, t]
        path = np.zeros(T, int)
        path[-1] = cost.argmin()
        for t in range(T - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        out[:, idx] = arm[path, np.arange(T)]
        switches[side] = int((np.diff(path) != 0).sum())
    return out, switches


def solve_frame(rb, tgt, q_prev, iters, tol=1e-5):
    m, d, nv = rb.m, rb.d, rb.nv
    jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
    jb = np.zeros((3, nv))
    w = WEIGHTS
    for _ in range(iters):
        rb.fk()
        rows, errs = [], []

        def add(jac, err, weight):
            rows.append(weight * jac)
            errs.append(weight * err)

        rb.jac_body("pelvis", jp, jr)
        e = tgt["root"] - d.qpos[:3]
        add(jp[:2].copy(), e[:2], w["root_xy"])
        add(jp[2:3].copy(), e[2:3], w["root_z"])
        # pelvis orientation error in the target pelvis frame, with a weak pitch component
        ax = tgt["pelvis"].T * np.array([[w["pelvis"]], [w["pelvis_pitch"]], [w["pelvis"]]])
        add(ax @ jr, ax @ log_so3(tgt["pelvis"] @ rb.rot("pelvis").T), 1.0)
        rb.jac_body("torso_link", jp, jr)
        add(jr.copy(), log_so3(tgt["torso"] @ rb.rot("torso_link").T), w["torso"])
        for s in SIDES.values():
            rb.jac_body(f"foot_{s}", jp, jr)
            add(jr.copy(), log_so3(tgt[f"foot_{s}"] @ rb.rot(f"foot_{s}").T), tgt[f"foot_w_{s}"])
            rb.ankle[s].jac(m, d, jp)
            add(jp.copy(), tgt[f"ankle_{s}"] - rb.ankle[s].pos(d), tgt[f"ankle_w_{s}"])
        seg_w = [w[seg[4]] for seg in rb.segments]
        if "hand_left" in tgt:
            for k, s in SIDES.items():
                conf = tgt[f"hand_w_{s}"]
                rb.jac_body(f"hand_{s}", jp, jr)
                add(jr.copy(), log_so3(tgt[f"hand_{s}"] @ rb.rot(f"hand_{s}").T), w["hand_rot"] * np.sqrt(conf))
                seg_w[rb.arm_segments[k][-1]] *= np.sqrt(1 - conf)
        for k, (_, _, pa, pb, _) in enumerate(rb.segments):
            pa.jac(m, d, jp)
            pb.jac(m, d, jb)
            add(jb - jp, tgt["dirs"][k] * rb.seg_len[k] - (pb.pos(d) - pa.pos(d)), seg_w[k])
        q = d.qpos[7:]
        eye = np.eye(nv)[6:]
        add(eye * rb.temporal_w[:, None], (q_prev - q) * rb.temporal_w, 1.0)
        add(eye * rb.prior_w[:, None], -q * rb.prior_w, 1.0)
        A, b = np.vstack(rows), np.concatenate(errs)
        dq = np.linalg.solve(A.T @ A + w["damping"] * np.eye(nv), A.T @ b)
        mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
        d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
        d.qpos[7:] = np.clip(d.qpos[7:], rb.lo + 1e-3, rb.hi - 1e-3)
        if np.abs(dq).max() < tol:
            break
    rb.fk()


# ---- main --------------------------------------------------------------------------

def stance_phases(c, min_len=4, max_gap=3):
    """[start, end) runs of c > 0.5, with gaps of up to max_gap frames filled and runs under min_len dropped."""
    on = np.r_[False, c > 0.5, False]
    edges = np.flatnonzero(np.diff(on.astype(int)))
    runs = [list(r) for r in edges.reshape(-1, 2)]
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= max_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged if b - a >= min_len]


def lock_feet(xy, yaw, phases):
    """Constant (mean) position and heading inside each stance phase; outside, the offset to the free
    trajectory is interpolated between the neighbouring phases, so the target stays continuous."""
    T = len(xy)
    if not phases:
        return xy, yaw
    yaw = np.unwrap(yaw)
    off = np.zeros((T, 3))
    held = np.zeros(T, bool)
    for a, b in phases:
        off[a:b, :2] = xy[a:b].mean(0) - xy[a:b]
        off[a:b, 2] = yaw[a:b].mean() - yaw[a:b]
        held[a:b] = True
    t = np.arange(T)
    for j in range(3):
        off[~held, j] = np.interp(t[~held], t[held], off[held, j])
    return xy + off[:, :2], yaw + off[:, 2]


def build_targets(h, rb, r_wc, origin, scale, foot_lock=True):
    P = (h.joints - origin) @ r_wc.T  # (T,B,3) world, human metres
    Rw = r_wc @ h.delta @ C.T  # (T,B,3,3) segment orientation in robot convention
    T = len(P)
    pw = lambda n: P[:, h.i(n)]  # noqa: E731
    rw = lambda n: Rw[:, h.i(n)]  # noqa: E731

    root_z_stand = np.percentile(pw("root")[:, 2], 90)
    root = np.c_[scale * pw("root")[:, :2],
                 rb.stand_pelvis_z + scale * (pw("root")[:, 2] - root_z_stand)]
    pelvis_yaw = yaw_of_matrix(rw("root"))
    hip_half = np.median(np.linalg.norm(pw("hip_L") - pw("hip_R"), axis=1)) / 2
    widen = rb.ankle_half_width - scale * hip_half

    contact, stance_count = {}, {}
    tg = [dict() for _ in range(T)]
    for k, s in SIDES.items():
        a = pw(f"ankle_{k}")
        vh = np.linalg.norm(np.gradient(a[:, :2], axis=0), axis=1) * h.fps
        c = np.clip((0.08 - a[:, 2]) / 0.05, 0, 1) * np.clip((0.5 - vh) / 0.25, 0, 1)
        contact[s] = gaussian_filter1d(c, 1.0, mode="nearest")
        side = 1.0 if k == "L" else -1.0
        lateral = np.stack([-np.sin(pelvis_yaw), np.cos(pelvis_yaw), np.zeros(T)], 1) * side * widen
        ankle = np.c_[scale * a[:, :2], rb.ankle_above_sole + scale * a[:, 2]] + lateral
        foot_yaw = yaw_of_matrix(rw(f"ankle_{k}"))
        phases = stance_phases(contact[s])
        locked = np.zeros(T)
        for p0, p1 in phases:
            locked[p0:p1] = 1.0
        if foot_lock:
            ankle[:, :2], foot_yaw = lock_feet(ankle[:, :2], foot_yaw, phases)
            contact[s] = np.maximum(locked, np.minimum(contact[s], 0.49))  # stance = the locked phases
        stance_count[s] = len(phases)
        for t in range(T):
            tg[t][f"ankle_{s}"] = ankle[t]
            tg[t][f"ankle_w_{s}"] = WEIGHTS["ankle_locked"] if foot_lock and locked[t] else WEIGHTS["ankle"]
            tg[t][f"foot_{s}"] = rot_z(foot_yaw[t])
            tg[t][f"foot_w_{s}"] = WEIGHTS["foot_air"] + (WEIGHTS["foot_contact"] - WEIGHTS["foot_air"]) * contact[s][t]
    dirs = np.stack([normalize(pw(b) - pw(a)) for a, b, *_ in rb.segments], 1)  # (T,S,3)
    for t in range(T):
        tg[t].update(root=root[t], pelvis=rw("root")[t], torso=rw("chest")[t], dirs=dirs[t])
    info = {"leg_scale": float(scale), "ankle_widen_m": float(widen),
            "human_pelvis_height_m": float(root_z_stand),
            "foot_lock": bool(foot_lock), "stance_phases": stance_count,
            "contact_fraction": {s: float((c > 0.5).mean()) for s, c in contact.items()}}
    return tg, contact, info


def add_hands(tg, path, h, r_wc):
    """Palm orientation targets (world) and confidences from extract_hands.py, for the retargeted frames."""
    with np.load(path, allow_pickle=False) as z:
        if z["side"].tolist() != list(SIDES):
            raise SystemExit(f"{path}: unexpected hand order")
        k0 = h.video_frames[0] - int(z["frame_range"][0])
        rot, weight = z["hand_rot"][k0:k0 + len(tg)], z["hand_weight"][k0:k0 + len(tg)]
    if len(rot) != len(tg):
        raise SystemExit(f"{path} does not cover the retargeted frames")
    for t, g in enumerate(tg):
        for j, s in enumerate(SIDES.values()):
            g[f"hand_{s}"], g[f"hand_w_{s}"] = r_wc @ rot[t, j], float(np.clip(weight[t, j], 0, 1))
    return {"hands": str(path), "hand_confident_fraction": np.round((weight > 0.3).mean(0), 3).tolist()}


def limit_speed(q, fps, vmax, reach=3, rounds=200):
    """Joint trajectories (T,n) with no step faster than vmax (rad/s): around each faster step the samples count
    less and less in a smoothing fit, so the turn spreads over the neighbouring frames; the rest barely moves."""
    T = len(q)
    d2 = np.diff(np.eye(T), n=2, axis=0)
    penalty = 0.2 * d2.T @ d2
    bands = np.stack([np.r_[np.zeros(k), np.diag(penalty, k)] for k in (2, 1, 0)])
    out = q.copy()
    for j in range(q.shape[1]):
        w, x = np.ones(T), q[:, j]
        for _ in range(rounds):
            fast = np.flatnonzero(np.abs(np.diff(x)) * fps > vmax)
            if not len(fast):
                break
            near = np.unique(np.clip(fast[:, None] + np.arange(-reach, reach + 2), 0, T - 1))
            w[near] *= 0.8
            system = bands.copy()
            system[2] += w
            x = solveh_banded(system, w * q[:, j])
        out[:, j] = x
    return out


def hermite(x, c0, c1, fps):
    """Cubic curve over frames c0..c1 of x (T, k) that joins its neighbours in position and speed."""
    n, T = c1 - c0, len(x)
    u = np.arange(n + 1)[:, None] / n
    v0 = (x[c0] - x[c0 - 1]) * fps if c0 > 0 else 0 * x[c0]
    v1 = (x[c1 + 1] - x[c1]) * fps if c1 < T - 1 else 0 * x[c1]
    span = n / fps
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * x[c0] + (u ** 3 - 2 * u ** 2 + u) * span * v0
            + (3 * u ** 2 - 2 * u ** 3) * x[c1] + (u ** 3 - u ** 2) * span * v1)


def slow_flips(q, fps, groups, lo, hi, flip_speed, vmax):
    """Arm configuration changes stretched into a swing no faster than vmax (rad/s).

    Near the shoulder-roll limit an arm can have to change IK branch (shoulder pitch and yaw by about pi) within a
    few frames; a real arm with its soft gains cannot follow that. Each run of frames in which a joint of a group
    (columns of q) moves faster than flip_speed is replaced, for the whole group, by a cubic Hermite curve that
    joins the frames around it in position and speed, the span grown until the curve stays under vmax."""
    out, flips = q.copy(), []
    T = len(q)
    for name, idx in groups.items():
        x = out[:, idx]
        while True:
            fast = np.flatnonzero(np.abs(np.diff(x, axis=0)).max(1) * fps > flip_speed)
            if not len(fast):
                break
            a = b = fast[0]
            while b + 1 < T - 1 and np.abs(x[b + 2] - x[b + 1]).max() * fps > flip_speed:
                b += 1
            c0, c1, before = a, b + 1, np.abs(np.diff(x[a:b + 2], axis=0)).max() * fps
            while True:
                curve = np.clip(hermite(x, c0, c1, fps), lo[idx], hi[idx])
                if np.abs(np.diff(curve, axis=0)).max() * fps <= vmax or (c0 == 0 and c1 == T - 1):
                    break
                c0, c1 = max(c0 - 1, 0), min(c1 + 1, T - 1)
            jump = float(np.abs(x[b + 1] - x[a]).max())
            x[c0:c1 + 1] = curve
            flips.append({"arm": name, "at_s": round(float(a) / fps, 2), "jump_rad": round(jump, 2),
                          "speed_before": round(float(before), 1), "swing_s": [round(float(c0) / fps, 2), round(float(c1) / fps, 2)]})
        out[:, idx] = x
    return out, flips


def hand_report(rb, qpos, tg, fps):
    """How well the hand links follow the measured palms, and what the wrists do for it."""
    err, w = np.zeros((len(qpos), 2)), np.zeros((len(qpos), 2))
    for t in range(len(qpos)):
        rb.d.qpos[:] = qpos[t]
        rb.fk()
        for j, s in enumerate(SIDES.values()):
            err[t, j] = np.degrees(np.linalg.norm(log_so3(tg[t][f"hand_{s}"] @ rb.rot(f"hand_{s}").T)))
            w[t, j] = tg[t][f"hand_w_{s}"]
    q = qpos[:, 7:]
    return {"hand_rot_err_deg_median": [round(float(np.median(err[w[:, j] > 0.1, j])), 1) for j in range(2)],
            "hand_rot_err_deg_p95": [round(float(np.percentile(err[w[:, j] > 0.1, j], 95)), 1) for j in range(2)],
            "wrist_range_deg_p1_p99": {g1_model.G1_JOINT_NAMES[i]: np.degrees(np.percentile(q[:, i], [1, 99])).round().tolist()
                                       for i in rb.wrist_joints},
            "wrist_speed_rad_s_p99_max": {g1_model.G1_JOINT_NAMES[i]: np.round(
                [np.percentile(v := np.abs(np.diff(q[:, i])) * fps, 99), v.max()], 1).tolist() for i in rb.wrist_joints}}


def quat_smooth(q, sigma):
    q = g1_model.hemisphere_continuous(q)
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def ground(rb, qpos, contact):
    """Root height offset per frame: support soles on z=0, nothing below it."""
    T = len(qpos)
    soles = np.zeros((T, 2))
    for t in range(T):
        rb.d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(rb.m, rb.d)
        soles[t] = g1_model.sole_z(rb.d, rb.feet)
    c = np.stack([contact["left"], contact["right"]], 1) > 0.5
    sup = np.where(c, soles, np.inf).min(1)
    has = np.isfinite(sup)
    t = np.arange(T)
    dz = np.interp(t, t[has], -sup[has]) if has.any() else -soles.min(1)
    dz = gaussian_filter1d(np.maximum(dz, -soles.min(1)), 2.0, mode="nearest")
    return np.maximum(dz, -soles.min(1)), soles


def evaluate(rb, qpos, tg, contact, fps):
    seg_err, rot_err, ankle_err, skate, soles = [], [], [], [], []
    prev = None
    for t in range(len(qpos)):
        rb.d.qpos[:] = qpos[t]
        rb.fk()
        d = rb.d
        seg_err.append([np.degrees(np.arccos(np.clip(normalize(pb.pos(d) - pa.pos(d)) @ tg[t]["dirs"][k], -1, 1)))
                        for k, (_, _, pa, pb, _) in enumerate(rb.segments)])
        rot_err.append([np.degrees(np.linalg.norm(log_so3(tg[t][n] @ rb.rot(b).T)))
                        for n, b in (("pelvis", "pelvis"), ("torso", "torso_link"))])
        ankle_err.append([np.linalg.norm(tg[t][f"ankle_{s}"][:2] - rb.ankle[s].pos(d)[:2]) for s in SIDES.values()])
        feet = np.array([d.xpos[rb.body[f"foot_{s}"]].copy() for s in SIDES.values()])
        if prev is not None:
            for j, s in enumerate(SIDES.values()):
                if contact[s][t] > 0.5 and contact[s][t - 1] > 0.5:
                    skate.append(np.linalg.norm(feet[j, :2] - prev[j, :2]) * fps)
        prev = feet
        soles.append(g1_model.sole_z(d, rb.feet))
    seg_err = np.array(seg_err)
    names = [f"{a}->{b}" for a, b, *_ in rb.segments]
    q = qpos[:, 7:]
    at_limit = (q <= rb.lo + 2e-3) | (q >= rb.hi - 2e-3)
    speed = np.abs(np.diff(q, axis=0)) * fps
    return {
        "max_joint_speed_rad_s": {g1_model.G1_JOINT_NAMES[j]: round(float(speed[:, j].max()), 1)
                                  for j in np.argsort(speed.max(0))[::-1][:4]},
        "frames_over_10_rad_s": int((speed > 10).any(1).sum()),
        "segment_dir_err_deg_mean": dict(zip(names, np.round(seg_err.mean(0), 2).tolist())),
        "segment_dir_err_deg_p95": float(np.percentile(seg_err, 95)),
        "pelvis_torso_rot_err_deg_mean": np.round(np.mean(rot_err, 0), 2).tolist(),
        "ankle_xy_err_m_mean": float(np.mean(ankle_err)),
        "support_foot_skate_m_per_s_mean": float(np.mean(skate)) if skate else None,
        "min_sole_z_m": float(np.min(soles)),
        "joint_frames_at_limit": {g1_model.G1_JOINT_NAMES[j]: int(at_limit[:, j].sum())
                                  for j in np.flatnonzero(at_limit.any(0))},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hmr", type=Path)
    p.add_argument("--out", type=Path, required=True, help="output path stem (.csv/.npz/.json are added)")
    p.add_argument("--hands", type=Path, help="extract_hands.py output: follow the measured palm orientation")
    p.add_argument("--wrist-speed", type=float, default=15.0, help="with --hands: fastest wrist joint speed, rad/s")
    p.add_argument("--flip-speed", type=float, default=20.0,
                   help="a shoulder or elbow faster than this (rad/s) is an arm changing IK branch: it is slowed down")
    p.add_argument("--arm-speed", type=float, default=10.0, help="fastest swing such a branch change becomes, rad/s")
    p.add_argument("--start-s", type=float, default=0.0, help="window within the extracted frames")
    p.add_argument("--end-s", type=float, default=None)
    p.add_argument("--scale", type=float, default=None, help="robot/human length ratio (default: leg lengths)")
    p.add_argument("--sigma-pos", type=float, default=1.5, help="pre-IK smoothing of limb positions, frames")
    p.add_argument("--sigma-root", type=float, default=3.0, help="pre-IK smoothing of the body translation")
    p.add_argument("--sigma-rot", type=float, default=1.5, help="pre-IK smoothing of bone rotations")
    p.add_argument("--sigma-post", type=float, default=1.0, help="post-IK smoothing of the robot trajectory")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--no-foot-lock", action="store_true", help="let support feet follow the estimate freely")
    p.add_argument("--no-steady-root", action="store_true", help="keep the estimated distance to the camera, jitter included")
    p.add_argument("--jump-cost", type=float, default=60.0,
                   help="arm splice: direction error (deg) worth one radian of joint jump between frames")
    p.add_argument("--up", choices=("auto", "trunk", "camera", "plane"), default="auto",
                   help="world up: trunk line (auto unless the ankle plane is trustworthy), level camera, ankle plane")
    p.add_argument("--output-fps", type=float, default=50.0)
    args = p.parse_args()

    t0 = time.time()
    h = Human(args.hmr, args.start_s, args.end_s, args.sigma_pos, args.sigma_root, args.sigma_rot)
    r_wc, origin, frame_info = world_frame(h, args.up)
    if not args.no_steady_root:
        shift, frame_info["steady_root"] = steady_root(h, r_wc, origin)
        h.joints += (shift @ r_wc)[:, None]
    rb = Robot()
    human_leg = np.median(np.linalg.norm(h.p("knee_L") - h.p("hip_L"), axis=1)
                          + np.linalg.norm(h.p("ankle_L") - h.p("knee_L"), axis=1))
    scale = args.scale or rb.leg_length / human_leg
    tg, contact, target_info = build_targets(h, rb, r_wc, origin, scale, foot_lock=not args.no_foot_lock)
    T = len(tg)
    if args.hands:
        target_info.update(add_hands(tg, args.hands, h, r_wc))
        rb.follow_hands()

    rb.zero()
    rb.d.qpos[:3] = tg[0]["root"]
    mujoco.mju_mat2Quat(rb.d.qpos[3:7], tg[0]["pelvis"].reshape(-1))
    solve_with_restarts(rb, tg[0], rb.d.qpos[7:].copy(), 200)
    q_fwd, e_fwd, r_fwd = ik_pass(rb, tg, range(T), args.iters, rb.d.qpos.copy())
    q_bwd, e_bwd, r_bwd = ik_pass(rb, tg, range(T - 1, -1, -1), args.iters, q_fwd[-1])
    qpos, arm_switches = splice_arms(rb, [q_fwd, q_bwd], [e_fwd, e_bwd], args.jump_cost)
    restarts = r_fwd + r_bwd
    t_ik = time.time() - t0

    if args.sigma_post > 0:
        qpos[:, :3] = gaussian_filter1d(qpos[:, :3], args.sigma_post, axis=0, mode="nearest")
        qpos[:, 3:7] = quat_smooth(qpos[:, 3:7], args.sigma_post)
        qpos[:, 7:] = np.clip(gaussian_filter1d(qpos[:, 7:], args.sigma_post, axis=0, mode="nearest"), rb.lo, rb.hi)
    groups = {s: 7 + np.array(rb.arm_joints[s][:4]) for s in SIDES}  # shoulder pitch, roll, yaw and elbow
    qpos, arm_flips = slow_flips(qpos, h.fps, groups, np.r_[np.zeros(7), rb.lo], np.r_[np.zeros(7), rb.hi],
                                 args.flip_speed, args.arm_speed)
    for flip in arm_flips:
        print(f"arm {flip['arm']} changes IK branch at {flip['at_s']} s ({flip['jump_rad']} rad at {flip['speed_before']} rad/s): "
              f"slowed into a swing over {flip['swing_s'][0]}-{flip['swing_s'][1]} s")
    if args.hands:
        wrist = 7 + np.array(rb.wrist_joints)
        qpos[:, wrist] = limit_speed(qpos[:, wrist], h.fps, args.wrist_speed)
    dz, soles_before = ground(rb, qpos, contact)
    qpos[:, 2] += dz

    report = {"source": str(args.hmr), "video_frames": list(h.video_frames), "fps": h.fps, "frames": T,
              "gap_filled_frames": h.filled, "ik_seconds": round(t_ik, 1), "arm_restarts": int(restarts),
              "arm_pass_switches": arm_switches, "arm_flips_slowed": arm_flips,
              "world_frame": {**frame_info, "R_world_from_camera": r_wc.tolist(), "origin_camera": origin.tolist()},
              "targets": target_info, "ground_offset_m": [float(dz.min()), float(dz.max())],
              **evaluate(rb, qpos, tg, contact, h.fps)}
    if args.hands:
        report["hand"] = hand_report(rb, qpos, tg, h.fps)
        print(json.dumps(report["hand"], indent=1))

    rows = np.c_[qpos[:, :3], qpos[:, [4, 5, 6, 3]], qpos[:, 7:]]
    rows[:, 3:7] = g1_model.hemisphere_continuous(rows[:, 3:7])
    out_csv, out_npz, out_json = (args.out.with_suffix(s) for s in (".csv", ".npz", ".json"))
    g1_model.save_csv(out_csv, rows)
    motion = convert(rows, h.fps, args.output_fps, source=out_csv.name)
    np.savez(out_npz, **motion)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ("frames", "fps", "ik_seconds", "arm_restarts", "arm_pass_switches",
                                             "max_joint_speed_rad_s", "targets",
                                             "segment_dir_err_deg_mean", "pelvis_torso_rot_err_deg_mean",
                                             "ankle_xy_err_m_mean", "support_foot_skate_m_per_s_mean",
                                             "min_sole_z_m", "joint_frames_at_limit")}, indent=1))
    print(f"world frame: {frame_info}")
    print(f"{out_csv} ({T} frames @ {h.fps:g}), {out_npz} ({len(motion['joint_pos'])} frames @ {args.output_fps:g} Hz)")


if __name__ == "__main__":
    main()
