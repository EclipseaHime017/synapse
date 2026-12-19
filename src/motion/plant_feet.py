"""Repair the foot placement of a retargeted G1 motion and add stance buffers for deployment.

  envs/sim/bin/python -m motion.plant_feet resources/amanda/versions/raw.npz \
      --out resources/amanda/versions/full.npz

Retargeting grounds only the lowest point of the body per frame, so support feet hover, stand on an edge
and slowly twist. This tool
  * splits each foot into steps (it travels, turns, or is lifted more than LIFT_M) and stances (everything else);
  * plants every stance: sole flat on the floor at one fixed position and heading;
  * carries each step from one plant to the next along the original swing, offset smoothly, and lifts it so
    the lowest sole point clears --clearance at mid-swing;
  * shifts the pelvis sideways, smoothly, so the zero-moment point stays over the planted feet as far as the
    motion allows (--balance 0 turns this off): a retargeted one-leg pose often stands beside its own foot;
  * re-solves the two legs, letting the pelvis move slightly (smoothed) where a leg cannot reach, and rise where a
    squat is deeper than the ankles allow a flat foot (G1 has no toe joint). All joints above the pelvis keep
    their original angles.
The buffer is  stance hold -> blend in -> motion -> blend out -> stance hold  (mjlab KNEES_BENT_KEYFRAME, as
clip_motion.py --buffer), but feet never slide: one foot of the stance is put exactly on its plant in the
motion, and the other takes one real step while the pelvis shifts over the support foot.

Output fields match clip_motion.py --buffer, plus foot_contact (frames, left/right) with the planned support.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import lsq_linear
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from motion.clip_motion import (Kinematics, axis_angle, continuous, default_stance, quat_conj, quat_mul,
                                        smoothstep)
from robot import g1_model

SIDES = ("left", "right")
MOVE_SPEED = 0.08  # m/s; a foot slower than this is not travelling
MOVE_GAP = 6  # frames; shorter pauses do not end a movement
STEP_TRAVEL, STEP_TURN_DEG = 0.06, 15.0  # a movement below both is stance wobble, not a step
STEP_PAD = 3  # frames added at both ends of a step for lift-off and touch-down
MAX_TILT = np.radians(2.0)  # a planted foot tilted more than this (ankle at its limit) raises the pelvis
LIFT_M = 0.05  # a sole centre this far above its floor level is in the air, also when it does not travel
LIMIT_MARGIN = 0.02  # rad kept from the joint limits
KNEE_MIN = 0.15  # rad; near a straight knee small foot errors turn into large knee speeds
W_FOOT_POS, W_FOOT_ROT, W_FOOT_ROT_SWING = 100.0, 12.0, 4.0
W_PELVIS_XY, W_PELVIS_Z, W_PELVIS_ROT, W_POSTURE = 6.0, 4.0, 6.0, 0.05


def wxyz(rot):
    return rot.as_quat()[..., [3, 0, 1, 2]]


def from_wxyz(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]])


def heading(rot):
    m = rot.as_matrix()
    return np.arctan2(m[..., 1, 0], m[..., 0, 0])


def rot_z(yaw):
    return Rotation.from_rotvec(np.stack((0 * yaw, 0 * yaw, yaw), -1))


class Legs:
    """G1 kinematics with each sole described by its centre point on the sole plane."""

    def __init__(self):
        self.m = g1_model.load_g1()
        self.d = mujoco.MjData(self.m)
        self.feet = g1_model.foot_contact_points(self.m)
        self.sole = []
        for _, c, r in self.feet:
            bottom = (c[:, 2] - r)
            if np.ptp(bottom) > 2e-3:
                raise SystemExit("the foot collision geometry is not flat")
            self.sole.append(np.array([*c[:, :2].mean(0), bottom.min()]))
        lo, hi = g1_model.joint_limits(self.m)
        self.lo, self.hi = lo[:12] + LIMIT_MARGIN, hi[:12] - LIMIT_MARGIN
        for i, name in enumerate(g1_model.G1_JOINT_NAMES[:12]):
            if "knee" in name:
                self.lo[i] = KNEE_MIN

    def set(self, pos, quat, q):
        self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[7:] = pos, quat, q

    def fk(self):
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def foot(self, j):
        b = self.feet[j][0]
        r = self.d.xmat[b].reshape(3, 3)
        return self.d.xpos[b] + r @ self.sole[j], r.copy()

    def low_below_centre(self, j, r):
        """How far the lowest sole point lies below the sole centre for foot rotation matrices r (T,3,3)."""
        _, c, rad = self.feet[j]
        rel = (c - self.sole[j]) @ np.swapaxes(r, -1, -2)
        return -(rel[..., 2] - rad).min(-1)

    def solve(self, t, pelvis_free, iters=12):
        """Fit the targets t (dict) from the current pose; legs only, or legs plus pelvis."""
        m, d = self.m, self.d
        cols = np.arange(18) if pelvis_free else np.arange(6, 18)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            self.fk()
            rows, errs = [], []
            for j in range(2):
                p, r = self.foot(j)
                mujoco.mj_jac(m, d, jp, jr, p, self.feet[j][0])
                rows += [W_FOOT_POS * jp[:, cols], t["w_rot"][j] * jr[:, cols]]
                errs += [W_FOOT_POS * (t["foot_p"][j] - p),
                         t["w_rot"][j] * Rotation.from_matrix(t["foot_r"][j] @ r.T).as_rotvec()]
            if pelvis_free:
                r = np.zeros(9)
                mujoco.mju_quat2Mat(r, d.qpos[3:7])
                r = r.reshape(3, 3)
                w = np.array([W_PELVIS_XY, W_PELVIS_XY, W_PELVIS_Z])
                a = np.zeros((6, 18))
                a[:3, :3], a[3:, 3:6] = np.diag(w), W_PELVIS_ROT * r
                rows.append(a)
                errs.append(np.r_[w * (t["pelvis_p"] - d.qpos[:3]),
                                  W_PELVIS_ROT * Rotation.from_matrix(t["pelvis_r"] @ r.T).as_rotvec()])
            a = np.zeros((12, len(cols)))
            a[:, -12:] = W_POSTURE * np.eye(12)
            rows.append(a)
            errs.append(W_POSTURE * (t["legs"] - d.qpos[7:19]))
            low, high = self.lo - d.qpos[7:19], self.hi - d.qpos[7:19]
            pad = len(cols) - 12
            res = lsq_linear(np.vstack(rows), np.concatenate(errs),
                             (np.r_[np.full(pad, -0.2), np.minimum(low, -1e-9)],
                              np.r_[np.full(pad, 0.2), np.maximum(high, 1e-9)]), method="bvls")
            dq = np.zeros(m.nv)
            dq[cols] = res.x
            mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
            d.qpos[7:19] = np.clip(d.qpos[7:19], self.lo, self.hi)
            if np.abs(dq).max() < 1e-5:
                break
        self.fk()

    def cost(self, t):
        """Foot and pelvis part of the solve() cost in the current pose, plus the pull to the posture."""
        total = 0.0
        for j in range(2):
            p, r = self.foot(j)
            total += np.sum((W_FOOT_POS * (t["foot_p"][j] - p)) ** 2)
            total += np.sum((t["w_rot"][j] * Rotation.from_matrix(t["foot_r"][j] @ r.T).as_rotvec()) ** 2)
        w = np.array([W_PELVIS_XY, W_PELVIS_XY, W_PELVIS_Z])
        total += np.sum((w * (t["pelvis_p"] - self.d.qpos[:3])) ** 2)
        r = from_wxyz(self.d.qpos[3:7]).as_matrix()
        total += np.sum((W_PELVIS_ROT * Rotation.from_matrix(t["pelvis_r"] @ r.T).as_rotvec()) ** 2)
        return total + np.sum((W_POSTURE * (t["legs"] - self.d.qpos[7:19])) ** 2)


# ---- steps and stances -------------------------------------------------------------

def find_steps(p, yaw, fps):
    """[start, end) frames in which a foot (sole centre p, heading yaw) travels or turns to a new place, or is
    lifted: a kick or knee lift comes down where it took off, and moves mostly up, not sideways."""
    speed = np.linalg.norm(np.gradient(p, axis=0), axis=1) * fps
    lifted = p[:, 2] - np.percentile(p[:, 2], 5) > LIFT_M
    edges = np.flatnonzero(np.diff(np.r_[0, (speed > MOVE_SPEED) | lifted, 0].astype(int))).reshape(-1, 2)
    moves = []
    for a, b in edges.tolist():
        if moves and a - moves[-1][1] < MOVE_GAP:
            moves[-1][1] = b
        else:
            moves.append([a, b])
    steps, last = [], len(p) - 1
    for a, b in moves:
        e = min(b, last)
        travel, turn = np.linalg.norm(p[e, :2] - p[a, :2]), abs(np.degrees(yaw[e] - yaw[a]))
        if travel > STEP_TRAVEL or turn > STEP_TURN_DEG or p[a:b, 2].max() - p[a, 2] > LIFT_M:
            steps.append([a, b])
    return steps


def separate(steps, n):
    """Pad steps for lift-off and touch-down without ever leaving both feet in the air."""
    air = np.zeros((n, 2), bool)
    for j in range(2):
        for a, b in steps[j]:
            air[a:b, j] = True
    for both in np.flatnonzero(np.diff(np.r_[0, air.all(1), 0].astype(int))).reshape(-1, 2).tolist():
        a, b = both  # a hand-over: the foot that took off first lands half-way through the overlap
        mid = (a + b) // 2
        first = int(np.argmin([max([s for s, e in steps[j] if s <= a < e], default=n) for j in range(2)]))
        air[mid:b, first] = False
        air[a:mid, 1 - first] = False
    for _ in range(STEP_PAD):
        for j in range(2):
            grown = air[:, j] | np.r_[air[1:, j], False] | np.r_[False, air[:-1, j]]
            air[:, j] = grown & (~air[:, 1 - j] | air[:, j])
            air[[0, -1], j] = False
    return air


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0].astype(int))).reshape(-1, 2).tolist()


def plant(legs, j, p, rot, air, clearance):
    """Foot targets (sole centre, rotation): flat constant stances joined by the original swings."""
    n = len(p)
    out_p, yaw = p.copy(), np.unwrap(heading(rot))
    out_r = rot.as_matrix()
    stances = runs(~air)
    for a, b in stances:
        out_p[a:b] = [*p[a:b, :2].mean(0), 0.0]
        out_r[a:b] = rot_z(np.full(b - a, yaw[a:b].mean())).as_matrix()
    for a, b in runs(air):
        s = smoothstep((np.arange(a, b) - a + 1) / (b - a + 1))
        off0, off1 = out_p[a - 1] - p[a - 1], out_p[b] - p[b]
        out_p[a:b] = p[a:b] + (1 - s)[:, None] * off0 + s[:, None] * off1
        d0 = Rotation.from_matrix(out_r[a - 1]) * rot[a - 1].inv()
        d1 = Rotation.from_matrix(out_r[b]) * rot[b].inv()
        turn = (d1 * d0.inv()).as_rotvec()
        fix = Rotation.from_rotvec(s[:, None] * turn) * d0
        out_r[a:b] = (fix * rot[a:b]).as_matrix()
        # Height is set by the lowest sole point: the original arc, raised to the clearance.
        low = out_p[a:b, 2] - legs.low_below_centre(j, out_r[a:b])
        arc = np.sin(np.pi * (np.arange(a, b) - a + 1) / (b - a + 1)) ** 2
        low = np.maximum(low, 0.0)
        lift = max(0.0, clearance - low.max())
        out_p[a:b, 2] = np.maximum(low + lift * arc, clearance * arc) + legs.low_below_centre(j, out_r[a:b])
    return out_p, out_r


def soften(foot_p, foot_r, sigma=2.0):
    """Round the velocity corners where steps meet stances; frames well inside a stance do not change."""
    p = gaussian_filter1d(foot_p, sigma, axis=0, mode="nearest")
    q = continuous(wxyz(Rotation.from_matrix(foot_r)))
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    r = from_wxyz(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    return p, r


# ---- balance -----------------------------------------------------------------------

def support_planes(legs, foot_p, foot_r, contact, margin=0.015):
    """Per frame, the planned support polygon, slightly shrunk: (normals, offsets, corners), n @ x <= c inside."""
    out, cache = [], {}
    for t in range(len(contact)):
        pts = []
        for j in range(2):
            if contact[t, j]:
                _, c, _ = legs.feet[j]
                pts.append((foot_p[t, j] + (c - legs.sole[j]) @ foot_r[t, j].T)[:, :2])
        pts = np.concatenate(pts).round(4)
        key = pts.tobytes()
        if key not in cache:
            hull = ConvexHull(pts)
            # Corners pulled towards the middle by the margin; planes from the shrunken polygon.
            v = pts[hull.vertices]
            mid = v.mean(0)
            v = mid + (v - mid) * (1 - margin / np.linalg.norm(v - mid, axis=1, keepdims=True))
            e = ConvexHull(v).equations
            cache[key] = (e[:, :2], -e[:, 2], v[ConvexHull(v).vertices])
        out.append(cache[key])
    return out


def projector(planes):
    """f(x): nearest point of each frame's convex polygon to x (T,2). Frames sharing a polygon go together."""
    groups = {}
    for t, p in enumerate(planes):
        groups.setdefault(id(p), (p, []))[1].append(t)

    def f(x):
        y = x.copy()
        for (n, c, v), frames in groups.values():
            idx = np.array(frames)
            idx = idx[(x[idx] @ n.T > c).any(1)]
            if not len(idx):
                continue
            a, e = v, np.roll(v, -1, axis=0) - v
            u = np.clip(((x[idx, None] - a) * e).sum(-1) / (e * e).sum(-1), 0, 1)
            q = a + u[..., None] * e
            y[idx] = q[np.arange(len(idx)), np.linalg.norm(q - x[idx, None], axis=-1).argmin(1)]
        return y
    return f


def balance_shift(com, planes, fps, strength, rounds=150):
    """Smooth horizontal shift of the body that brings the zero-moment point into the support polygons:
    minimises strength * |zmp outside|^2 + |shift|^2 + smoothness, alternating with the projection."""
    n = len(com)
    s = gaussian_filter1d(com, 3.0, axis=0, mode="nearest")
    acc = np.gradient(np.gradient(s, axis=0), axis=0) * fps ** 2
    tc = com[:, 2].mean() / 9.81
    zmp = com[:, :2] - com[:, 2:3] * acc[:, :2] / (9.81 + acc[:, 2:3])
    d2 = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n)).tolil()
    d2[0, :2], d2[-1, -2:] = [-1.0, 1.0], [1.0, -1.0]  # at rest at both ends
    d2 = d2.tocsr() * fps ** 2
    to_zmp = identity(n) - tc * d2
    solve = splu((strength * to_zmp.T @ to_zmp + identity(n) + 2e-3 * d2.T @ d2).tocsc())
    shift, nearest = np.zeros((n, 2)), projector(planes)
    for _ in range(rounds):
        goal = nearest(zmp + to_zmp @ shift)
        shift = solve.solve(strength * (to_zmp.T @ (goal - zmp)))
    z = zmp + to_zmp @ shift

    def outside(x):
        return np.array([max(0.0, (p[0] @ x[t] - p[1]).max()) for t, p in enumerate(planes)])
    return shift, outside(zmp), outside(z)


# ---- stance buffer -----------------------------------------------------------------

def blend_targets(legs, q_def, end, support, n_blend, clearance, fps):
    """Targets for stance -> motion frame `end` (dict: pelvis_p, pelvis_r, q, foot_p, foot_r, and velocities
    v_pelvis, w_pelvis, v_q). The support foot keeps its plant from the motion; the other one steps."""
    yaw = heading(Rotation.from_matrix(end["foot_r"][support]))
    legs.set(np.zeros(3), [1.0, 0, 0, 0], q_def)
    legs.fk()
    feet = [legs.foot(j) for j in range(2)]
    turn = yaw - heading(Rotation.from_matrix(feet[support][1]))
    rz = rot_z(np.float64(turn)).as_matrix()
    pelvis0 = np.array([*(end["foot_p"][support][:2] - (rz @ feet[support][0])[:2]), -feet[support][0][2]])
    foot0 = [(pelvis0 + rz @ f[0], rot_z(np.float64(heading(Rotation.from_matrix(rz @ f[1])))).as_matrix()) for f in feet]
    foot0 = [(np.array([p[0], p[1], 0.0]), r) for p, r in foot0]

    x = np.arange(1, n_blend + 1) / (n_blend + 1)
    back = (np.arange(1, n_blend + 1) - (n_blend + 1)) / fps
    tau = 0.12  # s; arrive with the motion's velocity instead of stopping just before it
    run_up = tau * (np.exp(back / tau) - 1)
    s = smoothstep(x)
    # Other foot steps in the middle of the blend.
    other = 1 - support
    u = np.clip((x - 0.36) / 0.34, 0, 1)
    k = smoothstep(u)
    air = (u > 0) & (u < 1)
    foot_p = np.zeros((n_blend, 2, 3))
    foot_r = np.zeros((n_blend, 2, 3, 3))
    foot_p[:, support], foot_r[:, support] = end["foot_p"][support], end["foot_r"][support]
    pa, ra = foot0[other]
    pb, rb = end["foot_p"][other], end["foot_r"][other]
    foot_p[:, other] = pa + k[:, None] * (pb - pa)
    foot_p[:, other, 2] = clearance * np.sin(np.pi * u) ** 2
    turn_v = (Rotation.from_matrix(rb) * Rotation.from_matrix(ra).inv()).as_rotvec()
    foot_r[:, other] = (Rotation.from_rotvec(k[:, None] * turn_v) * Rotation.from_matrix(ra)).as_matrix()
    # Pelvis: to the motion pose, over the support foot while the other is in the air.
    target = end["pelvis_p"] + run_up[:, None] * end["v_pelvis"]
    pelvis = pelvis0 + s[:, None] * (target - pelvis0)
    hold = smoothstep(np.clip(x / 0.34, 0, 1)) * smoothstep(np.clip((1 - x) / 0.28, 0, 1))
    pelvis[:, :2] += (0.8 * hold)[:, None] * (end["foot_p"][support][:2] - pelvis[:, :2])
    r0, r1 = Rotation.from_matrix(rz), Rotation.from_matrix(end["pelvis_r"])
    full = (r1 * r0.inv()).as_rotvec()
    pelvis_r = (Rotation.from_rotvec((s * run_up)[:, None] * end["w_pelvis"])
                * Rotation.from_rotvec(s[:, None] * full) * r0).as_matrix()
    q = q_def + s[:, None] * (end["q"] + run_up[:, None] * end["v_q"] - q_def)
    contact = np.ones((n_blend, 2), bool)
    contact[:, other] = ~air
    stance = dict(pelvis_p=pelvis0, pelvis_r=rz, q=q_def, foot_p=np.array([f[0] for f in foot0]),
                  foot_r=np.array([f[1] for f in foot0]))
    return stance, dict(pelvis_p=pelvis, pelvis_r=pelvis_r, q=q, foot_p=foot_p, foot_r=foot_r), contact, \
        dict(support=SIDES[support], step_m=float(np.linalg.norm((pb - pa)[:2])))


def stack(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in ("pelvis_p", "pelvis_r", "q", "foot_p", "foot_r")}


def repeat(stance, n):
    return {k: np.repeat(np.asarray(v)[None], n, axis=0) for k, v in stance.items()}


# ---- main --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("motion", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clearance", type=float, default=0.06, help="lowest-sole height at mid-swing (m)")
    p.add_argument("--balance", type=float, default=3.0, help="weight of keeping the zero-moment point supported")
    p.add_argument("--no-buffer", action="store_true", help="only repair the feet")
    p.add_argument("--hold-in", type=float, default=1.0)
    p.add_argument("--blend-in", type=float, default=2.5)
    p.add_argument("--blend-out", type=float, default=2.5)
    p.add_argument("--hold-out", type=float, default=2.0)
    args = p.parse_args()

    with np.load(args.motion, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    fps = float(z["fps"].item())
    names = z["body_names"].tolist()
    root = names.index("pelvis")
    pos, quat = z["body_pos_w"][:, root].astype(float), z["body_quat_w"][:, root].astype(float)
    q = z["joint_pos"].astype(float)
    n = len(q)
    legs = Legs()
    kin = Kinematics(names, z["joint_names"].tolist())

    foot_p, foot_r = np.zeros((n, 2, 3)), np.zeros((n, 2, 3, 3))
    for t in range(n):
        legs.set(pos[t], quat[t], q[t])
        legs.fk()
        for j in range(2):
            foot_p[t, j], foot_r[t, j] = legs.foot(j)
    rots = [Rotation.from_matrix(foot_r[:, j]) for j in range(2)]
    steps = [find_steps(foot_p[:, j], np.unwrap(heading(rots[j])), fps) for j in range(2)]
    air = separate(steps, n)
    tp, tr = np.zeros_like(foot_p), np.zeros_like(foot_r)
    for j in range(2):
        tp[:, j], tr[:, j] = plant(legs, j, foot_p[:, j], rots[j], air[:, j], args.clearance)
    motion = dict(pelvis_p=pos, pelvis_r=from_wxyz(quat).as_matrix(), q=q, foot_p=tp, foot_r=tr)
    contact = ~air
    layout, notes = np.array([0, 0, n, 0, 0]), {}
    if not args.no_buffer:
        q_def = default_stance(z["joint_names"].tolist())
        n_in, n_bi, n_bo, n_out = (round(x * fps) for x in (args.hold_in, args.blend_in, args.blend_out, args.hold_out))
        ends = {}
        for name, t, sign in (("in", 0, 1.0), ("out", n - 1, -1.0)):
            ends[name] = {k: motion[k][t] for k in motion}
            ends[name].update(v_pelvis=sign * z["body_lin_vel_w"][t, root], w_pelvis=sign * z["body_ang_vel_w"][t, root],
                              v_q=sign * z["joint_vel"][t])
        # Support for a blend: the foot that stays down longer at that end of the motion.
        sup_in = int(np.argmax([np.argmax(air[:, j]) if air[:, j].any() else n for j in range(2)]))
        sup_out = int(np.argmax([np.argmax(air[::-1, j]) if air[:, j].any() else n for j in range(2)]))
        st_in, bl_in, c_in, notes["blend_in"] = blend_targets(legs, q_def, ends["in"], sup_in, n_bi, args.clearance, fps)
        st_out, bl_out, c_out, notes["blend_out"] = blend_targets(legs, q_def, ends["out"], sup_out, n_bo, args.clearance, fps)
        motion = stack([repeat(st_in, n_in), bl_in, motion, {k: v[::-1] for k, v in bl_out.items()}, repeat(st_out, n_out)])
        contact = np.concatenate([np.ones((n_in, 2), bool), c_in, contact, c_out[::-1], np.ones((n_out, 2), bool)])
        layout = np.array([n_in, n_bi, n, n_bo, n_out])
    for j in range(2):
        motion["foot_p"][:, j], motion["foot_r"][:, j] = soften(motion["foot_p"][:, j], motion["foot_r"][:, j])

    total = len(motion["q"])
    w_rot = np.where(contact, W_FOOT_ROT, W_FOOT_ROT_SWING)
    w_rot = gaussian_filter1d(w_rot, 2.0, axis=0, mode="nearest")

    def sweep(pelvis_p, pelvis_r, free):
        out = np.zeros((total, legs.m.nq))
        for t in range(total):
            # Upper body as given; legs from the original pose and from the previous frame, better one kept.
            target = dict(foot_p=motion["foot_p"][t], foot_r=motion["foot_r"][t], w_rot=w_rot[t],
                          pelvis_p=pelvis_p[t], pelvis_r=pelvis_r[t], legs=motion["q"][t, :12])
            best = np.inf
            for leg0 in [motion["q"][t, :12]] + ([out[t - 1, 7:19]] if t else []):
                legs.set(pelvis_p[t], wxyz(Rotation.from_matrix(pelvis_r[t])),
                         np.r_[np.clip(leg0, legs.lo, legs.hi), motion["q"][t, 12:]])
                legs.solve(target, free)
                cost = legs.cost(target)
                if cost < best - 1e-9:
                    best, out[t] = cost, legs.d.qpos
        return out

    first = sweep(motion["pelvis_p"], motion["pelvis_r"], True)
    # Smooth only the pelvis correction, then fit the legs to it.
    dp = gaussian_filter1d(first[:, :3] - motion["pelvis_p"], 5.0, axis=0, mode="nearest")
    base = Rotation.from_matrix(motion["pelvis_r"])
    dr = gaussian_filter1d((from_wxyz(first[:, 3:7]) * base.inv()).as_rotvec(), 5.0, axis=0, mode="nearest")
    pelvis_r = (Rotation.from_rotvec(dr) * base).as_matrix()

    def missed(qpos):
        out = np.zeros((total, 2, 3))
        for t in range(total):
            legs.set(*np.split(qpos[t], [3, 7]))
            legs.fk()
            out[t] = [legs.foot(j)[0] - motion["foot_p"][t, j] for j in range(2)]
        return out

    if args.balance > 0:
        planes = support_planes(legs, motion["foot_p"], motion["foot_r"], contact)
        for k in range(3):
            qpos = sweep(motion["pelvis_p"] + dp, pelvis_r, False)
            com = np.zeros((total, 3))
            for t in range(total):
                legs.set(*np.split(qpos[t], [3, 7]))
                legs.fk()
                com[t] = legs.d.subtree_com[0]
            shift, before, after = balance_shift(com, planes, fps, args.balance)
            if k == 0:
                first_before = before
            dp[:, :2] += shift
        print(f"ZMP outside the support by >5 cm: {100 * (first_before > 0.05).mean():.1f}% -> {100 * (after > 0.05).mean():.1f}% "
              f"of frames, worst {100 * first_before.max():.0f} -> {100 * after.max():.0f} cm")
    def tilted(qpos):
        """Angle (rad) between each planted foot and its flat target; 0 for a foot in the air."""
        out = np.zeros(total)
        for t in range(total):
            legs.set(*np.split(qpos[t], [3, 7]))
            legs.fk()
            for j in range(2):
                if contact[t, j]:
                    err = Rotation.from_matrix(motion["foot_r"][t, j] @ legs.foot(j)[1].T).magnitude()
                    out[t] = max(out[t], err)
        return out

    raised, tilt0 = np.zeros(total), None
    for _ in range(12):
        qpos = sweep(motion["pelvis_p"] + dp, pelvis_r, False)
        # A leg that is still too short leaves its foot off target: lower the pelvis there, smoothly.
        short = np.linalg.norm(missed(qpos), axis=2).max(1)
        # A squat deeper than the ankles allow tilts a planted foot onto its toe: raise the pelvis there.
        tilt = tilted(qpos)
        tilt0 = tilt if tilt0 is None else tilt0
        if short.max() < 0.004 and tilt.max() < MAX_TILT:
            break
        dp[:, 2] -= gaussian_filter1d(maximum_filter1d(np.where(short > 0.002, 1.3 * short, 0.0), 15), 4.0, mode="nearest")
        up = gaussian_filter1d(maximum_filter1d(np.where(tilt > MAX_TILT, 0.15 * tilt, 0.0), 15), 4.0, mode="nearest")
        dp[:, 2] += up
        raised += up
    print(f"planted feet tilted by up to {np.degrees(tilt0.max()):.0f} -> {np.degrees(tilt.max()):.1f} deg; "
          f"pelvis raised for that by up to {100 * raised.max():.1f} cm")

    P, Q, J = qpos[:, :3], continuous(qpos[:, 3:7]), qpos[:, 7:]
    dt = 1.0 / fps
    lin, qd = np.gradient(P, dt, axis=0), np.gradient(J, dt, axis=0)
    ang = axis_angle(quat_mul(Q[2:], quat_conj(Q[:-2]))) / (2 * dt)
    ang = np.concatenate((ang[:1], ang, ang[-1:]))
    out = {"joint_pos": J, "joint_vel": qd, **kin.body_states(P, Q, J, lin, ang, qd)}

    err = np.linalg.norm(missed(qpos), axis=2)
    m0 = int(layout[:2].sum())
    body = slice(m0, m0 + n)
    print(f"steps left/right: {len(runs(air[:, 0]))}/{len(runs(air[:, 1]))}; both feet in the air: {int(air.all(1).sum())} frames")
    print(f"pelvis moved by up to {100 * np.linalg.norm(dp[body], axis=1).max():.1f} cm (mean "
          f"{100 * np.linalg.norm(dp[body], axis=1).mean():.1f}), turned by up to {np.degrees(np.linalg.norm(dr[body], axis=1)).max():.1f} deg")
    print(f"foot target missed by p99 {100 * np.percentile(err, 99):.2f} cm, max {100 * err.max():.2f} cm "
          f"(frame {int(err.max(1).argmax())})")
    dl = np.degrees(np.abs(J[body][:, :12] - q[:, :12]))
    print(f"leg joints changed by mean {dl.mean():.1f} deg, max {dl.max():.1f}; upper-body joints by "
          f"{np.degrees(np.abs(J[body][:, 12:] - q[:, 12:])).max():.4f}")
    for k, v in notes.items():
        print(f"{k}: {v['support']} foot stays, the other steps {100 * v['step_m']:.0f} cm")

    z.update({k: v.astype(np.float32) for k, v in out.items()})
    z["foot_contact"] = contact
    if not args.no_buffer:
        z["buffer_layout_frames"] = layout
        z["buffer_layout_names"] = np.array(["hold_in", "blend_in", "motion", "blend_out", "hold_out"])
        z["stance_joint_pos"] = default_stance(z["joint_names"].tolist()).astype(np.float32)
    z["clip_of"], z["clip_frames"] = np.array(args.motion.name), np.array([0, n])
    np.savez(args.out, **z)
    print(f"{args.out}: {total} frames = {total / fps:g} s, layout {layout.tolist()}")


if __name__ == "__main__":
    main()
