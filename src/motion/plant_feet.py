"""Repair the foot placement of a retargeted G1 motion and add stance buffers for deployment.

  envs/sim/bin/python -m motion.plant_feet resources/amanda/versions/raw.npz \
      --out resources/amanda/versions/full.npz

Retargeting grounds only the lowest point of the body per frame, so support feet hover, stand on an edge
and slowly twist. This tool
  * splits each foot into steps and stances so that the planted feet stay closest to the original ones; a foot whose
    lowest sole point is over LIFT_M up (a kick, a knee lift) is always in a step;
  * plants every stance: sole flat on the floor at one fixed position and heading;
  * carries each step from one plant to the next along the original swing, offset smoothly, and lifts it so
    the lowest sole point clears --clearance at mid-swing;
  * shifts the pelvis sideways, smoothly, so the zero-moment point stays over the planted feet as far as the
    motion allows (--balance 0 turns this off; --balance-only limits it to time spans): a retargeted one-leg pose
    often stands beside its own foot;
  * re-solves the two legs, letting the pelvis move slightly (smoothed) where a leg cannot reach, and rise where a
    squat is deeper than the ankles allow a flat foot (G1 has no toe joint). All joints above the pelvis keep
    their original angles.
The buffer is  stance hold -> blend in -> motion -> blend out -> stance hold  (mjlab KNEES_BENT_KEYFRAME, as
clip_motion.py --buffer), but feet never slide: one foot of the stance is put exactly on its plant in the
motion, and the other takes one real step while the pelvis shifts over the support foot. A motion that starts or
ends in a squat gets the step at stance height and goes up or down on both feet (blend longer by that).

Output fields match clip_motion.py --buffer, plus foot_contact (frames, left/right) with the planned support and
source_time (s of the input motion per frame, which --max-turn stretches).
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter1d, maximum_filter1d
from scipy.optimize import lsq_linear
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from motion.clip_motion import (Kinematics, axis_angle, continuous, default_stance, quat_conj, quat_mul,
                                        smoothstep)
from robot import g1_model

SIDES = ("left", "right")
# Step planning: how far a planted foot may be from its original path (m, rad; one unit of cost per frame), the
# sole height above which a foot counts as lifted, the price of a frame in the air and of a step, and the lengths.
PLANT_TOL, PLANT_TURN_TOL, PLANT_HIGH = 0.03, np.radians(12.0), 0.02
LIFT_M, LIFTED_PRICE = 0.05, 1e4  # a lowest sole point this high is in the air (outside squats): planting costs this a frame
SWING_PRICE, STEP_PRICE = 1.2, 6.0
MIN_SWING, MAX_SWING, MIN_DOUBLE, MIN_PLANT = 13, 150, 3, 10  # frames at 50 Hz
MAX_SPLAY = np.radians(45.0)  # between the headings of a foot and the pelvis
SOLE_LINE = np.linspace(-0.093, 0.074, 6)  # m, points on the centre line of a sole, from its centre
MIN_GAP = 0.09  # m between the centre lines of the two soles (a sole is 0.072 wide)
MIN_SIDE = 0.07  # m from the middle of the pelvis to the side, for each foot of the original motion
KEEP_SIDE = 0.05  # m, the same for a planted foot while the body moves over it
MAX_TILT = np.radians(2.0)  # a planted foot tilted more than this (ankle at its limit) raises the pelvis
MAX_RAISE = 0.15  # m
MARGIN, MARGIN_SQUAT = 0.015, 0.08  # m, how far inside the edge of the support the zero-moment point is kept
LIMIT_MARGIN = 0.02  # rad kept from the joint limits
KNEE_MIN = 0.15  # rad; near a straight knee small foot errors turn into large knee speeds
# A blend to or from a pose this much lower than the stance (m) goes down on both feet at this mean speed (m/s), after
# the step and a pause (s): no foot is lifted in a squat.
RISE_MIN, RISE_SPEED, RISE_PAUSE = 0.08, 0.18, 0.4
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

def plan_steps(p, yaw, both, low):
    """In-air mask (frames, left/right) for the foot paths p (T,2,3: sole centres) and headings yaw (T,2);
    both (T): frames in which no foot may be lifted; low (T,2): height of the lowest sole point, above LIFT_M a foot
    is in the air (a kick lifts from its first frame, a foot on its toes stays down).

    Splits the motion into plants and swings so that the planted feet differ least from the original ones: a
    planted foot costs its squared distance from its own mean place and heading and its height, a swinging foot a
    fixed price per frame. Quick shuffles and turns therefore become alternating steps of at least MIN_SWING
    frames, always with a foot on the floor and a short double support between two swings. First both feet
    together (a search that remembers one plan per frame), then each foot exactly with the other one given."""
    n = len(p)
    x = np.concatenate((p[..., :2] / PLANT_TOL, yaw[..., None] / PLANT_TURN_TOL), -1)  # (T,2,3)
    high = (np.maximum(p[..., 2] - PLANT_HIGH, 0) / PLANT_TOL) ** 2
    high += LIFTED_PRICE * ((low > LIFT_M) & ~both[:, None])
    c1 = np.concatenate((np.zeros((1, 2, 3)), np.cumsum(x, 0)))
    c2 = np.concatenate((np.zeros((1, 2)), np.cumsum((x ** 2).sum(-1) + high, 0)))

    def planted(j, start, end):
        return c2[end, j] - c2[start, j] - ((c1[end, j] - c1[start, j]) ** 2).sum(-1) / np.maximum(end - start, 1)

    def swing(start, end, banned):
        return SWING_PRICE * (end - start) + STEP_PRICE + np.where(banned[end] > banned[start], np.inf, 0.0)

    # Both feet: segments of kind 0 (both down), 1 (left up), 2 (right up); since = start of each foot's plant.
    count = np.r_[0, np.cumsum(both)]
    best, came = np.full((3, n + 1), np.inf), np.zeros((3, n + 1, 2), int)
    since = np.zeros((3, n + 1, 2), int)
    for t in range(1, n + 1):
        for k in range(3):
            start = np.arange(0 if k == 0 else max(0, t - MAX_SWING), t - (MIN_SWING if k else MIN_DOUBLE) + 1)
            if not len(start):
                continue
            for before in ((0,) if k else (1, 2)):
                total = best[before, start]
                if k == 0:
                    total = np.where(start == 0, 0.0, total)
                else:
                    total = total + swing(start, t, count)
                for j in range(2):
                    if k != j + 1:  # a foot that stays down goes on with its plant, one that lands begins a new one
                        own = since[before, start, j]
                        total = total + planted(j, own, t) - planted(j, own, start)
                i = int(total.argmin())
                if total[i] < best[k, t]:
                    best[k, t], came[k, t] = total[i], (before, start[i])
                    since[k, t] = since[before, start[i]] if start[i] else 0
                    if k:
                        since[k, t, k - 1] = t
    air, t, k = np.zeros((n, 2), bool), n, 0
    while t > 0:
        before, start = came[k, t]
        if k:
            air[start:t, k - 1] = True
        t, k = start, before

    def one_foot(j):
        count = np.r_[0, np.cumsum(binary_dilation(air[:, 1 - j], iterations=MIN_DOUBLE) | both)]
        down, up = np.full(n + 1, np.inf), np.full(n + 1, np.inf)
        down_from, up_from = np.zeros(n + 1, int), np.zeros(n + 1, int)
        up[0] = 0.0  # the motion begins and ends planted
        for t in range(MIN_PLANT, n + 1):
            start = np.arange(0, t - MIN_PLANT + 1)
            total = up[start] + planted(j, start, t)
            down_from[t] = total.argmin()
            down[t] = total[down_from[t]]
            start = np.arange(max(1, t - MAX_SWING), t - MIN_SWING + 1)
            if len(start):
                total = down[start] + swing(start, t, count)
                up_from[t] = start[total.argmin()]
                up[t] = total.min()
        out, t = np.zeros(n, bool), n
        while t > 0:
            t = down_from[t]
            if t > 0:
                out[up_from[t]:t] = True
                t = up_from[t]
        return out

    for _ in range(5):
        before = air.copy()
        for j in range(2):
            air[:, j] = one_foot(j)
        if (air == before).all():
            break
    return air


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0].astype(int))).reshape(-1, 2).tolist()


def between(pa, ya, pb, yb):
    """Horizontal vector (..., 2) from sole b to sole a at their closest points, given centres and headings."""
    line = lambda p, y: p[..., None, :2] + SOLE_LINE[:, None] * np.stack([np.cos(y), np.sin(y)], -1)[..., None, :]  # noqa: E731
    d = line(pa, ya)[..., :, None, :] - line(pb, yb)[..., None, :, :]
    d = d.reshape(*d.shape[:-3], -1, 2)
    k = np.linalg.norm(d, axis=-1).argmin(-1)
    return np.take_along_axis(d, k[..., None, None], -2)[..., 0, :]


def places(p, yaw, air, pos, left, squat):
    """Per foot its stances [start, end, place (2), heading]: the mean of the original path (of its squat frames
    if it has any: the feet stand where they are in the squat, not where the performer comes from), moved outwards
    where the body would turn or travel across the planted foot, and apart where both feet would stand on each other."""
    out = []
    for j, side in enumerate((1.0, -1.0)):
        out.append([])
        for a, b in runs(~air[:, j]):
            own = np.arange(a, b)[squat[a:b]] if squat[a:b].any() else np.arange(a, b)
            at = p[own, j, :2].mean(0)
            room = side * ((at - pos[own, :2]) * left[own, :2]).sum(1)
            k = int(room.argmin())
            out[j].append([a, b, at + side * max(KEEP_SIDE - room[k], 0.0) * left[own[k], :2], yaw[own, j].mean()])
    for _ in range(20):
        close = False
        for one in out[0]:
            for two in out[1]:
                if min(one[1], two[1]) <= max(one[0], two[0]):
                    continue
                d = between(one[2], one[3], two[2], two[3])
                gap = np.linalg.norm(d)
                if gap < MIN_GAP - 1e-3:
                    way = d / gap if gap > 0.02 else left[max(one[0], two[0]), :2]
                    one[2], two[2] = one[2] + 0.5 * (MIN_GAP - gap) * way, two[2] - 0.5 * (MIN_GAP - gap) * way
                    close = True
        if not close:
            break
    return out


def plant(legs, j, p, rot, air, stances, clearance):
    """Foot targets (sole centre, rotation): flat constant stances joined by the original swings."""
    out_p, yaw = p.copy(), np.unwrap(heading(rot))
    out_r = rot.as_matrix()
    for a, b, at, turned in stances:
        out_p[a:b] = [*at, 0.0]
        out_r[a:b] = rot_z(np.full(b - a, turned)).as_matrix()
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


def pass_by(foot_p, foot_r, air):
    """Swinging feet led around the standing one."""
    out, yaw = foot_p.copy(), np.arctan2(foot_r[..., 1, 0], foot_r[..., 0, 0])
    for j in range(2):
        away = between(foot_p[:, j], yaw[:, j], foot_p[:, 1 - j], yaw[:, 1 - j])
        gap = np.linalg.norm(away, axis=1)
        push = np.where(air[:, j], np.maximum(MIN_GAP - gap, 0.0), 0.0)
        for a, b in runs(air[:, j]):  # the push grows and fades inside the swing
            u = (np.arange(a, b) - a + 1) / (b - a + 1)
            push[a:b] = np.minimum(maximum_filter1d(push[a:b], 5), MIN_GAP * np.sin(np.pi * u))
        out[:, j, :2] += (gaussian_filter1d(push, 1.5) * air[:, j])[:, None] * away / np.maximum(gap, 1e-3)[:, None]
    return out


def soften(foot_p, foot_r, sigma=2.0):
    """Round the velocity corners where steps meet stances; frames well inside a stance do not change."""
    p = gaussian_filter1d(foot_p, sigma, axis=0, mode="nearest")
    q = continuous(wxyz(Rotation.from_matrix(foot_r)))
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    r = from_wxyz(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    return p, r


def slow_turns(pos, rot, q, fps, limit):
    """The motion resampled so that the pelvis turns no faster than limit (deg/s), and the original time of each
    frame. The feet cannot step along with a faster spin; everything else keeps its speed."""
    n = len(q)
    rate = np.abs(np.gradient(gaussian_filter1d(np.degrees(np.unwrap(heading(rot))), 1.0, mode="nearest"))) * fps
    stretch = gaussian_filter1d(maximum_filter1d(np.maximum(rate / limit, 1.0), 17), 4.0, mode="nearest")
    at = np.r_[0.0, np.cumsum(0.5 * (stretch[1:] + stretch[:-1]))]
    k = np.interp(np.arange(int(np.floor(at[-1])) + 1), at, np.arange(n))
    quat = continuous(wxyz(rot))

    def pick(x):
        return np.stack([np.interp(k, np.arange(n), c) for c in x.T], 1)
    return pick(pos), from_wxyz(pick(quat)), pick(q), k / fps


# ---- balance -----------------------------------------------------------------------

def support_planes(legs, foot_p, foot_r, contact, margin):
    """Per frame, the planned support polygon with its corners pulled in by margin (T, m): (normals, offsets,
    corners), n @ x <= c inside."""
    out, cache = [], {}
    for t in range(len(contact)):
        pts = []
        for j in range(2):
            if contact[t, j]:
                _, c, _ = legs.feet[j]
                pts.append((foot_p[t, j] + (c - legs.sole[j]) @ foot_r[t, j].T)[:, :2])
        pts = np.concatenate(pts).round(4)
        key = pts.tobytes() + np.float64(margin[t]).tobytes()
        if key not in cache:
            hull = ConvexHull(pts)
            # Corners pulled towards the middle by the margin; planes from the shrunken polygon.
            v = pts[hull.vertices]
            mid = v.mean(0)
            v = mid + (v - mid) * (1 - margin[t] / np.linalg.norm(v - mid, axis=1, keepdims=True))
            e = ConvexHull(v).equations
            cache[key] = (e[:, :2], -e[:, 2], v[ConvexHull(v).vertices])
        out.append(cache[key])
    return out


def projector(planes):
    """f(x): nearest point of each frame's convex polygon to x (T,2). Frames sharing a polygon go together."""
    groups = {}
    for t, p in enumerate(planes):
        if p is not None:  # None: no support constraint in this frame (outside --balance-only)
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
        return np.array([max(0.0, (p[0] @ x[t] - p[1]).max()) if p is not None else 0.0 for t, p in enumerate(planes)])
    return shift, outside(zmp), outside(z)


# ---- stance buffer -----------------------------------------------------------------

def blend_targets(legs, q_def, end, support, n_blend, clearance, fps):
    """Targets for stance -> motion frame `end` (dict: pelvis_p, pelvis_r, q, foot_p, foot_r, and velocities
    v_pelvis, w_pelvis, v_q). The support foot keeps its plant from the motion; the other one steps.
    A motion frame over RISE_MIN below the stance (a squat) is reached in two parts, so that no foot is lifted in a
    squat: the step, at stance height, onto the plants of `end`; a pause; then down to `end` on both feet at
    RISE_SPEED. The blend is longer by the pause and the descent."""
    stance, blend, contact, notes = step_blend(legs, q_def, end, support, n_blend, clearance, fps)
    drop = float(stance["pelvis_p"][2] - end["pelvis_p"][2])
    if drop < RISE_MIN:
        return stance, blend, contact, notes
    feet0 = np.mean(stance["foot_p"], 0)
    up = dict(pelvis_p=np.mean(end["foot_p"], 0) + stance["pelvis_p"] - feet0, pelvis_r=stance["pelvis_r"], q=q_def,
              foot_p=end["foot_p"], foot_r=end["foot_r"], v_pelvis=np.zeros(3), w_pelvis=np.zeros(3),
              v_q=np.zeros_like(q_def))
    stance, step, contact, notes = step_blend(legs, q_def, up, support, n_blend, clearance, fps)
    n_pause, n_rise = round(RISE_PAUSE * fps), round(max(1.0, drop / RISE_SPEED) * fps)
    k = np.arange(1, n_rise + 1)
    s = smoothstep(k / (n_rise + 1))
    run_up = 0.12 * (np.exp((k - (n_rise + 1)) / fps / 0.12) - 1)  # as in step_blend
    r0, r1 = Rotation.from_matrix(up["pelvis_r"]), Rotation.from_matrix(end["pelvis_r"])
    full = (r1 * r0.inv()).as_rotvec()
    down = dict(pelvis_p=up["pelvis_p"] + s[:, None] * (end["pelvis_p"] + run_up[:, None] * end["v_pelvis"] - up["pelvis_p"]),
                pelvis_r=(Rotation.from_rotvec((s * run_up)[:, None] * end["w_pelvis"])
                          * Rotation.from_rotvec(s[:, None] * full) * r0).as_matrix(),
                q=q_def + s[:, None] * (end["q"] + run_up[:, None] * end["v_q"] - q_def),
                foot_p=np.repeat(end["foot_p"][None], n_rise, 0), foot_r=np.repeat(end["foot_r"][None], n_rise, 0))
    blend = stack([step, repeat({k: v for k, v in up.items() if k in step}, n_pause), down])
    contact = np.concatenate([contact, np.ones((n_pause + n_rise, 2), bool)])
    notes.update(rise_m=drop, rise_s=n_rise / fps)
    return stance, blend, contact, notes


def step_blend(legs, q_def, end, support, n_blend, clearance, fps):
    """blend_targets with one step, whatever the height of `end`."""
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

def take_span(z, start, end, fps, reach=0.3):
    """Cut the frames of a motion in place, at its own ends or at calm frames with both feet down: [first, last)."""
    n, pelvis = len(z["joint_pos"]), z["body_names"].tolist().index("pelvis")
    layout = z.get("buffer_layout_frames", [0, 0, n])
    first, last = int(layout[0] + layout[1]), int(layout[0] + layout[1] + layout[2])
    speed = (np.linalg.norm(z["body_lin_vel_w"][:, pelvis, :2], axis=1) + 0.3 * np.abs(z["body_ang_vel_w"][:, pelvis, 2])
             + 0.1 * np.abs(z["joint_vel"]).max(1))
    if "foot_contact" in z:
        speed = np.where(z["foot_contact"].all(1), speed, np.inf)

    def calm(t):
        t, r = int(round(t * fps)), int(round(reach * fps))
        if t <= first or t >= last:
            return min(max(t, first), last - 1)
        lo = max(t - r, first)
        k = lo + int(speed[lo:min(t + r + 1, last)].argmin())
        if not np.isfinite(speed[k]):
            raise SystemExit(f"no moment with both feet down within {reach} s of {t / fps:g} s")
        return k
    a, b = calm(start), calm(end) + 1
    if b - a < fps:
        raise SystemExit("the span is shorter than a second")
    for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w", "foot_contact", "source_time"):
        if k in z:
            z[k] = z[k][a:b]
    return a, b


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("motion", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clearance", type=float, default=0.06, help="lowest-sole height at mid-swing (m)")
    p.add_argument("--balance", type=float, default=3.0, help="weight of keeping the zero-moment point supported")
    p.add_argument("--balance-only", nargs="*", default=[], metavar="FROM-TO",
                   help="keep the zero-moment point supported only in these spans (s of the input motion), e.g. a long "
                        "one-leg pose; elsewhere the pelvis is left where it is. Default: everywhere")
    p.add_argument("--squat", nargs="*", default=[], metavar="FROM-TO:HEIGHT",
                   help="spans (s of the input motion) of sitting to turn into a squat: both feet stay planted where "
                        "they are in the squat, the body stays well over them and the pelvis no lower than HEIGHT (m). "
                        "Start the span where the feet have arrived: steps before it bring them there")
    p.add_argument("--max-turn", type=float, default=0.0, help="slow down spins to this rate (deg/s); 0: off")
    p.add_argument("--span", nargs=2, type=float, metavar=("FROM", "TO"),
                   help="use only this part (s of the input, its stances left out); moves by up to 0.3 s to a calm "
                        "moment with both feet down. Contacts planned before are kept")
    p.add_argument("--no-buffer", action="store_true", help="only repair the feet")
    p.add_argument("--hold-in", type=float, default=1.0)
    p.add_argument("--blend-in", type=float, default=2.5)
    p.add_argument("--blend-out", type=float, default=2.5)
    p.add_argument("--hold-out", type=float, default=2.0)
    args = p.parse_args()

    with np.load(args.motion, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    fps = float(z["fps"].item())
    taken = take_span(z, *args.span, fps) if args.span else (0, len(z["joint_pos"]))
    planned = z.get("foot_contact") if args.span else None
    names = z["body_names"].tolist()
    root = names.index("pelvis")
    pos, quat = z["body_pos_w"][:, root].astype(float), z["body_quat_w"][:, root].astype(float)
    q = z["joint_pos"].astype(float)
    rot, clock = from_wxyz(quat), z.get("source_time", np.arange(len(q)) / fps).astype(float)
    if args.max_turn > 0:
        if planned is not None:
            raise SystemExit("--max-turn is for motions whose steps are not planned yet")
        pos, rot, q, k = slow_turns(pos, rot, q, fps, args.max_turn)
        quat, clock = wxyz(rot), np.interp(k, np.arange(len(clock)) / fps, clock)
        print(f"turns over {args.max_turn:g} deg/s slowed down: {len(z['joint_pos']) / fps:.1f} -> {len(q) / fps:.1f} s")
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
    ahead = heading(rot)
    left = np.stack([-np.sin(ahead), np.cos(ahead), 0 * ahead], 1)
    for j, side in enumerate((1.0, -1.0) if planned is None else ()):
        # A foot the performer spins on has to follow the body in steps, and no foot crosses the other.
        away = (heading(rots[j]) - ahead + np.pi) % (2 * np.pi) - np.pi
        rots[j] = rot_z(np.clip(away, -MAX_SPLAY, MAX_SPLAY) - away) * rots[j]
        out = side * ((foot_p[:, j] - pos) * left).sum(1)
        foot_p[:, j] += side * gaussian_filter1d(np.maximum(MIN_SIDE - out, 0.0), 2.0, mode="nearest")[:, None] * left
    floor, margin = np.zeros(n), np.full(n, MARGIN)
    for spec in args.squat:
        span, height = spec.split(":")
        a, b = np.searchsorted(clock, [float(x) for x in span.split("-")])
        floor[a:b], margin[a:b] = float(height), MARGIN_SQUAT
    yaws = np.stack([np.unwrap(heading(r)) for r in rots], 1)
    if planned is None:
        low = np.stack([foot_p[:, j, 2] - legs.low_below_centre(j, rots[j].as_matrix()) for j in range(2)], 1)
        air = plan_steps(foot_p, yaws, floor > 0, low)
        stances = places(foot_p, yaws, air, pos, left, floor > 0)
    else:
        air = ~planned
        stances = [[(a, b, foot_p[a:b, j, :2].mean(0), yaws[a:b, j].mean()) for a, b in runs(planned[:, j])] for j in range(2)]
    tp, tr = np.zeros_like(foot_p), np.zeros_like(foot_r)
    for j in range(2):
        tp[:, j], tr[:, j] = plant(legs, j, foot_p[:, j], rots[j], air[:, j], stances[j], args.clearance)
    tp = pass_by(tp, tr, air)
    motion = dict(pelvis_p=pos, pelvis_r=from_wxyz(quat).as_matrix(), q=q, foot_p=tp, foot_r=tr)
    contact = ~air
    layout, notes = np.array([0, 0, n, 0, 0]), {}
    if not args.no_buffer:
        q_def = default_stance(z["joint_names"].tolist())
        n_in, n_bi, n_bo, n_out = (round(x * fps) for x in (args.hold_in, args.blend_in, args.blend_out, args.hold_out))
        ends = {}
        for name, t, sign in (("in", 0, 1.0), ("out", n - 1, -1.0)):
            ends[name] = {k: motion[k][t] for k in motion}
            own = 0 if name == "in" else -1  # the velocities are in the frames of the input
            ends[name].update(v_pelvis=sign * z["body_lin_vel_w"][own, root], w_pelvis=sign * z["body_ang_vel_w"][own, root],
                              v_q=sign * z["joint_vel"][own])
        # Support for a blend: the foot that stays down longer at that end of the motion.
        sup_in = int(np.argmax([np.argmax(air[:, j]) if air[:, j].any() else n for j in range(2)]))
        sup_out = int(np.argmax([np.argmax(air[::-1, j]) if air[:, j].any() else n for j in range(2)]))
        st_in, bl_in, c_in, notes["blend_in"] = blend_targets(legs, q_def, ends["in"], sup_in, n_bi, args.clearance, fps)
        st_out, bl_out, c_out, notes["blend_out"] = blend_targets(legs, q_def, ends["out"], sup_out, n_bo, args.clearance, fps)
        n_bi, n_bo = len(bl_in["q"]), len(bl_out["q"])  # longer than asked where a blend rises from a squat
        motion = stack([repeat(st_in, n_in), bl_in, motion, {k: v[::-1] for k, v in bl_out.items()}, repeat(st_out, n_out)])
        contact = np.concatenate([np.ones((n_in, 2), bool), c_in, contact, c_out[::-1], np.ones((n_out, 2), bool)])
        layout = np.array([n_in, n_bi, n, n_bo, n_out])
        before, after = n_in + n_bi, n_bo + n_out
        floor, margin = np.pad(floor, (before, after)), np.pad(margin, (before, after), mode="edge")
        clock = np.r_[clock[0] - np.arange(before, 0, -1) / fps, clock, clock[-1] + np.arange(1, after + 1) / fps]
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
    dp[:, 2] += gaussian_filter1d(np.maximum(floor - motion["pelvis_p"][:, 2] - dp[:, 2], 0.0) * (floor > 0), 4.0, mode="nearest")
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
        planes = support_planes(legs, motion["foot_p"], motion["foot_r"], contact, margin)
        if args.balance_only:
            active = np.zeros(total, bool)
            for spec in args.balance_only:
                a, b = np.searchsorted(clock, [float(x) for x in spec.split("-")])
                active[a:b] = True
            planes = [p if on else None for p, on in zip(planes, active)]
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
        """Largest angle (rad) between a planted foot and its flat target, and the same for feet whose ankle pitch
        is at its limit: only these get flatter with a higher pelvis."""
        out, deep = np.zeros(total), np.zeros(total)
        for t in range(total):
            legs.set(*np.split(qpos[t], [3, 7]))
            legs.fk()
            for j in range(2):
                if contact[t, j]:
                    err = Rotation.from_matrix(motion["foot_r"][t, j] @ legs.foot(j)[1].T).magnitude()
                    out[t] = max(out[t], err)
                    if qpos[t, 7 + 6 * j + 4] < legs.lo[6 * j + 4] + 0.02:
                        deep[t] = max(deep[t], err)
        return out, deep

    raised, tilt0 = np.zeros(total), None
    for _ in range(12):
        qpos = sweep(motion["pelvis_p"] + dp, pelvis_r, False)
        # A leg that is still too short leaves its foot off target: lower the pelvis there, smoothly.
        straight = qpos[:, [7 + 3, 7 + 9]] < KNEE_MIN + 0.02
        short = np.where(straight, np.linalg.norm(missed(qpos), axis=2), 0.0).max(1)
        # A squat deeper than the ankles allow tilts a planted foot onto its toe: raise the pelvis there.
        tilt, deep = tilted(qpos)
        tilt0 = tilt if tilt0 is None else tilt0
        deep = np.where(raised < MAX_RAISE, deep, 0.0)
        if short.max() < 0.004 and deep.max() < MAX_TILT:
            break
        dp[:, 2] -= gaussian_filter1d(maximum_filter1d(np.where(short > 0.002, 1.3 * short, 0.0), 15), 4.0, mode="nearest")
        up = gaussian_filter1d(maximum_filter1d(np.where(deep > MAX_TILT, 0.15 * deep, 0.0), 15), 4.0, mode="nearest")
        dp[:, 2] += up
        raised += up
    print(f"planted feet tilted by up to {np.degrees(tilt0.max()):.0f} -> {np.degrees(tilt.max()):.1f} deg; "
          f"pelvis raised for that by up to {100 * raised.max():.1f} cm")
    for what, bad in (("still tilted", tilt > 1.5 * MAX_TILT), ("raised by over 3 cm", raised > 0.03)):
        if bad.any():
            print(f"  {what} at (s of the output): " + ", ".join(f"{a / fps:.1f}-{b / fps:.1f}" for a, b in runs(bad)))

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
        rise = f", on both feet {100 * v['rise_m']:.0f} cm {'down' if k == 'blend_in' else 'up'} in {v['rise_s']:.1f} s" if "rise_m" in v else ""
        print(f"{k}: {v['support']} foot stays, the other steps {100 * v['step_m']:.0f} cm{rise}")

    z.update({k: v.astype(np.float32) for k, v in out.items()})
    z["foot_contact"] = contact
    if args.max_turn > 0 or "source_time" in z:
        z["source_time"] = clock.astype(np.float32)
    if not args.no_buffer:
        z["buffer_layout_frames"] = layout
        z["buffer_layout_names"] = np.array(["hold_in", "blend_in", "motion", "blend_out", "hold_out"])
        z["stance_joint_pos"] = default_stance(z["joint_names"].tolist()).astype(np.float32)
    z["clip_of"], z["clip_frames"] = np.array(args.motion.name), np.array(taken)
    np.savez(args.out, **z)
    print(f"{args.out}: {total} frames = {total / fps:g} s, layout {layout.tolist()}")


if __name__ == "__main__":
    main()
