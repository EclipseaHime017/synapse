"""Move the arms of a retargeted G1 motion out of the body and out of each other. Runs in envs/sim.

retarget_g1.py copies directions only, so a hand at the performer's ear can end up inside the robot's larger head. This
changes the 14 arm joints as little as possible; root, legs and waist stay as they are.
  * Checked: upper arms, forearms, wrists and hands against head, torso, pelvis and legs, and left arm against right.
    Every link is its convex hull. The shoulder joints themselves are left out, their hulls always touch the torso.
  * The whole motion is solved at once (Gauss-Newton): upper-arm and forearm directions and palm rotation stay near
    the input, and the change itself has to be smooth over time. Solving frame by frame would push a hand out of the
    front of the head in one frame and out of its back in the next. The frames of the 50 Hz output that lie between
    the video frames are checked as well.
  * That finds the nearest way out. If two hands (or a hand and the body) would still have to pass through each other,
    that span is solved again with the hand first pushed to each side, and the clear solution closest to the input wins.
  * With --fingers, both the rubber hands and those dexterous hands in their finger pose are kept clear, so one body
    motion serves the real robot and the simulated hands.

  envs/sim/bin/python -m motion.avoid_collisions resources/reze/versions/retarget \
      --fingers resources/reze/work/fingers-revo2.npz --out resources/reze/versions/clear-revo2
"""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from motion import robot_hands
from motion.retarget_g1 import ARM_JOINTS, convert, log_so3, normalize
from motion.robot_hands import SIDES, g1_model

W = dict(arm=0.6, hand=0.3, joint=0.05, velocity=0.5, acceleration=1.0, collision=30.0, push=5.0)
DAMPING, STEP = 3.0, 0.05  # joint change per iteration: regularisation and limit (rad)
PUSH = 0.15  # m
DIRECTIONS = {"left": (0, 1, 0), "right": (0, -1, 0), "forward": (1, 0, 0), "back": (-1, 0, 0), "up": (0, 0, 1), "down": (0, 0, -1)}
TOLERANCE = 0.001  # overlap (m) that counts as clear
STALE = ("segment_dir_err_deg_mean", "segment_dir_err_deg_p95", "hand", "max_joint_speed_rad_s", "frames_over_10_rad_s",
         "joint_frames_at_limit")  # report entries that describe the arms of the input


class Arms:
    """The robot as convex hulls, with the 14 arm joints as unknowns."""

    def __init__(self, hand=None, finger_names=()):
        spec = robot_hands.g1_spec(hand, keep_rubber=True)
        for geom in spec.geoms:  # only meshes that can collide get a hull
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
                geom.contype = geom.conaffinity = 1
        for mesh in spec.meshes:
            mesh.maxhullvert = 64
        self.m = m = spec.compile()
        self.d = mujoco.MjData(m)
        self.finger_names = finger_names
        names = [f"{s}_{j}_joint" for s in SIDES for j in ARM_JOINTS]
        self.dofs = np.array([m.joint(n).dofadr[0] for n in names])
        self.qpos = np.array([m.joint(n).qposadr[0] for n in names])
        self.cols = 7 + np.array([g1_model.G1_JOINT_NAMES.index(n) for n in names])  # in a G1 CSV row
        limits = np.array([m.joint(n).range for n in names])
        self.lo, self.hi = limits[:, 0] + 1e-3, limits[:, 1] - 1e-3
        self.links = [[m.body(f"{s}_{b}_link").id for b in ("shoulder_roll", "elbow", "wrist_pitch", "wrist_yaw")]
                      for s in SIDES]
        self._find_pairs()

    def _find_pairs(self):
        m = self.m
        wrist = {m.body(f"{s}_wrist_yaw_link").id: s for s in SIDES}
        arm, body, seen = {s: [] for s in SIDES}, [], set()
        for g in range(m.ngeom):
            b, mesh_id = int(m.geom_bodyid[g]), int(m.geom_dataid[g])
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or b == 0 or (b, mesh_id) in seen:
                continue
            seen.add((b, mesh_id))
            mesh, name, parent = m.mesh(mesh_id).name, m.body(b).name, b
            while parent and parent not in wrist:
                parent = m.body_parentid[parent]
            if parent in wrist:
                arm[wrist[parent]].append((g, "rubber" if "rubber_hand" in mesh else "link" if parent == b else "fingers"))
            elif any(k in name for k in ("shoulder_yaw", "elbow", "wrist")):
                arm[name.split("_")[0]].append((g, "link"))
            elif not any(k in mesh for k in ("shoulder", "logo", "waist")):
                body.append(g)
        pairs = [(a, b) for s in SIDES for a, _ in arm[s] for b in body]
        # the rubber hand of one side never meets the dexterous hand of the other
        pairs += [(a, b) for a, ka in arm["left"] for b, kb in arm["right"] if {ka, kb} != {"rubber", "fingers"}]
        self.pairs = np.array(pairs)
        self.arm_geoms = {g for s in SIDES for g, _ in arm[s]}
        self.reach = m.geom_rbound[self.pairs].sum(1)

    def pose(self, row, fingers, arms):
        robot_hands.set_pose(self.m, self.d, row, fingers, self.finger_names)
        self.d.qpos[self.qpos] = arms
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def close_pairs(self, margin):
        """(pair, distance, witness points) of the links closer than margin; overlaps are negative."""
        centre, out, points = self.d.geom_xpos[self.pairs], [], np.zeros(6)
        for i in np.flatnonzero(np.linalg.norm(centre[:, 0] - centre[:, 1], axis=1) < self.reach + margin):
            dist = mujoco.mj_geomDistance(self.m, self.d, *map(int, self.pairs[i]), margin, points)
            if dist < margin:
                out.append((i, dist, points.copy()))
        return out

    def overlap(self):
        return max([-dist for _, dist, _ in self.close_pairs(0.0)], default=0.0)

    def shape(self):
        """Upper-arm and forearm direction and palm rotation of both arms."""
        x = self.d.xpos
        return [(normalize(x[b] - x[a]), normalize(x[c] - x[b]), self.d.xmat[w].reshape(3, 3).copy())
                for a, b, c, w in self.links]

    def shape_rows(self, goal):
        m, d = self.m, self.d
        rows, errs = [], []
        for (a, b, c, w), (upper, fore, palm) in zip(self.links, goal):
            ja, jb, jc, jr = (np.zeros((3, m.nv)) for _ in range(4))
            for jac, link in ((ja, a), (jb, b), (jc, c)):
                mujoco.mj_jacBody(m, d, jac, None, link)
            mujoco.mj_jacBody(m, d, None, jr, w)
            for p, q, jac, want in ((a, b, jb - ja, upper), (b, c, jc - jb, fore)):
                v = d.xpos[q] - d.xpos[p]
                n = np.linalg.norm(v)
                v /= n
                rows.append(W["arm"] * (np.eye(3) - np.outer(v, v)) @ jac[:, self.dofs] / n)
                errs.append(W["arm"] * (want - v))
            rows.append(W["hand"] * jr[:, self.dofs])
            errs.append(W["hand"] * log_so3(palm @ d.xmat[w].reshape(3, 3).T))
        return np.vstack(rows), np.concatenate(errs)

    def culprits(self, x, rows, fingers, between, k):
        """The hand, and the other hand if it is involved, of the deepest overlap in sample k."""
        if k < len(rows):
            self.pose(rows[k], fingers[k], x[k])
        else:
            t, part, row, finger = between[k - len(rows)]
            self.pose(row, finger, (1 - part) * x[t] + part * x[t + 1])
        pair = self.pairs[min(self.close_pairs(0.0), key=lambda c: c[1])[0]]
        sides = [next((s for s in SIDES if self.m.body(self.m.geom_bodyid[g]).name.startswith(s)), None) for g in pair]
        on_arm = [s if g in self.arm_geoms else None for s, g in zip(sides, pair)]
        return on_arm[0], on_arm[1]

    def push_row(self, start, now, row, finger, hand, other, direction):
        """Gradient and shortfall of a hand's way along direction (torso axes), see clear_arms."""
        def offset():
            d = self.d
            origin = d.site(f"{other}_palm").xpos if other else d.body("torso_link").xpos
            return d.body("torso_link").xmat.reshape(3, 3).T @ (d.site(f"{hand}_palm").xpos - origin)

        wanted = PUSH
        if not other:
            self.pose(row, finger, start)
            wanted += direction @ offset()
            self.pose(row, finger, now)
        jac, sub = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jac, None, self.m.site(f"{hand}_palm").id)
        if other:
            mujoco.mj_jacSite(self.m, self.d, sub, None, self.m.site(f"{other}_palm").id)
        world = self.d.body("torso_link").xmat.reshape(3, 3) @ direction
        return world @ (jac - sub)[:, self.dofs], max(wanted - direction @ offset(), 0.0)

    def distance_row(self, i, dist, points):
        """Gradient of a pair's distance."""
        j1, j2 = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for jac, point, geom in ((j1, points[:3], self.pairs[i, 0]), (j2, points[3:], self.pairs[i, 1])):
            mujoco.mj_jac(self.m, self.d, jac, None, point, self.m.geom_bodyid[geom])
        normal = (points[3:] - points[:3]) / dist if abs(dist) > 1e-6 else np.zeros(3)
        return normal @ (j2 - j1)[:, self.dofs]


def motion_rows(motion):
    """G1 CSV rows (root position, quaternion xyzw, joints) of a tracking NPZ."""
    return np.c_[motion["body_pos_w"][:, 0], motion["body_quat_w"][:, 0][:, [1, 2, 3, 0]], motion["joint_pos"]]


def clear_arms(arms, rows, fingers, between, margin, iters, init=None, push=None):
    """Arm joints (T,14) without overlaps, the deepest overlap per sample before and after, and the cost of the change.

    Samples are the T frames and then those of `between`: (frame, fraction, row, fingers) at times between two
    frames, where the arms are interpolated. Hands that cross quickly would otherwise pass through each other there.
    init: joints to start from, with the collisions at full weight at once. push: (frames, hand, other, direction) holds
    a hand PUSH away from the other one (from its place in the torso without other) during the first half."""
    T, n = len(rows), len(arms.dofs)
    start = rows[:, arms.cols].copy()
    samples = [(t, 0.0, rows[t], fingers[t]) for t in range(T)] + between

    def at(x, t, part):
        return x[t] if part == 0 else (1 - part) * x[t] + part * x[t + 1]

    goal, before = [], np.zeros(len(samples))
    for k, (t, part, row, finger) in enumerate(samples):
        arms.pose(row, finger, at(start, t, part))
        before[k] = arms.overlap()
        if k < T:
            goal.append(arms.shape())
    d1 = sp.diags([-1.0, 1.0], [0, 1], (T - 1, T))
    d2 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], (T - 2, T))
    smooth = sp.kron(W["acceleration"] * d2.T @ d2 + W["velocity"] * d1.T @ d1, sp.eye(n)).tocsc()
    index = np.arange(T * n).reshape(T, n)
    i_next = np.repeat(index[:-1, :, None], n, 2).ravel(), np.repeat(index[1:, None, :], n, 1).ravel()
    x, best, best_overlap, best_cost = start.copy() if init is None else init.copy(), start, before, np.inf
    for it in range(iters + 1):
        weight = W["collision"] * (1.0 if init is not None else min(1.0, 0.05 + 1.5 * it / iters))
        cost = float((x - start).reshape(-1) @ (smooth @ (x - start).reshape(-1)))
        H, H_next, g = np.zeros((T, n, n)), np.zeros((T - 1, n, n)), np.zeros((T, n))
        overlap = np.zeros(len(samples))
        for k, (t, part, row, finger) in enumerate(samples):
            arms.pose(row, finger, at(x, t, part))
            if k < T:
                J, e = arms.shape_rows(goal[t])
                H[t] += J.T @ J + W["joint"] ** 2 * np.eye(n)
                g[t] += J.T @ e + W["joint"] ** 2 * (start[t] - x[t])
                cost += e @ e + W["joint"] ** 2 * ((start[t] - x[t]) ** 2).sum()
                if push and it < iters / 2 and push[0][0] <= t <= push[0][1]:
                    row, e = arms.push_row(start[t], x[t], rows[t], finger, *push[1:])
                    H[t] += W["push"] ** 2 * np.outer(row, row)
                    g[t] += W["push"] ** 2 * row * e
            for i, dist, points in arms.close_pairs(margin):
                r = weight * arms.distance_row(i, dist, points)
                e = weight * (margin - dist)
                H[t] += (1 - part) ** 2 * np.outer(r, r)
                g[t] += (1 - part) * r * e
                if part:
                    H[t + 1] += part ** 2 * np.outer(r, r)
                    H_next[t] += (1 - part) * part * np.outer(r, r)
                    g[t + 1] += part * r * e
                overlap[k] = max(overlap[k], -dist)
        # the latest clear iterate is the best settled one; until there is one, the least overlapping
        if overlap.max() <= max(best_overlap.max(), TOLERANCE):
            best, best_overlap, best_cost = x.copy(), overlap, cost
        if it == iters:
            break
        link = sp.coo_matrix((H_next.ravel(), i_next), shape=(T * n, T * n))
        system = sp.block_diag(list(H), format="csc") + link + link.T + smooth + DAMPING ** 2 * sp.eye(T * n)
        dx = splu(system.tocsc()).solve(g.reshape(-1) - smooth @ (x - start).reshape(-1)).reshape(T, n)
        dx *= np.minimum(1.0, STEP / np.maximum(np.abs(dx).max(1, keepdims=True), 1e-9))
        x = np.clip(x + dx, arms.lo, arms.hi)
    return best, before, best_overlap, best_cost


def clear_motion(arms, rows, fingers, between, margin, iters):
    """clear_arms, and where that gets stuck (a hand would have to pass through something), the best way around it."""
    frame = np.r_[np.arange(len(rows)), [t for t, *_ in between]].astype(int)
    x, before, after, _ = clear_arms(arms, rows, fingers, between, margin, iters)
    detours = []
    for _ in range(3):
        stuck = np.unique(frame[after > TOLERANCE])
        if not len(stuck):
            break
        for group in np.split(stuck, np.flatnonzero(np.diff(stuck) > 10) + 1):
            first, last = int(group[0]), int(group[-1]) + 1
            a, b = max(first - 20, 0), min(last + 21, len(rows))
            part = [(t - a, w, row, finger) for t, w, row, finger in between if a <= t < b - 1]
            worst = [k for k in np.flatnonzero(after > TOLERANCE) if first <= frame[k] <= last]
            hand, other = arms.culprits(x, rows, fingers, between, max(worst, key=lambda k: after[k]))
            options = []
            for name, direction in DIRECTIONS.items():
                push = ((first - 3 - a, last + 3 - a), hand, other, np.array(direction, float))
                y, _, left, cost = clear_arms(arms, rows[a:b], fingers[a:b], part, margin, iters, push=push)
                options.append((max(left.max(), TOLERANCE), cost, name, y))
            left, cost, name, y = min(options, key=lambda o: o[:2])
            detours.append({"frames": [first, last], "hand": hand, "away_from": other or "body", "moved": name,
                            "cost": round(cost, 3), "costs": {o[2]: round(o[1], 3) if o[0] <= TOLERANCE else None for o in options}})
            fade = np.clip(np.minimum(np.arange(b - a) / 8 if a else 1, np.arange(b - a)[::-1] / 8 if b < len(rows) else 1), 0, 1)
            x[a:b] += fade[:, None] * (y - x[a:b])
        x, _, after, _ = clear_arms(arms, rows, fingers, between, margin, iters // 2, init=x)
    return x, before, after, detours


def change_report(arms, rows, out, fingers, fps):
    """What the avoidance did to the arms."""
    turn = np.zeros((len(rows), 2, 3))
    for t in range(len(rows)):
        arms.pose(rows[t], fingers[t], rows[t, arms.cols])
        a = arms.shape()
        arms.pose(out[t], fingers[t], out[t, arms.cols])
        for s, (p, q) in enumerate(zip(a, arms.shape())):
            turn[t, s] = [np.arccos(np.clip(p[0] @ q[0], -1, 1)), np.arccos(np.clip(p[1] @ q[1], -1, 1)),
                          np.linalg.norm(log_so3(p[2] @ q[2].T))]
    turn = np.degrees(turn)
    speed = [np.abs(np.diff(r[:, 7:], axis=0)) * fps for r in (rows, out)]
    return {"frames_changed_over_5_deg": int((turn.max((1, 2)) > 5).sum()),
            "direction_change_deg_max": dict(zip(("upper_arm", "forearm", "palm"), turn.max((0, 1)).round(1).tolist())),
            "frames_over_10_rad_s_before_after": [int((v > 10).any(1).sum()) for v in speed],
            "max_joint_speed_rad_s_before_after": [round(float(v.max()), 1) for v in speed]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("motion", type=Path, help="retarget_g1.py output stem (.csv/.json), or a training motion (.npz)")
    p.add_argument("--out", type=Path, required=True, help="output path stem (.csv/.npz/.json are added; .npz only for an .npz)")
    p.add_argument("--fingers", type=Path, help="retarget_fingers.py output: keep these hands clear too")
    p.add_argument("--margin", type=float, default=0.008, help="distance to keep, m")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--output-fps", type=float, default=50.0)
    args = p.parse_args()
    if args.out.resolve() == args.motion.resolve():
        raise SystemExit("--out must not overwrite the input motion")

    t0 = time.time()
    if args.motion.suffix == ".npz":
        with np.load(args.motion, allow_pickle=False) as z:
            motion = {k: z[k] for k in z.files}
        rows, fps, arms = motion_rows(motion).astype(float), float(motion["fps"].item()), Arms()
        overlap = 0.0
        for row in rows:
            arms.pose(row, None, row[arms.cols])
            overlap = max(overlap, arms.overlap())
        if overlap <= TOLERANCE:
            np.savez(args.out, **motion)
            print(f"{args.out}: the arms are clear already ({time.time() - t0:.0f} s)")
            return
        joints, before, after, _ = clear_motion(arms, rows, [None] * len(rows), [], args.margin, args.iters)
        rows[:, arms.cols] = joints
        motion.update(convert(rows, fps, fps, source=args.motion.name))
        np.savez(args.out, **motion)
        print(f"{args.out}: arms overlapped by up to {1000 * before.max():.0f} mm in {int((before > TOLERANCE).sum())} frames, "
              f"now {1000 * after.max():.1f} mm in {int((after > TOLERANCE).sum())} ({time.time() - t0:.0f} s)")
        return
    rows = np.loadtxt(args.motion.with_suffix(".csv"), delimiter=",", ndmin=2)
    report = json.loads(args.motion.with_suffix(".json").read_text())
    hand, names, fingers, fingers50 = None, (), [None] * len(rows), None
    if args.fingers:
        with np.load(args.fingers, allow_pickle=False) as z:
            hand, names = robot_hands.HANDS[str(z["hand"])], z["joint_names"].tolist()
            fingers, fingers50 = z["joint_pos_src"], z["joint_pos"]
        if len(fingers) != len(rows):
            raise SystemExit("finger motion and body motion have different lengths")
    arms = Arms(hand, names)
    fps = report["fps"]
    rows50 = motion_rows(convert(rows, fps, args.output_fps))  # the training motion is at another rate
    between = []
    for k, row in enumerate(rows50):
        t, part = divmod(k / args.output_fps * fps, 1)
        if 1e-6 < part < 1 - 1e-6 and t + 1 < len(rows):
            between.append((int(t), part, row, None if fingers50 is None else fingers50[min(k, len(fingers50) - 1)]))
    joints, before, after, detours = clear_motion(arms, rows, fingers, between, args.margin, args.iters)
    out = rows.copy()
    out[:, arms.cols] = joints

    out_csv, out_npz, out_json = (args.out.with_suffix(s) for s in (".csv", ".npz", ".json"))
    g1_model.save_csv(out_csv, out)
    motion = convert(out, fps, args.output_fps, source=out_csv.name)
    np.savez(out_npz, **motion)

    final = np.zeros(len(rows50))
    for k, row in enumerate(motion_rows(motion)):
        arms.pose(row, None if fingers50 is None else fingers50[min(k, len(fingers50) - 1)], row[arms.cols])
        final[k] = arms.overlap()
    count = lambda v: [int((v > 0.001).sum()), int((v > 0.01).sum()), round(float(v.max() * 1e3), 1)]  # noqa: E731
    report["before_avoidance"] = {k: report.pop(k) for k in STALE if k in report}
    report["avoidance"] = {"motion": str(args.motion), "fingers": str(args.fingers) if args.fingers else None,
                           "overlap_frames_over_1mm_10mm_deepest_mm": {"before": count(before[:len(rows)]),
                                                                       "after": count(after[:len(rows)]),
                                                                       "after_at_output_fps": count(final)},
                           "detours": detours, **change_report(arms, rows, out, fingers, fps), "seconds": round(time.time() - t0, 1)}
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["avoidance"], indent=1))
    print(f"{out_csv} ({len(out)} frames), {out_npz} ({len(final)} frames @ {args.output_fps:g} Hz)")


if __name__ == "__main__":
    main()
