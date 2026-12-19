"""Make a stretch of a G1 motion dynamically feasible: keep the zero-moment point inside the support feet.

A retargeted motion copies the performer's poses, not the robot's balance. For a fast one-leg move the ground
would have to push from outside the standing foot, so a tracking policy cannot follow it and improvises; in the
training sim it then gets by on the edge of its foot, which the real robot does not.

This changes the whole body over a time window, as little as possible:
  * the zero-moment point (ZMP) is exact: inverse dynamics of the full model gives the ground wrench the motion
    needs, angular momentum included; it has to stay --margin inside the support polygon (sole contact lines of
    the feet on the ground);
  * support feet keep their pose, a lifted foot its path (less strictly), joints stay near the input, the pelvis
    keeps its orientation, and the change itself is smooth in time; arms and waist are cheaper to move than legs;
  * the frames are solved together (Gauss-Newton; ZMP derivatives by finite differences), because a ZMP
    depends on accelerations. The ZMP condition is written times the vertical ground force, which stays finite when
    that force vanishes, and the ground has to carry at least MIN_FZ of the weight.
The window should start and end in double support; frames outside it are copied.

  envs/sim/bin/python -m motion.balance_motion resources/amanda/versions/full.npz 3.0 12.4 \
      --out resources/amanda/versions/full-balanced.npz
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull

from motion.clip_motion import Kinematics, axis_angle, continuous, quat_conj, quat_mul
from robot import g1_model

SIDES = ("left", "right")
CONTACT_M = 0.012  # a sole within this of the floor supports
EPS = 1e-5  # finite-difference step (rad or m)
W = dict(legs=1.0, waist=0.4, arms=0.25, pelvis_rot=2.0, stance_pos=60.0, stance_rot=20.0, swing_pos=8.0,
         swing_rot=1.0, smooth=6.0, accel=0.2, zmp=40, damping=1e-2)
MIN_FZ = 0.2  # the ground carries at least this fraction of the weight in a supported frame
SMOOTH_FRAMES = 2.0  # the input is low-passed this much (Gaussian sigma) first: frame-to-frame jitter of a few mm
# is an acceleration of metres per s^2 at 50 Hz and would throw the ZMP metres away


def log_rot(r):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, r.reshape(-1))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class Robot:
    def __init__(self):
        self.m = g1_model.load_g1()
        self.m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT  # inverse dynamics: the ground is unknown
        self.d = mujoco.MjData(self.m)
        self.nv = self.m.nv
        self.adr = np.array([self.m.joint(n).qposadr[0] for n in g1_model.G1_JOINT_NAMES])
        self.feet = [self.m.body(f"{s}_ankle_roll_link").id for s in SIDES]
        self.capsules = [[g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == f
                          and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE] for f in self.feet]
        self.pelvis = self.m.body("pelvis").id
        w = np.zeros(self.nv)
        for i, n in enumerate(g1_model.G1_JOINT_NAMES):
            w[6 + i] = W["legs"] if any(k in n for k in ("hip", "knee", "ankle")) else W["waist"] if "waist" in n else W["arms"]
        self.joint_w = w[6:]
        self.v, self.a = np.zeros(self.nv), np.zeros(self.nv)
        self.tmp = np.zeros(self.m.nq)
        self.weight = float(self.m.body_subtreemass[1] * 9.81)

    def kin(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def sole_lines(self, foot):
        """End points of the foot's sole capsules (world), and the lowest sole height."""
        pts = []
        for g in self.capsules[foot]:
            c, r, h = self.d.geom_xpos[g], self.d.geom_xmat[g].reshape(3, 3), self.m.geom_size[g][1]
            pts += [c + h * r[:, 2], c - h * r[:, 2]]
        pts = np.array(pts)
        return pts, pts[:, 2].min() - self.m.geom_size[self.capsules[foot][0]][0]

    def moments(self, qm, q0, qp, dt, floor):
        """(Fz px, Fz py, Fz) at the middle frame: vertical ground force times the ZMP, and that force. Unlike
        the ZMP itself this stays finite when the force vanishes (a hop, the drop into a squat)."""
        p, fz = self.zmp(qm, q0, qp, dt, floor, raw=True)
        return np.array([p[0], p[1], fz])

    def zmp(self, qm, q0, qp, dt, floor, raw=False):
        """ZMP (xy) and vertical ground force at the middle frame, by inverse dynamics."""
        m, d = self.m, self.d
        mujoco.mj_differentiatePos(m, self.v, 2 * dt, qm, qp)
        vm, vp = np.zeros(self.nv), np.zeros(self.nv)
        mujoco.mj_differentiatePos(m, vm, dt, qm, q0)
        mujoco.mj_differentiatePos(m, vp, dt, q0, qp)
        d.qpos[:], d.qvel[:], d.qacc[:] = q0, self.v, (vp - vm) / dt
        mujoco.mj_inverse(m, d)
        f = d.qfrc_inverse[:3]
        moment = d.xmat[self.pelvis].reshape(3, 3) @ d.qfrc_inverse[3:6]
        o = d.xpos[self.pelvis]
        h = floor - o[2]
        fp = np.array([o[0] * f[2] + h * f[0] - moment[1], o[1] * f[2] + moment[0] + h * f[1]])
        return (fp, f[2]) if raw else (fp / f[2], f[2])

    def moments_jacobian(self, qs, dt, floor):
        """moments() and its derivative by the tangent offsets of the three frames, (3, 3 nv)."""
        p0 = self.moments(*qs, dt, floor)
        jac = np.zeros((3, 3 * self.nv))
        dq = np.zeros(self.nv)
        for k in range(3):
            moved = list(qs)
            for i in range(self.nv):
                dq[:] = 0
                dq[i] = EPS
                self.tmp[:] = qs[k]
                mujoco.mj_integratePos(self.m, self.tmp, dq, 1.0)
                moved[k] = self.tmp.copy()
                jac[:, k * self.nv + i] = (self.moments(*moved, dt, floor) - p0) / EPS
        return p0, jac


def support_polygons(rb, qref, floor, margin, contact=None):
    """Per frame: (A, b) with A p + b <= 0 inside the support shrunk by margin, and which feet support.
    contact (T, 2): the planned support (plant_feet.py writes it); without it, soles near the floor."""
    out, feet = [], []
    for t, q in enumerate(qref):
        rb.kin(q)
        lines = [rb.sole_lines(f) for f in range(2)]
        on = [f for f in range(2) if (contact[t, f] if contact is not None else lines[f][1] < floor + CONTACT_M)]
        feet.append(on)
        if not on:
            out.append(None)
            continue
        pts = np.vstack([lines[f][0][:, :2] for f in on])
        eq = ConvexHull(pts).equations
        out.append((eq[:, :2], eq[:, 2] + margin))
    return out, feet


def margin_of(p, poly):
    a, b = poly
    return float(-(a @ p + b).max())


def optimise(rb, qref, polys, feet, a, b, dt, floor, iters, log=print):
    """Joint trajectory for frames a..b-1 (inclusive of a, exclusive of b); a-1 and b stay fixed.
    Gauss-Newton with the ZMP weight ramped up over the first half, steps capped (0.1, then 0.03 rad or m) and
    the iterate of lowest cost kept:
    the ZMP terms are one-sided, so a step can push other edges over the line, which a trust-region method
    (tried: Levenberg-Marquardt) keeps rejecting."""
    nv, n = rb.nv, b - a
    goal_feet, goal_pelvis = [], []
    for t in range(len(qref)):
        rb.kin(qref[t])
        goal_feet.append([(rb.d.xpos[f].copy(), rb.d.xmat[f].reshape(3, 3).copy()) for f in rb.feet])
        goal_pelvis.append(rb.d.xmat[rb.pelvis].reshape(3, 3).copy())
    jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
    eye = np.eye(nv)

    def system(q, jacobian, zmp_weight):
        """Residuals (and their sparse Jacobian) of the whole cost, plus ZMP statistics."""
        rows, cols, vals, res = [], [], [], []
        row = 0

        def add(block, frames, r):
            nonlocal row
            if jacobian:
                for j, t in enumerate(frames):
                    if a <= t < b:
                        rr, cc = np.nonzero(np.abs(block[:, j * nv:(j + 1) * nv]) > 0)
                        rows.append(row + rr)
                        cols.append((t - a) * nv + cc)
                        vals.append(block[rr, j * nv + cc])
            res.append(np.atleast_1d(r))
            row += len(np.atleast_1d(r))

        offset = np.zeros((len(q), nv))
        for t in range(a - 1, b + 1):
            mujoco.mj_differentiatePos(rb.m, offset[t], 1.0, qref[t], q[t])
        outside = 0
        for t in range(a, b):
            rb.kin(q[t])
            add(np.diag(np.r_[np.zeros(6), rb.joint_w]), [t], np.r_[np.zeros(6), rb.joint_w * offset[t, 6:]])
            mujoco.mj_jacBody(rb.m, rb.d, None, jr, rb.pelvis)
            add(W["pelvis_rot"] * jr, [t], -W["pelvis_rot"] * log_rot(goal_pelvis[t] @ rb.d.xmat[rb.pelvis].reshape(3, 3).T))
            for f, body in enumerate(rb.feet):
                stance = f in feet[t]
                wp, wr = (W["stance_pos"], W["stance_rot"]) if stance else (W["swing_pos"], W["swing_rot"])
                mujoco.mj_jacBody(rb.m, rb.d, jp, jr, body)
                gp, gr = goal_feet[t][f]
                add(wp * jp, [t], -wp * (gp - rb.d.xpos[body]))
                add(wr * jr, [t], -wr * log_rot(gr @ rb.d.xmat[body].reshape(3, 3).T))
            # smooth change: second difference of the offset from the input
            add(W["smooth"] * np.hstack([eye, -2 * eye, eye]), [t - 1, t, t + 1],
                W["smooth"] * (offset[t - 1] - 2 * offset[t] + offset[t + 1]))
            # and no needless acceleration (rad/s^2, m/s^2), which is what moves the ZMP
            vm, vp = np.zeros(nv), np.zeros(nv)
            mujoco.mj_differentiatePos(rb.m, vm, dt, q[t - 1], q[t])
            mujoco.mj_differentiatePos(rb.m, vp, dt, q[t], q[t + 1])
            add(W["accel"] * np.hstack([eye, -2 * eye, eye]) / dt, [t - 1, t, t + 1], W["accel"] * (vp - vm))
            if polys[t] is None:
                continue
            qs = (q[t - 1], q[t], q[t + 1])
            w, jac = rb.moments_jacobian(qs, dt, floor) if jacobian else (rb.moments(*qs, dt, floor), None)
            A, bb = polys[t]
            # A p + b <= 0 times Fz > 0, over the robot's weight: metres of violation at full weight
            G = np.hstack([A, bb[:, None]]) / rb.weight
            viol = G @ w
            outside += viol.max() > 0
            # one-sided: only edges at or near their limit get a gradient, the others must stay free to move
            near = (viol > -0.002)[:, None]
            add(zmp_weight * near * (G @ jac) if jacobian else np.zeros((len(G), 3 * nv)), [t - 1, t, t + 1],
                zmp_weight * np.maximum(viol, 0.0))
            lift = (MIN_FZ * rb.weight - w[2]) / rb.weight  # the feet can push, not pull
            add(zmp_weight * (lift > -0.02) * np.array([[0.0, 0.0, -1.0 / rb.weight]]) @ jac if jacobian
                else np.zeros((1, 3 * nv)), [t - 1, t, t + 1], np.array([zmp_weight * max(lift, 0.0)]))
        r = np.concatenate(res)
        J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(row, n * nv)) \
            if jacobian else None
        return J, r, outside

    q = qref.copy()
    best, best_cost = q.copy(), np.inf
    for it in range(iters):
        ramp = min(1.0, 0.2 + it / (0.5 * iters))
        J, r, outside = system(q, True, W["zmp"] * ramp)
        full = r if ramp == 1.0 else system(q, False, W["zmp"])[1]
        cost = float(full @ full)  # at the final ZMP weight, so iterations compare
        if cost < best_cost:
            best, best_cost = q.copy(), cost
        H = (J.T @ J + W["damping"] * sp.eye(n * nv)).tocsc()
        dx = -splu(H).solve(J.T @ r).reshape(n, nv)
        cap = 0.1 if ramp < 1.0 else 0.03  # smaller steps once the weight is final: the one-sided terms can flip
        dx *= np.minimum(1.0, cap / np.maximum(np.abs(dx).max(1, keepdims=True), 1e-9))
        for t in range(a, b):
            mujoco.mj_integratePos(rb.m, q[t], dx[t - a], 1.0)
            q[t, 3:7] /= np.linalg.norm(q[t, 3:7])
        log(f"  it {it:2d}: cost {cost:.4g}, frames with the ZMP over the margin line {outside}, step {np.abs(dx).max():.3f}")
    _, r, _ = system(q, False, W["zmp"])
    if float(r @ r) < best_cost:
        best, best_cost = q, float(r @ r)
    log(f"  kept the lowest cost {best_cost:.4g}")
    q = best
    return q


def low_pass(q, a, b, sigma, fade=10):
    """Gaussian-smoothed copy of frames a..b-1 (root position, quaternion, joints), faded in and out at the ends."""
    out = q.copy()
    smooth = q.copy()
    smooth[:, :3] = gaussian_filter1d(q[:, :3], sigma, axis=0, mode="nearest")
    smooth[:, 3:7] = gaussian_filter1d(continuous(q[:, 3:7]), sigma, axis=0, mode="nearest")
    smooth[:, 3:7] /= np.linalg.norm(smooth[:, 3:7], axis=1, keepdims=True)
    smooth[:, 7:] = gaussian_filter1d(q[:, 7:], sigma, axis=0, mode="nearest")
    k = np.arange(a, b)
    w = np.clip(np.minimum(k - a + 1, b - k) / fade, 0, 1)[:, None]
    out[a:b] = (1 - w) * q[a:b] + w * smooth[a:b]
    out[a:b, 3:7] /= np.linalg.norm(out[a:b, 3:7], axis=1, keepdims=True)
    return out


def report(rb, qs, polys, a, b, dt, floor, sigma=0.0):
    """Margins of the ZMP (positive = inside the support by that much, before the margin is taken off)."""
    out = []
    qq = low_pass(qs, 1, len(qs) - 1, sigma, fade=1) if sigma else qs
    for t in range(a, b):
        if polys[t] is None:
            continue
        p, fz = rb.zmp(qq[t - 1], qq[t], qq[t + 1], dt, floor)
        out.append((t, margin_of(p, polys[t]), fz))
    return np.array(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("motion", type=Path)
    p.add_argument("start_s", type=float)
    p.add_argument("end_s", type=float)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--margin", type=float, default=0.01, help="ZMP distance kept inside the sole contact lines (m)")
    p.add_argument("--iters", type=int, default=60)
    args = p.parse_args()

    with np.load(args.motion, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    fps = float(z["fps"].item())
    dt = 1.0 / fps
    names = z["body_names"].tolist()
    root = names.index("pelvis")
    rb = Robot()
    qref = np.zeros((len(z["joint_pos"]), rb.m.nq))
    qref[:, :3], qref[:, 3:7], qref[:, rb.adr] = z["body_pos_w"][:, root], z["body_quat_w"][:, root], z["joint_pos"]
    soles = []
    for q in qref:
        rb.kin(q)
        soles.append([rb.sole_lines(f)[1] for f in range(2)])
    soles = np.array(soles)
    contact = z.get("foot_contact")
    if contact is not None and len(contact) != len(qref):
        contact = None
    # the floor under the support feet; a few frames with a foot dipping in must not lower it
    floor = float(np.median(soles[contact])) if contact is not None else float(np.median(soles.min(1)))
    a, b = max(round(args.start_s * fps), 1), min(round(args.end_s * fps), len(qref) - 1)
    polys, feet = support_polygons(rb, qref, floor, args.margin, contact)
    print(f"floor z {floor:+.4f} m; support from {'the foot_contact field' if contact is not None else 'sole heights'}")

    t0 = time.time()
    start = low_pass(qref, a, b, SMOOTH_FRAMES)
    q = optimise(rb, start, polys, feet, a, b, dt, floor, args.iters)
    rows = [("input", report(rb, qref, polys, a, b, dt, floor)),
            (f"input low-passed (sigma {SMOOTH_FRAMES:g})", report(rb, start, polys, a, b, dt, floor)),
            ("output", report(rb, q, polys, a, b, dt, floor)),
            ("output, check with sigma 1.5", report(rb, q, polys, a, b, dt, floor, sigma=1.5))]
    single = np.array([len(feet[int(t)]) == 1 for t in rows[0][1][:, 0]])
    for name, r in rows:
        m = r[:, 1] + args.margin  # distance inside the contact lines
        print(f"{name}: ZMP outside the feet in {np.mean(m < 0) * 100:.0f}% of supported frames "
              f"({np.mean(m[single] < 0) * 100:.0f}% of single support), within the {100 * args.margin:g} cm margin "
              f"{np.mean(r[:, 1] < -0.001) * 100:.0f}% short; worst {1000 * m.min():.0f} mm; vertical force min {r[:, 2].min():.0f} N")

    P, Q, J = q[:, :3], continuous(q[:, 3:7]), q[:, rb.adr]
    lin, qd = np.gradient(P, dt, axis=0), np.gradient(J, dt, axis=0)
    ang = axis_angle(quat_mul(Q[2:], quat_conj(Q[:-2]))) / (2 * dt)
    ang = np.concatenate((ang[:1], ang, ang[-1:]))
    kin = Kinematics(names, z["joint_names"].tolist())
    states = kin.body_states(P, Q, J, lin, ang, qd)
    window = slice(a, b)
    change = np.degrees(np.abs(J[window] - z["joint_pos"][window]))
    groups = {"legs": slice(0, 12), "waist": slice(12, 15), "arms": slice(15, 29)}
    print("joint change, max (mean) deg: " + ", ".join(f"{k} {change[:, s].max():.0f} ({change[:, s].mean():.1f})" for k, s in groups.items()))
    feet_ids = [names.index(f"{s}_ankle_roll_link") for s in SIDES]
    moved = np.linalg.norm(states["body_pos_w"][window][:, feet_ids] - z["body_pos_w"][window][:, feet_ids], axis=-1)
    stance = np.array([[f in feet[t] for f in range(2)] for t in range(a, b)])
    print(f"feet moved: support max {100 * moved[stance].max():.2f} cm, lifted max {100 * moved[~stance].max():.1f} cm; "
          f"pelvis moved max {100 * np.linalg.norm(P[window] - qref[window, :3], axis=1).max():.1f} cm; {time.time() - t0:.0f} s")
    z.update({"joint_pos": J.astype(np.float32), "joint_vel": qd.astype(np.float32)})
    z.update({k: v.astype(np.float32) for k, v in states.items()})
    z["balanced_frames"] = np.array([a, b])
    np.savez(args.out, **z)
    print(f"{args.out}: frames {a}..{b - 1} ({a / fps:.2f}-{b / fps:.2f} s) balanced")


if __name__ == "__main__":
    main()
