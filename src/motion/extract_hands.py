"""Hand orientation per frame from MediaPipe landmarks on body-guided crops. Runs in envs/hands.

Multi-HMR 2 does not articulate the wrist or the fingers (its hand bones move almost rigidly with the
forearm). This adds what it misses, using its body estimate only to know where to look:
  * detection: around each wrist of hmr.npz, several crops (sizes, and one turned so the forearm points up)
    go through MediaPipe's hand landmarker; every hand found is kept as a candidate;
  * palm frame of a candidate, in camera coordinates: x = wrist -> middle of the knuckles, z = pinky side ->
    index side, y = z cross x (the G1 hand link convention at its zero pose). MediaPipe's 3D landmarks are
    relative to the crop's viewing ray, so they are turned by the ray's angle to the optical axis;
  * the depth sign of a small hand seen from one camera is ambiguous, and MediaPipe often takes a hand for
    the opposite one. Each candidate therefore also exists mirrored in depth, and one path through all
    candidates is chosen per hand (dynamic programming): close to the wrist, fingers curling towards the
    palm of *this* hand, within reach of the forearm, smooth in time. Frames can be skipped;
  * the path is cleaned up by averaging the candidates that agree with it.

  envs/hands/bin/python -m motion.extract_hands VIDEO resources/reze/work/hmr.npz \
      --out resources/reze/work/hands.npz
  (--reuse keeps the detections of an existing --out and only repeats the selection)
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/mediapipe/hand_landmarker.task"
HAND_M = 0.18  # adult hand length used to size the crops
CROPS = [(k, turn) for k in (1.2, 1.7, 2.4) for turn in (False, True)]  # half width / hand length, forearm up
CROP_PX = 448
WRIST, THUMB_TIP, INDEX, MIDDLE, RING, PINKY = 0, 4, 5, 9, 13, 17


def frames(video, f0, f1, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vf",
                          f"select='between(n\\,{f0}\\,{f1 - 1})'", "-fps_mode", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    while True:
        raw = p.stdout.read(w * h * 3)
        if len(raw) < w * h * 3:
            break
        yield np.frombuffer(raw, np.uint8).reshape(h, w, 3)
    p.stdout.close()
    p.wait()


def detect(video, z):
    """Every hand found in the crops around each wrist: dict of arrays with one row per detection."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODEL)), num_hands=2,
        min_hand_detection_confidence=0.15, min_hand_presence_confidence=0.15))
    labels = z["bone_labels"].tolist()
    w, h = (int(v) for v in z["image_size"])
    K, f0 = z["K"], int(z["frame_range"][0])
    rows = []
    for t, img in enumerate(frames(video, f0, int(z["frame_range"][1]), w, h)):
        if not z["valid"][t]:
            continue
        for s, c in enumerate("LR"):
            iw, ie = labels.index(f"wrist.{c}"), labels.index(f"lowerarm01.{c}")
            wrist, elbow = z["j2d"][t, iw], z["j2d"][t, ie]
            size = float(K[0, 0]) * HAND_M / float(z["joints"][t, iw, 2])
            fore = (wrist - elbow) / max(np.linalg.norm(wrist - elbow), 0.4 * size)
            centre = wrist + 0.35 * size * fore
            for c_id, (k, turn) in enumerate(CROPS):
                a = np.arctan2(fore[0], -fore[1]) if turn else 0.0  # image rotation that puts the forearm up
                if turn and np.abs(a) < 0.35:
                    continue
                r2 = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])  # crop axes -> image axes
                scale = 2 * k * size / CROP_PX
                m = np.c_[scale * r2, centre - scale * r2 @ np.array([CROP_PX / 2, CROP_PX / 2])]
                crop = cv2.warpAffine(img, m, (CROP_PX, CROP_PX), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                      borderValue=(128, 128, 128))
                res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                for lm, wl, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
                    px = np.array([[q.x, q.y] for q in lm]) * CROP_PX @ m[:, :2].T + m[:, 2]
                    xyz = np.array([[q.x, q.y, q.z] for q in wl])
                    xyz[:, :2] = xyz[:, :2] @ r2.T
                    rows.append((t, s, c_id, px, xyz, hd[0].score, hd[0].category_name == "Left", size))
        if t % 100 == 0:
            print(f"frame {t}: {len(rows)} detections", flush=True)
    cols = list(zip(*rows))
    names = ("frame", "crop_side", "crop", "px", "xyz", "score", "label_left", "hand_px")
    return {f"det_{n}": np.array(c) for n, c in zip(names, cols)}


# ---- geometry ----------------------------------------------------------------------

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def angle(a, b):
    """Rotation angle between rotation matrices, degrees (broadcasts)."""
    return np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", a, b) - 1) / 2, -1, 1)))


def palm_frame(wrist, index, middle, ring, pinky):
    """Columns x = wrist -> knuckles, y = z cross x, z = pinky -> index side."""
    x = unit((index + middle + ring + pinky) / 4 - wrist)
    side = index - pinky
    z = unit(side - (side * x).sum(-1, keepdims=True) * x)
    return np.stack([x, np.cross(z, x), z], -1)


def ray_rotation(px, K):
    """Shortest rotation from the optical axis to the viewing ray of each pixel."""
    u = unit(np.c_[(px - K[:2, 2]) / np.diag(K)[:2], np.ones(len(px))])
    a = np.cross([0.0, 0.0, 1.0], u)
    S = np.zeros((len(px), 3, 3))
    S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = -a[:, 2], a[:, 1], -a[:, 0]
    S -= np.swapaxes(S, 1, 2)
    return np.eye(3) + S + S @ S / (1 + u[:, 2])[:, None, None]


# ---- choosing one hand per side and frame -------------------------------------------

PATH = dict(max_wrist_dist=0.8,  # hand lengths from the body estimate's wrist
            dist=1.5, other_wrist=2.0, score=1.0, bend=1.0, body=0.6,
            curl=3.0, curl_free=-0.05,  # fingers may bend back a little before it counts as the wrong palm side
            twist=0.7, twist_free=110.0,  # forearm rotation from thumb-up, deg
            step_deg=15.0, step_move=120.0,  # free turn between frames: fixed + per hand length moved in the image
            step_cap=20.0, skip=4.0, max_skip=15)
# Ways to read a detection: (mirror depth, swap thumb side and little-finger side, extra cost). A raised
# little finger is sometimes taken for the thumb; the depth is then right and the side axis is not.
HYPOTHESES = ((False, False, 0.0), (True, False, 0.0), (False, True, 3.0), (True, True, 4.0))


def body_frames(z, c):
    """Per frame: smoothed elbow, wrist, the body model's palm frame, and the forearm frame in the robot's
    convention (x = forearm, y = elbow hinge; thumb up = z) with how well the bent elbow defines it."""
    from scipy.ndimage import gaussian_filter1d
    labels = z["bone_labels"].tolist()
    J = gaussian_filter1d(z["joints"].astype(float), 1.0, axis=0, mode="nearest")
    g = lambda b: J[:, labels.index(f"{b}.{c}")]  # noqa: E731
    palm = palm_frame(g("wrist"), *(g(f"finger{k}-1") for k in (2, 3, 4, 5)))
    upper, fore = unit(g("lowerarm01") - g("upperarm01")), unit(g("wrist") - g("lowerarm01"))
    hinge = np.cross(fore, upper)
    bent = np.linalg.norm(hinge, axis=1)
    hinge = unit(hinge)
    return palm, np.stack([fore, hinge, np.cross(fore, hinge)], -1), np.clip((bent - 0.2) / 0.3, 0, 1)


def candidates(det, z, s, c, facing=()):
    """Candidates for one body hand: every nearby detection, read in the ways of HYPOTHESES. facing: spans
    (side, first, last, +1 palm / -1 back towards the camera) given by a person; other readings are ruled out."""
    K = z["K"].astype(float)
    labels = z["bone_labels"].tolist()
    own = z["j2d"][det["det_frame"], labels.index(f"wrist.{c}")]
    other = z["j2d"][det["det_frame"], labels.index(f"wrist.{'RL'[s]}")]
    d_own = np.linalg.norm(det["det_px"][:, WRIST] - own, axis=1) / det["det_hand_px"]
    d_other = np.linalg.norm(det["det_px"][:, WRIST] - other, axis=1) / det["det_hand_px"]
    i = np.flatnonzero(d_own < PATH["max_wrist_dist"])
    ray = ray_rotation(det["det_px"][i][:, [WRIST, INDEX, MIDDLE, RING, PINKY]].mean(1), K)
    palm, fore, bent = body_frames(z, c)
    t = det["det_frame"][i]
    out = []
    for h_id, (mirror, swap, h_cost) in enumerate(HYPOTHESES):
        X = det["det_xyz"][i] * ([1, 1, -1] if mirror else [1, 1, 1])
        X = np.einsum("nij,nkj->nki", ray, X)
        knuckles = (PINKY, RING, MIDDLE, INDEX) if swap else (INDEX, MIDDLE, RING, PINKY)
        R = palm_frame(*(X[:, k] for k in (WRIST, *knuckles)))
        tips = X[:, [8, 12, 16, 20]].mean(1) - X[:, [INDEX, MIDDLE, RING, PINKY]].mean(1)
        curl = (tips * R[:, :, 1]).sum(1) / np.linalg.norm(X[:, MIDDLE] - X[:, WRIST], axis=1)
        curl *= -1.0 if c == "L" else 1.0  # > 0: fingers bend towards this hand's palm
        rel = np.einsum("nji,njk->nik", fore[t], R)  # hand in the forearm frame
        bend = np.degrees(np.arccos(np.clip(rel[:, 0, 0], -1, 1)))
        # twist about the forearm left after removing the bend (shortest rotation x_forearm -> x_hand)
        v = np.cross([1.0, 0.0, 0.0], rel[:, :, 0])
        zh = rel[:, :, 2]
        # rotate z_hand back by the bend
        ax, sa, ca = unit(v), -np.linalg.norm(v, axis=1)[:, None], rel[:, 0, 0][:, None]
        zb = zh * ca + np.cross(ax, zh) * sa + ax * (ax * zh).sum(1, keepdims=True) * (1 - ca)
        twist = np.degrees(np.arctan2(-zb[:, 1], zb[:, 2]))
        cost = (PATH["dist"] * np.clip(d_own[i] - 0.15, 0, None)
                + PATH["other_wrist"] * np.clip(d_own[i] - d_other[i] + 0.1, 0, 0.5)
                + PATH["score"] * (1 - det["det_score"][i])
                + PATH["curl"] * np.clip(PATH["curl_free"] - curl, 0, 0.5)
                + PATH["bend"] * np.clip((bend - 60) / 20, 0, 3)
                + PATH["twist"] * bent[t] * np.clip((np.abs(twist) - PATH["twist_free"]) / 20, 0, 3)
                + PATH["body"] * angle(R, palm[t]) / 90 + h_cost)
        towards = R[:, 2, 1] * (1.0 if c == "L" else -1.0)  # palm normal towards the camera (camera z points away)
        for side, a, b, sign in facing:
            if side == c:
                cost += 20.0 * ((t >= a) & (t <= b) & (sign * towards < 0))
        out.append((t, i, np.full(len(i), h_id), X, R, cost, curl, bend, twist))
    return [np.concatenate(v) for v in zip(*out)]


def best_path(t, R, cost, px, T):
    """Index of the chosen candidate per frame, -1 where skipped. px (N,5,2): wrist and knuckles in hand lengths.
    A real turn moves them in the image; a change of reading of the same picture does not, and is expensive."""
    by = [np.flatnonzero(t == k) for k in range(T)]
    total, back = np.full(len(t), np.inf), np.full(len(t), -1)
    far, far_i = np.inf, -1  # best end more than max_skip frames ago: the path goes on after a longer gap
    for k in range(T):
        old = by[k - PATH["max_skip"] - 1] if k > PATH["max_skip"] else []
        if len(old):
            i = old[total[old].argmin()]
            if total[i] - PATH["skip"] * t[i] < far:
                far, far_i = total[i] - PATH["skip"] * t[i], i
        if not len(by[k]):
            continue
        best = np.full(len(by[k]), PATH["skip"] * k)
        prev = np.full(len(by[k]), -1)
        if far + PATH["skip"] * (k - 1) + PATH["step_cap"] < PATH["skip"] * k:
            best[:], prev[:] = far + PATH["skip"] * (k - 1) + PATH["step_cap"], far_i
        for gap in range(1, min(PATH["max_skip"] + 1, k) + 1):
            p = by[k - gap]
            if not len(p):
                continue
            a, b = px[by[k]][:, None], px[p][None]
            moved = np.minimum(np.linalg.norm(a - b, axis=-1).mean(-1),
                               np.linalg.norm(a - b[:, :, [0, 4, 3, 2, 1]], axis=-1).mean(-1))
            step = angle(R[by[k]][:, None], R[p][None]) / (PATH["step_deg"] * np.sqrt(gap) + PATH["step_move"] * moved)
            tot = total[p][None] + np.minimum(step**2, PATH["step_cap"]) + PATH["skip"] * (gap - 1)
            j = tot.argmin(1)
            m = tot[np.arange(len(j)), j]
            better = m < best
            best[better], prev[better] = m[better], p[j[better]]
        total[by[k]], back[by[k]] = best + cost[by[k]], prev
    end = total + PATH["skip"] * (T - 1 - t)
    path, i = np.full(T, -1), int(end.argmin())
    while i >= 0:
        path[t[i]] = i
        i = back[i]
    return path


def select(det, z, facing=()):
    """Chosen palm frames: R (T,2,3,3), weight (T,2), px (T,2,21,2), xyz (T,2,21,3); NaN / 0 where nothing fits."""
    from scipy.ndimage import gaussian_filter1d
    T = len(z["valid"])
    cand = [candidates(det, z, s, c, facing) for s, c in enumerate("LR")]
    extra = [np.zeros(len(c[0])) for c in cand]
    knuckles = det["det_px"][:, [WRIST, INDEX, MIDDLE, RING, PINKY]] / np.median(det["det_hand_px"])
    for _ in range(4):  # both sides on the same hand: the side it fits worse has to look elsewhere
        path = [best_path(c[0], c[4], c[5] + e, knuckles[c[1]], T) for c, e in zip(cand, extra)]
        clashes = 0
        for k in range(T):
            a, b = path[0][k], path[1][k]
            if a < 0 or b < 0:
                continue
            pa, pb = det["det_px"][cand[0][1][a]], det["det_px"][cand[1][1][b]]
            size = det["det_hand_px"][cand[0][1][a]]
            if np.linalg.norm(pa - pb, axis=1).mean() < 0.3 * size:
                clashes += 1
                loser = int(cand[1][5][b] > cand[0][5][a])
                px = (pa, pb)[loser]
                c = cand[loser]
                same = (c[0] == k) & (np.linalg.norm(det["det_px"][c[1]] - px, axis=2).mean(1) < 0.3 * size)
                extra[loser][same] += 10.0
        if not clashes:
            break
    out = dict(R=np.full((T, 2, 3, 3), np.nan), weight=np.zeros((T, 2)), px=np.full((T, 2, 21, 2), np.nan),
               xyz=np.full((T, 2, 21, 3), np.nan), reading=np.zeros((T, 2), int), bend=np.full((T, 2), np.nan),
               twist=np.full((T, 2), np.nan), fingers=np.full((T, 2, 21, 3), np.nan), finger_weight=np.zeros((T, 2)))
    for s in range(2):
        t, i, reading, X, R, cost, curl, bend, twist = cand[s]
        for k in np.flatnonzero(path[s] >= 0):
            p = path[s][k]
            m = np.flatnonzero(t == k)
            near = angle(R[m], R[p]) < 30
            w = det["det_score"][i[m]] * np.exp(-cost[m]) * near
            u, _, vt = np.linalg.svd(np.einsum("n,nij->ij", w, R[m]))
            out["R"][k, s] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
            n_det = len(np.unique(i[m]))  # detections near this wrist
            agree = len(np.unique(i[m[near]])) / max(n_det, 3)
            out["weight"][k, s] = agree * min(1.0, 1.5 * det["det_score"][i[p]]) * np.exp(-0.5 * cost[p])
            out["px"][k, s], out["xyz"][k, s], out["reading"][k, s] = det["det_px"][i[p]], X[p], reading[p]
            out["bend"][k, s], out["twist"][k, s] = bend[p], twist[p]
            # landmarks in the palm frame, in palm lengths; with the side axis swapped the finger names are wrong
            if not HYPOTHESES[reading[p]][1]:
                use = m[near & (w > 0) & ~np.array([HYPOTHESES[q][1] for q in reading[m]])]
                local = np.einsum("nji,nkj->nki", R[use], X[use] - X[use][:, :1])
                local /= local[:, [INDEX, MIDDLE, RING, PINKY], 0].mean(1)[:, None, None]
                wu = det["det_score"][i[use]] * np.exp(-cost[use])
                out["fingers"][k, s] = np.einsum("n,nkj->kj", wu / wu.sum(), local)
                out["finger_weight"][k, s] = min(1.0, out["weight"][k, s])
    return out, path


def smooth(sel, z, stiffness, max_gap):
    """Fill gaps and smooth, as an offset from the body model's palm frame so the hand stays with the arm.
    Penalised least squares on the offset's second difference: confident frames are followed closely, weak ones
    lean on their neighbours. The weight fades to zero max_gap frames away from any detection (the caller falls
    back to the body model there)."""
    from scipy.linalg import solveh_banded
    from scipy.ndimage import distance_transform_edt, gaussian_filter1d
    T = len(z["valid"])
    R, W = np.zeros((T, 2, 3, 3)), np.zeros((T, 2))
    d1, d2 = np.diff(np.eye(T), axis=0), np.diff(np.eye(T), n=2, axis=0)
    penalty = stiffness * (d2.T @ d2) + 0.01 * (d1.T @ d1)
    bands = np.stack([np.r_[np.zeros(k), np.diag(penalty, k)] for k in (2, 1, 0)])
    for s, c in enumerate("LR"):
        palm = body_frames(z, c)[0]
        w = np.clip(sel["weight"][:, s], 0, 1)
        rel = np.where((w > 0)[:, None, None], np.einsum("nji,njk->nik", palm, np.nan_to_num(sel["R"][:, s])), 0.0)
        system = bands.copy()
        system[2] += w + 1e-6
        u, _, vt = np.linalg.svd(solveh_banded(system, rel.reshape(T, 9) * w[:, None]).reshape(T, 3, 3))
        fix = np.repeat(np.eye(3)[None], T, 0)
        fix[:, 2, 2] = np.linalg.det(u @ vt)
        R[:, s] = palm @ (u @ fix @ vt)
        gap = distance_transform_edt(w <= 0)  # frames to the nearest detection
        seen = gaussian_filter1d((w > 0) * 1.0, 1.5)
        conf = gaussian_filter1d(w, 1.5) / np.maximum(seen, 1e-3)
        W[:, s] = np.clip(conf, 0.3, 1.0) * np.clip(1.5 - gap / max_gap, 0, 1)
    return R, W


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("hmr", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reuse", action="store_true", help="reuse the detections stored in --out")
    p.add_argument("--stiffness", type=float, default=3.0, help="smoothing of the hand orientation")
    p.add_argument("--max-gap", type=float, default=10.0, help="frames from a detection at which it stops counting")
    p.add_argument("--facing", nargs="*", default=[], metavar="SIDE:FIRST-LAST:palm|back",
                   help="side of the hand the camera sees in these frames, where the automatic choice is wrong")
    args = p.parse_args()
    facing = []
    for spec in args.facing:
        side, span, what = spec.split(":")
        first, last = (int(v) for v in span.split("-"))
        facing.append((side, first, last, {"palm": 1.0, "back": -1.0}[what]))
    z = dict(np.load(args.hmr, allow_pickle=False))
    if args.reuse:
        with np.load(args.out) as old:
            det = {k: old[k] for k in old.files if k.startswith("det_")}
    else:
        det = detect(args.video, z)
    sel, _ = select(det, z, facing)
    R, weight = smooth(sel, z, args.stiffness, args.max_gap)
    np.savez(args.out, **det, hand_rot=R, hand_weight=weight, raw_rot=sel["R"], raw_weight=sel["weight"],
             px=sel["px"], xyz=sel["xyz"], fingers=sel["fingers"], finger_weight=sel["finger_weight"], reading=sel["reading"], side=np.array(["L", "R"]), fps=z["fps"],
             frame_range=z["frame_range"], source=z["source"], facing=np.array(args.facing, dtype=str))
    for s, c in enumerate("LR"):
        ok = sel["weight"][:, s] > 0
        raw = sel["R"][:, s]
        both = ok[1:] & ok[:-1]
        print(f"{c}: hand found in {100 * ok.mean():.0f}% of frames, read as "
              f"detected/mirrored/swapped/both {np.bincount(sel['reading'][ok, s], minlength=4).tolist()}, "
              f"wrist bend median {np.median(sel['bend'][ok, s]):.0f} / p95 {np.percentile(sel['bend'][ok, s], 95):.0f} deg, "
              f"frame-to-frame turn median {np.median(angle(raw[1:][both], raw[:-1][both])):.0f} / p95 "
              f"{np.percentile(angle(raw[1:][both], raw[:-1][both]), 95):.0f} deg")


if __name__ == "__main__":
    main()
