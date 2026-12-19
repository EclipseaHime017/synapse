"""Score tracking rollouts: falls, how the support feet are used, jitter, tracking, and the motion's own highlights.

  envs/sim/bin/python -m eval.score --out score.json --jobs jobs.json

jobs.json: [{"group": "reze/stable|baseline", "rollout": "x.npz", "reference": "y.npz", "offset_s": 0.0,
             "highlights": [...]}, ...]; the CLI (./train.sh eval) writes it. Every number is the median over the
seeds of a group, falls are counted. Measured on the dance itself, without the stances around it:
  foot_tilt    p95 of the support foot's tilt in single support (deg); over ~5 the policy rocks on its edges
  few_contacts share of those frames with fewer than 3 of the 7 sole contacts (%)
  cop_margin   median distance of the pressure centre from the edge of the sole (mm)
  jitter       mean absolute second difference of the policy's actions; lower is smoother
  rmse         leg joint error against the reference (deg)
Highlights come from resource.yaml: the height of a body in a time window of the motion, with the reference's.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SOLE_X, SOLE_Y, SOLE_Z = (-0.054, 0.132), (-0.026, 0.026), -0.025  # sole contact lines in the ankle_roll frame (m)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FPS = 50


def quat_mat(q):
    w, x, y, z = np.moveaxis(np.asarray(q, dtype=float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def score(job):
    with np.load(job["rollout"], allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    with np.load(job["reference"], allow_pickle=False) as f:
        ref = {k: f[k] for k in f.files}
    names, joints = z["body_names"].tolist(), z["joint_names"].tolist()
    feet = [names.index(n) for n in FEET]
    n_ref = len(ref["joint_pos"])
    rf = np.clip(z["reference_frame"], 0, n_ref - 1)
    layout = ref.get("buffer_layout_frames", np.array([0, 0, n_ref, 0, 0]))
    first, last = int(layout[:2].sum()), int(layout[:3].sum())
    dance = (rf >= first) & (rf < last)
    floor = ref["body_pos_w"][:, feet, 2].min(0)
    contact = ref.get("foot_contact")
    if contact is None or len(contact) != n_ref:
        contact = ref["body_pos_w"][:, feet, 2] - floor < 0.02
    support = contact[rf]

    t = np.flatnonzero(dance & (support.sum(1) == 1))
    out = {"fall": bool(z["physical_fall"])}
    if len(t):
        s = support[t].argmax(1)
        foot = np.array(feet)[s]
        rot = quat_mat(z["body_quat_w"][t, foot])
        out["foot_tilt"] = np.percentile(np.degrees(np.arccos(np.clip(rot[:, 2, 2], -1, 1))), 95)
        found = z["contact_found"][t, s] > 0
        out["few_contacts"] = 100 * np.mean(found.sum(1) < 3)
        w = np.abs(z["contact_force"][t, s, :, 2]) * found
        loaded = w.sum(1) >= 50  # N
        centre = (z["contact_pos"][t, s] * w[..., None]).sum(1) / np.maximum(w.sum(1), 1e-9)[:, None]
        local = np.einsum("tji,tj->ti", rot, centre - z["body_pos_w"][t, foot])
        margin = np.minimum.reduce([local[:, 0] - SOLE_X[0], SOLE_X[1] - local[:, 0], local[:, 1] - SOLE_Y[0], SOLE_Y[1] - local[:, 1]])
        out["cop_margin"] = 1000 * np.median(margin[loaded]) if loaded.any() else np.nan
    legs = [i for i, j in enumerate(joints) if any(k in j for k in ("hip", "knee", "ankle"))]
    out["rmse"] = np.degrees(np.sqrt(((z["joint_pos"][dance][:, legs] - ref["joint_pos"][rf[dance]][:, legs]) ** 2).mean()))
    acts = z["actions"][dance[: len(z["actions"])]]
    out["jitter"] = float(np.abs(np.diff(acts, 2, axis=0)).mean()) if len(acts) > 3 else np.nan

    clock = (rf - first) / FPS + job.get("offset_s", 0.0)
    out["highlights"] = {}
    for h in job.get("highlights", []):
        k = dance & (clock >= h["start_s"]) & (clock < h["end_s"])
        if not k.any():
            continue
        b = names.index(h["body"])
        base = ref["body_pos_w"][:, b, 2].min() if h["measure"] == "max_height" else 0.0
        take = np.max if h["measure"] == "max_height" else np.median
        out["highlights"][h["name"]] = [100 * take(z["body_pos_w"][k, b, 2] - base), 100 * take(ref["body_pos_w"][rf[k], b, 2] - base)]
    return job["group"], out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    jobs = json.loads(args.jobs.read_text())
    groups = defaultdict(list)
    with ProcessPoolExecutor(args.workers) as pool:
        for group, result in pool.map(score, jobs, chunksize=4):
            groups[group].append(result)
    table = {}
    for group, rs in groups.items():
        row = {"seeds": len(rs), "falls": sum(r["fall"] for r in rs)}
        for key in ("foot_tilt", "few_contacts", "cop_margin", "jitter", "rmse"):
            values = [r[key] for r in rs if key in r and np.isfinite(r[key])]
            if values:
                row[key] = round(float(np.median(values)), 3 if key == "jitter" else 1)
        for name in dict.fromkeys(k for r in rs for k in r["highlights"]):
            pairs = np.array([r["highlights"][name] for r in rs if name in r["highlights"]])
            row.setdefault("highlights", {})[name] = [round(float(v), 1) for v in np.median(pairs, 0)]
        table[group] = row
    args.out.write_text(json.dumps(table, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
