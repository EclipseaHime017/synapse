"""Render a side-by-side video: reference motion (left) and the simulated tracking rollout (right).

Same look as research/ttm-e2e-2026-11-21/render_comparison.py (640x400 panels, fixed world camera,
50 fps, CJK labels), without the speech track. Inputs are a motion NPZ and the tracking-rollout.npz
written by research/ttm-e2e-2026-11-21/scoring/rollout.py for that motion.

Example:
  envs/sim/bin/python data/render_tracking.py --reference data/clip.npz \
      --rollout runs/<run>/eval/tracking-rollout.npz --out tmp/comparison.mp4 --right-label "仿真实测"
"""

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src/g1_tools"))
import g1_model  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
WIDTH, HEIGHT, FPS = 640, 400, 50


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--rollout", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--left-label", default="参考动作")
    p.add_argument("--right-label", default="仿真实测")
    args = p.parse_args()

    model = g1_model.load_g1(floor=True)
    data = mujoco.MjData(model)
    with np.load(args.reference, allow_pickle=False) as z:
        names, joint_names = z["body_names"].tolist(), z["joint_names"].tolist()
        root = names.index("pelvis")
        ref = (z["joint_pos"], z["body_pos_w"], z["body_quat_w"][:, root])
        layout = z["buffer_layout_frames"] if "buffer_layout_frames" in z.files else None
    with np.load(args.rollout, allow_pickle=False) as z:
        if z["body_names"].tolist() != names or z["joint_names"].tolist() != joint_names:
            raise ValueError("reference and rollout use different G1 body or joint orders")
        frames = z["reference_frame"]
        sim = (z["joint_pos"], z["body_pos_w"], z["body_quat_w"][:, root])
        fell = bool(z["physical_fall"])
    if not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError("rollout must start at reference frame 0 and advance one frame per step")
    if joint_names != [model.joint(i).name for i in range(1, model.njnt)]:
        raise ValueError("motion joint order differs from the G1 model")
    body_ids = [model.body(name).id for name in names]
    n, m = len(ref[0]), len(frames)

    model.vis.global_.offwidth = max(WIDTH, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(HEIGHT, model.vis.global_.offheight)
    paths = np.concatenate((ref[1][:, root], sim[1][:, root]))
    lo, hi = paths.min(axis=0), paths.max(axis=0)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [*(0.5 * (lo[:2] + hi[:2])), 0.72]
    cam.elevation = -10
    cam.azimuth = float(np.rad2deg(g1_model.yaw_xyzw(ref[2][0, [1, 2, 3, 0]]))) + 180
    half_fov = math.radians(model.vis.global_.fovy / 2)
    cam.distance = max(2.8, 1.13 * (np.linalg.norm(hi[:2] - lo[:2]) + 1.55) / (2 * math.tan(half_fov) * WIDTH / HEIGHT))

    style = f"fontfile={FONT}:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=5"
    filters = [f"drawtext={style}:x={i * WIDTH + 14}:y=14:text='{label}'"
               for i, label in enumerate((args.left_label, args.right_label))]
    filters.append(f"drawtext={style}:x=14:y=h-40:text='%{{pts\\:hms}}'")
    if layout is not None:  # stance-buffered clip from clip_motion.py --buffer
        edges = np.cumsum(np.r_[0, layout])
        phases = ["站立保持", "渐入", "原动作", "渐出", "站立保持"]
        spans = [(edges[i], edges[i + 1], name) for i, name in enumerate(phases)]
        if n > edges[-1]:
            spans.append((edges[-1], n, "片段结束后（末帧保持）"))
        for a, b, name in spans:
            filters.append(f"drawtext={style}:x=w-tw-14:y=h-40:text='{name}':enable='between(n,{a},{b - 1})'")
    if fell:
        filters.append(f"drawtext={style}:x={WIDTH + 70}:y=h/2:text='本次回放已确认摔倒':enable='gte(n,{m})'")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(".partial.mp4")
    ff = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
          "-s", f"{2 * WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0", "-vf", ",".join(filters),
          "-c:v", "libx264", "-crf", "19", "-preset", "veryfast", "-pix_fmt", "yuv420p",
          "-movflags", "+faststart", str(partial)]
    fk_error = 0.0
    blank = np.full((HEIGHT, WIDTH, 3), 36, dtype=np.uint8)
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        def panel(seq, i):
            nonlocal fk_error
            q, pos, rot = seq
            data.qpos[:3], data.qpos[3:7], data.qpos[7:] = pos[i, root], rot[i], q[i]
            mujoco.mj_forward(model, data)
            fk_error = max(fk_error, float(np.linalg.norm(data.xpos[body_ids] - pos[i], axis=1).max()))
            renderer.update_scene(data, camera=cam)
            return renderer.render()

        proc = subprocess.Popen(ff, stdin=subprocess.PIPE)
        try:
            for t in range(n):
                right = panel(sim, t) if t < m else blank
                proc.stdin.write(np.concatenate((panel(ref, t), right), axis=1).tobytes())
        finally:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
    # Rendering from qpos must reproduce the recorded body positions, or the panels are not the data.
    if fk_error > 5e-4:
        raise ValueError(f"rendered FK differs from recorded body positions by {fk_error:.2e} m")
    partial.replace(args.out)
    print(f"{args.out}: {n} frames at {FPS} fps, {2 * WIDTH}x{HEIGHT}, max FK error {fk_error:.1e} m")


if __name__ == "__main__":
    main()
