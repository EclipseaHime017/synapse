"""Side-by-side video: source frames (left, with the Multi-HMR 2 skeleton) | G1 (right).

The G1 is the retargeted motion, or with --rollout a simulated policy rollout of it (rollout.py output,
50 Hz, sampled at the video's frame times). The G1 camera sits where the real camera was, looks along its
optical axis with its vertical field of view (world frame from retarget_g1.py's report, scaled like the
motion), pulled back by --camera-pullback for some margin. Runs in envs/sim.

  envs/sim/bin/python -m motion.preview VIDEO resources/reze/work/hmr.npz \
      resources/reze/versions/footlock --out outputs/videos/reze/preview.mp4
  # original video vs the trained policy in simulation, no overlays
  envs/sim/bin/python -m motion.preview VIDEO resources/reze/work/hmr.npz \
      resources/reze/versions/footlock --rollout runs/eval/<motion>/<policy>/baseline-s1.npz \
      --no-text --no-skeleton --out outputs/videos/reze/video-vs-policy.mp4
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from robot import g1_model  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
HEIGHT = 720
BONES = [("root", "upperleg01.{}"), ("upperleg01.{}", "lowerleg01.{}"), ("lowerleg01.{}", "foot.{}"),
         ("root", "spine01"), ("spine01", "neck01"), ("neck01", "head"), ("spine01", "upperarm01.{}"),
         ("upperarm01.{}", "lowerarm01.{}"), ("lowerarm01.{}", "wrist.{}"), ("wrist.{}", "finger3-1.{}")]
COLORS = {"L": (80, 170, 255), "R": (255, 120, 80), "": (240, 240, 240)}


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "json", str(video)], check=True, capture_output=True,
                         text=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"])


def rollout_rows(path, motion_npz, n, fps):
    """G1 CSV-layout rows (root pos, quat xyzw, joints) from a 50 Hz rollout, at the video's frame times."""
    with np.load(path, allow_pickle=False) as ro:
        if str(ro["training_reference_sha256"]) != hashlib.sha256(motion_npz.read_bytes()).hexdigest():
            raise SystemExit(f"{path} was not produced by a policy trained on {motion_npz}")
        if ro["joint_names"].tolist() != list(g1_model.G1_JOINT_NAMES):
            raise SystemExit("rollout joint order differs from the G1 CSV layout")
        rate = float(ro["fps"])
        pelvis = ro["body_names"].tolist().index("pelvis")
        pos, quat, q = ro["body_pos_w"][:, pelvis], ro["body_quat_w"][:, pelvis], ro["joint_pos"]
    k = np.minimum(np.round(np.arange(n) * rate / fps).astype(int), len(q) - 1)
    if k[-1] < round((n - 1) * rate / fps):
        print(f"warning: rollout ends at {len(q) / rate:.2f} s, before the video window")
    return np.c_[pos[k], quat[k][:, [1, 2, 3, 0]], q[k]].astype(np.float64)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("hmr", type=Path)
    p.add_argument("motion", type=Path, help="retarget_g1.py output stem (reads .csv and .json)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rollout", type=Path, help="show this simulated rollout of the motion instead of the motion")
    p.add_argument("--camera-pullback", type=float, default=1.25,
                   help="camera distance factor along the source camera's axis (1 = the video's own framing)")
    p.add_argument("--side", action="store_true", help="add a third panel: G1 seen from its left side")
    p.add_argument("--no-text", action="store_true", help="no labels or timecode")
    p.add_argument("--no-skeleton", action="store_true", help="plain source frames")
    args = p.parse_args()

    report = json.loads(args.motion.with_suffix(".json").read_text())
    rows = np.loadtxt(args.motion.with_suffix(".csv"), delimiter=",", ndmin=2)
    fps = report["fps"]
    if args.rollout:
        rows = rollout_rows(args.rollout, args.motion.with_suffix(".npz"), len(rows), fps)
    f0, f1 = report["video_frames"]
    z = np.load(args.hmr, allow_pickle=False)
    labels = z["bone_labels"].tolist()
    k0 = f0 - int(z["frame_range"][0])
    j2d, valid = z["j2d"][k0:k0 + len(rows)], z["valid"][k0:k0 + len(rows)]
    pairs = []
    for a, b in BONES:
        for s in ("L", "R") if "{}" in a + b else ("",):
            pairs.append((labels.index(a.format(s)), labels.index(b.format(s)), COLORS[s]))

    w, h = probe(args.video)
    lw = round(w * HEIGHT / h) // 2 * 2
    rw = lw  # same aspect and vertical field of view as the video
    model = g1_model.load_g1(floor=True)
    model.vis.global_.offwidth = max(rw, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(HEIGHT, model.vis.global_.offheight)
    model.vis.global_.fovy = math.degrees(2 * math.atan(h / 2 / float(z["K"][1, 1])))
    data = mujoco.MjData(model)

    # camera: the real camera's position and optical axis in the robot world (scaled like the motion)
    wf = report["world_frame"]
    r_wc, origin = np.array(wf["R_world_from_camera"]), np.array(wf["origin_camera"])
    s = report["targets"]["leg_scale"]
    eye, axis = s * (r_wc @ -origin), r_wc @ [0.0, 0.0, 1.0]
    depth = s * float(np.linalg.norm(origin))
    cam = mujoco.MjvCamera()
    cam.lookat[:] = eye + depth * axis
    cam.azimuth = math.degrees(math.atan2(axis[1], axis[0]))
    cam.elevation = math.degrees(math.asin(axis[2]))
    cam.distance = depth * args.camera_pullback
    cams = [cam]
    if args.side:
        centre = np.array([*rows[:, :2].mean(0), 0.65])
        side = mujoco.MjvCamera()
        side.lookat[:], side.distance, side.elevation = centre, cam.distance, -8.0
        heading = float(np.degrees(g1_model.yaw_xyzw(rows[:, 3:7]).mean()))
        side.azimuth = heading - 90.0  # camera on the robot's left, looking right
        cams.append(side)
    total_w = lw + rw * len(cams)

    src = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(args.video), "-vf",
                            f"select='between(n\\,{f0}\\,{f1 - 1})',scale={lw}:{HEIGHT}", "-fps_mode", "passthrough",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    style = f"fontfile={FONT}:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=5"
    g1_label = "G1 仿真实测（相机视角）" if args.rollout else "G1 重定向（相机视角）"
    vf = (f"drawtext={style}:x=12:y=12:text='{'原视频' if args.no_skeleton else '视频 + Multi-HMR 2'}',"
          f"drawtext={style}:x={lw + 12}:y=12:text='{g1_label}',"
          + (f"drawtext={style}:x={lw + rw + 12}:y=12:text='G1 侧视',"  if args.side else "") +
          f"drawtext={style}:x=12:y=h-40:text='%{{pts\\:hms}}'")
    vf_args = [] if args.no_text else ["-vf", vf]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{total_w}x{HEIGHT}", "-r", f"{fps:g}", "-i", "pipe:0", *vf_args, "-c:v", "libx264",
                            "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(args.out)], stdin=subprocess.PIPE)
    k = HEIGHT / h
    n = 0
    with mujoco.Renderer(model, height=HEIGHT, width=rw) as renderer:
        for t in range(len(rows)):
            raw = src.stdout.read(lw * HEIGHT * 3)
            if len(raw) < lw * HEIGHT * 3:
                break
            img = Image.frombytes("RGB", (lw, HEIGHT), raw)
            if valid[t] and not args.no_skeleton:
                draw = ImageDraw.Draw(img)
                for a, b, col in pairs:
                    draw.line([tuple(j2d[t, a] * k), tuple(j2d[t, b] * k)], fill=col, width=4)
            g1_model.set_row(model, data, rows[t])
            mujoco.mj_forward(model, data)
            panels = [np.asarray(img)]
            for c in cams:
                renderer.update_scene(data, camera=c)
                panels.append(renderer.render())
            enc.stdin.write(np.concatenate(panels, axis=1).tobytes())
            n += 1
    src.stdout.close()
    src.wait()
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg encode failed")
    print(f"{args.out}: {n} frames, {total_w}x{HEIGHT} @ {fps:g} fps")


if __name__ == "__main__":
    main()
