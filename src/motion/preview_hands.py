"""Hand comparison video: source | one or more retargeted motions, each with close-ups of both hands below.

All G1 views use the source camera's direction, so a hand should look like the one in the first column. The
close-ups follow the hands (image-left hand first). Runs in envs/sim.

  envs/sim/bin/python -m motion.preview_hands VIDEO resources/reze/work/hmr.npz \
      --motion resources/reze/versions/footlock 原重定向 --motion resources/reze/versions/retarget 手腕跟随 \
      --out outputs/videos/reze/wrist.mp4 [--speed 0.5]

A third value after --motion is a retarget_fingers.py file: that column shows its dexterous hands instead of the
rubber ones, with their fingers moving:
      --motion resources/reze/versions/retarget Revo2 resources/reze/work/fingers-revo2.npz

--skeleton HANDS draws on the source what the retargeting was given: the Multi-HMR 2 body skeleton and the hand
landmarks of extract_hands.py (no hand is drawn in frames where none was found).
"""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

from motion import robot_hands  # noqa: E402
from motion.preview import BONES, COLORS, FONT, probe  # noqa: E402
from robot import g1_model  # noqa: E402

HEIGHT, CLOSE = 780, 300
CLOSE_M = 0.36  # width covered by a close-up, metres
FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20), (5, 9, 13, 17)]
GRAY = {"rubber": 0.5, "palm": 0.5, "finger": 0.62, "adapter": 0.3}  # visible on black and against the silver arm


def build(fingers):
    """Preview model: rubber hands, or the hands a finger motion was made for. Hands painted grey."""
    model = g1_model.load_g1(floor=True) if fingers is None else robot_hands.load_g1(robot_hands.HANDS[fingers["hand"]], floor=True)
    knuckles = set() if fingers is None else {model.joint(n).bodyid[0] for n in fingers["names"]}
    for i in range(model.ngeom):
        if model.geom_dataid[i] < 0:
            continue
        kind = "rubber" if "rubber_hand" in model.mesh(model.geom_dataid[i]).name else None
        body = model.geom_bodyid[i]
        while body and kind is None:
            name = model.body(body).name
            kind = ("finger" if body in knuckles else "adapter" if name.endswith("hand_adapter") else
                    "palm" if name.endswith(("_palm_link", "_base_link")) else None)
            body = model.body_parentid[body]
        if kind:
            model.geom_matid[i], model.geom_rgba[i] = -1, (GRAY[kind],) * 3 + (1.0,)
    return model


def load_fingers(path):
    with np.load(path, allow_pickle=False) as z:
        return {"q": z["joint_pos_src"], "names": z["joint_names"].tolist(), "hand": str(z["hand"])}


def skeleton_lines(z, hands, k0, n):
    """Per frame: list of (polyline in source pixels, colour, is_hand)."""
    labels = z["bone_labels"].tolist()
    body = [(labels.index(a.format(s)), labels.index(b.format(s)), COLORS[s]) for a, b in BONES if "finger" not in b
            for s in (("L", "R") if "{}" in a + b else ("",))]
    j2d, valid = z["j2d"], z["valid"]
    if int(hands["frame_range"][0]) != int(z["frame_range"][0]) or len(hands["px"]) != len(valid):
        raise SystemExit("the hand file does not belong to this hmr.npz")
    out = []
    for t in range(k0, k0 + n):
        lines = [(j2d[t, [a, b]], c, False) for a, b, c in body] if valid[t] else []
        for i, s in enumerate("LR"):
            if hands["raw_weight"][t, i] > 0:
                lines += [(hands["px"][t, i][list(f)], COLORS[s], True) for f in FINGERS]
        out.append(lines)
    return out


def draw_lines(img, lines, offset, scale, body_width, hand_width):
    draw = ImageDraw.Draw(img)
    for pts, colour, is_hand in lines:
        q = [tuple(v) for v in (np.asarray(pts) - offset) * scale]
        width = hand_width if is_hand else body_width
        draw.line(q, fill=colour, width=width, joint="curve")
        r = width * (0.9 if is_hand else 1.0)
        for x, y in q:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 255, 255))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("hmr", type=Path)
    p.add_argument("--motion", nargs="+", action="append", required=True, metavar="STEM LABEL [FINGERS]")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--no-text", action="store_true", help="no labels or timecode")
    p.add_argument("--skeleton", type=Path, metavar="HANDS", help="draw the body skeleton and these hand landmarks")
    p.add_argument("--camera-pullback", type=float, default=1.1)
    args = p.parse_args()

    z = np.load(args.hmr, allow_pickle=False)
    labels = z["bone_labels"].tolist()
    if any(len(m) not in (2, 3) for m in args.motion):
        raise SystemExit("--motion takes STEM LABEL [FINGERS]")
    motions = [(Path(m[0]), m[1]) for m in args.motion]
    reports = [json.loads(s.with_suffix(".json").read_text()) for s, _ in motions]
    rows = [np.loadtxt(s.with_suffix(".csv"), delimiter=",", ndmin=2) for s, _ in motions]
    rep = reports[0]
    if any(r["video_frames"] != rep["video_frames"] or r["fps"] != rep["fps"] for r in reports):
        raise SystemExit("the motions cover different video frames")
    (f0, f1), fps, n = rep["video_frames"], rep["fps"], len(rows[0])
    fingers = [load_fingers(m[2]) if len(m) == 3 else None for m in args.motion]
    if any(f is not None and len(f["q"]) != n for f in fingers):
        raise SystemExit("finger motion and body motion have different lengths")
    k0 = f0 - int(z["frame_range"][0])

    w, h = probe(args.video)
    pw = round(w * HEIGHT / h) // 2 * 2
    cw = pw // 2
    k = HEIGHT / h
    lines = skeleton_lines(z, np.load(args.skeleton), k0, n) if args.skeleton else None
    j2d, depth_w = z["j2d"][k0:k0 + n].astype(float), z["joints"][k0:k0 + n, :, 2].astype(float)
    sides = []  # image-left hand of the performer's average pose first
    for s in ("R", "L"):
        a, b = labels.index(f"wrist.{s}"), labels.index(f"finger3-1.{s}")
        centre = gaussian_filter1d(0.4 * j2d[:, a] + 0.6 * j2d[:, b], 1.0, axis=0)
        size = float(np.median(z["K"][0, 0] * CLOSE_M / depth_w[:, a]))
        sides.append((s, centre * k, size * k))

    fovy = 2 * math.atan(h / 2 / float(z["K"][1, 1]))
    models = [build(f) for f in fingers]
    for model in models:
        model.vis.global_.offwidth = max(pw, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(HEIGHT, model.vis.global_.offheight)
        model.vis.global_.fovy = math.degrees(fovy)
        model.vis.map.znear = 0.01
    datas = [mujoco.MjData(model) for model in models]
    wf = rep["world_frame"]
    r_wc, origin, scale = np.array(wf["R_world_from_camera"]), np.array(wf["origin_camera"]), rep["targets"]["leg_scale"]
    axis = r_wc @ [0.0, 0.0, 1.0]
    body_cam, close_cam = mujoco.MjvCamera(), mujoco.MjvCamera()
    dist = scale * float(np.linalg.norm(origin))
    body_cam.lookat[:], body_cam.distance = scale * (r_wc @ -origin) + dist * axis, dist * args.camera_pullback
    close_cam.distance = CLOSE_M / 2 / math.tan(fovy / 2)
    for c in (body_cam, close_cam):
        c.azimuth, c.elevation = math.degrees(math.atan2(axis[1], axis[0])), math.degrees(math.asin(axis[2]))
    names = {"L": "left_palm", "R": "right_palm"}

    src = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(args.video), "-vf",
                            f"select='between(n\\,{f0}\\,{f1 - 1})',scale={pw}:{HEIGHT}", "-fps_mode", "passthrough",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    total_w, total_h = pw * (1 + len(motions)), HEIGHT + CLOSE
    style = f"fontfile={FONT}:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=5"
    vf = [f"drawtext={style}:x={i * pw + 10}:y=10:text='{t}'" for i, t in enumerate(["原视频 + 骨架" if args.skeleton else "原视频", *(m[1] for m in motions)])]
    vf.append(f"drawtext={style}:x=10:y={HEIGHT - 40}:text='%{{pts\\:hms}}'")
    if args.no_text:
        vf = []
    if args.speed != 1:
        vf += [f"setpts=PTS/{args.speed}", f"fps={fps:g}"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{total_w}x{total_h}", "-r", f"{fps:g}", "-i", "pipe:0", "-vf", ",".join(vf) or "null", "-c:v",
                            "libx264", "-crf", "19", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags",
                            "+faststart", str(args.out)], stdin=subprocess.PIPE)
    renderers = [(mujoco.Renderer(m, height=HEIGHT, width=pw), mujoco.Renderer(m, height=CLOSE, width=cw)) for m in models]
    try:
        for t in range(n):
            raw = src.stdout.read(pw * HEIGHT * 3)
            if len(raw) < pw * HEIGHT * 3:
                raise SystemExit(f"video ended at frame {t} of {n}")
            img = Image.frombytes("RGB", (pw, HEIGHT), raw)
            closes = []
            for _, centre, size in sides:
                half = np.array([size / 2, size / 2 * CLOSE / cw])
                close = img.transform((cw, CLOSE), Image.Transform.EXTENT, (*(centre[t] - half), *(centre[t] + half)),
                                      Image.Resampling.BICUBIC)
                if lines:
                    draw_lines(close, lines[t], (centre[t] - half) / k, k * cw / size, 4, 2)
                closes.append(np.asarray(close))
            if lines:
                draw_lines(img, lines[t], 0.0, k, 4, 1)
            columns = [np.vstack([np.asarray(img), np.hstack(closes)])]
            for model, data, (big, small), q, f in zip(models, datas, renderers, rows, fingers):
                robot_hands.set_pose(model, data, q[t], *(() if f is None else (f["q"][t], f["names"])))
                mujoco.mj_forward(model, data)
                big.update_scene(data, camera=body_cam)
                closes = []
                for s, _, _ in sides:
                    close_cam.lookat[:] = data.site(names[s]).xpos
                    small.update_scene(data, camera=close_cam)
                    closes.append(small.render())
                columns.append(np.vstack([big.render(), np.hstack(closes)]))
            frame = np.hstack(columns)
            frame[HEIGHT - 1:HEIGHT + 1] = 255
            frame[HEIGHT:, cw::cw] = 255
            for c in range(1, len(columns)):
                frame[:, c * pw - 1:c * pw + 1] = 255
            enc.stdin.write(frame.tobytes())
    finally:
        for pair in renderers:
            for renderer in pair:
                renderer.close()
    src.stdout.close()
    src.wait()
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg encode failed")
    print(f"{args.out}: {n} frames, {total_w}x{total_h}, speed {args.speed:g}")


if __name__ == "__main__":
    main()
