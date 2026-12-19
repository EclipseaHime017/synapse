"""Comparison video: source video, reference motion and simulated policies side by side, on the motion's own clock.

  envs/sim/bin/python -m eval.render --job job.json        (./train.sh play writes the job)

job.json: {"out": "x.mp4", "fps": 50, "speed": 1, "start_s": 0, "end_s": 17.6, "camera_report": "versions/x.json" or null,
           "columns": [{"video": "reze.mp4", "label": "..."}, {"motion": "ready.npz", "frame": 175, "offset_s": 0}, ...]}
frame and offset_s say which frame of a 50 Hz motion or rollout is at which time of the motion's clock. With
camera_report (a retarget_g1 report) the G1 is seen from the source video's camera, otherwise from a fixed camera in
front that covers the whole path. "labels": true writes each column's label and the time; the default is no text.
A rollout that ended early (a fall) leaves its column grey from there on.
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

from robot import g1_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
HEIGHT, WIDTH, RATE = 780, 640, 50
PULLBACK = 1.1  # move the source camera back a little: the robot is framed less tightly


class Track:
    """A 50 Hz motion or rollout NPZ as G1 poses."""

    def __init__(self, column):
        with np.load(column["motion"], allow_pickle=False) as z:
            self.names = z["body_names"].tolist()
            if "joint_names" in z.files and z["joint_names"].tolist() != list(g1_model.G1_JOINT_NAMES):
                raise SystemExit(f"{column['motion']}: joint order differs from the G1 model")
            root = self.names.index("pelvis")
            self.bodies, self.q = z["body_pos_w"], z["joint_pos"]
            self.pos, self.quat = z["body_pos_w"][:, root], z["body_quat_w"][:, root]
        self.frame, self.offset = int(column["frame"]), float(column["offset_s"])

    def index(self, clock):
        return self.frame + round((clock - self.offset) * RATE)


def source_camera(report_path, model):
    report = json.loads(Path(report_path).read_text())
    with np.load(ROOT / report["source"], allow_pickle=False) as hmr:
        k, (w, h) = hmr["K"].astype(float), hmr["image_size"].tolist()
    model.vis.global_.fovy = math.degrees(2 * math.atan(h / 2 / k[1, 1]))
    wf, scale = report["world_frame"], report["targets"]["leg_scale"]
    r_wc, origin = np.array(wf["R_world_from_camera"]), np.array(wf["origin_camera"])
    axis, depth = r_wc @ [0.0, 0.0, 1.0], scale * float(np.linalg.norm(origin))
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance = scale * (r_wc @ -origin) + depth * axis, depth * PULLBACK
    cam.azimuth, cam.elevation = math.degrees(math.atan2(axis[1], axis[0])), math.degrees(math.asin(axis[2]))
    return cam, round(HEIGHT * w / h) // 2 * 2


def fixed_camera(tracks, model):
    path = np.concatenate([t.pos for t in tracks])
    lo, hi = path.min(0), path.max(0)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [*(0.5 * (lo[:2] + hi[:2])), 0.72]
    cam.elevation = -10
    first = tracks[0]
    cam.azimuth = float(np.degrees(g1_model.yaw_xyzw(first.quat[max(first.frame, 0), [1, 2, 3, 0]]))) + 180
    half = math.radians(model.vis.global_.fovy / 2)
    cam.distance = max(2.8, 1.13 * (np.linalg.norm(hi[:2] - lo[:2]) + 1.55) / (2 * math.tan(half) * min(WIDTH / HEIGHT, 1.0)))
    return cam, WIDTH


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", type=Path, required=True)
    job = json.loads(p.parse_args().job.read_text())
    columns, fps = job["columns"], float(job["fps"])
    tracks = {i: Track(c) for i, c in enumerate(columns) if "motion" in c}

    model = g1_model.load_g1(floor=True)
    data = mujoco.MjData(model)
    for i in range(model.ngeom):  # grey rubber hands: visible on the black background
        if model.geom_dataid[i] >= 0 and "rubber_hand" in model.mesh(model.geom_dataid[i]).name:
            model.geom_matid[i], model.geom_rgba[i] = -1, (0.5, 0.5, 0.5, 1.0)
    cam, width = source_camera(job["camera_report"], model) if job.get("camera_report") else fixed_camera(list(tracks.values()), model)
    model.vis.global_.offwidth, model.vis.global_.offheight = max(width, 640), max(HEIGHT, 480)
    ids = {i: [model.body(b).id for b in track.names] for i, track in tracks.items()}
    adr = np.array([model.joint(j).qposadr[0] for j in g1_model.G1_JOINT_NAMES])

    n = round((job["end_s"] - job["start_s"]) * fps)
    videos = {}
    for i, c in enumerate(columns):
        if "video" in c:
            lead = max(-job["start_s"], 0.0)  # the stance before the dance has no source video
            videos[i] = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{max(job['start_s'], 0.0):.4f}", "-i", c["video"], "-vf", f"scale={width}:{HEIGHT}",
                                          "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE), round(lead * fps)
    filters = [f"drawbox=x={k * width - 1}:y=0:w=2:h=ih:color=white@0.8:t=fill" for k in range(1, len(columns))]
    if job.get("labels"):
        style = f"fontfile={FONT}:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=5"
        filters += [f"drawtext={style}:x={i * width + 10}:y=10:text='{c['label']}'" for i, c in enumerate(columns)]
        filters.append(f"drawtext={style}:x=10:y=h-40:text='%{{pts\\:hms}}'")
    speed = float(job.get("speed", 1.0))
    if speed != 1:
        filters += [f"setpts=PTS/{speed}", f"fps={fps:g}"]
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.mp4")
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width * len(columns)}x{HEIGHT}", "-r", f"{fps:g}",
                            "-i", "pipe:0", "-vf", ",".join(filters) or "null", "-c:v", "libx264", "-crf", "19", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(partial)], stdin=subprocess.PIPE)
    blank, fk_error = np.full((HEIGHT, width, 3), 36, np.uint8), 0.0
    with mujoco.Renderer(model, HEIGHT, width) as renderer:
        for t in range(n):
            row = []
            for i in range(len(columns)):
                if i in videos:
                    proc, lead = videos[i]
                    raw = proc.stdout.read(width * HEIGHT * 3) if t >= lead else b""
                    row.append(np.frombuffer(raw, np.uint8).reshape(HEIGHT, width, 3) if len(raw) == width * HEIGHT * 3 else blank)
                    continue
                track = tracks[i]
                k = track.index(job["start_s"] + t / fps)
                if not 0 <= k < len(track.q):
                    row.append(blank)
                    continue
                data.qpos[:] = 0
                data.qpos[:3], data.qpos[3:7], data.qpos[adr] = track.pos[k], track.quat[k], track.q[k]
                mujoco.mj_forward(model, data)
                fk_error = max(fk_error, float(np.linalg.norm(data.xpos[ids[i]] - track.bodies[k], axis=1).max()))
                renderer.update_scene(data, camera=cam)
                row.append(renderer.render())
            enc.stdin.write(np.hstack(row).tobytes())
    for proc, _ in videos.values():  # the video may be longer than the window shown
        proc.kill()
        proc.wait()
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    if fk_error > 5e-4:  # the panels must show the recorded poses
        raise SystemExit(f"rendered kinematics differ from the recorded body positions by {fk_error:.1e} m")
    partial.replace(out)
    print(f"{out}: {n} frames, {width * len(columns)}x{HEIGHT}")


if __name__ == "__main__":
    main()
