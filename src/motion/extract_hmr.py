"""Video -> per-frame 3D human pose (Multi-HMR 2 + Anny body model), main performer only.

Runs in envs/hmr. No registration-walled assets: the Anny body model is Apache-2.0 (MakeHuman CC0 assets,
downloaded on first use into $ANNY_CACHE_DIR) and the Multi-HMR 2 checkpoint is a plain download from NAVER
(non-commercial licence, see the README).

Two passes over the frames:
  1. encoder only: the network predicts a field of view per frame; take the median focal length,
  2. encoder + decoder with that focal fixed, so depth (which the decoder derives from the focal) does not
     jitter with per-frame FOV noise. A static camera is assumed.
Persons are linked over time with Multi-HMR 2's FeatPelvisTracker; the main performer is the track with the
highest summed confidence.

Output NPZ (camera frame: OpenCV, x right, y down, z forward, metres):
  bone_rot (T,J,3,3)       posed global bone rotations       rest_rot (T,J,3,3) rest-pose bone rotations
  joints (T,J,3)           bone heads                        j2d (T,J,2) bone heads in source-video pixels
  rest_joints (T,J,3)      bone heads in the rest pose (Anny model frame: z up, x = person's left, facing -y)
  valid (T,)               main performer detected           conf (T,), shape (T,S)
  bone_labels, bone_parents, K (3,3) in source-video pixels, fps, image_size (w,h), frame_range, focal_px (T,)

Example:
  envs/hmr/bin/python -m motion.extract_hmr resources/reze/source/reze.mp4 --out resources/reze/work/hmr.npz
"""

import argparse
import json
import os
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("ANNY_CACHE_DIR", str(ROOT / "cache/anny"))
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / "cache/warp"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache/torch"))  # DINOv3 backbone code via torch.hub (no weights)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import torch  # noqa: E402
from multihmr2.api import InferenceSession  # noqa: E402
from multihmr2.tracker import FeatPelvisTracker  # noqa: E402

DEFAULT_CKPT = ROOT / "models/multihmr2/multihmr2.pt"


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "json", str(video)],
                         check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den)


def read_frames(video, w, h, start, end):
    """Decode frames [start, end) as RGB uint8 arrays (frame indices of the source stream)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select='between(n\\,{start}\\,{end - 1})'",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8)
    n = frames.size // (w * h * 3)
    return frames[: n * w * h * 3].reshape(n, h, w, 3)


def network_geometry(w, h, size, patch):
    """Scale and padding applied by ImagePreproc (longest side -> size, centre pad to a multiple of patch)."""
    scale = size / max(w, h)
    rw, rh = round(w * scale), round(h * scale)
    pw, ph = int(np.ceil(rw / patch)) * patch, int(np.ceil(rh / patch)) * patch
    return scale, ((pw - rw) // 2, (ph - rh) // 2), (rw, rh)


def batches(n, bs):
    for i in range(0, n, bs):
        yield slice(i, min(i + bs, n))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--start-s", type=float, default=0.0)
    p.add_argument("--end-s", type=float, default=None)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--conf", type=float, default=0.4, help="person detection threshold")
    p.add_argument("--focal-px", type=float, default=None,
                   help="known focal length in source-video pixels (skips FOV estimation)")
    args = p.parse_args()
    if not args.ckpt.is_file():
        p.error(f"checkpoint missing: {args.ckpt} (download {CHECKPOINT_HINT})")

    w, h, fps = probe(args.video)
    start = round(args.start_s * fps)
    frames = read_frames(args.video, w, h, start, 10**9 if args.end_s is None else round(args.end_s * fps))
    n = len(frames)
    print(f"{args.video.name}: {w}x{h} @ {fps:g} fps, frames {start}..{start + n - 1}")

    t0 = time.time()
    session = InferenceSession(args.ckpt)
    model, dev = session.model, session.device
    size, patch = session.img_size, session.patch_size
    scale, (pad_x, pad_y), _ = network_geometry(w, h, size, patch)
    pre = session.preprocessor
    print(f"model loaded in {time.time() - t0:.1f} s on {dev}; network input scale {scale:.4f}, pad ({pad_x},{pad_y})")

    def encode(sl):
        x = torch.stack([pre(f) for f in frames[sl]]).to(dev)
        return x, model.encoder(x)

    amp = dict(device_type="cuda", enabled=session.use_cuda)
    with torch.inference_mode(), torch.amp.autocast(**amp):
        if args.focal_px is None:
            focal_net = np.concatenate([encode(sl)[1].K[:, 0, 0].float().cpu().numpy() for sl in batches(n, args.batch)])
            f_fixed = float(np.median(focal_net))
            print(f"pass 1: focal {f_fixed:.1f} px (network), per-frame spread "
                  f"{np.percentile(focal_net, 5):.1f}..{np.percentile(focal_net, 95):.1f}")
        else:
            f_fixed, focal_net = args.focal_px * scale, np.full(n, np.nan)

        preds = []
        for sl in batches(n, args.batch):
            x, z = encode(sl)
            K = z.K.clone()
            K[:, 0, 0] = K[:, 1, 1] = f_fixed
            z.K = K
            out = model.full_body_decoder(z, K=K, conf_thresh=args.conf, dist_thresh_nms=0.25, lowres=False)
            preds += [o.to("cpu") for o in out]
            cx, cy = float(K[0, 0, 2]), float(K[0, 1, 2])
    print(f"pass 2 done: {n} frames in {time.time() - t0:.1f} s total")

    tracker = FeatPelvisTracker()
    tracker.reset()
    for t, pr in enumerate(preds):
        ps = pr.persons
        if ps.num_person == 0:
            ps.track_id = torch.empty((0,), dtype=torch.long)
            continue
        ijn = torch.cat([ps.j2d[:, 0] / size, torch.log(1 / ps.transl_pelvis[:, 2:3].clamp_min(1e-5))], -1)
        ps.track_id = tracker.track_next_frame(t, ps.trackfeat.float(), ps.transl_pelvis.float(),
                                               ijn.float(), ps.bone_poses[:, 0, :3, :3].float())

    score = {}
    for pr in preds:
        for tid, c in zip(pr.persons.track_id.tolist(), pr.persons.conf[:, 0].tolist()):
            score[tid] = score.get(tid, 0.0) + c
    if not score:
        raise SystemExit("no person detected")
    main_id = max(score, key=score.get)
    print("tracks (id: summed confidence): " + ", ".join(f"{k}: {v:.1f}" for k, v in sorted(score.items())))

    bm = session.body_model_world
    nj = len(bm.bone_labels)
    out = {k: np.zeros(s, np.float32) for k, s in (
        ("bone_rot", (n, nj, 3, 3)), ("rest_rot", (n, nj, 3, 3)), ("joints", (n, nj, 3)), ("rest_joints", (n, nj, 3)),
        ("j2d", (n, nj, 2)), ("conf", (n,)))}
    out["valid"] = np.zeros(n, bool)
    shapes = []
    for t, pr in enumerate(preds):
        ids = pr.persons.track_id.tolist()
        if main_id not in ids:
            shapes.append(None)
            continue
        i = ids.index(main_id)
        ps = pr.persons
        out["valid"][t] = True
        out["bone_rot"][t] = ps.bone_poses[i, :, :3, :3].float().numpy()
        out["rest_rot"][t] = ps.rest_bone_poses[i, :, :3, :3].float().numpy()
        out["joints"][t] = ps.j3d[i].float().numpy()
        out["rest_joints"][t] = ps.rest_bone_poses[i, :, :3, 3].float().numpy()
        out["j2d"][t] = (ps.j2d[i].float().numpy() - [pad_x, pad_y]) / scale
        out["conf"][t] = float(ps.conf[i, 0])
        shapes.append(ps.shape[i].float().numpy())
    good = [s for s in shapes if s is not None]
    out["shape"] = np.stack([s if s is not None else np.mean(good, 0) for s in shapes]).astype(np.float32)

    f_src = f_fixed / scale
    out.update(
        bone_labels=np.array(bm.bone_labels), bone_parents=np.asarray(bm.bone_parents, np.int64),
        K=np.array([[f_src, 0, (cx - pad_x) / scale], [0, f_src, (cy - pad_y) / scale], [0, 0, 1]], np.float32),
        focal_px=(focal_net / scale).astype(np.float32), fps=np.float32(fps),
        image_size=np.array([w, h]), frame_range=np.array([start, start + n]),
        source=np.array(args.video.name), main_track=np.int64(main_id))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    v = out["valid"]
    print(f"{args.out}: main track {main_id} in {v.sum()}/{n} frames, "
          f"conf median {np.median(out['conf'][v]):.2f}, pelvis depth "
          f"{np.median(out['joints'][v, 0, 2]):.2f} m, focal {f_src:.0f} px")


CHECKPOINT_HINT = "https://download.europe.naverlabs.com/ComputerVision/MultiHMR/multihmr2.pt"

if __name__ == "__main__":
    main()
