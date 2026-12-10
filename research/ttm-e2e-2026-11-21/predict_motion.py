"""Roll the specified adapter from its ten-frame G1 seed, without target video or motion."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from adapter.model import MotionAdapter
from adapter.motion import FIELD_WIDTHS, FPS, G1_JOINT_NAMES, MotionFields, PREFIX_FRAMES, world_to_motion
from adapter.real_data import quaternion_matrix
from adapter.rollout import DEFAULT_CHUNK, DEFAULT_COMMIT, rollout
from runtime import HERE, read, save, sha


@torch.inference_mode()
def predict(features, checkpoint, out, lowpass_hz=3.0):
    torch.set_num_threads(2)
    start=time.perf_counter()
    ckpt=torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ckpt.get("fps",50)!=FPS:
        raise ValueError("Adapter frame rate differs from the native 50 Hz clock")
    model=MotionAdapter(**ckpt["config"]).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    key=read(HERE/"assets/g1-default-state.json")
    joints=torch.tensor([key["joint_pos_by_name"][name] for name in G1_JOINT_NAMES],dtype=torch.float32)
    p=torch.tensor(key["root_position"],dtype=torch.float32)
    q=torch.tensor(key["root_quat_wxyz"],dtype=torch.float32)
    prefix=world_to_motion(joints.repeat(PREFIX_FRAMES,1),p.repeat(PREFIX_FRAMES,1),quaternion_matrix(q).repeat(PREFIX_FRAMES,1,1))
    with np.load(features,allow_pickle=False) as z:
        text=torch.from_numpy(z["thinker_reply"])
        timing=torch.from_numpy(z["talker_hidden"])
        flag=torch.from_numpy(z["is_speaking"])
    loaded=time.perf_counter()
    motion=rollout(model,text,timing,prefix,chunk=DEFAULT_CHUNK,commit=DEFAULT_COMMIT,is_speaking=flag,
                   lowpass_hz=lowpass_hz,blend_frames=5)
    end=time.perf_counter()
    if motion.shape!=(len(timing),39) or not torch.isfinite(motion).all():
        raise ValueError("Invalid adapter output")
    np.savez_compressed(out/"prediction.npz",motion=motion.numpy(),fps=FPS,joint_names=G1_JOINT_NAMES,
                        field_widths=FIELD_WIDTHS,field_names=MotionFields._fields,
                        initial_root_position=p.numpy(),initial_root_quat_wxyz=q.numpy())
    meta=dict(steps=ckpt.get("steps"),training_seed=ckpt.get("training_seed"),input_version=ckpt.get("input_version"),
              training_recording=ckpt.get("recording"),loss_weights=ckpt.get("loss_weights"),
              model_config=ckpt["config"],checkpoint_sha256=sha(checkpoint),prefix_frames=PREFIX_FRAMES,
              prefix=key["pose"],prefix_emitted=False,chunk=DEFAULT_CHUNK,commit=DEFAULT_COMMIT,
              lowpass_hz=lowpass_hz,blend_frames=5 if lowpass_hz else 0,
              filter_method="per-plan fourth-order zero-phase Butterworth" if lowpass_hz else "bypass",
              chunks=(len(timing)+DEFAULT_COMMIT-1)//DEFAULT_COMMIT,frames=len(timing),device="cpu",
              load_and_seed_s=loaded-start,forward_rollout_s=end-loaded)
    save(out/"adapter.json",meta)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("features","checkpoint","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--lowpass-hz",type=float,default=3.0,help="Final -3 dB cutoff at 50 Hz. Use 0 to bypass filtering and blending.")
    a=p.parse_args()
    predict(a.features,a.checkpoint,a.out,a.lowpass_hz)
