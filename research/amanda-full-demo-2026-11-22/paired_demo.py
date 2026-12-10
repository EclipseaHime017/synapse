"""Roll out the three Amanda adapters on the published v3 clock and evaluate E3."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
import wave

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1] / "ttm-e2e-2026-11-21"
sys.path.insert(0, str(TOOLS))
from adapter.model import MotionAdapter
from adapter.rollout import rollout
from runtime import configuration, read, save, sha
from verify_run import audio_match, pcm

def prediction(inputs, out, name, weights, hz):
    ckpt = torch.load(weights, weights_only=True, map_location="cpu")
    model = MotionAdapter(**ckpt["config"]).eval()
    model.load_state_dict(ckpt["model"])
    with np.load(inputs/"clip.npz", allow_pickle=False) as clip:
        t = torch.from_numpy(clip["talker_hidden"])
        flags = torch.from_numpy(clip["is_speaking"])
        p = torch.from_numpy(clip["motion"][:10])
        opts = dict(talker_history=t[6:10], history_speaking=flags[6:10]) if model.talker_filter!="none" else {}
        with torch.inference_mode():
            y = rollout(model,torch.from_numpy(clip["thinker_reply"]),t[10:],p,
                        is_speaking=flags[10:],chunk=50,commit=15,lowpass_hz=hz,blend_frames=5,**opts)
        motion = torch.cat((p,y)).numpy()
        assert motion.shape==(3031,39) and np.isfinite(motion).all()
        meta = dict(checkpoint_sha256=sha(weights), model_config=ckpt["config"],
                    training_seed=ckpt["training_seed"], frames=len(motion), lowpass_hz=hz,
                    blend_frames=5 if hz else 0, prefix_frames=10, prefix="measured", prefix_emitted=True)
        if name in ("a","c"):
            published = inputs/f"{name}-published.npz"
            with np.load(published,allow_pickle=False) as archive:
                for key in ("joint_names","initial_root_position","initial_root_quat_wxyz"):
                    np.testing.assert_array_equal(archive[key],clip[key])
                np.testing.assert_array_equal(archive["motion"][:10],p.numpy())
                meta["max_difference_recomputed_vs_published"] = float(np.max(np.abs(motion-archive["motion"])))
                motion = archive["motion"]
            meta["published_prediction_sha256"] = sha(published)
        fields = {k:clip[k] for k in ("joint_names","initial_root_position","initial_root_quat_wxyz","fps","source_time_s")}
        np.savez_compressed(out/"prediction.npz",motion=motion,**fields)
    save(out/"adapter.json",meta)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","out","config","full","combined"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--phase",choices=("track","render"),required=True)
    args=p.parse_args()
    inputs,out=args.inputs.resolve(),args.out.resolve()
    cfg=configuration(args.config)
    torch.set_num_threads(2)
    for name,weights,hz in (("a",args.full,0),("b",args.full,3),("c",args.combined,0)):
        arm=out/name
        arm.mkdir(parents=True,exist_ok=True)
        times=read(arm/"times.json") if (arm/"times.json").exists() else {}
        def stage(key,fn):
            start=time.perf_counter()
            fn()
            times[key]=time.perf_counter()-start
            save(arm/"times.json",times)
        def call(*cmd):
            subprocess.run([str(c) for c in cmd],cwd=TOOLS,check=True)
        py=cfg["sim_python"]
        config=args.config.resolve()
        if args.phase=="track":
            stage("adapter",lambda:prediction(inputs,arm,name,weights,hz))
            stage("export",lambda:call(py,"-m","adapter.export_reference",arm/"prediction.npz",arm/"reference.npz","--xml",cfg["xml"]))
            stage("tracking_and_scoring",lambda:call(py,"evaluate_e3.py","--config",config,"--motion",arm/"reference.npz","--out",arm/"e3"))
            stage("motion_quality",lambda:call(py,"motion_quality.py",arm/"e3","--out",arm/"motion-quality.json"))
        else:
            stage("render_and_mux",lambda:call(py,"render_comparison.py","--config",config,"--run",arm,"--speech-dir",inputs,"--follow"))
            corr=audio_match(arm/"comparison.mp4",pcm(inputs/"speech.wav"))
            video=read(arm/"video.json")
            ev=read(arm/"e3/metrics.json")
            assert video["frames"]==3031 and video["actual_panel_frames"]==ev["scored_frames"] and video["actual_panel_first_frame"]==100
            save(arm/"verification.json",dict(audio_correlation=corr,video_sha256=sha(arm/"comparison.mp4"),
                 audio_source_sha256=sha(inputs/"speech.wav"),scored_frames=ev["scored_frames"]))
        print(name,args.phase,times,flush=True)

if __name__=="__main__":
    main()
