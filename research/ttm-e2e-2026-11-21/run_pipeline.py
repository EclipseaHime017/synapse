"""Text -> Qwen scripted speech -> adapter rollout -> G1 reference -> E3 tracking -> synchronized video."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import tempfile
import time

from runtime import DEFAULT_CONFIG, HERE, configuration, gpu, read, save, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text",help="Scripted dialogue, with optional line breaks between utterances")
    src.add_argument("--text-file",type=Path,help="UTF-8 dialogue; each nonempty line is teacher-forced as one utterance")
    p.add_argument("--adapter-checkpoint",type=Path,help="Adapter weights.pt; defaults to full v3, training seed 17")
    p.add_argument("--spline-checkpoint",type=Path,help="Track the B-spline adapter on the same speech clock")
    p.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    p.add_argument("--speech-seed",type=int,default=20261121)
    clock=p.add_mutually_exclusive_group()
    clock.add_argument("--speech-layout",type=Path,help="Place native Qwen utterances on a fixed sample-based pause schedule")
    clock.add_argument("--align-transcript",type=Path,help="Force-align freshly synthesized takes and preserve the source transcript pauses")
    p.add_argument("--alignment-runtime",type=Path,help="WhisperX packages, weights and NLTK data for native alignment")
    p.add_argument("--compare-unfiltered",action="store_true",
                   help="Track a second raw rollout on the identical soundtrack and render a three-panel comparison")
    smoothing=p.add_mutually_exclusive_group()
    smoothing.add_argument("--lowpass-hz",type=float,default=3.0,help="Per-plan -3 dB cutoff at 50 Hz. Defaults to 3. Use 0 to disable.")
    smoothing.add_argument("--no-smoothing",dest="lowpass_hz",action="store_const",const=0.0,
                           help="Commit the raw adapter forecast, including block boundaries")
    p.add_argument("--out",type=Path,help="New directory; default is runs/ and a unique timestamp")
    args=p.parse_args()
    if bool(args.align_transcript)!=bool(args.alignment_runtime):
        p.error("Supply --align-transcript and --alignment-runtime together")
    if not 0 <= args.lowpass_hz < 25:
        p.error("--lowpass-hz must be in [0,25)")
    if args.compare_unfiltered and not args.lowpass_hz:
        p.error("A paired comparison needs a positive cutoff for its filtered arm")
    text=args.text if args.text is not None else args.text_file.read_text(encoding="utf-8-sig")
    if not text.strip():
        p.error("Supply nonempty dialogue")
    layout_opts=["--speech-layout",args.speech_layout.resolve(strict=True)] if args.speech_layout else []
    cfg=configuration(args.config)
    config=args.config.absolute()
    weights=(args.adapter_checkpoint or cfg["adapter_checkpoint"]).absolute()
    if not weights.is_file():
        p.error(f"Missing adapter checkpoint: {weights}")
    out=(args.out or Path("runs")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")).absolute()
    if out.exists():
        p.error(f"Output already exists: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix="."+out.name+"-",dir=out.parent))
    total_start=time.perf_counter()
    stages={}
    env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="0",
             MUJOCO_GL="egl", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    try:
        (staging/"text.txt").write_bytes(text.encode("utf-8"))
        def stage(name,command):
            print(f"Starting {name}", flush=True)
            then=time.perf_counter()
            with (staging/(name+".log")).open("w",encoding="utf-8") as log:
                subprocess.run(command,env=env,cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
            stages[name]=time.perf_counter()-then
            save(staging/"stage-times.json",stages)
            print(f"Completed {name} in {stages[name]:.2f} s",flush=True)
        py=cfg["motion_python"]
        speech_dir=staging/"speech"
        stage("qwen_speech_and_hidden",[py,HERE/"speech_features.py","--config",config,"--input",staging/"text.txt",
              "--out",speech_dir,"--seed",str(args.speech_seed),*layout_opts])
        if args.align_transcript:
            stage("native_word_alignment_and_layout",[cfg["qwen_python"],HERE/"align_native_speech.py",
                  speech_dir,args.align_transcript.resolve(strict=True),args.alignment_runtime.resolve(strict=True)])
        speech=read(speech_dir/"timeline.json")
        video_args=[py,HERE/"render_comparison.py","--config",config,"--speech-dir",speech_dir]
        if args.compare_unfiltered or args.align_transcript:
            video_args.append("--follow")

        def run_arm(folder, hz, prefix, checkpoint=weights):
            prior=set(stages)
            stage(prefix+"adapter_chunked_rollout",[py,HERE/"predict_motion.py","--features",speech_dir/"features.npz",
                  "--checkpoint",checkpoint,"--out",folder,"--lowpass-hz",str(hz)])
            stage(prefix+"g1_export_fk",[py,"-m","adapter.export_reference",folder/"prediction.npz",folder/"reference.npz",
                  "--xml",cfg["xml"]])
            stage(prefix+"e3_tracking_and_scoring",[py,HERE/"evaluate_e3.py","--config",config,"--motion",folder/"reference.npz",
                  "--out",folder/"e3"])
            evaluation=read(folder/"e3/metrics.json")
            quality=None
            if evaluation["status"]=="tracked":
                stage(prefix+"motion_quality",[py,HERE/"motion_quality.py",folder/"e3","--out",folder/"motion-quality.json"])
                quality=read(folder/"motion-quality.json")
            render_gpu=gpu()
            stage(prefix+"video_render_and_mux",[*video_args,"--run",folder])
            adapter,video=read(folder/"adapter.json"),read(folder/"video.json")
            if not (speech["frames"]==adapter["frames"]==evaluation["source_frames"]==video["frames"]):
                raise ValueError("Speech, motion, simulation source clock and video lengths differ")
            metrics=dict(status="complete", input_text_sha256=sha(staging/"text.txt"),speech_seed=args.speech_seed,
                utterances=len(speech["utterances"]),thinker_reply_shape=[speech["text_tokens"],2048],
                talker_hidden_shape=[speech["frames"],896],audio_samples=speech["samples"],duration_s=speech["seconds"],
                audio_rate=24000,features_sha256=speech["features_sha256"],adapter=adapter,tracker=evaluation,
                motion_quality=quality,video=video,render_gpu_before=render_gpu,
                stage_elapsed_s={k:v for k,v in stages.items() if k not in prior})
            save(folder/"metrics.json",metrics)
            return metrics

        metrics=run_arm(staging,args.lowpass_hz,"")
        if args.compare_unfiltered:
            raw=staging/"unfiltered"
            raw.mkdir()
            other=run_arm(raw,0,"unfiltered_")
            if (other["adapter"]["checkpoint_sha256"]!=metrics["adapter"]["checkpoint_sha256"]
                    or other["video"]["audio_source_sha256"]!=metrics["video"]["audio_source_sha256"]
                    or other["features_sha256"]!=metrics["features_sha256"]):
                raise ValueError("The two arms must share the checkpoint, soundtrack and hidden features")
            stage("three_panel_render_and_mux",[*video_args,"--run",staging,"--extra-reference",raw/"reference.npz"])
            metrics["unfiltered_metrics"]="unfiltered/metrics.json"
            metrics["three_panel_video"]=read(staging/"video-3panel.json")
        if args.spline_checkpoint:
            spline=staging/"spline"
            spline.mkdir()
            spline_metrics=run_arm(spline,0,"spline_",args.spline_checkpoint.resolve(strict=True))
            if spline_metrics["adapter"]["model_config"].get("control_stride",1)==1:
                raise ValueError("Expected a B-spline checkpoint")
            stage("spline_verify_soundtrack_and_motion",[py,HERE/"verify_run.py",spline])
            metrics["spline_metrics"]="spline/metrics.json"
        metrics["stage_elapsed_s"]=stages
        metrics["elapsed_total_s"]=time.perf_counter()-total_start
        save(staging/"metrics.json",metrics)
        if args.compare_unfiltered or args.align_transcript:
            stage("verify_soundtrack_and_motion",[py,HERE/"verify_run.py",staging])
        if args.compare_unfiltered:
            stage("unfiltered_verify_soundtrack_and_motion",[py,HERE/"verify_run.py",raw])
        metrics["elapsed_total_s"]=time.perf_counter()-total_start
        save(staging/"metrics.json",metrics)
        staging.rename(out)
    except BaseException as error:
        save(staging/"failed.json",dict(error=str(error),completed_stages=stages))
        print(f"Run interrupted. Logs and partial results are in {staging}",flush=True)
        raise
    print(out/"comparison.mp4",flush=True)
    print(out/"metrics.json",flush=True)


if __name__=="__main__":
    main()
