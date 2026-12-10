"""Train three Amanda v3 seeds on one CUDA device, with fixed split-wide monitoring."""

import argparse
from dataclasses import fields, replace
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import time

import torch

from .data import MotionBatch
from .motion import FPS, PREFIX_FRAMES, VELOCITY_WEIGHT, motion_loss
from .pair_recording import read_json, save_json
from .paired_experiment import CONFIGS, TRAIN_SEEDS, full_recording_versions, load_versions, make_model, random_batch
from .train import train_step
from .temporal import ARCHITECTURES


EXPERIMENT = "adapter/experiment-convergence-v3"
SMOOTH_STUDY = "adapter/experiment-baselines-smooth-v3"
ALL_SENTENCES = "adapter/amanda-all15-v3-2026-11-22"
SMOOTH_WEIGHTS = {"velocity_weight":4*VELOCITY_WEIGHT, "acceleration_weight":4/FPS**4}
INTERVAL = 250
# The late rates apply if the three seeds still show training drift at 50k or 70k.
RATES = ((0,.002), (4000,.0007), (8000,.0002), (50000,.00006), (70000,.00002))
MEDIAN_POINTS = 4
TOLERANCES = {"loss":.03, "joint_rmse":.02}


def split_bounds(v, split):
    if split == "train":
        return PREFIX_FRAMES, v.split, v.clip.thinker_reply[:v.token_split]
    return v.split, v.clip.frames, v.clip.thinker_reply[v.token_split:]


def fixed_windows(versions, split, size=150, *, talker_context=False):
    """Tile every scored frame exactly once. Every window starts from measured past motion."""
    batches = []
    for v in versions:
        start, stop, memory = split_bounds(v, split)
        groups = {}
        for i in range(start,stop,size):
            w = v.clip.window(i,min(size,stop-i),talker_context=talker_context)
            groups.setdefault(len(w.target), []).append(w)
        for length, windows in groups.items():
            for i in range(0,len(windows),8):
                ws = windows[i:i+8]
                def stack(key):
                    return torch.stack([getattr(w,key) for w in ws])
                batches.append(MotionBatch(memory.expand(len(ws),-1,-1), stack("talker_hidden"),
                                           stack("action_prefix"),stack("target"),is_speaking=stack("is_speaking"),
                                           talker_history=stack("talker_history") if talker_context else None,
                                           history_speaking=stack("history_speaking") if talker_context else None))
    return batches


@torch.inference_mode()
def monitor(model, batches, loss_weights=None):
    model.eval()
    frames = 0
    total = next(model.parameters()).new_zeros(3,dtype=torch.float64)
    for batch in batches:
        context = (dict(talker_history=batch.talker_history, history_speaking=batch.history_speaking)
                   if batch.talker_history is not None else {})
        predicted = model(batch.thinker_reply,batch.talker_hidden,batch.action_prefix,is_speaking=batch.is_speaking,**context)
        loss = motion_loss(predicted,batch.target,batch.action_prefix,**(loss_weights or {}))
        comparable = loss.joints + loss.root + VELOCITY_WEIGHT*loss.velocity
        count = batch.target.shape[0]*batch.target.shape[1]
        total += torch.stack((loss.total,loss.joints,comparable)).double()*count
        frames += count
    value, mse, common_loss = (total/frames).tolist()
    result = dict(loss=value,joint_rmse=math.sqrt(mse),frames=frames)
    if loss_weights:
        result["original_objective"] = common_loss
    return result


def plateau(history):
    """Compare three disjoint groups at a constant low learning rate, without mixing stages."""
    stage_start,rate = next((i,lr) for i,lr in reversed(RATES) if i < history[-1]["step"] or i == 0)
    if rate > .0002:
        return False, {}
    stage = [p for p in history if p["step"] > stage_start]
    if len(stage) < 3*MEDIAN_POINTS:
        return False, {}
    detail = {}
    for key, tolerance in TOLERANCES.items():
        values = [p["train"][key] for p in stage[-3*MEDIAN_POINTS:]]
        medians = [median(values[i:i+MEDIAN_POINTS]) for i in range(0,len(values),MEDIAN_POINTS)]
        change = [abs(b-a)/max(a,1e-12) for a,b in zip(medians,medians[1:])]
        detail[key] = dict(medians=medians,relative_changes=change,threshold=tolerance)
    return all(max(s["relative_changes"]) <= s["threshold"] for s in detail.values()), detail


def gpu_snapshot():
    def query(opt):
        return subprocess.check_output(["nvidia-smi",opt,"--format=csv,noheader,nounits"],text=True).strip()
    gpu = query("--query-gpu=name,memory.total,memory.free,utilization.gpu")
    gpu_name, total, free, use = (part.strip() for part in gpu.splitlines()[0].split(","))
    return dict(name=gpu_name,total_mib=int(total),free_mib=int(free),utilization_pct=int(use),
                processes=query("--query-compute-apps=pid,process_name,used_memory"),unix_time=time.time())


def move_versions(versions, device):
    for v in versions:
        values = {f.name:getattr(v.clip,f.name).to(device) for f in fields(v.clip) if getattr(v.clip,f.name) is not None}
        v.clip = replace(v.clip,**values)


def save_weights(folder, config, step, models, loss_weights=None, model_options=None, recording=None):
    sem,timing = CONFIGS[config]
    for seed,model in models.items():
        path = folder/f"train-{seed}"
        path.mkdir(exist_ok=True)
        temp = path/"weights.tmp"
        torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                        config=dict(use_semantic=sem,use_timing=timing,**(model_options or {})),steps=step,training_seed=seed,
                        input_version="v3",fps=50,loss_weights=loss_weights or {},
                        **({"recording":recording} if recording else {})),temp)
        temp.replace(path/"weights.pt")


def run(root, config, max_minutes, smoothing=False, all_sentences=False, architecture="full", device="cuda",
        output_dir=None, heading_weight=0., displacement_weight=0.):
    if smoothing and config != "full":
        raise ValueError("smoothness retraining uses the full model")
    if all_sentences and (smoothing or config != "full"):
        raise ValueError("Amanda demo uses both inputs and the original converged objective")
    if not all_sentences and (architecture != "full" or device != "cuda"):
        raise ValueError("architecture and device selection apply to the full-recording study")
    weights = SMOOTH_WEIGHTS if smoothing else {}
    if heading_weight or displacement_weight:
        if not all_sentences or output_dir is None or min(heading_weight,displacement_weight) < 0:
            raise ValueError("window trajectory supervision needs nonnegative weights and a separate all-sentence run directory")
        weights = dict(heading_weight=heading_weight, displacement_weight=displacement_weight)
    folder = root/SMOOTH_STUDY/"smooth-full" if smoothing else root/EXPERIMENT/config
    if all_sentences:
        folder = root/ALL_SENTENCES/architecture
    if output_dir is not None:
        folder = Path(output_dir)
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"training.json"
    resume_file = folder/"resume.pt"
    if path.exists() and read_json(path).get("status") == "complete":
        completed = read_json(path)
        if (completed.get("architecture","full") != architecture or completed.get("loss_weights",{}) != weights
                or completed.get("all_sentences",False) != all_sentences or completed.get("config") != config):
            raise ValueError("completed run differs from the requested configuration")
        print("Completed run already present",flush=True)
        return
    fixed_steps = None
    schedule = RATES
    if config != "full" or smoothing or all_sentences:
        full = read_json(root/EXPERIMENT/"full/training.json")
        if full["stop_reason"] != "training_plateau":
            raise ValueError("matched ablation requires a completed full-model plateau")
        fixed_steps = full["steps"]
        schedule = full["lr_schedule"]
    preflight = None
    if device == "cuda":
        preflight = gpu_snapshot()
        while preflight["free_mib"] < 1800:
            print("Waiting for GPU memory", preflight, flush=True)
            time.sleep(20)
            preflight = gpu_snapshot()
        if "4090" not in preflight["name"] or not torch.cuda.is_available():
            raise RuntimeError(f"expected CUDA on the shared 4090: {preflight}")
        print("GPU immediately before training",preflight,flush=True)
        torch.cuda.set_per_process_memory_fraction(.12)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    versions = full_recording_versions(root) if all_sentences else load_versions(root,"v3")
    move_versions(versions, device)
    memory = torch.stack([v.clip.thinker_reply[:v.token_split] for v in versions])
    model_options = ARCHITECTURES[architecture]
    context = "talker_filter" in model_options
    monitors = {split:fixed_windows(versions,split,talker_context=context)
                for split in (("train",) if all_sentences else ("train","test"))}
    models = {s:make_model(config,s,**model_options).to(device) for s in TRAIN_SEEDS}
    optimizers = {s:torch.optim.AdamW(m.parameters(),lr=RATES[0][1],weight_decay=0.) for s,m in models.items()}
    generators = {s:torch.Generator().manual_seed(s) for s in TRAIN_SEEDS}
    histories = {s:[] for s in TRAIN_SEEDS}
    step,elapsed_before = 0,0.
    if resume_file.exists():
        saved = torch.load(resume_file,weights_only=True,map_location="cpu")
        if (saved["pair_hashes"] != [v.pair_sha256 for v in versions] or saved.get("loss_weights",{}) != weights
                or saved.get("architecture","full") != architecture or saved.get("all_sentences",False) != all_sentences):
            raise ValueError("resume dataset or loss differs")
        step,elapsed_before,histories = saved["step"],saved["elapsed"],saved["histories"]
        for s in TRAIN_SEEDS:
            models[s].load_state_dict(saved["models"][s])
            optimizers[s].load_state_dict(saved["optimizers"][s])
            generators[s].set_state(saved["generators"][s])
    preflights = [preflight]
    if path.exists() and resume_file.exists():
        previous = read_json(path)
        preflights = previous.get("preflights", [previous["preflight"]]) + preflights
    start_time = time.monotonic()
    last_interval_seconds = 0.
    reason = None
    while True:
        for s in TRAIN_SEEDS:
            if not histories[s] or histories[s][-1]["step"] != step:
                point = {split:monitor(models[s],batches,weights) for split,batches in monitors.items()}
                histories[s].append(dict(step=step, **point))
        elapsed = elapsed_before + time.monotonic()-start_time
        tests = {s:plateau(histories[s]) for s in TRAIN_SEEDS} if not all_sentences else {}
        if fixed_steps is None and all(value[0] for value in tests.values()):
            reason = "training_plateau"
        elif fixed_steps is not None and step >= fixed_steps:
            reason = "matched_full_steps"
        elif not all_sentences and config == "full" and elapsed+last_interval_seconds >= max_minutes*60:
            reason = "wall_time_limit"
        if reason or step % 1000 == 0:
            save_weights(folder,config,step,models,weights,model_options,"Amanda s01-s15" if all_sentences else None)
            temp = resume_file.with_suffix(".tmp")
            torch.save(dict(step=step,elapsed=elapsed,histories=histories,loss_weights=weights,pair_hashes=[v.pair_sha256 for v in versions],
                       architecture=architecture,all_sentences=all_sentences,
                       models={s:m.state_dict() for s,m in models.items()},optimizers={s:o.state_dict() for s,o in optimizers.items()},
                       generators={s:g.get_state() for s,g in generators.items()}), temp)
            temp.replace(resume_file)
        save_json(path,dict(config=config,status="complete" if reason else "running",stop_reason=reason,steps=step,
                  elapsed_seconds=elapsed,training_seeds=TRAIN_SEEDS,histories=histories,plateau_diagnostics=tests,
                  monitor_interval=INTERVAL,monitor_window=150,lr_schedule=schedule,foot_weight=0.,
                  loss_weights=weights, matched_target_steps=fixed_steps,
                  cpu_threads=2,device="cuda:0" if device=="cuda" else "cpu",preflight=preflights[0],preflights=preflights,torch_version=str(torch.__version__),
                  architecture=architecture,all_sentences=all_sentences,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if device=="cuda" else None,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None,
                  split={v.seed:v.split_info for v in versions},pair_hashes={v.seed:v.pair_sha256 for v in versions}))
        print(step, round(elapsed), [(s,round(histories[s][-1]["train"]["loss"],6),
              round(histories[s][-1]["train"]["joint_rmse"],5)) for s in TRAIN_SEEDS], reason or "",flush=True)
        if reason:
            return
        block_begin = time.monotonic()
        lr = next(rate for start,rate in reversed(schedule) if start <= step)
        for s,model in models.items():
            for group in optimizers[s].param_groups:
                group["lr"] = lr
            for _ in range(INTERVAL):
                train_step(model,optimizers[s],random_batch(versions,memory,generators[s],talker_context=context),**weights)
        step += INTERVAL
        last_interval_seconds = time.monotonic()-block_begin


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--config",choices=CONFIGS,default="full")
    p.add_argument("--max-minutes",type=float,default=60.)
    p.add_argument("--smoothing",action="store_true",help="match the trained full model's steps with velocity and acceleration regularization")
    p.add_argument("--all-sentences",action="store_true",help="train on s01-s15 for the Amanda demo")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--architecture",choices=ARCHITECTURES,default="full")
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--heading-weight",type=float,default=0.)
    p.add_argument("--displacement-weight",type=float,default=0.)
    args=p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    run(args.root,args.config,args.max_minutes,args.smoothing,args.all_sentences,args.architecture,args.device,
        args.output_dir,args.heading_weight,args.displacement_weight)
