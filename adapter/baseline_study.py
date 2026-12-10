"""Score Amanda v3 test baselines, offline filtered predictions and a matched smoothness retrain."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .bounded_pair import MOTION_SOURCES
from .evaluate_convergence import SegmentScorer, predict_blocks
from .experiment_metrics import FootEvaluator
from .fit_convergence import EXPERIMENT, SMOOTH_STUDY, SMOOTH_WEIGHTS, split_bounds
from .model import MotionAdapter
from .motion_diagnostics import (acoustic_onsets,baseline_blocks,distribution_metrics,lowpass,
                                mean_training_motion,peak_prominence)
from .pair_recording import digest,read_json,save_json
from .paired_experiment import TRAIN_SEEDS,load_versions
from .real_data import load_g1
from .rollout import rollout


STUDY=SMOOTH_STUDY
RANDOM_SEED=20261124


def rmse150(blocks,truth):
    return float((torch.cat(blocks).double()-truth.double())[:,:29].square().mean().sqrt())


class Study:
    def __init__(self,root):
        self.root=root
        self.out=root/STUDY
        self.out.mkdir(exist_ok=True,parents=True)
        self.versions=load_versions(root,"v3")
        rec=load_g1(root/MOTION_SOURCES["v3"])
        feet=FootEvaluator()
        self.scorers={v.seed:SegmentScorer(v.clip,rec.resample(torch.tensor(v.source_times)),feet) for v in self.versions}
        self.prominence=peak_prominence(self.versions)
        self.audio={}
        self.events={}
        for v in self.versions:
            wav=root/"adapter/paired-bounded-v3"/f"seed-{v.seed}"/"paired.wav"
            times,threshold=acoustic_onsets(wav,v.split)
            self.audio[v.seed]=times
            self.events[v.seed]=dict(wav_sha256=digest(wav),flux_threshold=threshold,
                train_seconds_from_clip_start=times["train"].tolist(),test_seconds_from_test_start=times["test"].tolist())

    def score(self,v,split,mode,blocks,method,rep,*,extra=True):
        start,stop,_=split_bounds(v,split)
        score=self.scorers[v.seed].score(blocks,start,mode)
        if extra:
            t=self.audio[v.seed][split]
            if split=="train":
                t=t-start/50
            t=t[(t>=0)&(t<(stop-start)/50)]
            metric,details=distribution_metrics(blocks,v.clip,start,t,self.prominence)
            score["metrics"].update(metric)
            score.update(details)
        return dict(method=method,replicate=rep,audio_seed=v.seed,split=split,mode=mode,**score)

    def baselines(self):
        rows, draws, fixed=[],{},[]
        mean_pose=mean_training_motion(self.versions)
        for v in self.versions:
            start,stop,_=split_bounds(v,"test")
            n=stop-start
            rng=np.random.default_rng(np.random.SeedSequence([RANDOM_SEED,v.seed]))
            starts=rng.choice(v.split-n+1,size=10,replace=False).tolist()
            draws[v.seed]=[dict(trial=i+1,train_start=p,train_stop=p+n,
                               source_first_s=float(v.source_times[p]),source_last_s=float(v.source_times[p+n-1]))
                           for i,p in enumerate(starts)]
            for method in ("truth","hold","mean","random"):
                for trial,source in enumerate(starts if method=="random" else [None],1):
                    for mode,horizon in (("one_block",50),("rollout",n),("monitor150",150)):
                        if method=="truth":
                            blocks=list(v.clip.motion[start:stop].split(horizon))
                        else:
                            blocks=baseline_blocks(method,v,start,stop,horizon,mean_pose,source)
                        if mode=="monitor150":
                            fixed.append(dict(method=method,replicate=trial,audio_seed=v.seed,
                                        joint_rmse=rmse150(blocks,v.clip.motion[start:stop]),frames=n))
                        else:
                            rows.append(self.score(v,"test",mode,blocks,method,trial))
            print("Baselines",v.seed,flush=True)
        save_json(self.out/"baselines.json",dict(rows=rows,monitor150=fixed,random_seed=RANDOM_SEED,
                  random_segments=draws,training_mean_motion=mean_pose.tolist(),
                  motion_peak_prominence_rad_s=self.prominence,audio_events=self.events))

    def models(self,smooth):
        folder=self.out/"smooth-full" if smooth else self.root/EXPERIMENT/"full"
        method="smooth" if smooth else "full"
        train=read_json(folder/"training.json")
        if train["status"]!="complete":
            raise ValueError("model training is incomplete")
        control=read_json(self.root/EXPERIMENT/"full/training.json")
        if smooth:
            if (train["steps"]!=control["steps"] or train["stop_reason"]!="matched_full_steps"
                    or train["loss_weights"]!=SMOOTH_WEIGHTS or train["foot_weight"]!=0):
                raise ValueError("smoothness run did not match the planned objective and budget")
            for k in ("training_seeds","monitor_window","monitor_interval","lr_schedule","split","pair_hashes"):
                if train[k]!=control[k]:
                    raise ValueError(f"mismatched control setting: {k}")
            for s in TRAIN_SEEDS:
                for partition in ("train","test"):
                    before=control["histories"][str(s)][0][partition]
                    now=train["histories"][str(s)][0][partition]
                    if abs(before["loss"]-now["original_objective"])>1e-6 or abs(before["joint_rmse"]-now["joint_rmse"])>1e-6:
                        raise ValueError("initial monitor differs between the two objectives")
        accepted={}
        if not smooth:
            accepted={(r["training_seed"],r["audio_seed"],r["split"],r["mode"]):r["metrics"]
                      for r in read_json(folder/"evaluation.json")["rows"]}
        rows,fixed,hashes=[],[],{}
        max_diff=0.
        for seed in TRAIN_SEEDS:
            path=folder/f"train-{seed}"/"weights.pt"
            ckpt=torch.load(path,weights_only=True,map_location="cpu")
            hashes[seed]=digest(path)
            if ckpt["steps"]!=train["steps"] or ckpt["training_seed"]!=seed or ckpt["input_version"]!="v3":
                raise ValueError("unexpected checkpoint metadata")
            if smooth and ckpt["loss_weights"]!=SMOOTH_WEIGHTS:
                raise ValueError("unexpected loss in smoothness checkpoint")
            model=MotionAdapter(**ckpt["config"]).eval()
            model.load_state_dict(ckpt["model"])
            for v in self.versions:
                for split in ("train","test"):
                    start,stop,memory=split_bounds(v,split)
                    w=v.clip.window(start,stop-start)
                    short=predict_blocks(model,v.clip,memory,start,stop)
                    open_pred=rollout(model,memory,w.talker_hidden,w.action_prefix,is_speaking=w.is_speaking)
                    if split=="test":
                        p=predict_blocks(model,v.clip,memory,start,stop,chunk=150)
                        fixed.append(dict(method=method,replicate=seed,audio_seed=v.seed,
                                     joint_rmse=rmse150(p,v.clip.motion[start:stop]),frames=stop-start))
                    for mode,blocks in (("one_block",short),("rollout",[open_pred])):
                        row=self.score(v,split,mode,blocks,method,seed)
                        if not smooth:
                            original=accepted[(seed,v.seed,split,mode)]
                            max_diff=max(max_diff,max(abs(row["metrics"][k]-val) for k,val in original.items()))
                        rows.append(row)
                        if not smooth:
                            for hz in (6,3):
                                filtered=[lowpass(b,hz) for b in blocks]
                                rows.append(self.score(v,split,mode,filtered,f"lowpass{hz}",seed,extra=False))
            print(method,seed,"done",flush=True)
        if max_diff>1e-5:
            raise ValueError(f"accepted checkpoint replay differs by {max_diff}")
        for seed in TRAIN_SEEDS:
            per_voice=[r for r in fixed if r["replicate"]==seed]
            pooled=(sum(r["frames"]*r["joint_rmse"]**2 for r in per_voice)/sum(r["frames"] for r in per_voice))**.5
            if abs(pooled-train["histories"][str(seed)][-1]["test"]["joint_rmse"])>2e-4:
                raise ValueError("fixed 150-frame score does not reproduce the GPU monitor")
        save_json(self.out/f"{method}.json",dict(rows=rows,monitor150=fixed,weight_sha256=hashes,steps=train["steps"],
                  seed_order=TRAIN_SEEDS,max_accepted_metric_replay_error=max_diff,
                  motion_peak_prominence_rad_s=self.prominence,audio_events=self.events))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("baselines","full","smooth"))
    args=p.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        study=Study(args.root)
        if args.phase=="baselines":
            study.baselines()
        else:
            study.models(args.phase=="smooth")
