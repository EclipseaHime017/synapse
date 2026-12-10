"""Score independently conditioned 50-frame blocks and a single uninterrupted Amanda v3 rollout."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from .bounded_pair import MOTION_SOURCES
from .experiment_metrics import FootEvaluator, speed_distribution
from .fit_convergence import EXPERIMENT, fixed_windows, monitor, split_bounds
from .model import MotionAdapter
from .motion import FPS, RootPose, motion_loss, motion_to_world, unpack_motion
from .pair_recording import digest, read_json, save_json
from .paired_experiment import CONFIGS, TRAIN_SEEDS, export_prediction, load_versions
from .real_data import load_g1, quaternion_matrix
from .rollout import DEFAULT_CHUNK, DEFAULT_COMMIT, rollout


@torch.inference_mode()
def predict_blocks(model, clip, memory, start, stop, chunk=DEFAULT_CHUNK):
    """Use distinct measured prefixes. Pad only the final block's future and score its real frames."""
    predictions = []
    for group_start in range(start,stop,8*chunk):
        batch = [clip.window(i,min(chunk,stop-i)) for i in range(group_start,min(group_start+8*chunk,stop),chunk)]
        timing = torch.stack([F.pad(b.talker_hidden,(0,0,0,chunk-len(b.target))) for b in batch])
        flags = torch.stack([F.pad(b.is_speaking,(0,chunk-len(b.target))) for b in batch])
        prefix = torch.stack([b.action_prefix for b in batch])
        pred = model(memory.expand(len(batch),-1,-1),timing,prefix,is_speaking=flags)
        predictions.extend(x[:len(b.target)] for x,b in zip(pred,batch,strict=True))
    return predictions


class SegmentScorer:
    """All interval-based metrics start from the actual reference pose before each independent forecast."""
    def __init__(self, clip, roots, feet):
        self.clip, self.roots, self.feet = clip, roots, feet

    def score(self, blocks, start, mode):
        pred = torch.cat(blocks)
        target = self.clip.motion[start:start+len(pred)]
        if not torch.isfinite(pred).all() or pred.shape != target.shape:
            raise ValueError("invalid prediction")
        yaw_errors, yaw_end, pred_skid, true_skid = [], [], [], []
        pred_speeds, true_speeds, world_errors, losses = [], [], [], []
        feet_mask = self.clip.foot_contacts[start:start+len(pred)]
        t = start
        for block in blocks:
            n = len(block)
            clip = self.clip
            w = clip.window(t,n)
            a, b = unpack_motion(block.double()), unpack_motion(w.target.double())
            err = torch.rad2deg((a.yaw_delta-b.yaw_delta).flatten().cumsum(0))
            yaw_errors.append(err)
            if mode == "rollout" or n == DEFAULT_CHUNK:
                yaw_end.append(err[-1])
            previous = w.action_prefix[-1,:29]
            xyz, quat = self.roots.positions[t-1,0], self.roots.quaternions[t-1,0]
            anchor = RootPose(xyz.double(),quaternion_matrix(quat.double()))
            for source,skids,speeds in [(block,pred_skid,pred_speeds),(w.target,true_skid,true_speeds)]:
                skids.append(self.feet.horizontal_speed(source,xyz,quat,previous))
                q = torch.cat((previous[None],source[:,:29])).double()
                speeds.append(q.diff(dim=0).abs().amax(dim=1)*FPS)
            pxyz = motion_to_world(block.double(),anchor).root_position[:,:2]
            txyz = motion_to_world(w.target.double(),anchor).root_position[:,:2]
            world_errors.append((pxyz-txyz).diff(dim=0,prepend=torch.zeros_like(pxyz[:1]))*FPS)
            losses.append(float(motion_loss(block,w.target,w.action_prefix).total)*n)
            t += n
        def diagnostics(values, slip, speeds):
            raw = torch.cat(slip)
            contact = raw[feet_mask]
            peaks = torch.cat(speeds)
            stride = DEFAULT_CHUNK if mode == "one_block" else DEFAULT_COMMIT
            interior = feet_mask & (torch.arange(len(raw)) % stride != 0)[:,None]
            return dict(**speed_distribution(values), skid_mean=float(contact.mean()),
                        skid_left=float(raw[:,0][feet_mask[:,0]].mean()), skid_right=float(raw[:,1][feet_mask[:,1]].mean()),
                        skid_interior_mean=float(raw[interior].mean()),
                        skid_p95=float(contact.quantile(.95)), skid_over_010_pct=100*float((contact>.10).double().mean()),
                        skid_over_030_pct=100*float((contact>.30).double().mean()),
                        frames_over_8=int((peaks>8.).sum()),max_joint_speed=float(peaks.max()))
        a, b = unpack_motion(pred.double()), unpack_motion(target.double())
        endings = torch.stack(yaw_end)
        metrics = dict(loss=sum(losses)/len(pred),joint_rmse=float((a.joints-b.joints).square().mean().sqrt()),
                       local_vel_rmse=float((a.local_vel_xy-b.local_vel_xy).square().sum(-1).mean().sqrt()),
                       world_vel_rmse=float(torch.cat(world_errors).square().sum(-1).mean().sqrt()),
                       yaw_end_abs_deg=float(endings.abs().mean()),yaw_end_signed_deg=float(endings.mean()),
                       yaw_rmse_deg=float(torch.cat(yaw_errors).square().mean().sqrt()),
                       **diagnostics(pred,pred_skid,pred_speeds))
        return dict(metrics=metrics,truth=diagnostics(target,true_skid,true_speeds), frames=len(pred),
                    contact_intervals_lr=feet_mask.sum(0).tolist(),blocks=len(blocks),yaw_endpoint_count=len(endings))


@torch.inference_mode()
def evaluate(root, config, publish=False):
    from .export_reference import export_packed_motion

    folder = root/EXPERIMENT/config
    train = read_json(folder/"training.json")
    if train["status"] != "complete":
        raise ValueError("training is still running")
    if publish and (config != "full" or train["stop_reason"] != "training_plateau"):
        raise ValueError("publishing requires the converged full model")
    versions = load_versions(root,"v3")
    recording = load_g1(root/MOTION_SOURCES["v3"])
    foot_model = FootEvaluator()
    scorers = {v.seed:SegmentScorer(v.clip,recording.resample(torch.tensor(v.source_times)),foot_model) for v in versions}
    batches = {split:fixed_windows(versions,split) for split in ("train","test")}
    rows, exports, replay_errors = [], [], []
    for seed in TRAIN_SEEDS:
        checkpoint_file = folder/f"train-{seed}"/"weights.pt"
        ckpt = torch.load(checkpoint_file,map_location="cpu",weights_only=True)
        if ckpt["training_seed"] != seed or ckpt["steps"] != train["steps"] or ckpt["input_version"] != "v3":
            raise ValueError("checkpoint does not match the published curves")
        model = MotionAdapter(**ckpt["config"]).eval()
        model.load_state_dict(ckpt["model"])
        for split in ("train","test"):
            cpu_value = monitor(model,batches[split])
            gpu_value = train["histories"][str(seed)][-1][split]
            replay_errors.extend(abs(cpu_value[k]-gpu_value[k]) for k in ("loss","joint_rmse"))
        for v in versions:
            for split in ("train","test"):
                start,stop,memory = split_bounds(v,split)
                w = v.clip.window(start,stop-start)
                open_pred = rollout(model,memory,w.talker_hidden,w.action_prefix,is_speaking=w.is_speaking)
                short = predict_blocks(model,v.clip,memory,start,stop)
                for mode, blocks in (("one_block",short),("rollout",[open_pred])):
                    row = scorers[v.seed].score(blocks,start,mode)
                    rows.append(dict(config=config,training_seed=seed,audio_seed=v.seed,mode=mode,split=split,**row))
                if publish and split == "test":
                    file = checkpoint_file.parent/f"test-audio-{v.seed}.npz"
                    export_prediction(file,open_pred,v,start,stop,seed)
                    with np.load(file,allow_pickle=False) as z:
                        np.testing.assert_array_equal(z["motion"],open_pred)
                    with tempfile.TemporaryDirectory() as tmp:
                        ref=load_g1(export_packed_motion(file,Path(tmp)/"reference.npz"))
                        np.testing.assert_array_equal(ref.joints,open_pred[:,:29])
                        anchor=RootPose(v.anchors[start][0].double(),quaternion_matrix(v.anchors[start][1].double()))
                        world=motion_to_world(open_pred.double(),anchor)
                        torch.testing.assert_close(ref.positions[:,0].double(),world.root_position,atol=2e-6,rtol=2e-6)
                    exports.append(dict(file=file.relative_to(folder.parent).as_posix(),sha256=digest(file),
                             training_seed=seed,audio_seed=v.seed,frames=len(open_pred),paired_start_frame=start,
                             checkpoint_sha256=digest(checkpoint_file),converter_verified=True))
    if max(replay_errors) > 2e-4:
        raise ValueError(f"CPU/GPU monitor differs by {max(replay_errors):.6g}")
    evaluation_path = folder/"evaluation.json"
    result = dict(config=config, steps=train["steps"], rows=rows, max_cpu_gpu_monitor_difference=max(replay_errors))
    if not publish or not evaluation_path.exists():
        save_json(evaluation_path,result)
    if publish:
        save_json(folder.parent/"predictions.json",dict(layout=[29,6,1,2,1],fps=FPS,
                  anchor="world pelvis xyz + wxyz immediately before first test frame",predictions=exports))
    print(config,train["steps"],len(rows),"scores; CPU/GPU monitor difference",max(replay_errors),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--config",choices=CONFIGS,default="full")
    p.add_argument("--publish-predictions",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    evaluate(args.root,args.config,args.publish_predictions)
