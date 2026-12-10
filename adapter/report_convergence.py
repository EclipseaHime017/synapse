"""Plot split-wide learning curves and report v3 one-block and open-loop metrics."""

import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

from .bounded_pair import ORIGINAL_SEEDS
from .fit_convergence import EXPERIMENT
from .pair_recording import read_json, save_json
from .paired_experiment import CONFIGS, TRAIN_SEEDS


CONFIG_NAMES = {"full":"完整","no_semantic":"去语义","no_timing":"去时序"}
SPLITS = {"train":"训练","test":"测试"}
MODES = {"one_block":"真值前缀单块","rollout":"开环滚动"}
KEYS = {
    "joint_rmse":"关节 RMSE (rad)", "local_vel_rmse":"局部速度 RMSE (m/s)",
    "yaw_end_abs_deg":"绝对偏航漂移 (°)", "speed_mean":"平均根速度 (m/s)",
    "moving_pct":"根速度 >0.3 m/s (%)", "skid_mean":"支撑期脚滑 (m/s)",
    "frames_over_8":"超 8 rad/s 帧数", "skid_p95":"脚滑 P95 (m/s)",
    "skid_over_010_pct":"脚滑 >0.10 m/s (%)", "skid_over_030_pct":"脚滑 >0.30 m/s (%)",
}


def plot_curve(training, file):
    fig, axes = plt.subplots(2,2,figsize=(11.4,6.9),sharey="row",layout="constrained")
    colors=("#196984","#c16028","#595caa")
    for col, split in enumerate(("train","test")):
        for row,(key,label) in enumerate((("loss","Regression loss"),("joint_rmse","Joint RMSE (rad)"))):
            ax=axes[row,col]
            ax.spines[["top","right"]].set_visible(False)
            for seed,color in zip(TRAIN_SEEDS,colors):
                h=training["histories"][str(seed)]
                ax.plot([p["step"] for p in h],[p[split][key] for p in h],c=color,lw=1.35,label=f"Seed {seed}")
            for at,_ in training["lr_schedule"][1:]:
                if at < training["steps"]:
                    ax.axvline(at,color="#58606b",ls="--",lw=.8,alpha=.65)
            if training["stop_reason"]=="training_plateau":
                ax.axvspan(training["steps"]-2750,training["steps"],color="#bbcfb4",alpha=.28,zorder=0)
            ax.set_yscale("log")
            ax.tick_params(axis="y",labelleft=True)
            ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,3,5,7),numticks=10))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:.3g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v/1000:g}k" if v else "0"))
            ax.grid(axis="y",color="#c9d0d3",linewidth=.6,alpha=.65)
            ax.set_ylabel(label + "  ·  log scale")
            ax.set_xlim(0,training["steps"]*1.012)
            if col==0 and row==0:
                ax.legend(loc="upper right",frameon=False,ncol=3,fontsize=9)
            if row==0:
                ax.set_title("Training sentences  |  s01–s10" if col==0 else "Held-out sentences  |  s11–s15",
                             loc="left",fontweight="bold")
            else:
                ax.set_xlabel("Optimizer steps per seed")
    fig.suptitle("Amanda v3   /   Full motion adapter" if training["config"]=="full" else
                 f"Amanda v3   /   {training['config'].replace('_',' ')}",fontweight="bold",fontsize=15)
    fig.savefig(file,dpi=170,facecolor="white")
    plt.close(fig)


def stats(seq):
    return dict(mean=mean(seq),min=min(seq),max=max(seq))


def summarize(rows):
    out = {}
    for split in SPLITS:
        out[split]={}
        for mode in MODES:
            sub=[r for r in rows if r["mode"]==mode and r["split"]==split]
            if len(sub)!=9 or len({(r["audio_seed"],r["training_seed"]) for r in sub})!=9:
                raise ValueError("incomplete seed grid")
            ks = sub[0]["metrics"].keys()
            by_model={s:{k:mean(r["metrics"][k] for r in sub if r["training_seed"]==s) for k in ks} for s in TRAIN_SEEDS}
            by_voice={}
            refs={}
            for voice in ORIGINAL_SEEDS:
                group=[r for r in sub if r["audio_seed"]==voice]
                by_voice[voice]={k:stats([r["metrics"][k] for r in group]) for k in ks}
                assert all(r["truth"]==group[0]["truth"] for r in group)
                refs[voice]=group[0]["truth"]
            out[split][mode]=dict(across_training_seeds={k:stats([m[k] for m in by_model.values()]) for k in ks},
                 by_training_seed=by_model,by_audio_seed=by_voice,truth_by_audio_seed=refs,
                 truth={k:mean(v[k] for v in refs.values()) for k in sub[0]["truth"]})
    return out


def fmt(key,value):
    digits=1 if (key.endswith("_pct") or key.endswith("_deg") or key=="frames_over_8") else 3
    if isinstance(value,dict):
        return f"{value['mean']:.{digits}f} [{value['min']:.{digits}f}, {value['max']:.{digits}f}]"
    return f"{value:.{digits}f}"


def table(headers,rows):
    return ["","| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |",
            *["| "+" | ".join(map(str,row))+" |" for row in rows],""]


def report(root, disposition):
    exp=root/EXPERIMENT
    pair=root/"adapter/paired-bounded-v3"
    pindex=read_json(pair/"index.json")
    validation=read_json(pair/"validation.json")
    runs,results={},{}
    for config in CONFIGS:
        if (exp/config/"evaluation.json").exists():
            runs[config]=read_json(exp/config/"training.json")
            results[config]=summarize(read_json(exp/config/"evaluation.json")["rows"])
            plot_curve(runs[config],exp/config/"curves.png")
    train=runs["full"]
    stop=train["stop_reason"]
    save_json(exp/"metrics.json",dict(aggregate=results,disposition=disposition,final_steps=train["steps"],
                                      stop_reason=stop))
    full=results["full"]
    def ref(split,mode,key):
        return full[split][mode]["truth"][key]
    def metric(split,mode,key):
        return full[split][mode]["across_training_seeds"][key]
    notes={
        "pause-for-contact":"已按打滑条件暂停。去语义、去时序和新预测的跟踪交付等待触地损失决定。",
        "completed":"完整模型和两种等步数消融均已完成。完整模型的三种训练种子 × 三种语音种子已导出。[预测与根位姿索引](predictions.json)",
        "time-limit":"达到完整模型训练的时间上限。曲线尚未同时满足三个种子的走平条件，以下评测对应限时停点。",
        "measured":"已完成完整模型评测。"
    }
    lines=["# Amanda v3 · 平滑参考与收敛实验","",
           f"完整模型的三个种子各训练 **{train['steps']:,} 步**。测试段开环时，真值支撑期的预测脚底平均滑速为 "
           f"**{fmt('skid_mean',metric('test','rollout','skid_mean'))} m/s**，真值为 {ref('test','rollout','skid_mean'):.3f} m/s。"
           f"根速度大于 0.3 m/s 的帧占 {fmt('moving_pct',metric('test','rollout','moving_pct'))}%，真值为 {ref('test','rollout','moving_pct'):.1f}%。",
           "",f"测试段每 50 帧重置真值前缀，平均脚滑仍为 {metric('test','one_block','skid_mean')['mean']:.3f} m/s。"
           f"开环预测的平均根速度为 {metric('test','rollout','speed_mean')['mean']:.3f} m/s，真值为 {ref('test','rollout','speed_mean'):.3f} m/s。"
           f"训练段开环对应两值为 {metric('train','rollout','speed_mean')['mean']:.3f} 和 {ref('train','rollout','speed_mean'):.3f} m/s。"
           f"测试段关节 RMSE 在单块预测为 {metric('test','one_block','joint_rmse')['mean']:.3f} rad，开环为 {metric('test','rollout','joint_rmse')['mean']:.3f} rad。"
           "训练段学到的行走速度和姿态没有充分泛化到五句留出台词。","",
           notes[disposition],"","## 配对与时间切分","",
           "动作来自指定的 50 Hz 平滑参考。三条 WAV、词级时间轴、逐句种子、原生隐藏状态、说话标志和每帧源时间均与 v2 复核一致。10 处句内长停顿和 14 处句间停顿沿用原时长。"]
    lines+=table(["语音种子","总帧数","配对峰值 (rad/s)","超 8 rad/s 帧数","峰值帧（从 0 起）","测试首帧 / 配对时间","测试帧数"],
                 [[v["seed"],v["frames"],f"{v['spike_stats']['max_rad_s']:.3f}",v["spike_stats"]["frames_over_8"],
                   v["spike_stats"]["peak_frame"],f"{s['first_test_frame']} / {s['first_test_grid_s']:.2f} s",s["test_frames"]]
                  for v in pindex["versions"] for s in [train["split"][str(v["seed"])]] ])
    raw=validation["original_motion_spikes"]
    peak_times, peak_intervals = [], []
    for v in pindex["versions"]:
        with np.load(pair/v["clip"],allow_pickle=False) as z:
            src=z["source_time_s"]
        i=v["spike_stats"]["peak_frame"]
        peak_times.append(src[i])
        peak_intervals.append(1000*(src[i]-src[i-1]))
    lines += [f"三条配对峰值都在左肩侧摆。配对前的平滑参考按相邻 20 ms 差分有 {raw['frames_over_8']} 帧超过阈值，峰值为 {raw['max_rad_s']:.5f} rad/s。"
              "源参考报告用中心差分计算速度。配对仍沿用 0.5–2 倍的动作时长映射。"
              f"三个峰值对应原声 {min(peak_times):.3f}–{max(peak_times):.3f} s，单个 20 ms 配对间隔跨过 {min(peak_intervals):.1f}–{max(peak_intervals):.1f} ms 的源动作。"
              " [v3 索引](../paired-bounded-v3/index.json) · [原生数据与动作校验](../paired-bounded-v3/validation.json)","",
              "源时钟在 44.615 s 的 s11 开头切分，训练用 s01–s10，测试用 s11–s15。每个划分只给本划分的 Thinker 文本。训练每步均取三个语音种子各一窗，窗口长 100–200 帧，每个窗口带真实的前 10 帧。","","## 训练曲线","",
              f"每 250 步按固定的 150 帧窗口覆盖训练和测试的每一个计分帧，最后一窗取实际余数。各窗均从真值前缀起步。损失为原有关节和根 L2 加一阶速度项，按帧加权，关节 RMSE 按帧及 29 轴加权。"
              "训练和选停均使用原有完整模型与损失。脚接触权重为 0。","",
              "三个种子共用一个 4090 进程，2 层、4 头、宽度 64、FP32、AdamW、梯度裁剪 5。"
              "实际学习率按步数为 "+ "、".join(f"{at:,} 步 {lr:g}" for at,lr in train["lr_schedule"] if at < train["steps"])+"。"
              "观察到 44,750 步时训练损失仍有短窗波动后，给尚未走平的模型增设了第 50,000、70,000 步的降档。"
              "在同一学习率不高于 0.0002 的阶段，每个种子取最近三组连续的四次观测，每组用中位数。"
              "各相邻两组训练损失的绝对相对变化均须 ≤3%，关节 RMSE 均须 ≤2%。三个种子同时通过才记为走平。测试曲线只用来观察泛化。","",
              f"GPU 启动前有 {train['preflight']['free_mib']:,} MiB 空闲，训练进程 PyTorch 峰值保留 {train['peak_reserved_mib']:.1f} MiB。"
              f"三个种子合计耗时 {train['elapsed_seconds']/60:.2f} 分钟。每个种子的优化步数相同。图中纵轴为对数，同一行的训练与测试使用相同刻度。虚线标记降学习率，阴影标记参与走平判定的最后十二次记录。"
              " [原始曲线数据](full/training.json)","","![训练与测试的损失和关节 RMSE](full/curves.png)"]
    def final_row(seed):
        end=train["histories"][str(seed)][-1]
        d=train["plateau_diagnostics"][str(seed)][1]
        return [seed,end["step"],f"{end['train']['loss']:.5f}",f"{end['test']['loss']:.5f}",
                f"{end['train']['joint_rmse']:.4f}",f"{end['test']['joint_rmse']:.4f}",
                " / ".join(f"{v:.5f}" for v in d.get("loss",{}).get("medians",[])),
                " / ".join(f"{v:.4f}" for v in d.get("joint_rmse",{}).get("medians",[]))]
    lines+=table(["训练种子","停训步数","训练损失","测试损失","训练关节 RMSE","测试关节 RMSE","末三组训练损失中位数","末三组训练 RMSE 中位数"],
                 [final_row(s) for s in TRAIN_SEEDS])
    lines+=["## 从真值前缀预测一块与完整开环","",
            "单块每 50 帧重置一次真实的 10 帧前缀和世界根位姿，整段每个真实帧只计一次。最后不足 50 帧时把未来填为静音，仅评分有效帧。偏航漂移为各完整 50 帧块末端绝对漂移的平均值。"
            "开环从片段起点只给一次真值前缀，预测 50 帧并提交 15 帧，偏航漂移为整段末帧累计绝对角误差。两种漂移的积分时长不同。","",
            "局部速度 RMSE 按二维误差向量模长计算。脚滑和超速均包括每个预测起点由其真实前一帧过渡的区间。用 G1 正运动学跟踪鞋底材料点，只在真值支撑的脚与帧上计算水平滑速。"
            "超速帧定义为 29 轴中任一相邻帧角差乘 50 后超过 8 rad/s。","",
            "以下各格为三个训练种子的均值 [最小值, 最大值]，每个模型内对三条语音等权。平均帧数可有小数。"]
    lines+=["",f"只看测试段每次提交的内部帧，排除片首和每 15 帧的交接帧，完整模型开环的支撑期平均脚滑为 "
            f"{fmt('skid_interior_mean',metric('test','rollout','skid_interior_mean'))} m/s，"
            f"同口径真值为 {ref('test','rollout','skid_interior_mean'):.3f} m/s。"]
    groups=[("追踪误差",["joint_rmse","local_vel_rmse","yaw_end_abs_deg","frames_over_8"]),
            ("根移动与脚滑",["speed_mean","moving_pct","skid_mean","skid_p95","skid_over_010_pct","skid_over_030_pct"])]
    for group,keys in groups:
        lines+=["",f"### {group}"]
        data=[]
        for split in SPLITS:
            for mode in MODES:
                truth=full[split][mode]["truth"]
                data.append([SPLITS[split],MODES[mode],"真值"]+[fmt(k,truth[k]) if k in truth else "—" for k in keys])
                for config in runs:
                    stats_=results[config][split][mode]["across_training_seeds"]
                    data.append([SPLITS[split],MODES[mode],CONFIG_NAMES[config]]+[fmt(k,stats_[k]) for k in keys])
        lines+=table(["片段","预测方式","配置"]+[KEYS[k] for k in keys],data)
    if len(runs)>1:
        lines+=["## 等步数消融","",
                f"全部配置在同一 v3 数据上使用完整模型的 {train['steps']:,} 步、相同学习率序列和每个种子的同一窗口序列。"
                "上表给出三种配置在同一预测条件下的差异。"
                " [去语义曲线](no_semantic/curves.png) · [去时序曲线](no_timing/curves.png)"]
    lines+=["","## 逐语音指标","",
            "各语音行单独统计三个训练种子。JSON 另含逐种子读数、速度分位数、支撑左右脚分项和偏航轨迹误差。"
            " [汇总 JSON](metrics.json) · [完整模型 36 条原始评测](full/evaluation.json)"]
    for group,keys in groups:
        lines+=["",f"### {group}"]
        data=[]
        for split in SPLITS:
            for mode in MODES:
                for voice in ORIGINAL_SEEDS:
                    truth=full[split][mode]["truth_by_audio_seed"][voice]
                    data.append([SPLITS[split],MODES[mode],voice,"真值"]+[fmt(k,truth[k]) if k in truth else "—" for k in keys])
                    for config in runs:
                        s=results[config][split][mode]["by_audio_seed"][voice]
                        data.append([SPLITS[split],MODES[mode],voice,CONFIG_NAMES[config]]+[fmt(k,s[k]) for k in keys])
        lines+=table(["片段","预测方式","语音","配置"]+[KEYS[k] for k in keys],data)
    (exp/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(exp/"report.md",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--disposition",choices=("measured","pause-for-contact","completed","time-limit"),required=True)
    args=p.parse_args()
    report(args.root,args.disposition)
