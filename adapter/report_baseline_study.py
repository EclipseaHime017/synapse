"""Report paired baselines, zero-phase diagnostics and the equal-budget smoothness experiment."""

import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from .fit_convergence import EXPERIMENT, SMOOTH_STUDY
from .motion_diagnostics import aligned_test_onsets, alignment
from .pair_recording import read_json, save_json
from .paired_experiment import TRAIN_SEEDS


NAMES={"truth":"真值","hold":"保持末帧","mean":"训练均值","random":"随机训练片段 ×10",
       "full":"原完整模型","smooth":"平滑损失完整模型","lowpass6":"原预测 + 6 Hz","lowpass3":"原预测 + 3 Hz"}
MODES={"one_block":"真值前缀，预测 50 帧","rollout":"开环 50/15"}
SPLITS={"train":"训练","test":"测试"}
MAIN=["joint_rmse","local_vel_rmse","yaw_end_abs_deg","speed_mean","moving_pct","skid_mean",
      "frames_over_8","joint_velocity_w1","onset_f1_pct","onset_excess_pp"]
HEADERS=["关节 RMSE","局部速度 RMSE","绝对偏航漂移 °","根速","根速 >0.3 (%)","脚滑","超 8 帧",
         "关节速度 W1","起音 F1 (%)","F1 超移位对照 (pp)"]


def stats(values):
    v=[x for x in values if x is not None]
    return dict(mean=mean(v),min=min(v),max=max(v)) if v else dict(mean=None,min=None,max=None)


def aggregate(rows):
    reps=sorted({r["replicate"] for r in rows})
    voices=sorted({r["audio_seed"] for r in rows})
    if len(voices)!=3 or len(reps)*3!=len(rows) or len({(r["replicate"],r["audio_seed"]) for r in rows})!=len(rows):
        raise ValueError("incomplete voice/replicate grid")
    keys=rows[0]["metrics"].keys()
    by_rep={s:{k:stats([r["metrics"][k] for r in rows if r["replicate"]==s])["mean"] for k in keys} for s in reps}
    by_voice={s:{k:stats([r["metrics"][k] for r in rows if r["audio_seed"]==s]) for k in keys} for s in voices}
    return dict(summary={k:stats([by_rep[s][k] for s in reps]) for k in keys},by_replicate=by_rep,by_voice=by_voice)


def format_value(key,x):
    if x is None:
        return "—"
    digits=1 if (key.endswith(("_pct","_pp","_deg","_count","_ms")) or key in ("frames_over_8","onset_matches")) else 3
    return f"{x:.{digits}f}"


def cell(key,x,with_range=False):
    text=format_value(key,x["mean"])
    if with_range and x["min"] is not None:
        text+=f" [{format_value(key,x['min'])}, {format_value(key,x['max'])}]"
    return text


def table(head,rows):
    return ["","| "+" | ".join(head)+" |","| "+" | ".join("---" for _ in head)+" |",
            *["| "+" | ".join(str(c) for c in row)+" |" for row in rows],""]


def monitor_scores(entries):
    methods=sorted({e["method"] for e in entries})
    result={}
    for method in methods:
        group=[e for e in entries if e["method"]==method]
        scores={}
        for rep in sorted({r["replicate"] for r in group}):
            voices=[r for r in group if r["replicate"]==rep]
            assert len(voices)==3
            scores[rep]=(sum(r["frames"]*r["joint_rmse"]**2 for r in voices)/sum(r["frames"] for r in voices))**.5
        result[method]=dict(pooled=stats(scores.values()),by_replicate=scores,
                            by_voice={s:stats([r["joint_rmse"] for r in group if r["audio_seed"]==s])
                                      for s in sorted({r["audio_seed"] for r in group})})
    return result


def paired_effect(before,after,keys):
    return {k:stats([values[k]-before["by_replicate"][s][k] for s,values in after["by_replicate"].items()])
            for k in keys}


def timing_sensitivity(root,rows,split_info):
    events={}
    for key,info in split_info.items():
        timeline=read_json(root/"adapter/paired-bounded-v3"/f"seed-{key}/timeline.json")
        events[int(key)]=aligned_test_onsets(timeline,info)
    collected={}
    for r in rows:
        if r["split"]!="test" or "motion_peak_seconds" not in r:
            continue
        peaks=np.asarray(r["motion_peak_seconds"])
        by_method=collected.setdefault(r["mode"],{}).setdefault(r["method"],[])
        values={}
        for kind,audio in events[r["audio_seed"]].items():
            metrics=alignment(audio,peaks,r["frames"]/50)
            for k in ("onset_count","onset_f1_pct","onset_excess_pp","onset_recall_pct"):
                values[kind+"_"+k]=metrics[k]
        by_method.append(dict(audio_seed=r["audio_seed"],replicate=r["replicate"],metrics=values))
    return {mode:{m:aggregate(rs) for m,rs in group.items()} for mode,group in collected.items()}, {
        v:{k:t.tolist() for k,t in group.items()} for v,group in events.items()}


def learning_figure(original,smooth,file):
    fig,axes=plt.subplots(2,2,figsize=(11.1,6.8),sharex=True,sharey="row",layout="constrained")
    for i,metric in enumerate(("objective","joint_rmse")):
        for j,split in enumerate(("train","test")):
            ax=axes[i,j]
            for config,label,color in ((original,"Original loss","#247190"),(smooth,"Velocity + acceleration","#bd5623")):
                k=("original_objective" if config is smooth else "loss") if metric=="objective" else metric
                x=np.array([p["step"] for p in config["histories"]["17"]])
                y=np.array([[p[split][k] for p in config["histories"][str(s)]] for s in TRAIN_SEEDS])
                ax.fill_between(x,y.min(0),y.max(0),color=color,alpha=.14,linewidth=0)
                ax.plot(x,y.mean(0),lw=1.6,color=color,label=label)
            ax.set_yscale("log")
            ax.grid(axis="y",alpha=.28)
            ax.spines[["right","top"]].set_visible(False)
            ax.set_ylabel("Original objective" if i==0 else "Joint RMSE (rad)")
            ax.tick_params(axis="y",labelleft=True)
            if not i:
                ax.set_title("Training sentences" if split=="train" else "Held-out sentences",loc="left")
            else:
                ax.set_xlabel("Optimizer steps per seed")
            for at,_ in original["lr_schedule"][1:]:
                if at<original["steps"]:
                    ax.axvline(at,color="#7e8587",ls=":",lw=.65)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda n,_: f"{n/1000:g}k" if n else "0"))
    axes[0,0].legend(frameon=False,loc="upper right")
    fig.suptitle("Amanda v3  /  Matched training runs",fontweight="bold")
    fig.savefig(file,dpi=170,facecolor="white")
    plt.close(fig)


def report(root):
    out=root/SMOOTH_STUDY
    baseline=read_json(out/"baselines.json")
    original=read_json(out/"full.json")
    available=(out/"smooth.json").exists()
    parts=[baseline,original]
    if available:
        parts.append(read_json(out/"smooth.json"))
    all_rows=[r for part in parts for r in part["rows"]]
    fixed=monitor_scores([r for part in parts for r in part["monitor150"]])
    methods=["truth","hold","mean","random","full"]+(["smooth"] if available else [])
    scores,effects={},{}
    for split in SPLITS:
        scores[split],effects[split]={},{}
        for mode in MODES:
            data=[r for r in all_rows if r["split"]==split and r["mode"]==mode]
            by_method={m:aggregate([r for r in data if r["method"]==m]) for m in sorted({r["method"] for r in data})}
            scores[split][mode]=by_method
            keys=["joint_rmse","local_vel_rmse","yaw_end_abs_deg","speed_mean","moving_pct","skid_mean","frames_over_8"]
            effects[split][mode]={m:paired_effect(by_method["full"],by_method[m],keys) for m in
                                  (["lowpass6","lowpass3"]+(["smooth"] if available else []))}
    def value(split,mode,method,key):
        return scores[split][mode][method]["summary"][key]["mean"]
    def test(mode,m,k):
        return value("test",mode,m,k)
    def f150(method):
        return fixed[method]["pooled"]["mean"]
    reduction={}
    for split in SPLITS:
        reduction[split]={}
        for mode in MODES:
            x=scores[split][mode]
            reduction[split][mode]={m:{s:100*(1.-sy["skid_mean"]/x["full"]["by_replicate"][s]["skid_mean"])
                                       for s,sy in x[m]["by_replicate"].items()} for m in ("lowpass6","lowpass3")}
    wins={}
    for mode in MODES:
        wins[mode]={}
        for model in ("full","smooth") if available else ("full",):
            wins[mode][model]={}
            for other in ("hold","mean","random"):
                records=[r for r in all_rows if (r["split"],r["mode"],r["method"])==("test",mode,model)]
                wins[mode][model][other]=sum(r["metrics"]["joint_rmse"]
                    <scores["test"][mode][other]["by_voice"][r["audio_seed"]]["joint_rmse"]["mean"] for r in records)
    previous=read_json(root/EXPERIMENT/"full/training.json")
    sensitivity,aligned_events=timing_sensitivity(root,all_rows,previous["split"])
    save_json(out/"summary.json",dict(scores=scores,paired_effects=effects,monitor150=fixed,skid_reduction_pct=reduction,
                                     joint_rmse_wins_out_of_9=wins,full_steps=original["steps"],smooth_complete=available,
                                     timing_sensitivity=sensitivity,aligned_test_events=aligned_events))
    lines=["# Amanda v3 · 平凡基线、滤波诊断与平滑损失", "",
           f"复用前一轮的监测方式，每次给 10 帧真值前缀、最多预测 150 帧。原完整模型的测试关节 RMSE 为 **{f150('full'):.3f} rad**，"
           f"保持前缀末帧为 **{f150('hold'):.3f}**，训练均值为 **{f150('mean'):.3f}**，随机训练片段为 **{f150('random'):.3f}**。"
           "该模型超越了随机截取基线，关节角误差仍高于两条确定性基线。","",
           f"原模型测试开环的真值支撑期脚滑由 {test('rollout','full','skid_mean'):.3f} m/s 降到 "
           f"6 Hz 的 {test('rollout','lowpass6','skid_mean'):.3f} 和 3 Hz 的 {test('rollout','lowpass3','skid_mean'):.3f} m/s。"
           f"三个训练种子的个体降幅分别落在 {min(reduction['test']['rollout']['lowpass6'].values()):.1f}–{max(reduction['test']['rollout']['lowpass6'].values()):.1f}%"
           f" 和 {min(reduction['test']['rollout']['lowpass3'].values()):.1f}–{max(reduction['test']['rollout']['lowpass3'].values()):.1f}% 内，触发等步数重训。"]
    if available:
        lines+=["",f"平滑重训后，150 帧监测的关节 RMSE 为 {f150('smooth'):.3f} rad，仍高于训练均值。"
                f"测试开环脚滑为 **{test('rollout','smooth','skid_mean'):.3f} m/s**，"
                f"真值为 **{test('rollout','truth','skid_mean'):.3f} m/s**。"
                f"超 8 rad/s 帧数由 {test('rollout','full','frames_over_8'):.1f} 变为 {test('rollout','smooth','frames_over_8'):.1f}，"
                f"关节 RMSE 由 {test('rollout','full','joint_rmse'):.3f} 变为 {test('rollout','smooth','joint_rmse'):.3f} rad。"]
    lines+=["","## 同一测试段的基线与完整模型","",
            "原声从 s11 开口的 44.615 s 留出至 s15 结束。三个配对版本分别评分 869、878、864 帧。50 帧单块每次重置真值前缀及根位姿，开环只在测试起点给一次真值前缀，完整模型预测 50 帧、提交 15 帧。"
            "单块漂移取完整块末端的平均绝对角误差，开环漂移取整段末帧，两者积分时长不同。","",
            "关节误差单位 rad，水平根速度、其误差与脚滑单位 m/s，关节速度分布距离单位 rad/s。每个训练种子先等权平均三条语音，再对三个种子取均值。"
            "随机基线对 10 个随机起点分别评分后取均值。真值行的起音 F1 衡量实测动作与语音的同步程度。"]
    data=[]
    for mode,label in MODES.items():
        for method in methods:
            v=scores["test"][mode][method]["summary"]
            data.append([label,NAMES[method]]+[cell(k,v[k]) for k in MAIN])
    lines+=table(["预测条件","方法"]+HEADERS,data)
    lines+=[f"训练均值姿态的开环关节 RMSE 为 {test('rollout','mean','joint_rmse'):.3f} rad，根速仅 {test('rollout','mean','speed_mean'):.3f} m/s。"
            f"随机训练片段的开环关节速度 W1 为 {test('rollout','random','joint_velocity_w1'):.3f} rad/s，原模型为 {test('rollout','full','joint_velocity_w1'):.3f} rad/s。"
            "前者保留了真实连续动作的速度分布，动作内容与留出句的对应关系取决于随机起点。","",
            "按每条语音分别比较三个训练种子，各有 9 个配对比较。随机基线用该语音的十次 RMSE 均值。"]
    lines+=table(["条件","模型","RMSE 低于保持末帧","低于训练均值","低于随机片段"],
                 [[MODES[mode],NAMES[m]]+[f"{w[base]}/9" for base in ("hold","mean","random")]
                  for mode,models in wins.items() for m,w in models.items()])
    lines+=["### 与 0.23 rad 直接对应的 150 帧监测","",
            "每 150 帧给一次真实 10 帧前缀。每个重复先将三个语音版本的平方误差按帧数汇总，再开方，与保存的 GPU 监测口径相同。括号为三个模型或十次截取的范围。"]
    lines+=table(["方法","测试关节 RMSE (rad)"],[[NAMES[m],cell("joint_rmse",fixed[m]["pooled"],m in ("random","full","smooth"))] for m in methods])
    lines+=["## 关节分布与语音起音","",
            "29 个关节各自比较 50 Hz 有符号角速度的经验分布，等样本数时逐关节排序、求对应样本的平均绝对差，再将 29 轴等权平均，得到一阶 Wasserstein 距离 W1。"
            "每个预测块包含从真实前一帧到首帧的角差。下表另给绝对角速度的 W1。","",
            "起音直接从各自的配对 WAV 提取。40 ms Hann 窗、10 ms 步长，在 80–8,000 Hz 上计算正向对数谱通量。峰间至少 120 ms，峰高与突出度阈值使用该语音训练段活动帧通量 P90 的 35%。"
            "动作端采用 29 轴角速度 RMS 的速度峰，时间平滑 σ=40 ms，峰间至少 160 ms。"
            f"所有方法共享从训练动作确定的峰突出度 {baseline['motion_peak_prominence_rad_s']:.3f} rad/s。只在预测块内部找峰，前缀重置处的角跳变单独计入尖峰和 W1。","",
            "每个起音至多匹配一个动作峰，容许 ±120 ms。先最大化配对数，再最小化绝对延迟总和。F1 同时计入多检和漏检。"
            "将音频事件在片段内循环平移 64 次、排除起点附近 ±1 s，保持两个序列的事件数，作为偶然对齐对照。F1 差按百分点计。移位也改变了说话与静音的时段，因此超额可同时来自说话区间及更细的起音时序。没有动作峰时 F1 取 0，匹配延迟无定义。"]
    keys=["joint_speed_w1","onset_count","peak_count","onset_matches","onset_precision_pct","onset_recall_pct","mean_abs_lag_ms","onset_null_f1_pct"]
    lines+=table(["条件","方法","绝对速度 W1","起音数","动作峰数","匹配数","精确率 %","召回率 %","平均绝对时差 (ms)","移位 F1 %"],
                 [[MODES[mode],NAMES[m]]+[cell(k,scores["test"][mode][m]["summary"][k]) for k in keys]
                  for mode in MODES for m in methods])
    lines+=[f"测试开环中，原模型平均生成 {test('rollout','full','peak_count'):.1f} 个动作峰，参考动作有 {test('rollout','truth','peak_count'):.1f} 个。"
            f"原模型的 F1 为 {test('rollout','full','onset_f1_pct'):.1f}%，移位对照为 {test('rollout','full','onset_null_f1_pct'):.1f}%。"
            "读 F1 时应结合峰数、移位对照和关节速度分布差异。三个版本共享一条源动作。","",
            "用另一种起音定义复核完整开环。采用已对齐的合成词首，或只取源时长至少 300 ms 的保护停顿后首次开口，沿用相同的动作峰和配对容差。"
            f"三个测试版本各含 {len(next(iter(aligned_events.values()))['words'])} 个词首、{len(next(iter(aligned_events.values()))['restarts'])} 处重新开口。"
            "重新开口数较少，同时给出命中率。"]
    keys=["words_onset_f1_pct","words_onset_excess_pp","restarts_onset_f1_pct","restarts_onset_recall_pct"]
    lines+=table(["开环方法","词首 F1 (%)","词首超移位 (pp)","重新开口 F1 (%)","重新开口命中率 (%)"],
                 [[NAMES[m]]+[cell(k,sensitivity["rollout"][m]["summary"][k]) for k in keys] for m in methods])
    lines+=["## 离线零相位滤波诊断","",
            "原模型在训练、测试区间分别生成预测，再在每个独立预测序列内做四阶 Butterworth 正反向滤波。开环按整段，单块按各自最多 50 帧独立处理。"
            "双程有效 −3 dB 截止分别为 6 Hz、3 Hz，使用奇对称端点延拓。滤波覆盖 29 个关节、根倾斜、偏航增量、局部水平速度和高度。倾斜重新投影为有效无偏航旋转，偏航增量连续化后滤波并回绕。"
            "起始世界根位姿、真实前缀和真值支撑标签沿用原评测。该诊断使用将来预测帧。","",
            "以下为三个训练种子的均值 [最小, 最大]。滑速降幅为两种方法的宏平均脚滑之差除以原值。"]
    data=[]
    for split in SPLITS:
        for mode in MODES:
            for m in ("full","lowpass6","lowpass3"):
                s=scores[split][mode][m]["summary"]
                reduction_pct=100*(1-s["skid_mean"]["mean"]/value(split,mode,"full","skid_mean"))
                data.append([SPLITS[split],MODES[mode],NAMES[m],cell("skid_mean",s["skid_mean"],True),
                             f"{reduction_pct:.1f}%",cell("frames_over_8",s["frames_over_8"],True),
                             cell("joint_rmse",s["joint_rmse"]),cell("speed_mean",s["speed_mean"])])
    lines+=table(["片段","条件","处理","支撑期脚滑 (m/s)","脚滑降幅","超 8 rad/s 帧数","关节 RMSE","平均根速"],data)
    lines+=[f"测试开环 3 Hz 后仍有 {test('rollout','lowpass3','skid_mean'):.3f} m/s 的支撑期脚滑，"
            f"平均根速从 {test('rollout','full','speed_mean'):.3f} 降到 {test('rollout','lowpass3','speed_mean'):.3f} m/s。"
            f"测试真值分别为 {test('rollout','truth','skid_mean'):.3f} 与 {test('rollout','truth','speed_mean'):.3f} m/s。"]
    if available:
        old=previous
        new=read_json(out/"smooth-full/training.json")
        learning_figure(old,new,out/"matched-training.png")
        lines+=["","## 平滑损失重训与原结果","",
                f"训练种子 17、29、43 在同一 4090 上分别从头训练 {new['steps']:,} 步，共 {new['elapsed_seconds']/60:.2f} 分钟。"
                f"开跑前可用显存 {new['preflight']['free_mib']:,} MiB。两次实验的模型初值、窗口序列、三个语音版本、句界、AdamW、梯度裁剪和学习率序列一致。"
                "速度监督权重由 1/50² 提高到 4/50²（0.0016）。另加 4/50⁴（0.00000064）乘预测姿态物理加速度的均方。"
                "两项均使用相同的 36 个姿态通道（关节、根倾斜 6D 和高度），加速度是预测本身的二阶差分乘 50²，窗口首帧包含前两帧的真实历史。"
                "根水平速度和偏航增量继续使用原根通道监督。触地权重为 0。下列平滑损失模型的输出均为直接预测。","",
                "比较曲线的损失统一按原目标重算。实线为三个种子的均值，阴影为最小到最大值。"
                " [两组学习曲线](matched-training.png) · [新训练逐步记录及实际优化目标](smooth-full/training.json)"]
        data=[]
        for seed in TRAIN_SEEDS:
            for label,run,key in (("原完整模型",old,"loss"),("平滑损失完整模型",new,"original_objective")):
                p=run["histories"][str(seed)][-1]
                data.append([seed,label,f"{p['train'][key]:.5f}",f"{p['test'][key]:.5f}",
                             f"{p['train']['joint_rmse']:.4f}",f"{p['test']['joint_rmse']:.4f}"])
        lines+=table(["训练种子","模型","训练损失（原目标）","测试损失（原目标）","训练关节 RMSE","测试关节 RMSE"],data)
        keys=["joint_rmse","local_vel_rmse","yaw_end_abs_deg","speed_mean","moving_pct","skid_mean","frames_over_8"]
        data=[]
        for split in SPLITS:
            for mode in MODES:
                for m in ("full","smooth"):
                    d=scores[split][mode][m]["summary"]
                    data.append([SPLITS[split],MODES[mode],NAMES[m]]+[cell(k,d[k],True) for k in keys])
        lines+=table(["片段","条件","模型","关节 RMSE","局部速度 RMSE","绝对漂移 °","平均根速","根速 >0.3 (%)","脚滑","超 8 帧"],data)
        ref=scores["test"]["rollout"]["full"]
        trial=scores["test"]["rollout"]["smooth"]
        def decrease(key):
            return 100*(1-trial["summary"][key]["mean"]/ref["summary"][key]["mean"])
        lines+=[f"未做后处理的平滑模型在测试开环中将平均脚滑降低 {decrease('skid_mean'):.1f}%，"
                f"超速帧减少 {decrease('frames_over_8'):.1f}%。"
                f"根速超过 0.3 m/s 的帧占 {test('rollout','smooth','moving_pct'):.1f}%，"
                f"参考动作占 {test('rollout','truth','moving_pct'):.1f}%。"
                "抖动减弱后，模型仍低估了走动幅度。","",
                "开环关节 RMSE 对训练种子敏感。三条语音分别求误差、再取平均后，"
                + "，".join(f"种子 {s} 从 {ref['by_replicate'][s]['joint_rmse']:.3f} 变为 "
                           f"{trial['by_replicate'][s]['joint_rmse']:.3f}" for s in TRAIN_SEEDS)
                + " rad。"]
    lines+=["","## 逐语音的测试结果","",
            "每行只统计一个语音版本。模型给三个训练种子的均值与范围，随机片段给十次的均值与范围。原始文件保留每次抽取的位置、各轴 W1 和逐个动作峰的时间。"]
    for title,keys,labels in (("角度与根运动",MAIN[:5],HEADERS[:5]),("支撑、尖峰与分布",MAIN[5:],HEADERS[5:])):
        lines+=["",f"### {title}"]
        data=[]
        for mode in MODES:
            for voice in sorted(baseline["audio_events"]):
                for m in methods:
                    d=scores["test"][mode][m]["by_voice"][int(voice)]
                    data.append([voice,MODES[mode],NAMES[m]]+[cell(k,d[k],m in ("random","full","smooth")) for k in keys])
        lines+=table(["语音种子","条件","方法"]+labels,data)
    lines+=["## 基线定义与复核","",
            "- 保持末帧固定 29 个关节、根倾斜和根高度，偏航增量和水平速度设为零，保持世界位姿。单块条件在每个块用新的真实前缀，开环只在测试起点取一次。",
            "- 训练均值只使用 s01–s10。三个语音等权平均关节、根高度、偏航增量和带方向的局部水平速度，平均根倾斜重新投影为旋转。方向抵消会减小平均速度向量的模。",
            "- 每条语音在其训练段内均匀无放回抽 10 个起点，分别取与整个测试段等长的连续片段。同一次抽取用于全部预测条件，保留原序列与局部根运动，单块时按评测块切开并重置根锚点。使用独立可复现的语音随机流。","",
            f"原完整模型保存的 36 条已验收评测与本次复现的全部既有指标最大绝对差为 {original['max_accepted_metric_replay_error']:.2g}。"
            " [随机截取及基线原始读数](baselines.json) · [原预测与滤波原始读数](full.json) · [按种子汇总与配对差值](summary.json)"
            +(" · [重训模型原始读数](smooth.json)" if available else "")
            +" · [原收敛完整模型的未滤波测试动作](../experiment-convergence-v3/predictions.json)",""]
    (out/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(out/"report.md",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root)
