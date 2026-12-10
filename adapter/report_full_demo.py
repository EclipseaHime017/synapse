"""Write the all-Amanda rollout comparison from verified full-length evaluations."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .fit_convergence import ALL_SENTENCES
from .pair_recording import read_json, save_json
from .temporal import ARCHITECTURES


NAMES = {"truth":"真值", "full":"逐帧完整模型", "spline5":"三次 B 样条控制点",
         "talker-mean5":"Talker 因果滑动平均", "talker-conv5":"Talker 可学习因果卷积"}
KINEMATICS = [("joint_rmse","关节 RMSE (rad)",3),("local_vel_rmse","局部速度 RMSE (m/s)",3),
              ("yaw_end_abs_deg","末端绝对偏航漂移 (°)",1),("speed_mean","平均根速 (m/s)",3),
              ("moving_pct","根速 >0.3 m/s (%)",1)]
SMOOTHNESS = [("acceleration_p95","关节加速度 P95 (rad/s²)",1),("angle_above_5hz_pct","关节角 >5 Hz 能量 (%)",5),
              ("velocity_above_5hz_pct","角速度 >5 Hz 能量 (%)",3),("skid_mean","支撑期脚滑 (m/s)",3),
              ("frames_over_8","超 8 rad/s 帧数",1)]


def table(headers, rows):
    return ["","| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |",
            *["| "+" | ".join(map(str,row))+" |" for row in rows], ""]


def compact(value, precision, ranges):
    result = f"{value['mean']:.{precision}f}"
    if ranges:
        result += f" [{value['min']:.{precision}f}, {value['max']:.{precision}f}]"
    return result


def compare_plot(series, output):
    names = {"truth":"Reference", "full":"Framewise", "spline5":"Cubic spline",
             "talker-mean5":"Talker mean", "talker-conv5":"Talker convolution"}
    codes = [("truth","truth"),("full","raw"),("full","lowpass3")]
    codes += [(arch,"raw") for arch in ARCHITECTURES if arch!="full" and arch in series]
    labels = [names[arch]+(" + 3 Hz" if treatment=="lowpass3" else "") for arch,treatment in codes]
    fig,axes = plt.subplots(1,3,figsize=(11,3.4),sharey=True,layout="constrained")
    for ax,key,title in zip(axes,("joint_rmse","acceleration_p95","skid_mean"),
                           ("Joint RMSE (rad)","Joint acceleration P95 (rad/s²)","Stance foot speed (m/s)")):
        for i,(arch,treatment) in enumerate(codes):
            d = series[arch][treatment]["summary"][key]
            color = "#454d52" if arch=="truth" else "#117382" if arch=="full" else "#975119"
            ax.plot([d["min"],d["max"]],[i,i],color=color,lw=1.8)
            ax.scatter(d["mean"],i,s=32,color=color,zorder=2,clip_on=False)
        ax.set_yticks(list(range(len(labels))),labels=labels)
        ax.set_xlim(left=0)
        ax.set_title(title,loc="left",fontsize=11)
        ax.grid(axis="x",alpha=.22)
        ax.tick_params(axis="y",length=0)
        ax.spines[["top","right","left"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("Full Amanda recording · three training seeds",fontsize=13,fontweight="bold")
    fig.savefig(output,dpi=170,facecolor="white")
    plt.close(fig)


def run(root):
    folder = root/ALL_SENTENCES
    completed, runs = {},{}
    for arch in ARCHITECTURES:
        if (folder/arch/"evaluation.json").exists():
            completed[arch] = read_json(folder/arch/"evaluation.json")
            runs[arch] = read_json(folder/arch/"training.json")
    full = completed["full"]
    series = {"truth":{"truth":full["by_method"]["truth"]}}
    keys = [("truth","truth"), ("full","raw"), ("full","lowpass3")]
    for arch,result in completed.items():
        series[arch] = result["by_method"]
        if result["by_method"]["truth"] != full["by_method"]["truth"]:
            raise ValueError("reference motion differs between evaluations")
        if arch != "full":
            keys.append((arch,"raw"))
        for k in ("pair_hashes","split","training_seeds","steps","lr_schedule","loss_weights","foot_weight"):
            if runs[arch][k] != runs["full"][k]:
                raise ValueError(f"{arch} training setting differs in {k}")
    save_json(folder/"summary.json",dict(
        completed=list(completed), training_seeds=full["training_seeds"], per_voice=runs["full"]["split"],
        pair_sha256=runs["full"]["pair_hashes"], chunk=50,commit=15, measured_prefix_frames=10,
        group_means_and_training_seed_ranges=series))
    def label(arch,tr):
        return NAMES[arch]+(" + 离线 3 Hz" if tr=="lowpass3" else "")
    def avg(arch,tr,key):
        return series[arch][tr]["summary"][key]["mean"]
    lines = ["# Amanda 全 15 句演示 · 开环动作评测","",
             "三条配对语音都参加训练与评测。每条从头给 10 帧实测动作，随后滚动到结尾，每次预测 50 帧、提交 15 帧。"
             "滚动过程中所有动作历史来自已提交的输出。以下误差衡量同一条源视频的重现程度。","",
             "## 全段开环","",
             "每个训练种子先等权平均三个语音版本，表中为这三个均值的平均值 [最小值, 最大值]。"
             "真值行取三条语音的均值。运动误差和频谱只计实际预测帧，包含所有块交接。"
             "结构变体行使用模型直接输出，各组 evaluation.json 也记录相同的 3 Hz 后处理结果。"]
    for metrics in (KINEMATICS,SMOOTHNESS):
        lines += table(["方法"]+[title for _,title,_ in metrics],
             [[label(a,tr)]+[compact(series[a][tr]["summary"][k],n,a!="truth") for k,_,n in metrics] for a,tr in keys])
    lines += [f"对原始逐帧输出做 3 Hz 处理后，关节 RMSE 从 {avg('full','raw','joint_rmse'):.4f} 变为 "
              f"{avg('full','lowpass3','joint_rmse'):.4f} rad，支撑期脚滑从 {avg('full','raw','skid_mean'):.3f} "
              f"变为 {avg('full','lowpass3','skid_mean'):.3f} m/s。"]
    if len(completed)>1:
        alts=[a for a in completed if a!="full"]
        rm=min(alts,key=lambda a:avg(a,"raw","joint_rmse"))
        truth_acc=avg("truth","truth","acceleration_p95")
        ac=min(alts,key=lambda a:abs(avg(a,"raw","acceleration_p95")-truth_acc))
        lines+=["",f"直接输出的结构变体中，{NAMES[rm]}的关节 RMSE 最低（{avg(rm,'raw','joint_rmse'):.4f} rad）。"
               f"{NAMES[ac]}的加速度 P95 为 {avg(ac,'raw','acceleration_p95'):.1f} rad/s²，最接近真值 {truth_acc:.1f}。"
               f"该结构的支撑期脚滑为 {avg(ac,'raw','skid_mean'):.3f} m/s，末端偏航漂移为 "
               f"{avg(ac,'raw','yaw_end_abs_deg'):.1f}°，逐帧模型经 3 Hz 滤波后分别为 "
               f"{avg('full','lowpass3','skid_mean'):.3f} m/s 和 {avg('full','lowpass3','yaw_end_abs_deg'):.1f}°。"]
    compare_plot(series, folder/"open-loop.png")
    lines += ["","![全段开环关节误差、加速度和脚滑](open-loop.png)","",
              "### 演示用的三个逐帧模型检查点","",
              "每个检查点在三条语音上各滚动一次，下表对三条语音取均值。"]
    seed_metrics = [KINEMATICS[0], KINEMATICS[1], KINEMATICS[2], SMOOTHNESS[0], SMOOTHNESS[3], SMOOTHNESS[4]]
    lines += table(["训练种子","处理"]+[title for _,title,_ in seed_metrics],
                   [[seed,"直接输出" if tr=="raw" else "离线 3 Hz"]+
                    [f"{series['full'][tr]['by_seed'][str(seed)][k]:.{n}f}" for k,_,n in seed_metrics]
                    for seed in full["training_seeds"] for tr in ("raw","lowpass3")])
    lines += ["## 训练与数据","",
              "所有模型使用 v3 平滑参考的 s01–s15、169 个 Thinker token、原生 Talker 和保留停顿的配对时钟。"
              "每步从每个语音版本各采一个 100–200 帧窗口，共三个样本，带真实 10 帧动作前缀。"
              "沿用原收敛模型的两层四头、宽度 64、AdamW、零权重衰减、梯度裁剪 5，以及关节/根回归和 1/50² 速度权重。"
              "额外加速度与触地损失权重均为 0。每个训练种子从头更新 53,000 步，学习率在第 0、4,000、8,000、50,000 步依次取 0.002、0.0007、0.0002、0.00006。"
              "逐帧对照在 4090 训练，三种结构变体在本机 CPU 训练，全部开环评测使用同一 CPU 环境。"]
    lines += table(["语音种子","配对时长 (s)","总帧数","开环评分帧数","真值前缀"],
             [[s,f"{x['paired_end_s']:.3f}",x["frames"],x["frames"]-10,"0–9"] for s,x in runs["full"]["split"].items()])
    lines += table(["训练模型","设备","训练种子","每种子步数","耗时 (min)","检查点与日志"],
             [[NAMES[a],r["device"],"17 / 29 / 43",r["steps"],f"{r['elapsed_seconds']/60:.2f}",
               f"[三个检查点]({a}/checkpoints.json) · [训练日志]({a}/training.json) · [九组逐声线、逐种子评测]({a}/evaluation.json)"]
              for a,r in runs.items()])
    gpu = runs["full"]["preflight"]
    lines += [f"第 1 步开跑前 nvidia-smi 报告 {gpu['name']} 可用显存 {gpu['free_mib']:,} / {gpu['total_mib']:,} MiB，"
              f"训练期间 PyTorch 预留显存峰值 {runs['full']['peak_reserved_mib']:.0f} MiB。","",
              "## 结构与评分约定","",
              "- 逐帧模型每个 Talker 帧生成一帧动作。3 Hz 为原预测整段上的离线双程四阶 Butterworth，双程截止为 −3 dB。"
              "不跨过初始 10 帧历史取未来真值。根倾斜在滤波后重新投影到有效旋转。",
              "- 三次 B 样条每五帧从当时可见的 Thinker、Talker 与前缀生成一个 39 维控制点。均匀三次基函数在 50 Hz 上求值，"
              "将根倾斜投影并回绕偏航后逐帧计算同一损失。首组以已执行末姿态和过去五帧的斜率初始化，"
              "以后各块保留已提交控制点及其相位，因此块边界连续。每个控制点只读到该时刻为止的 Talker，Thinker 提供整段语义。",
              "- Talker 的两种独立改法保留逐帧输出。每帧取自身及之前四帧做平均，或使用从五等权开始、"
              "逐通道学习的五抽头一维因果卷积（权重非负、和为 1）。随机训练窗和滚动块均传入真实的历史 Talker，"
              "停顿帧用学习到的静音向量，当前说话标志保持二值。",
              "- 关节 RMSE 对全部预测帧和 29 轴取均方根。局部速度按偏航局部平面上的向量误差求 RMSE。"
              "偏航漂移取预测与真值逐帧偏航增量之差的累积末值，再取绝对值（°）。",
              "- 关节加速度 P95 为 29 轴全部帧的绝对二阶差分乘 50² 的第 95 百分位，使用两帧前缀计算起始差分。"
              "频谱分别报告角度与角速度的 >5 Hz 能量占比，采用 256 帧 Hann 窗、50% 重叠、逐窗去均值的 Welch 功率谱。"
              "分子累加 29 轴在 (5,25] Hz 的功率，分母累加 (0,25] Hz 的功率。",
              "- 脚滑为用 G1 正运动学求得的脚底水平滑速，在真值支撑区间和支撑脚上取均值。"
              "超速帧计任一关节绝对角速度大于 8 rad/s 的不同时间帧。","",
              "## 演示文件与历史归档","",
              "逐帧模型导出的全长 39 通道 NPZ 包含起始根位姿、0–9 帧实测历史和之后的开环预测。"
              "每个模型种子和语音种子各提供直接输出与 3 Hz 离线版本，帧 0 与对应 WAV 对齐。"
              " [演示动作与配对 WAV 索引](full/predictions.json) · [全部汇总](summary.json)","",
              "原 s11–s15 留出研究、平凡基线、滤波诊断、权重和逐次结果已归档。ZIP 内 INDEX.json 给出 60 个文件的 SHA-256。"
              " [留出实验归档](../archive/amanda-s11-s15-2026-11-22.zip)",""]
    (folder/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(folder/"report.md")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
