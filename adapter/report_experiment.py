"""Summarize each voice separately and aggregate across training seeds without pooling seed types."""

import argparse
from pathlib import Path
from statistics import mean

from .bounded_pair import ORIGINAL_SEEDS
from .pair_recording import read_json, save_json
from .paired_experiment import CONFIGS, EXPERIMENT, TRAIN_SEEDS


NAMES = {"full":"完整", "no_semantic":"去语义", "no_timing":"去时序"}
LABELS = {
    "joint_rmse":"关节 RMSE (rad)", "local_vel_rmse":"偏航局部速度 RMSE (m/s)",
    "world_vel_rmse":"世界速度 RMSE (m/s)", "yaw_end_abs_deg":"末帧绝对偏航漂移 (°)",
    "yaw_end_signed_deg":"末帧有符号漂移 (°)", "yaw_rmse_deg":"偏航轨迹 RMSE (°)",
    "speed_mean":"平均速度 (m/s)", "speed_sd":"速度标准差 (m/s)", "speed_p50":"P50 (m/s)",
    "speed_p90":"P90 (m/s)", "speed_p95":"P95 (m/s)", "stationary_pct":"低于 0.1 m/s (%)",
    "moving_pct":"高于 0.3 m/s (%)", "skid_mean":"双脚平均 (m/s)", "skid_left":"左脚平均 (m/s)",
    "skid_right":"右脚平均 (m/s)", "skid_p95":"双脚 P95 (m/s)", "frames_over_8":"超 8 rad/s 帧数",
    "max_joint_speed":"最大关节速度 (rad/s)", "seam_joint_rms":"交接关节跳变 RMS (rad)",
    "seam_truth_rms":"真值交接跳变 RMS (rad)", "seam_error_rmse":"交接跳变误差 RMSE (rad)",
}


def stats(values):
    return dict(mean=mean(values), min=min(values), max=max(values))


def summarize(rows):
    per_voice, macro, reference = {}, {}, {}
    for split in ("train","test"):
        per_voice[split], macro[split], reference[split] = {}, {}, {}
        for config in CONFIGS:
            per_voice[split][config] = {}
            by_seed = {}
            for seed in TRAIN_SEEDS:
                voice_rows = [r for r in rows if (r["split"],r["config"],r["training_seed"]) == (split,config,seed)]
                assert sorted(r["audio_seed"] for r in voice_rows) == list(ORIGINAL_SEEDS)
                by_seed[seed] = {k:mean(r["metrics"][k] for r in voice_rows) for k in LABELS}
            macro[split][config] = {k:stats([by_seed[s][k] for s in TRAIN_SEEDS]) for k in LABELS}
            for voice in ORIGINAL_SEEDS:
                group = [r for r in rows if (r["split"],r["config"],r["audio_seed"]) == (split, config, voice)]
                assert sorted(r["training_seed"] for r in group) == list(TRAIN_SEEDS)
                per_voice[split][config][voice] = {k:stats([r["metrics"][k] for r in group]) for k in LABELS}
                for r in group:
                    truth = {**r["truth"], "seam_truth_rms":r["metrics"]["seam_truth_rms"]}
                    assert reference[split].setdefault(voice, truth) == truth
    return dict(per_voice=per_voice, voice_macro_average=macro, reference=reference)


def display(key, number):
    if "pct" in key or "deg" in key or key == "frames_over_8":
        return f"{number:.1f}"
    return f"{number:.3f}"


def value(key, item):
    if isinstance(item, dict):
        return f"{display(key,item['mean'])} [{display(key,item['min'])}, {display(key,item['max'])}]"
    return display(key, item)


def table(headers, rows):
    return ["", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |",
            *["| " + " | ".join(map(str,row)) + " |" for row in rows], ""]


def report(root):
    exp, pair = root/EXPERIMENT, root/"adapter/paired-bounded-v2"
    runs, rows = [], []
    for config in CONFIGS:
        for seed in TRAIN_SEEDS:
            run = read_json(exp/config/f"train-{seed}"/"run.json")
            assert (run["config"],run["training_seed"]) == (config,seed)
            if runs:
                assert all(run[k] == runs[0][k] for k in ("steps","settings","split","versions","device"))
            runs.append(run)
            rows.extend(run["results"])
    assert len(rows) == 54
    summary = summarize(rows)
    save_json(exp/"metrics.json", dict(**summary, split=runs[0]["split"], settings=runs[0]["settings"],
              updates_per_run=runs[0]["steps"], training_seeds=TRAIN_SEEDS, audio_seeds=ORIGINAL_SEEDS, raw=rows))
    paired, checked = read_json(pair/"index.json"), read_json(pair/"validation.json")
    preds, video = read_json(exp/"predictions.json"), read_json(exp/"comparison-original-audio.json")
    per_voice = summary["per_voice"]
    macro = summary["voice_macro_average"]
    reference = summary["reference"]
    def ref_mean(split,k):
        return mean(v[k] for v in reference[split].values())
    def central(split,config,key):
        return macro[split][config][key]["mean"]
    summary_metrics = ["joint_rmse","local_vel_rmse","yaw_end_abs_deg","skid_mean","frames_over_8"]
    lines = ["# Amanda 英语走说片段 · WP4 真实数据实验", "",
             "训练 s01–s10，测试 s11–s15。原声边界为 44.615 s，最后一帧取到 59.98 s。三个语音版本共享同一条源动作。表中各训练种子的范围衡量初始化和窗口采样的变化。", "",
             "## 滚动生成结果", "",
             "每格为三个训练种子的均值 [最小值, 最大值]。总表先在每个模型内给三条语音等权，再统计三个模型。针对每条语音的结果见后文。"]
    lines += table(["片段","配置"]+[LABELS[k] for k in summary_metrics],
                   [[label,NAMES[c]]+[value(k,macro[split][c][k]) for k in summary_metrics]
                    for split,label in (("test","测试"),("train","训练")) for c in CONFIGS])
    lines += [f"完整模型在测试段的平均水平根速度为 {central('test','full','speed_mean'):.3f} m/s，真值为 {ref_mean('test','speed_mean'):.3f} m/s。"
              f"其 P95 为 {central('test','full','speed_p95'):.3f} m/s，真值为 {ref_mean('test','speed_p95'):.3f} m/s。"
              f"速度高于 0.3 m/s 的帧从真值的 {ref_mean('test','moving_pct'):.1f}% 降到 {central('test','full','moving_pct'):.1f}%，出现小步挪动。"
              f"真值支撑期间，完整模型脚底的平均水平速度为 {central('test','full','skid_mean'):.3f} m/s，同口径真值为 {ref_mean('test','skid_mean'):.3f} m/s。", "",
              f"去语义的关节 RMSE 从训练段 {central('train','no_semantic','joint_rmse'):.3f} rad 增至测试段 {central('test','no_semantic','joint_rmse'):.3f} rad，"
              f"在三种配置中训练至测试的差距最大。完整模型分别为 {central('train','full','joint_rmse'):.3f} 和 {central('test','full','joint_rmse'):.3f} rad。"
              f"去时序在测试段高于 0.3 m/s 的帧占 {central('test','no_timing','moving_pct'):.1f}%，其较低的局部速度误差与明显偏窄的速度分布同时出现。"
              "这些数值只覆盖 Amanda 同一段视频中留出的五句话。", "",
              "## 重合成、时长与关节检查", "",
              "窗口 1 原合成脚本沿用同一英文台词、提示音频和模型。每次 Qwen 启动前记录了 4090 的空闲显存和计算进程。每条新 WAV 用 WhisperX 英文模型在 CPU 上重新对齐。"
              "原始 45 份音频、文本、隐藏状态及状态记录均与各自发布清单的 SHA-256 相符。"]
    lines += table(["原版本","最终种子","尝试","各次固定停顿后的块时长比（合成/原声）"],
                   [[slot,selection["used_seed"],len(selection["attempts"]),
                     " / ".join(f"{a['seed']} → "+", ".join(f"{x:.3f}" for x in a.get("ratios",[]))+
                              (" ✓" if a["accepted"] else " ×") for a in selection["attempts"])]
                    for slot,selection in paired["selections"].items()])
    pauses = read_json(pair/paired["versions"][0]["timeline"])["pauses"]
    inside = [p for p in pauses if p["kind"]=="within_sentence"]
    between = [p for p in pauses if p["kind"]=="between_sentences"]
    lines += [f"保留 {len(inside)} 处句内停顿，共 {sum(p['samples'] for p in inside)/24000:.3f} s，以及 {len(between)} 处句间停顿，共 {sum(p['samples'] for p in between)/24000:.3f} s。"
              "在每个受保护停顿两侧的词边界剪开原生合成 WAV，按样本插入零值 PCM。保留段的音频与原文件逐样本相等，Talker 只取原生整数行，Thinker 按句逐元素相等。"
              "同一连续说话块内沿相邻词界重新分配动作时长，固定两端，所有动作分段斜率均在 0.5–2 之间。表中最后一列给出动作词界相对新音频词界的最大偏移。"]
    lines += table(["语音种子","总帧数","WAV (s)","最小/最大比例","最大关节速度 (rad/s)","超 8 帧","最大词界调整 (s)"],
                   [[v["seed"],v["frames"],f"{v['duration_s']:.3f}",f"{v['min_rate']:.3f} / {v['max_rate']:.3f}",
                     f"{v['spike_stats']['max_rad_s']:.3f}",v["spike_stats"]["frames_over_8"],f"{v['max_adjusted_word_anchor_s']:.3f}"]
                    for v in paired["versions"]])
    raw = checked["original_motion_spikes"]
    lines += [f"原始 Task C 动作已有 {raw['frames_over_8']} 帧超过 8 rad/s。原动作和三条配对的最高峰均出现在前导静音第 {raw['peak_frame']} 帧，"
              f"即 1.16 s 的右肩俯仰（{raw['max_rad_s']:.3f} rad/s）。本次依用户要求统计原始运动和预测中的尖峰，跟踪输入保留实测值。"
              "各句最终种子、替换来源、原生文件、全部尝试和哈希可追溯。"
              " [配对索引](../paired-bounded-v2/index.json) · [声学与动作核验](../paired-bounded-v2/validation.json) · [新种子选择记录](../../scripted-speech-replacements/selections.json)", "",
              "## 切分与训练设置", "",
              "取离原声 45 s 最近的句首 s11。s10 末尾到 s11 开口的静音归训练区。所有时间区间左闭右开，配对测试从该句首之后的第一格 50 Hz 采样点开始。"]
    lines += table(["语音种子","s11 配对句首 (s)","首个测试帧 / 时间 (s)","计分训练帧","测试帧","配对结束 (s)"],
                   [[s,f"{v['paired_boundary_s']:.3f}",f"{v['first_test_frame']} / {v['first_test_grid_s']:.2f}",
                     v["train_frames_scored"],v["test_frames"],f"{v['paired_end_s']:.3f}"] for s,v in runs[0]["split"].items()])
    lines += ["每种配置使用训练种子 17、29、43。同一随机种子共享公共层初值和窗口采样序列。每次更新三条语音各取一窗，长度均匀采样 100–200 帧，窗口位置分别采样，附真实 10 帧前缀和同段 Talker。"
              "Thinker 使用当前划分内的完整台词，在训练与测试间按句切开。去时序一并移除 Talker、可学习静音向量和说话标志。", "",
              f"全部在 CPU 上从头训练 {runs[0]['steps']} 次更新，2 层、4 头、宽 64，AdamW 学习率 0.002，权重衰减 0，梯度裁剪 5。"
              "沿用已验收损失，关节和根节点使用 L2，关节角、根倾斜和高度的一阶差分速度误差均方乘以 1/50²。脚接触损失采用已有默认权重 0。"
              "固定末步权重，未按测试成绩挑选配置、权重或展示种子。训练和测试均整段滚动，只在开始给一次真值前缀，每块预测 50 帧、提交 15 帧。", "",
              "## 指标口径", "",
              "- 关节误差按所有帧 × 29 个角度的标量 RMSE。水平速度误差为二维向量误差平方范数的均值开方。速度分布取每帧水平速度模长。",
              "- 偏航从相同世界位姿逐帧积分。有符号末帧漂移、绝对末帧漂移和轨迹 RMSE 均使用连续展开角，保留累计完整转圈。",
              "- 脚底打滑使用真值的左右脚支撑标签。两端鞋底高度均不超过 0.025 m，上一姿态最低鞋底材料点的三维速度不超过 0.10 m/s。用同一 G1 MuJoCo 模型正运动学，在这些区间分别测量预测和真值的鞋底材料点水平速度。双脚同时支撑时分别计入。",
              "- 尖峰按 50 Hz 一阶关节差分统计。任一关节绝对速度超过 8 rad/s 则该帧计一次，包含从真值前缀末帧到首个预测帧的过渡。块交接跳变按每 15 个提交帧的相邻两帧计算。",
              "- 跨语音汇总的帧数为三条片段的平均帧数，因此可有小数。下面按语音给出三次训练的均值和范围。真值对同一语音固定。"]
    groups = [
        ("角度、根速度误差",["joint_rmse","local_vel_rmse","world_vel_rmse"],False),
        ("偏航漂移",["yaw_end_signed_deg","yaw_end_abs_deg","yaw_rmse_deg"],False),
        ("根速度分布",["speed_mean","speed_sd","speed_p50","speed_p90","speed_p95"],True),
        ("根速度区间占比",["stationary_pct","moving_pct"],True),
        ("支撑期脚底打滑",["skid_mean","skid_left","skid_right","skid_p95"],True),
        ("关节尖峰",["frames_over_8","max_joint_speed"],True),
        ("块交接",["seam_joint_rms","seam_truth_rms","seam_error_rmse"],False),
    ]
    for split, label in (("test","测试"), ("train","训练")):
        lines += ["",f"## {label}段逐语音结果"]
        for title, keys, show_truth in groups:
            lines += ["",f"### {title}"]
            data = []
            for voice in ORIGINAL_SEEDS:
                if show_truth:
                    data.append([voice,"真值"]+[value(k,reference[split][voice][k]) for k in keys])
                for config in CONFIGS:
                    data.append([voice,NAMES[config]]+[value(k,per_voice[split][config][voice][k]) for k in keys])
            lines += table(["语音种子","配置"]+[LABELS[k] for k in keys],data)
    lines += ["## 动作交付与原声视频", "",
              f"完整模型导出 {len(preds['predictions'])} 份测试动作，每份含 39 通道、50 Hz、关节名、紧邻首帧之前的世界系根位置和 wxyz 四元数。"
              "九份与从检查点重跑的输出逐元素相等，也已用窗口 1 的转换器转成 SuperMimic 参考并回编码。"
              " [动作与校验索引](predictions.json) · [逐运行和汇总数值](metrics.json)", "",
              f"对照视频左侧为 Task C 真值，右侧为事先选定的训练种子 {video['training_seed']}、语音种子 {video['audio_seed']} 的完整模型。"
              "用两边相同的固定机位和地板比例。先在配对时钟累计预测根轨迹，再用逐帧源时间映回原声时钟，位置和关节线性插值，根四元数球面插值。"
              f"取原声 [44.620, 60.000) s，共 {video['frames']} 帧，{video['duration_s']:.2f} s。MP4 中音轨经无损编码，解码结果与原 WAV 对应 PCM 逐样本相等。"
              " [原声对照视频](comparison-original-audio.mp4) · [视音频校验](comparison-original-audio.json)",""]
    (exp/"report.md").write_text("\n".join(lines), encoding="utf-8")
    print(exp/"report.md", flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    report(p.parse_args().root)
