# synapse：视频 → G1 动作 → 策略 → 真机

把一段舞蹈视频变成 Unitree G1（29 自由度，橡胶手）能跳的策略。两个脚本：

| 脚本 | 在哪里用 | 做什么 |
|---|---|---|
| `./test.sh` | 接机器人的电脑 | 跳舞之前的检查：链路、遥控器按键、站立 |
| `./run.sh` | 接机器人的电脑 | 在 G1 上运行策略 |
| `./train.sh` | 训练机 | 导入视频、重定向、训练、仿真评测 |

## 运行

```bash
./run.sh                            # 主页（终端菜单）：选项目、选策略加载，站起、跳；跳完由站立策略站着，接着选下一个
./run.sh list                       # 有哪些策略（* 默认，♪ 播放音频）
./run.sh reze/stable                # 无人值守：站起 → 跑完 → 回到站立；只写 reze 用默认策略
./run.sh --ckpt 路径/xxx.onnx       # 任意位置的检查点：.onnx、.pt 或整个目录
./run.sh --fake                     # 没有机器人，桌面演练（也可以加策略名）
./run.sh reze/stable <素材>/<策略> --manual   # 一次装两个，遥控器上/下键切换
```

站立、跳舞之间由站立策略 `policies/stand/` 保持平衡。它要和舞蹈策略一起复制到接机器人的电脑上，在训练机上用 `./train.sh stand` 训练（PPO，约 35 分钟）。

## 上机流程

在接机器人的电脑上、项目根目录下，机器人挂在吊架上。每步的判断标准和出问题怎么办见 [docs/deploy.md](docs/deploy.md)。

1. 网线接好，网口配 192.168.123.x/24（不能是 .161、.164），`ping 192.168.123.161` 能通。
2. `./test.sh link`：只收不发。摘要里 `rt/lowstate` 几百 Hz，`age p99` 几毫秒。
3. 遥控器 L2+R2 进调试模式（关节变软），`./test.sh buttons`：依次按 START、A、SELECT，每次打印 `remote: … pressed`；结束时 `rt/lowcmd from other programs: 0`，`pelvis tilt` 接近 0°。
4. `./test.sh stand`：3 s 后站起，出现 `BALANCE stand/ppo` 后慢慢放松吊绳，应自己站住；吊架承重后 Ctrl+C。
5. 新策略第一次上机：`./run.sh <素材>/<策略> --manual`，START 站起，悬空按 A 看动作方向和节奏，再着地跳。
6. 跳舞：`./run.sh` 主页（`l` 加载、`s` 站起、`a` 跳），或 `./run.sh <素材>/<策略>` 无人值守。
7. 结束：吊架承重，Ctrl+C（主页 `q` `y`），阻尼 1 s 后退出；重启机器人回到出厂运控。

有危险随时按遥控器 SELECT（主页 `d`）或 Ctrl+C 阻尼。加载时打印 `WARNING clip … IK branch jump` 的策略不要上机。

**音频**：把文件放到 `resources/<素材>/audio.wav`（也可以是 mp3 等，需要 ffmpeg），在策略的 `policy.yaml` 里写 `sound: true`，运行时由机器人自己的扬声器和动作同步播放（经 G1 的语音服务）。接机器人的电脑不出声，`--fake` 没有声音。
- 音乐默认从舞蹈开始时响起，前面的站立过渡不出声。要提前或推后，在 `resource.yaml` 里写 `audio: {file: audio.wav, start_s: 0.2}`，单位秒，正数推后；音频文件本身已包含 3.5 秒站立过渡的写 `start_s: -3.5`。
- 音量、延迟在 `configs/deploy.yaml` 的 `sound` 段：`volume` 为 0–100；声音比动作晚就调大 `latency_s`。
- 找不到文件、机器人语音服务不响应或播放出错时只打印提示，策略照常运行。

## 训练

```bash
./train.sh new reze --video ~/reze.mp4      # 1. 建素材（视频有声音时一起提取成 audio.wav）
./train.sh prepare reze                     # 2. 人体估计 → 重定向 → 手臂避让 → 修落脚点、加站立
./train.sh preview reze                     #    看动作对不对
./train.sh reze                             # 3. 训练、登记、评测（显存被占用时自动等待）
./train.sh play reze/stable                 #    看策略在仿真里的效果
```

其他常用：

```bash
./train.sh reze --name kick --set foot-flat-weight=3 --iters 12000   # 改配方里的选项，另存一个策略
./train.sh eval reze/stable reze/kick                                # 4 种工况 × 10 个种子，放在一张表里比
./train.sh play reze/kick --compare reze/stable --slow
./train.sh cut reze/ready 0 11 --name intro                          # 从完整版截一段，自动加站立
./train.sh stand                                                     # 站立策略（PPO，约 35 分钟），登记为 stand/ppo
```

已有重定向好的 G1 动作时，第 1 步用 `--motion x.npz`（50 Hz）或 `--motion x.csv --fps 30`。
名字里 `素材/版本` 指动作（prepare、preview、cut、训练），`素材/策略` 指策略（play、eval、run.sh）。

## 目录

| 目录 | 内容 | 进 git |
|---|---|---|
| `resources/<素材>/` | `resource.yaml` 登记来源、音频、各动作版本怎么来的；`source/` 原文件，`work/` 中间结果，`versions/` 动作，`audio.wav` 配乐 | 只有 reze 的 yaml |
| `policies/<素材>/<策略>/` | `policy.yaml` 默认策略、音频开关、来历，直接手改；`eval.yaml` 评测结果；`checkpoint-*/` 权重和 ONNX | 只有 reze/stable 的 yaml |
| `configs/` | `deploy.yaml` 机器人参数（增益、安全阈值、按键），`train.yaml` 训练配方 | 是 |
| `src/` | `motion` 重定向，`train` 训练，`eval` 仿真评测和渲染，`deploy` 实机，`cli` 三个脚本的命令 | 是 |
| `third_party/` | mjlab、SuperMimic（SuperMimic 有本项目的改动） | 是 |
| `setup/`、`tests/`、`docs/` | 环境安装脚本；单元测试；说明文档 | 是 |
| `runs/`、`outputs/`、`archive/`、`logs/` | 仿真和部署日志；视频；旧实验；进度总结和上机反馈 | 否 |
| `envs/`、`runtime/`、`models/`、`cache/` | Python 环境、第三方模型、缓存 | 否 |

动作项目只留在本机，仓库里只有 reze 的说明文件作为配置示例（不含视频、动作和权重）。`resources/` 和 `policies/` 要自己备份。

**把新策略带到接机器人的电脑**：复制 `policies/<素材>/<策略>/`；要播放音频再复制 `resources/<素材>/` 里的 `resource.yaml` 和 `audio.wav`。第一次要复制整个项目（含 `envs/deploy`、`runtime/`）。

单元测试：`PYTHONPATH=src envs/sim/bin/python -m unittest discover -s tests`（换成 `envs/deploy` 时跳过重定向部分）。给编程助手的约定见 [AGENT.md](AGENT.md)。
