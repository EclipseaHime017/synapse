# 实机部署内部说明（src/deploy）

把训练产物里的 `policy_motion.onnx` 部署到 Unitree G1（29 自由度，腰部未锁，灵巧手不控制）上运行。

流程沿用宇树 unitree_rl_gym `deploy_real` 的方案：零力矩 → 插值站起 → 站立保持 → 跑策略 → 回到站立；故障时进入阻尼。通信走 unitree_sdk2_python 的 DDS 话题 `rt/lowstate` / `rt/lowcmd`。

## 部署拓扑
- **远程部署（主方案）**：本程序跑在远端 PC 上，PC 用网线接入机器人内网（192.168.123.x），直接收发 DDS。机器人上的电脑只负责网络，不需要运行我们的任何程序。
- **机载部署（保留）**：同一套代码，在机器人上可以登录的那台电脑上运行，只需更换 `--net`。在那台电脑上用 `setup/deploy.sh` 建环境，传入它自己的 python3（≥3.8）。

## 目录
| 文件 | 作用 |
|---|---|
| `policy.py` | 读取 ONNX 元数据（kp/kd、默认姿态、action_scale、关节顺序），从 ONNX 中读回内置的参考轨迹，执行推理 |
| `observation.py` | 用 IMU、关节读数重建训练时的观测：10 帧 term-major 历史，10 帧步长为 5 的目标窗口，锚点 rot6d；在 TRACK 入口做一次 yaw 对齐 |
| `state_machine.py` | 状态机：ZERO_TORQUE → STAND_UP → STAND → PRE_TRACK → BALANCE（站立策略）→ TRACK → POST_TRACK → STAND → PRE_TRACK → BALANCE（`clip_end: stand_policy` 时 TRACK 直接 → BALANCE）；没有站立策略时，以及首尾不是静止站姿的片段，走 STAND → PRE_TRACK → TRACK → POST_TRACK → STAND；任何故障进入 DAMP；DAMP 中按 START 满足条件时重新站起，Ctrl+C 引起的 DAMP 不可恢复 |
| `menu.py` | 主页（curses，独立线程）：选项目、选策略，在后台线程加载（ONNX、参考表、音乐），主循环每 5 拍发布一次状态；两个线程都降为普通优先级 |
| `safety.py` | 故障检测：倾斜、lowstate 超时、NaN、关节越限、电机过温、目标偏差过大、控制周期超时；另做 TRACK 入口检查和电机温度预警 |
| `robot_io.py` | DDS 收发（CRC、mode_pr=PR、mode_machine 回填）。发指令前先听 1 s `rt/lowcmd`，有别人在发就不启动；MotionSwitcher 的模式名只作参考，因为调试模式下它仍报 `ai`。另有 `FakeG1Interface` 供测试使用 |
| `configs/deploy.yaml` | 时序、站立增益、安全阈值、关节限位、按键映射 |
| `run.py` | 主循环；`--menu` 为主页，`--auto` 为无人值守流程（站起 → 跑一遍 → 回站立并保持；不给 `--clip` 时只站立），`--listen-only` 只收不发，按键只打印不执行 |
| `sound.py` | 音频：启动前剪成和动作逐帧对齐的 WAV（16 kHz 单声道），交给扬声器进程；任何失败只打印提示 |
| `speaker.py` | 扬声器进程：单独的进程，通过 DDS 调 G1 语音服务的 `PlayStream`，每段 0.5 s、最多提前 1 s 发送，停止时调 `PlayStop`。不碰电机，也不占控制循环 |
| `setup/deploy.sh` | 重建 `envs/deploy` 环境 |
| `../cli/run.py` | `./run.sh`：不写策略进主页；写了就无人值守跑一遍。找音频、检查环境和网口，然后启动 `run.py` |
| `../cli/robot_test.py` | `./test.sh link / buttons / stand`：同样的环境和网口检查，然后以 `--listen-only` 或不带舞蹈的 `--auto` 启动 `run.py` |

## 环境
`envs/deploy`（Python 3.12）已经建好，路径是相对的，跟 `envs/sim` 一样可以随仓库一起移动。其中 CycloneDDS 0.10.2 没有对应的 wheel，C 库是从源码编译进 `envs/deploy/opt/` 的。复制到其他机器后可以直接用，要求 x86_64、glibc ≥ 2.34（Ubuntu 22.04+）。CycloneDDS 打了两处补丁：配置日志的缓冲区越界（Ubuntu 24.04+ 编译会崩溃），以及 glibc 2.38 的 `__isoc23_*` 符号。不满足要求的机器（如 G1 自带的 aarch64 Jetson）在本机重建（需要联网、python3-venv、git、cmake、gcc）：
```bash
bash setup/deploy.sh [python3] [envs/deploy]
```

## 桌面演练（不需要机器人）
`./run.sh --fake`（主页）或 `./run.sh reze/stable --fake`（自动流程）在假机器人上运行。每次运行前会自动跑部署代码的单元测试。假机器人没有物理，平衡策略在上面没有意义，所以不运行站立策略，只用 PD 站立；`--stand-policy stand` 可以强制运行。

## 对动作的要求
- 动作首尾都要落在默认站姿：`./train.sh prepare` 和 `cut` 默认会加上站立过渡。
- 首帧离站姿超过 0.15 rad 会拒绝开始。只有在吊架上才能加 `--first-frame`，先把机器人插值到首帧姿态。

## 真机操作
从开机、接网线、验证通信到启动、运行和结束的完整步骤见 [deploy.md](deploy.md)。

BALANCE（站立是一个状态，没有时长）：
- 站立策略 `policies/stand/<名字>/…/policy_stand.onnx` 由 `./train.sh stand`（`src/train/stand.py`）用 PPO 训练：mjlab 的 G1 平地速度任务，速度指令固定为 0，没有参考、没有时钟，回合超时按无限时域自举，所以站多久都一样。复位时偏离站姿（关节 ±0.1 rad、速度随机），每 1–3 s 推一次，PD 增益 ±25%。
- 它的输入正是舞蹈策略的本体部分：同样 5 项、同样 10 帧历史、term-major 排列，共 930 维；默认姿态、kp/kd、action_scale 也和舞蹈相同（共用 mjlab 的 G1 常量）。
- 按 A：本体历史和上一拍动作原样交给舞蹈策略，参考从首部静止段的最后一帧开始（`motion_span`），中间没有 PD 和增益过渡。
- 结尾看 `control.clip_end`。`pd`（默认）：播到最后一帧，POST_TRACK 回 PD 站姿，`balance_delay_s` 后经 PRE_TRACK 交给站立策略（新的历史），和站起后一样。`stand_policy`：跳到尾部静止段的第一帧就把历史交回站立策略，没有 PD。
- 片段首/末帧离默认姿态 ≤`entry_max_first_frame_offset` 且关节速度 ≤0.05 rad/s 才算静止站姿；不是的那一端走 PD。
- 没有站立策略时（`stand_policy: none` 或这台电脑上没有）只有 PD 站立，片段整段播放。
- 电机温度到 `warn_motor_temp_c`（70 °C）提示一次、之后每升 5 °C 再提示，不再开始新的舞，站立继续；`max_motor_temp_c`（85 °C）阻尼。

遥控器按键：START 站起，A 开始当前片段，B 中途放弃（平滑回到 PD 站姿；在 BALANCE 中按 B 则停在 PD 站姿，按 START 交回站立策略），上/下 切换片段，SELECT 随时进入阻尼；阻尼中按 START，在机身竖直、状态正常时从当前姿态重新站起。在终端按 Ctrl+C 也会进入阻尼，这种阻尼不能恢复，1 秒后程序退出。

每次运行的日志写到 `runs/deploy/<时间戳>/`：`log.npz` 是逐拍的状态、指令、观测、动作和耗时，`session.json` 记录配置、ONNX 的 sha 和事件。

## 已知事项
- 站立增益（腿 100/150/40，腰 60/40，臂 40）取自宇树的示例。策略增益来自 ONNX，用的是训练时的值，比站立增益软。PRE_TRACK 和 POST_TRACK 会在 0.5 s / 1 s 内把增益平滑过渡过去。PD 站立只是站起后到策略接管之间的 1 s，它不平衡。
- 站立策略没有位置输入（训练也没有），长时间站立可能慢慢挪位置或转向，它不会走回原处；场地要留余量。
- 日志每 5 分钟写一个分段（`log-000.npz`…，在后台线程写），长时间运行内存不会一直涨。
- 策略输出的目标位置不按关节限位裁剪，只限制在“限位 ±0.5 rad”以内。训练时目标就允许越过限位，amanda04 片段中最多越过 0.31 rad。
- 旧版导出的 ONNX 元数据只保留 3 位小数，动作缩放的误差 ≤0.0005，折合目标误差 <0.1°。新导出的 ONNX 另外带有 `goal_num_frames`、`goal_frame_stride`、`control_dt`、`motion_frames` 字段；旧文件会回退到同目录下的 `training-config.json`。
- 片段中 |q_target − q| 的仿真峰值约为 1.03 rad，触发 DAMP 的阈值是 1.5 rad。真机误差如果更大，要先看日志再决定是否调整这个阈值。
