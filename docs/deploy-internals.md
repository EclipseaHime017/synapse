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
| `state_machine.py` | 状态机：ZERO_TORQUE → STAND_UP → STAND → PRE_TRACK → TRACK → POST_TRACK → STAND；任何故障进入 DAMP；DAMP 中按 START 满足条件时重新站起，Ctrl+C 引起的 DAMP 不可恢复 |
| `safety.py` | 故障检测：倾斜、lowstate 超时、NaN、关节越限、电机过温、目标偏差过大、控制周期超时；另做 TRACK 入口检查 |
| `robot_io.py` | DDS 收发（CRC、mode_pr=PR、mode_machine 回填、MotionSwitcher）；另有 `FakeG1Interface` 供测试使用 |
| `configs/deploy.yaml` | 时序、站立增益、安全阈值、关节限位、按键映射 |
| `run.py` | 主循环；`--auto` 为无人值守流程（站起 → 跑一遍 → 回站立并保持） |
| `sound.py` | 音频：启动前剪成和动作逐帧对齐的 WAV，在单独的线程里用系统播放器播放；任何失败只打印提示 |
| `setup/deploy.sh` | 重建 `envs/deploy` 环境 |
| `../cli/run.py` | `./run.sh`：选策略、找音频、检查环境和网口，然后启动 `run.py` |

## 环境
`envs/deploy`（Python 3.12）已经建好，路径是相对的，跟 `envs/sim` 一样可以随仓库一起移动。其中 CycloneDDS 0.10.2 没有对应的 wheel，C 库是从源码编译进 `envs/deploy/opt/` 的。复制到其他机器后可以直接用，要求 x86_64、glibc ≥ 2.34（Ubuntu 22.04+）。CycloneDDS 打了两处补丁：配置日志的缓冲区越界（Ubuntu 24.04+ 编译会崩溃），以及 glibc 2.38 的 `__isoc23_*` 符号。不满足要求的机器（如 G1 自带的 aarch64 Jetson）在本机重建（需要联网、python3-venv、git、cmake、gcc）：
```bash
bash setup/deploy.sh [python3] [envs/deploy]
```

## 桌面演练（不需要机器人）
`./run.sh reze/stable --fake` 在假机器人上跑完整个自动流程。每次运行前会自动跑部署代码的单元测试。

## 对动作的要求
- 动作首尾都要落在默认站姿：`./train.sh prepare` 和 `cut` 默认会加上站立过渡。
- 首帧离站姿超过 0.15 rad 会拒绝开始。只有在吊架上才能加 `--first-frame`，先把机器人插值到首帧姿态。

## 真机操作
从开机、接网线、验证通信到启动、运行和结束的完整步骤见 [deploy.md](deploy.md)。

遥控器按键：START 站起，A 开始当前片段，B 中途放弃（平滑回到站姿），上/下 切换片段，SELECT 随时进入阻尼；阻尼中按 START，在机身竖直、状态正常时从当前姿态重新站起。在终端按 Ctrl+C 也会进入阻尼，这种阻尼不能恢复，1 秒后程序退出。

每次运行的日志写到 `runs/deploy/<时间戳>/`：`log.npz` 是逐拍的状态、指令、观测、动作和耗时，`session.json` 记录配置、ONNX 的 sha 和事件。

## 已知事项
- 站立增益（腿 100/150/40，腰 60/40，臂 40）取自宇树的示例。策略增益来自 ONNX，用的是训练时的值，比站立增益软。PRE_TRACK 和 POST_TRACK 会在 0.5 s / 1 s 内把增益平滑过渡过去。
- 策略输出的目标位置不按关节限位裁剪，只限制在“限位 ±0.5 rad”以内。训练时目标就允许越过限位，amanda04 片段中最多越过 0.31 rad。
- 旧版导出的 ONNX 元数据只保留 3 位小数，动作缩放的误差 ≤0.0005，折合目标误差 <0.1°。新导出的 ONNX 另外带有 `goal_num_frames`、`goal_frame_stride`、`control_dt`、`motion_frames` 字段；旧文件会回退到同目录下的 `training-config.json`。
- 片段中 |q_target − q| 的仿真峰值约为 1.03 rad，触发 DAMP 的阈值是 1.5 rad。真机误差如果更大，要先看日志再决定是否调整这个阈值。
