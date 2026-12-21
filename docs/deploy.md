# G1 上机步骤

所有命令都在接网线的电脑上、项目根目录下执行（机器人上不运行我们的程序）。第 2–4 步的检查用 `./test.sh`，跳舞用 `./run.sh`。`./run.sh` 不带策略名是主页（终端菜单），在里面选择加载；`<策略>` 写 `reze/stable` 这样的名字，`./run.sh list` 查看全部；不在策略库里的检查点用 `--ckpt 路径`。

这台电脑上要有站立策略 `policies/stand/`（和舞蹈策略一起复制过来）。

1. **链路**：
   - 网线插着的有线网口配好 192.168.123.x/24，不能是 .161 或 .164。没配过：`ip -br link` 找到插上网线后变为 UP 的网口，再 `sudo ip addr add 192.168.123.222/24 dev <网口>`；
   - `ping -c3 192.168.123.161` 能通。
   - 程序会自动找到这个网口并检查链路；有多个时加 `--net <网口>`。
2. **只收状态，不发指令**：`./test.sh link`（默认 10 s），看退出时打印的摘要：
   - `rt/lowstate … Hz` 稳定在几百 Hz；`age p99` 为几毫秒，超过 50 ms 运行时会进入阻尼；
   - `max motor temp` 合理；还没进调试模式时 `rt/lowcmd from other programs` 不为 0（出厂运控在发）；
   - 打印 `no rt/lowstate within 5 s`：网口名错、机器人未启动完成，或防火墙拦了 UDP。
3. **进入调试模式，查按键**：机器人在吊架上，按遥控器 L2+R2，关节变为阻尼。运行 `./test.sh buttons`（默认 20 s），期间依次按 START、A、SELECT：
   - 终端依次出现 `remote: start pressed -> stand_up`、`remote: A pressed -> play`、`remote: select pressed -> damp`；只打印，不发指令，机器人不动；
   - 结束时 `rt/lowcmd from other programs` 必须为 0；
   - `pelvis tilt` 接近 0°。吊歪了（如 50°）按 START 会直接 `DAMP: tilt`：先把机器人吊正。
4. **站立测试**（不跳舞）：`./test.sh stand`
   - 3 s 后站起，2.5 s 内到默认姿态：两膝微屈、左右对称，没有关节反向或顶到限位；有异常立即按 SELECT；
   - 再过约 1.5 s 终端显示 `BALANCE stand/ppo` 和 `auto: stand only: the stand policy keeps the robot standing`；
   - 脚着地后慢慢放松吊绳：应自己站住、不挪步，轻推能站回；站不住就收紧吊绳按 SELECT；
   - 结束：吊架承重，Ctrl+C。加秒数（`./test.sh stand 60`）到时自动阻尼。
5. **分步验证**（新机器人或新策略第一次上机时做，手动按键）：`./run.sh <策略> --manual`
   1. 启动后为零力矩，关节可以用手晃动。
   2. 按 START：站起，约 4 s 后终端显示 `BALANCE stand/ppo`：站立策略接管。
   3. 站立时拔掉网线，记录机器人的反应（保持姿态、变软还是阻尼），并确认一种不依赖网线的急停方法。插回网线后 Ctrl+C，重新启动程序。
   4. 悬空时按 A：终端依次显示 `TRACK`、`POST_TRACK (clip end)`、`STAND`，约 1.5 s 后 `BALANCE stand/ppo`。动作方向和节奏应与参考视频一致。
   5. 脚着地，在 `BALANCE` 下慢慢放松吊绳，站稳后按 A。站不住就收紧吊绳按 B（回到 PD 站立）。
6. **正式运行：主页** `./run.sh`
   - 启动后零力矩。`l` 选项目、选策略、Enter 加载；`s` 站起，约 4 s 后状态行显示 `策略保持平衡站立`，放松吊绳。
   - `a` 开始跳；跳完先回到 PD 站姿，约 1.5 s 后站立策略接管，回到主页：`a` 再跳一次，↑↓ + Enter 换成已加载的另一个，`l` 再加载新的。不用阻尼、不用重启。跳舞时不能加载。
   - `b`：跳舞中停下（平滑回到 PD 站姿，1 s 后交回站立策略）；站立中改为 PD 站立（要扶），`s` 交回策略。`d` 阻尼。`q` 再按 `y` 退出（退出即阻尼）。遥控器照常可用。
   - 状态行有倾斜和最热电机的温度。到 70 °C 显示 `电机过热`：继续站立，但不能开始新的舞，扶好让它降温；85 °C 阻尼。
   - 站立策略是 `configs/deploy.yaml` 里的 `control.stand_policy`（`stand`），启动时打印 `stand policy stand/ppo`。找不到时程序不启动；`--stand-policy none` 才只用 PD 站立（不平衡，要一直扶着或吊着），每段舞整段播放、前后走 PD。
   - 跳舞时跳过动作开头的静止站姿（站立策略已经站着），从过渡段开始，播到最后一帧。结束方式是 `control.clip_end`：`pd`（默认）先回 PD 站姿再交给站立策略；`stand_policy` 在结尾静止段的第一帧直接交给站立策略（reze 深蹲站起后腿还没跟上时，这样交接左踝误差接近阻尼阈值）。
   - 首尾不是静止站姿的动作（如 reze/footlock）在主页显示 `前后是 PD 站立，要扶`：先 `b` 再 `a`。
   - `policy.yaml` 里 `sound: true` 的策略由机器人自己的扬声器同步播放音频，启动时打印 `sound: robot speaker ready, volume N`；声音比动作晚就调大 `configs/deploy.yaml` 的 `sound.latency_s`，音量是 `sound.volume`。出现 `without music`、`sound off` 或 `robot speaker not available` 表示没有声音，动作不受影响。
7. **无人值守**：`./run.sh <策略>`
   - 时间线：0 s 零力矩 → 3 s 站起 → 7 s 站立策略接管（`BALANCE`），在这 5 s 里放松吊绳（不够就调大 `control.auto.settle_s`）→ 约 12 s 开始动作 → 跳完回到 PD 站姿，约 1.5 s 后站立策略接管，打印 `auto: clip done, the stand policy keeps the robot standing`。
   - 打印 `play refused` 时每秒重试一次（机器人还在晃、倾斜超过 8° 时也会这样），10 s 后放弃并保持站立。首尾不是静止站姿的动作不能无人值守，用主页。站立中按 B：不再开跳，保持 PD 站立。
8. **结束**：
   - 先让吊架承重，再按 Ctrl+C（主页按 `q` `y`），程序阻尼 1 s 后退出；
   - 把退出摘要的 `link`、`robot` 两行和第 2 步的结果对比；日志在 `runs/deploy/<时间>/`；
   - 重启机器人，回到出厂运控。

**中断**（任何时候都可以）：

| 情况 | 操作 | 结果 |
|---|---|---|
| 动作不对，但机器人站得稳 | 遥控器 B（主页 `b`） | 1 s 内平滑回到 PD 站姿，再过 1 s 站立策略接管 |
| 策略站立时晃得厉害 | 遥控器 B（主页 `b`） | 回到 PD 站姿并保持（不平衡，要扶）；START（主页 `s`）交回策略 |
| 电机过热预警 | 扶好或挂回吊架，等温度降下来 | 继续站立，但不开始新的舞 |
| 有危险 | 遥控器 SELECT（主页 `d`），或终端 Ctrl+C | 立即阻尼，机器人变软下沉。SELECT 后程序不退出，可以按 START 恢复站立；Ctrl+C 阻尼 1 s 后退出 |
| 网线断、电脑死机、程序卡住 | 第 5.3 步确认的独立急停 | 程序的指令已经到不了机器人 |

阻尼和 PD 站立时机器人都站不住：没有把握时保持吊绳挂着；动作不对但机器人还稳时，优先按 B。

**阻尼后恢复**：先让吊架承重，并按下表排除阻尼原因。
- **SELECT 或故障引起的阻尼**：按遥控器 START，从当前姿态用 2.5 s 站起，之后可以按 A 重跑。需同时满足：已阻尼 1 s 以上、状态正常（不超时、关节不越限、电机不过温）、机身倾斜小于 20°。所以摔倒躺在地上时不会被拉起来，要先挂回吊架扶正。不满足时终端打印 `stand_up refused: <原因>`。
- **Ctrl+C 引起的阻尼**：不能恢复，程序会退出，重新运行即可。机器人仍在调试模式，不用再按 L2+R2；重新运行后所有状态都会重新初始化。

**运行中出现 `DAMP: <原因>`**：J 是宇树电机编号。

| 原因 | 先查 |
|---|---|
| `lowstate stale` | 网线、电脑负载（看摘要里的 `age`） |
| `tilt` | 摔倒，或吊绳把机身拉偏 |
| `joint J target … from measured`、`joint J out of range` | 第 J 号电机卡住、碰撞或方向不对 |
| `motor J at N C` | 电机过温，停机冷却 |
| `consecutive control overruns` | 电脑太慢；用 root 运行 会开启实时优先级 |
| `WARNING clip … rad/s … IK branch jump`（加载时） | 参考动作里有关节跳变，真机会因目标误差进入阻尼；重新生成动作（`./train.sh prepare`）并重训 |
| `not started: … rt/lowcmd messages … from someone else`（启动时） | 没进调试模式，回到第 3 步；或另一个程序在发指令。调试模式下打印 `MotionSwitcher reports mode 'ai'` 属正常 |
