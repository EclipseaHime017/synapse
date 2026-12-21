# AGENT.md：给编程助手的约定

本仓库把舞蹈视频变成 Unitree G1（29 自由度、腰部解锁、橡胶手）能跳的策略，并在真机上运行。用法见 [README.md](README.md)，上机步骤见 [docs/deploy.md](docs/deploy.md)。

## 入口与代码

| 脚本 | 命令代码 | 用途 |
|---|---|---|
| `./train.sh` | `src/cli/train.py` 等 | 训练机：素材、重定向、训练、评测、渲染 |
| `./test.sh` | `src/cli/robot_test.py` | 接机器人的电脑：跳舞前的链路、按键、站立检查 |
| `./run.sh` | `src/cli/run.py` | 接机器人的电脑：运行策略（主页 / 无人值守 / `--manual`） |

- `src/motion`：重定向（`retarget_g1.py`、`plant_feet.py` 等），说明在 `docs/motion.md`。
- `src/train`、`src/eval`：训练和仿真评测。`third_party/` 里的 SuperMimic 有本项目的改动。
- `src/deploy`：真机部署（状态机、DDS、安全检查），说明在 `docs/deploy-internals.md`。
- `configs/deploy.yaml`：机器人参数。`configs/train.yaml`：训练配方。
- `resources/<素材>/resource.yaml`：动作版本来历。`policies/<素材>/<策略>/policy.yaml`：策略设置，例如 `sound`。

## 环境与测试

- 环境都在 `envs/`，由 `setup/*.sh` 建，不进 git：
  - `sim`：训练、重定向、评测；
  - `deploy`：部署，只依赖 numpy、onnxruntime、unitree_sdk2py；
  - `hmr`：视频人体估计；
  - `hands`：手部关键点。
- 改 `src/deploy` 不要引入 torch、mujoco 等训练依赖。
- 全部单元测试：`PYTHONPATH=src envs/sim/bin/python -m unittest discover -s tests`。
- 部署测试：`PYTHONPATH=src envs/deploy/bin/python -m unittest tests.test_deploy tests.test_cli`。`run.sh` 和 `test.sh` 每次启动前都会跑一遍 `test_deploy.py`，不过就不启动。
- 慢命令放后台运行。不要同时跑多个大任务压垮机器。

## 必须遵守

- **回复用户用中文。**
- **提交**：
  - 只在用户要求时提交；
  - 直接提交到 `main`；
  - 提交信息只写一行摘要，不写正文，不加 Co-Authored-By 等尾注。
- **推送**：`origin` 是公开的 GitHub 仓库，只在用户要求时 push。
- **动作项目只留在本机**：
  - `resources/`、`policies/` 里只有 `resources/reze/resource.yaml` 和 `policies/reze/stable/*.yaml` 进 git，作为示例；
  - 不要 `git add -f` 任何舞蹈的视频、动作、权重或配置。
- **不放个人信息**：用户名、邮箱、本机路径都不能进仓库，也不能发给外部服务。提交前检查暂存的改动。
- **训练**：
  - 每次训练前先问用户；
  - 开始前确认其他进程占用的 GPU 显存少于 12 GB；
  - 不检查是否接了电源。
- **真机**：
  - 训练、评测、部署、视频一律用橡胶手。灵巧手只在 reze 上试过。
  - 不做 sim2sim。
  - 新动作上机前，加载时不能出现 `WARNING clip … IK branch jump`。有这条说明参考动作里有关节跳变，真机会因目标误差进入阻尼，要重新生成动作再训练。
- **下载**：只用不需要注册账号的来源。
- **范围**：
  - 不修改上一级目录的外层仓库；
  - 只停止自己启动的进程（按 PID 或任务号）；
  - 删除不是自己创建的东西之前，先看里面有什么，内容不明时先问用户。
- **运维文档**（`docs/deploy.md` 这类）：只写有序的短步骤，每步写清怎么判断是否正常；不写准备工作和背景。
- **文档位置**：
  - 说明文档放 `docs/`；
  - 进度总结、上机反馈、测试记录放 `logs/`。它不进 git，不要提交。
