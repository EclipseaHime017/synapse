"""./train.sh: from a video to a trained policy, on the training machine. Started in envs/deploy; every step runs in its own."""

from __future__ import annotations

import argparse
import sys

from cli import policies, resources, stand
from cli.common import COMMANDS, list_policies, list_resources
from library import CASES, LibraryError

GROUPS = """\
训练
  ./train.sh <素材>[/<版本>]         训练一个策略，登记到 policies/<素材>/，再自动评测

素材
  ./train.sh new     <素材> --video x.mp4     导入视频（或 --motion 导入 G1 动作 .npz/.csv）
  ./train.sh prepare <素材>                   视频 → 重定向 → 手臂避让 → 修落脚点、加站立
  ./train.sh preview <素材>[/<版本>]          渲染动作视频
  ./train.sh cut     <素材>/<版本> 起 止 --name <新版本>   截取一段

看效果
  ./train.sh play    <策略> [--compare <策略>]   在仿真里跑一遍，渲染对比视频
  ./train.sh eval    <策略> ...                  多种子、多工况评测
  ./train.sh list                               全部素材和策略

站立
  ./train.sh stand                              训练站立策略（PPO，不用素材），登记到 policies/stand/

<策略> 写 reze/stable，或只写 reze 用默认策略。每个命令的选项：./train.sh <命令> -h，训练选项：./train.sh <素材> -h"""


def list_command(args) -> None:
    list_resources(args.resource)
    list_policies(args.resource)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="./train.sh", usage="./train.sh <素材> 或 ./train.sh <命令> ...", description=GROUPS, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = top.add_subparsers(dest="command", metavar="命令", help=argparse.SUPPRESS)

    def add(name, call, text, shown=None):
        p = sub.add_parser(name, prog=f"./train.sh {name if shown is None else shown}".rstrip(), description=text, help=argparse.SUPPRESS, formatter_class=argparse.RawDescriptionHelpFormatter)
        p.set_defaults(call=call)
        return p

    def gpu(p):
        p.add_argument("--gpu-limit", type=float, default=12.0, metavar="GB", help="其他进程占用的显存低于它才开始，否则等待（默认 12）")

    def view(p):
        p.add_argument("--slow", action="store_true", help="另外输出一份半速视频")
        p.add_argument("--labels", action="store_true", help="加文字标注（默认不加）")
        p.add_argument("--full", action="store_true", help="包含前后的站立")
        p.add_argument("--out", help="输出文件（默认 outputs/videos/<素材>/）")

    p = add("train", policies.train, "训练一个策略。显存被占用时等待；训完登记到 policies/<素材>/<名字>/，再自动评测", shown="")
    p.add_argument("motion", metavar="素材[/版本]")
    p.add_argument("--recipe", help="configs/train.yaml 里的配方（默认 stable）")
    p.add_argument("--name", help="策略名（默认和配方同名）")
    p.add_argument("--iters", type=int, metavar="N", help="迭代次数（默认用 resource.yaml 里该版本的设定，没有则 6000）")
    p.add_argument("--seed", type=int)
    p.add_argument("--set", action="append", metavar="选项=值", help="改配方里的单个选项，例如 --set foot-flat-weight=3，可多次使用")
    p.add_argument("--save-every", type=int, metavar="N", help="每 N 次迭代多存一个检查点（默认只存最后的）")
    p.add_argument("--note", help="写进 policy.yaml 的说明")
    p.add_argument("--no-eval", action="store_true", help="训完不评测")
    p.add_argument("--dry-run", action="store_true", help="只打印训练命令")
    gpu(p)

    p = add("stand", stand.stand, "训练真机两段舞之间用的站立策略：PPO，速度指令为 0，本体观测和舞蹈策略相同。"
            "训完登记到 policies/stand/<名字>/，真机由 configs/deploy.yaml 的 control.stand_policy 选用")
    p.add_argument("--name", default="ppo", help="策略名（默认 ppo）")
    p.add_argument("--iters", type=int, default=3000, metavar="N", help="迭代次数（默认 3000）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--from", dest="source", metavar="目录", help="不训练，登记一次已经跑完的训练（mjlab 的日志目录）")
    p.add_argument("--note", default="PPO 站立：速度指令为 0，每 1–3 秒推一次，PD 增益 ±25%", help="写进 policy.yaml 的说明")
    gpu(p)

    p = add("new", resources.new, "导入一个新素材：建立 resources/<素材>/ 并把原文件复制进去。视频带声音时会一起提取成 audio.wav")
    p.add_argument("name", help="素材名，字母、数字和 . _ -")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="单人动作视频，相机固定")
    src.add_argument("--motion", help="已经重定向好的 G1 动作：mjlab .npz（50 Hz），或 36 列 .csv")
    p.add_argument("--audio", help="配乐文件（默认用视频自己的声音）")
    p.add_argument("--fps", type=float, default=30.0, help=".csv 的帧率（默认 30）")
    p.add_argument("--title", help="中文标题")
    p.add_argument("--note", help="来源、授权等说明")

    p = add("prepare", resources.prepare, "把素材处理成可训练的动作。步骤：pose 人体估计 → hands 手掌朝向 → retarget 重定向 → clear 手臂避让 → ready 修落脚点和加站立。\n"
            "默认从第一个缺结果的步骤接着做；选项会记在 resource.yaml 里。")
    p.add_argument("motion", metavar="素材")
    p.add_argument("--from", dest="start", choices=resources.STEPS, help="从这一步重做到最后")
    p.add_argument("--no-hands", action="store_true", help="手腕不跟随视频里的手掌朝向")
    p.add_argument("--facing", nargs="+", metavar="侧:首帧-末帧:palm|back", help="手心手背认错的片段，例如 R:0-31:palm（配合 --from hands）")
    p.add_argument("--squat", nargs="*", metavar="起-止:骨盆高", help="把坐下的时段改成能自己站稳的下蹲，例如 33.3-36.0:0.58（秒、米）；存进素材配置")
    p.add_argument("--max-turn", type=float, metavar="度/秒", help="转身超过这个速度时自动放慢（默认不限；0 取消）；存进素材配置")
    p.add_argument("--balance", type=float, help="落脚点修正里平衡项的权重（默认 3；动作很剧烈、脚被带歪时用 0）")
    p.add_argument("--balance-only", nargs="*", metavar="起-止", help="平衡项只在这些时段起作用（秒），例如长时间的单腿支撑；存进素材配置")
    p.add_argument("--suffix", help="给这一套新版本的名字加后缀，例如 -2，不覆盖已有版本")

    p = add("preview", resources.preview, "渲染动作本身（不经过策略）；给多个版本就并排对比")
    p.add_argument("motion", nargs="+", metavar="素材[/版本]")
    p.add_argument("--detail", action="store_true", help="原视频叠加骨架，并带双手特写（只支持 retarget、clear 版本）")
    view(p)

    p = add("cut", resources.cut, "从一个版本里截取一段，默认对齐到双脚站稳的时刻并加前后站立")
    p.add_argument("motion", metavar="素材[/版本]")
    p.add_argument("start", type=float, help="起点，秒（在这个版本自己的时间轴上，含它前面的站立）")
    p.add_argument("end", type=float, help="终点，秒")
    p.add_argument("--name", required=True, help="新版本的名字")
    p.add_argument("--no-stance", action="store_true", help="直接截取，不加站立（这样的动作不能上真机）")
    p.add_argument("--note")

    p = add("play", policies.play, "在仿真里跑一遍策略并渲染视频：原视频（有的话）| 参考动作 | 策略 | 对比的策略")
    p.add_argument("policy")
    p.add_argument("--compare", nargs="+", metavar="策略", help="并排对比的其他策略")
    p.add_argument("--case", default="baseline", help="工况，同 eval（默认无扰动）")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--iter", type=int, metavar="N", help="用第 N 次迭代的检查点（默认最后一个）")
    p.add_argument("--fresh", action="store_true", help="不沿用已有的仿真结果")
    view(p)
    gpu(p)

    p = add("eval", policies.eval_command, "多种子、多工况评测，结果写进策略目录的 eval.yaml。给多个策略就放在一张表里比")
    p.add_argument("policy", nargs="+")
    p.add_argument("--cases", default=",".join(CASES), help="工况，逗号分隔；还可以用 wrist0.5、delay1-3，用 + 组合")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--iter", type=int, metavar="N", help="用第 N 次迭代的检查点（默认最后一个）")
    p.add_argument("--workers", type=int, default=4, help="同时跑几个仿真（默认 4）")
    p.add_argument("--fresh", action="store_true", help="不沿用已有的仿真结果")
    gpu(p)

    p = add("list", list_command, "列出素材的动作版本和策略")
    p.add_argument("resource", nargs="?", help="只看这个素材")
    return top


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(GROUPS)
        return 0
    if argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv.insert(0, "train")  # ./train.sh reze
    args = parser().parse_args(argv)
    try:
        args.call(args)
        return 0
    except LibraryError as error:
        print(f"[train] 错误：{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[train] 已取消", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
