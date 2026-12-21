"""Home page of ./run.sh: pick a project and a policy, load it while the robot keeps standing, play it, come back.

The control loop never waits for the page. The page runs in its own thread (curses) and only
* puts commands into ``Menu.commands``: ("event", name) | ("select", index) | ("load", spec) | ("quit",);
* reads the ``Status`` snapshot the loop publishes a few times a second, and the messages it logs.
Loading a policy (ONNX, reference table, music) runs in the ``Loader`` thread. Both threads drop the
real-time priority run.sh gives the process, so they can never hold up the control loop's core.
"""

from __future__ import annotations

import collections
import json
import os
import queue
import threading
import time
import traceback
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Deque, List, Optional, Tuple

# -- what the page shows ---------------------------------------------------------


@dataclass
class PolicyEntry:
  spec: str        # resource/policy
  name: str        # policy
  note: str
  default: bool
  seconds: float   # clip length, 0 if unknown
  falls: str       # "2/40" from eval.yaml, "" if never evaluated


@dataclass
class Project:
  name: str
  title: str
  policies: List[PolicyEntry]


def catalog() -> List[Project]:
  """Projects with at least one policy whose policy_motion.onnx is on this machine (the stand policy has none)."""
  import library  # only the page needs it; the robot loop does not

  projects = {}
  for p in library.policies():
    found = p.checkpoints
    if not found or not (found[max(found)] / library.ONNX).is_file():
      continue
    seconds = 0.0
    try:
      cfg = json.loads((found[max(found)] / "training-config.json").read_text(encoding="utf-8"))
      seconds = float(cfg["motion_frames"]) / float(cfg.get("motion_fps", 50.0))
    except (OSError, ValueError, KeyError):
      pass
    results = p.results
    standard = [r for case, r in results.items() if case in library.CASES and isinstance(r, dict)]  # as ./run.sh list
    falls = sum(int(r.get("falls", 0)) for r in standard)
    runs = sum(int(r.get("seeds", 0)) for r in standard)
    entry = PolicyEntry(p.spec, p.name, str(p.data.get("note", "")), p.is_default, seconds,
                        f"{falls}/{runs}" if runs else "")
    projects.setdefault(p.resource, []).append(entry)
  out = []
  for name, entries in sorted(projects.items()):
    title = name
    try:
      title = str(library.Resource(name).data.get("title", name))
    except Exception:  # resources/ need not be copied to the robot's PC
      pass
    out.append(Project(name, title, sorted(entries, key=lambda e: (not e.default, e.name))))
  return out


@dataclass
class Status:
  """What the control loop publishes for the page."""

  started: bool = False             # the control loop runs (a first policy is loaded)
  mode: str = ""                    # Mode name
  clips: List[str] = field(default_factory=list)
  stands: List[Tuple[bool, bool]] = field(default_factory=list)  # per clip: the stand policy stands (before, after)
  clip: int = 0
  seconds: List[float] = field(default_factory=list)
  frame: int = -1
  fault: Optional[str] = None
  pd_only: bool = False
  tilt: float = float("nan")
  loading: Optional[str] = None
  stand: str = ""                   # the stand policy, "" without one (PD stance only)
  temp: float = float("nan")        # hottest motor, deg C
  temp_warn: bool = False           # at or above safety.warn_motor_temp_c


MODE_TEXT = {
  "ZERO_TORQUE": "零力矩，关节是软的",
  "STAND_UP": "正在站起",
  "STAND": "PD 站立：不平衡，要扶",
  "PRE_TRACK": "策略正在接管",
  "BALANCE": "策略保持平衡站立",
  "TRACK": "跳舞中",
  "POST_TRACK": "回到站姿",
  "DAMP": "阻尼，关节变软",
}


def width(text: str) -> int:
  return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def fit(text: str, cols: int) -> str:
  """Cut text to at most cols terminal columns (CJK characters take two)."""
  out, used = [], 0
  for c in text:
    w = 2 if unicodedata.east_asian_width(c) in "WF" else 1
    if used + w > cols:
      break
    out.append(c)
    used += w
  return "".join(out)


def pad(text: str, cols: int) -> str:
  text = fit(text, cols)
  return text + " " * (cols - width(text))


# -- keys -> commands (no curses here, so it can be tested) ------------------------

UP, DOWN, ENTER, BACK = "up", "down", "enter", "back"


class MenuModel:
  def __init__(self, projects: Callable[[], List[Project]]):
    self._projects = projects
    self.screen = "home"   # home | projects | policies | quit
    self.cursor = {"home": 0, "projects": 0, "policies": 0}
    self.project: Optional[Project] = None
    self.list: List[Project] = []

  def _move(self, screen: str, step: int, count: int) -> None:
    if count:
      self.cursor[screen] = (self.cursor[screen] + step) % count

  def key(self, k: str, st: Status) -> List[tuple]:
    """One key press -> commands for the control loop."""
    if self.screen == "quit":
      self.screen = "home"
      return [("quit",)] if k in ("y", "Y") else []
    if self.screen == "projects":
      if k in (UP, DOWN):
        self._move("projects", -1 if k == UP else 1, len(self.list))
      elif k == ENTER and self.list:
        self.project = self.list[self.cursor["projects"]]
        self.cursor["policies"] = 0
        self.screen = "policies"
      elif k in (BACK, "q"):
        self.screen = "home"
      return []
    if self.screen == "policies":
      entries = self.project.policies if self.project else []
      if k in (UP, DOWN):
        self._move("policies", -1 if k == UP else 1, len(entries))
      elif k == ENTER and entries:
        spec = entries[self.cursor["policies"]].spec
        self.screen = "home"
        if spec in st.clips:
          self.cursor["home"] = st.clips.index(spec)
          return [("select", st.clips.index(spec))]
        return [("load", spec)]
      elif k in (BACK, "q"):
        self.screen = "projects"
      return []
    # home
    if k in (UP, DOWN):
      self._move("home", -1 if k == UP else 1, len(st.clips))
    elif k == ENTER and st.clips:
      return [("select", self.cursor["home"])]
    elif k == "l":
      if st.mode == "TRACK":
        return [("note", "跳舞时不能加载，跳完再加载")]
      self.list = self._projects()
      self.cursor["projects"] = min(self.cursor["projects"], max(len(self.list) - 1, 0))
      self.screen = "projects"
    elif k == "q":
      self.screen = "quit"
    elif not st.started:
      return [("note", "先按 l 加载一个策略")] if k in "sabd" and k else []
    elif k == "s":
      return [("event", "stand_up")]
    elif k == "a":
      return [("event", "play")]
    elif k == "b":
      return [("event", "abort")]
    elif k == "d":
      return [("event", "damp")]
    return []

  def actions(self, st: Status) -> List[str]:
    """Key hints valid in the current state."""
    if not st.started:
      return ["[l] 加载策略", "[q] 退出"]
    mode = st.mode
    out = []
    if mode in ("ZERO_TORQUE", "DAMP"):
      out.append("[s] 站起")
    if mode == "STAND" and st.pd_only:
      out.append("[s] 交给策略平衡")
    if mode in ("BALANCE", "STAND") and not st.temp_warn:
      out.append("[a] 开始跳")
    if mode == "BALANCE":
      out.append("[b] 改为 PD 站立")
    if mode in ("PRE_TRACK", "TRACK"):
      out.append("[b] 停下")
    if mode != "TRACK":
      out.append("[l] 加载策略")
    out += ["[d] 阻尼", "[q] 退出"]
    return out

  def lines(self, st: Status, messages: List[str], cols: int, rows: int) -> List[Tuple[str, bool]]:
    """Screen as (text, highlighted) rows."""
    rule = "─" * cols
    out: List[Tuple[str, bool]] = []
    if not st.started:
      state = "还没有可用的策略：按 l 选项目和策略（机器人不受控制）"
    else:
      state = MODE_TEXT.get(st.mode, st.mode)
      if st.mode == "TRACK" and st.frame >= 0:
        state += f"  {st.frame * 0.02:5.1f} / {st.seconds[st.clip]:.1f} s"
      if st.fault:
        state += f"（{st.fault}）"
      if st.temp_warn:
        state += f"  电机过热 {st.temp:.0f}°C：扶好，让它降温"
    out.append((f" G1 主页   {state}", True))
    current = st.clips[st.clip] if st.clips else "—"
    tilt = "" if st.tilt != st.tilt else f"  倾斜 {st.tilt:.1f}°"
    tilt += "" if st.temp != st.temp else f"  电机 {st.temp:.0f}°C"
    stand = f"  站立：{st.stand}" if st.stand else ""
    out.append((f" 当前：{current}{stand}{tilt}" + (f"  正在加载 {st.loading}…" if st.loading else ""), False))
    out.append((rule, False))
    if self.screen == "home":
      out.append((" 已加载的动作（↑↓ 选，Enter 设为当前）：", False))
      if not st.clips:
        out.append(("   （无）", False))
      for i, name in enumerate(st.clips):
        mark = "▶" if i == st.clip else " "
        before, after = st.stands[i] if i < len(st.stands) else (False, False)
        stand = "前后都由站立策略平衡" if before and after else "前后是 PD 站立，要扶" if not (before or after) else \
          "跳前由站立策略平衡" if before else "跳后由站立策略平衡"
        text = f" {mark} {pad(name, 26)} {st.seconds[i]:5.1f} s   {stand}"
        out.append((text, i == self.cursor["home"]))
      out.append((rule, False))
      out.append(("  " + "   ".join(self.actions(st)), False))
    elif self.screen == "projects":
      out.append((" 选择项目（↑↓ 选，Enter 进入，Esc 返回）：", False))
      for i, p in enumerate(self.list):
        out.append((f"   {pad(p.name, 14)} {pad(p.title, 34)} {len(p.policies)} 个策略", i == self.cursor["projects"]))
      if not self.list:
        out.append(("   policies/ 下没有带 policy_motion.onnx 的策略", False))
    elif self.screen == "policies":
      out.append((f" {self.project.name} 的策略（Enter 加载，Esc 返回）：", False))
      for i, e in enumerate(self.project.policies):
        tags = ("默认 " if e.default else "") + ("已加载 " if e.spec in st.clips else "")
        falls = f"仿真摔倒 {e.falls}" if e.falls else "未评测"
        text = f"   {pad(e.name, 14)} {e.seconds:5.1f} s  {pad(falls, 14)} {pad(tags, 12)} {e.note}"
        out.append((text, i == self.cursor["policies"]))
    elif self.screen == "quit":
      out.append(("", False))
      out.append((" 退出后机器人会阻尼变软：先让吊架承重或扶住。确定退出？ y 退出 / 其他键返回", True))
    out.append((rule, False))
    room = max(rows - len(out) - 1, 0)
    out.append((" 消息：", False))
    out += [(" " + m, False) for m in messages[-room:]] if room else []
    return [(fit(text, cols), bright) for text, bright in out]


# -- the page --------------------------------------------------------------------


def _ordinary_priority() -> None:
  """Threads of the page and the loader leave the real-time class the control loop runs in."""
  try:
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
  except (AttributeError, OSError):
    pass


class Menu:
  def __init__(self, projects: Callable[[], List[Project]] = catalog):
    self.model = MenuModel(projects)
    self.commands: "queue.Queue[tuple]" = queue.Queue()
    self.status = Status()
    self.messages: Deque[str] = collections.deque(maxlen=300)
    self.error: Optional[str] = None
    self._stop = threading.Event()
    self._thread = threading.Thread(target=self._run, name="menu", daemon=True)

  def start(self) -> None:
    self._thread.start()

  def stop(self) -> None:
    self._stop.set()
    if self._thread.is_alive():
      self._thread.join(2.0)

  def log(self, text: str) -> None:
    self.messages.append(f"{time.strftime('%H:%M:%S')} {text}")

  def take(self) -> List[tuple]:
    out = []
    while True:
      try:
        out.append(self.commands.get_nowait())
      except queue.Empty:
        return out

  def _run(self) -> None:
    _ordinary_priority()
    try:
      import curses
      import locale

      locale.setlocale(locale.LC_ALL, "")
      curses.wrapper(self._loop)
    except Exception:
      self.error = traceback.format_exc()
      self.commands.put(("note", "主页出错，已关闭；遥控器和 Ctrl+C 照常可用"))

  def _loop(self, screen) -> None:
    import curses

    try:
      curses.curs_set(0)
    except curses.error:
      pass
    screen.timeout(100)
    keys = {curses.KEY_UP: UP, curses.KEY_DOWN: DOWN, ord("k"): UP, ord("j"): DOWN, 10: ENTER, 13: ENTER,
            curses.KEY_ENTER: ENTER, 27: BACK, curses.KEY_LEFT: BACK, curses.KEY_BACKSPACE: BACK, 127: BACK}
    while not self._stop.is_set():
      rows, cols = screen.getmaxyx()
      screen.erase()
      for y, (text, bright) in enumerate(self.model.lines(self.status, list(self.messages), cols - 1, rows)):
        if y >= rows:
          break
        try:
          screen.addstr(y, 0, fit(text, cols - 1), curses.A_REVERSE if bright else curses.A_NORMAL)
        except curses.error:
          pass
      screen.refresh()
      code = screen.getch()
      if code < 0:
        continue
      k = keys.get(code) or (chr(code) if 32 <= code < 127 else None)
      if k is None:
        continue
      for command in self.model.key(k, self.status):
        if command[0] == "note":
          self.log(command[1])
        else:
          self.commands.put(command)


class Loader:
  """Loads policies in its own thread: ONNX session, reference table, the clip's music."""

  def __init__(self, load: Callable[[str], tuple]):
    self._load = load  # spec -> (Clip, music file or None, [messages]); raises on failure
    self._jobs: "queue.Queue[Optional[str]]" = queue.Queue()
    self.done: "queue.Queue[tuple]" = queue.Queue()
    self.busy: Optional[str] = None
    self._thread = threading.Thread(target=self._run, name="loader", daemon=True)
    self._thread.start()

  def request(self, spec: str) -> None:
    self._jobs.put(spec)

  def close(self) -> None:
    self._jobs.put(None)

  def take(self) -> List[tuple]:
    out = []
    while True:
      try:
        out.append(self.done.get_nowait())
      except queue.Empty:
        return out

  def _run(self) -> None:
    _ordinary_priority()
    try:
      os.nice(5)
    except OSError:
      pass
    while True:
      spec = self._jobs.get()
      if spec is None:
        return
      self.busy = spec
      try:
        clip, music, notes = self._load(spec)
        self.done.put((spec, clip, music, notes, None))
      except Exception as error:  # a policy that fails to load leaves the robot as it is
        self.done.put((spec, None, None, [], f"{type(error).__name__}: {error}"))
      self.busy = None
