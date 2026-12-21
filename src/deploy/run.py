"""Run SuperMimic motion policies on a Unitree G1 over DDS.

Normally started by ./run.sh <policy>, which finds the network interface and checks the machine first.
By hand, on the PC cabled to the robot:

  envs/deploy/bin/python -m deploy.run --net enp3s0 --clip reze/stable=policies/reze/stable/checkpoint-009001

  --clip NAME=DIR a checkpoint folder with policy_motion.onnx; give it several times to switch with up/down
  --sound NAME=FILE@SECONDS  music for that clip, played on the robot's own speaker (configs: sound);
                  SECONDS is the time in the file at the clip's first frame

  --listen-only   receive lowstate, publish nothing (./test.sh link / buttons): prints each remote
                  button press and its event without acting on it, and the link summary at exit
  --fake          no robot; a first-order joint model stands in, and
                  --script "1:start,5:A" presses remote buttons at given seconds
  --auto          unattended: stand up, settle, play the first clip once,
                  then hold the stance until Ctrl+C / SELECT; without --clip: stand only
  --menu          home menu in the terminal: pick a project and a policy, load it while the
                  robot keeps standing, play it, come back; --clip is optional then

Standing: after STAND_UP the PPO stand policy (control.stand_policy, --stand-policy)
takes the stance over (BALANCE) and keeps the robot balanced before, between and after
clips. Without it, and around clips that do not start / end standing still, the robot
holds the PD stance, which does not balance.

Remote: START stand up, A play clip, B abort: in a clip, back through the PD stance to the
stand policy; while standing, to the PD stance until START gives it back; up/down pick clip, SELECT damp; START in damp stands up again if the robot
is upright and the state is sane. Ctrl+C damps for good, then exits after one second.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import tempfile
import time
from datetime import datetime
from typing import Optional

import numpy as np

from deploy import config as config_mod
from deploy.joint_map import motor_indices
from deploy.menu import Loader, Menu, Status
from deploy.policy import FAST_REFERENCE, STAND_ONNX, OnnxMotionPolicy, OnnxStandPolicy, fastest_step
from deploy.recorder import Recorder
from deploy.remote import ButtonEdges, set_button
from deploy.robot_io import FakeG1Interface, G1Interface, JointCommand
from deploy.safety import SafetyMonitor, tilt_deg
from deploy.sound import Sound, cut_clip, speaker_command
from deploy.sound import prepare as prepare_sound
from deploy.state_machine import AutoRun, Clip, Controller, Mode, motion_span


def parse_script(text: str):
  steps = []
  for item in filter(None, (s.strip() for s in text.split(","))):
    at, button = item.split(":")
    steps.append((float(at), button.strip()))
  return sorted(steps)


def link_summary(rec: Recorder, io, seconds: float) -> list:
  """One-line health report of the DDS link and control loop, printed at exit."""
  def ms(key):
    v = np.asarray(rec.link_rows.get(key, []), dtype=np.float64) * 1e3
    return v[np.isfinite(v)]

  lines = []
  age, late, comp = ms("state_age"), ms("lateness_s"), ms("compute_s")
  count = getattr(io, "state_count", None)
  parts = []
  if count is not None and seconds > 0:
    parts.append(f"rt/lowstate {count} msgs, {count / seconds:.0f} Hz")
  if age.size:
    parts.append(f"age p50 {np.percentile(age, 50):.1f} / p99 {np.percentile(age, 99):.1f} / max {age.max():.1f} ms")
  if late.size:
    parts.append(f"loop lateness p99 {np.percentile(late, 99):.2f} ms, compute p99 {np.percentile(comp, 99):.2f} ms")
  if parts:
    lines.append("link: " + "; ".join(parts))
  if np.isfinite(rec.max_temp) and rec.last_quat is not None:
    lines.append(f"robot: max motor temp {rec.max_temp:.0f} C, pelvis tilt {tilt_deg(np.asarray(rec.last_quat)):.1f} deg at exit")
  foreign = getattr(io, "foreign_cmd_count", -1)
  if foreign >= 0:
    lines.append(f"rt/lowcmd from other programs: {foreign} msgs" + ("" if foreign == 0 else "  <- something else is commanding the motors"))
  return lines


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--config", default=config_mod.repo_path("configs/deploy.yaml"))
  p.add_argument("--clip", action="append", default=[], metavar="NAME=DIR", help="checkpoint folder to load")
  p.add_argument("--sound", action="append", default=[], metavar="NAME=FILE@SECONDS")
  p.add_argument("--entry", choices=("default", "first_frame"), default="default",
                 help="first_frame: also move to the clip's frame 0 before playing (clips that do not start in the "
                      "stance; gantry only)")
  p.add_argument("--net", help="network interface cabled to the robot")
  mode = p.add_mutually_exclusive_group()
  mode.add_argument("--listen-only", action="store_true")
  mode.add_argument("--fake", action="store_true")
  run_mode = p.add_mutually_exclusive_group()
  run_mode.add_argument("--auto", action="store_true", help="stand up, play the first clip once, hold the stance")
  run_mode.add_argument("--menu", action="store_true", help="home menu in this terminal")
  p.add_argument("--stand-policy", metavar="SPEC", help="library stand policy that keeps the robot standing "
                 "(default: control.stand_policy in the config; 'none': the PD stance only, which does not balance)")
  p.add_argument("--script", default="", help="--fake only: 'seconds:button,...'")
  p.add_argument("--max-seconds", type=float, default=0.0, help="stop after this long (0 = until Ctrl+C)")
  p.add_argument("--log-dir", help="default: <log_dir>/<timestamp>")
  args = p.parse_args()
  if not args.clip and not (args.menu or args.auto or args.listen_only):
    p.error("--clip is required (or --menu; --auto and --listen-only run the stand policy alone)")

  cfg = config_mod.load(args.config)
  threads = int(cfg["control"].get("onnx_threads", 2))
  menu = None
  if args.menu:
    menu = Menu()
    menu.start()

  def say(text: str) -> None:
    if menu is not None:
      menu.log(text)
    else:
      print(f"[deploy] {text}", flush=True)

  sound_dir = tempfile.TemporaryDirectory(prefix="g1-sound-")  # removed at exit
  try:
    return run(p, args, cfg, threads, menu, say, sound_dir.name)
  finally:
    if menu is not None:
      menu.stop()
      if menu.error:
        print(f"[deploy] the home menu failed:\n{menu.error}", file=sys.stderr)
    sound_dir.cleanup()


def played(text: str, policy: OnnxMotionPolicy, span) -> tuple:
  """'file@seconds' at the clip's frame 0 -> ('file@seconds' at the first frame played, seconds played)."""
  path, _, seconds = text.rpartition("@")
  dt = policy.spec.control_dt
  return f"{path}@{float(seconds) + span[0] * dt}", (span[1] - span[0]) * dt


def load_clip(spec: str, threads: int, entry: str, sound_dir: str, span):
  """A library policy for the home menu: (Clip, music file or None, messages). Runs in the loader thread."""
  import library

  c = library.checkpoint(spec)
  policy = OnnxMotionPolicy(str(c.onnx), threads=threads)
  clip = Clip(name=c.label, policy=policy, entry=entry)
  notes = [f"loaded {c.label}: {policy.spec.num_frames} frames, onnx {policy.onnx_sha256[:12]}"]
  music = None
  try:
    found = c.policy.music() if c.policy is not None else None
    if found is not None:
      out = os.path.join(sound_dir, f"{c.label.replace('/', '_')}.wav")
      text, seconds = played(f"{found[0]}@{found[1]}", policy, span(policy))
      notes.append(cut_clip(text, seconds, out))
      music = out
  except Exception as error:  # the policy runs with or without music
    notes.append(f"{c.label} without music: {error}")
  return clip, music, notes


def load_stander(cfg, args, threads: int, say) -> Optional[Clip]:
  """The PPO stand policy (control.stand_policy / --stand-policy, ./train.sh stand), or None: PD stance only."""
  spec = args.stand_policy if args.stand_policy is not None else str(cfg["control"].get("stand_policy") or "")
  if spec in ("", "none"):
    return None
  if args.fake and args.stand_policy is None:  # its upright IMU and lagging joints give a balance policy nothing to hold
    say(f"fake: stand policy {spec} not run (the fake robot has no physics), PD stance instead; --stand-policy {spec} runs it anyway")
    return None
  try:
    import library

    c = library.checkpoint(spec)
    policy = OnnxStandPolicy(str(c.dir / STAND_ONNX), threads=threads)
  except Exception as error:  # never stand in the PD stance unasked: it does not balance
    raise SystemExit(f"[deploy] stand policy {spec} not available: {error}\n[deploy] copy policies/stand/ to this "
                     "computer, or run with --stand-policy none (PD stance only, which does not balance: gantry)")
  say(f"stand policy {c.label}: onnx {policy.onnx_sha256[:12]}")
  return Clip(name=c.label, policy=policy)


def run(p, args, cfg, threads: int, menu, say, sound_dir: str) -> int:
  timing = config_mod.timing(cfg)
  clips = []
  for item in args.clip:
    name, _, folder = item.rpartition("=")
    if not name:
      p.error(f"--clip takes NAME=DIR, not {item!r}")
    policy = OnnxMotionPolicy(os.path.join(config_mod.repo_path(folder), "policy_motion.onnx"), threads=threads)
    clips.append(Clip(name=name, policy=policy, entry=args.entry))
    say(f"clip {name}: {policy.spec.num_frames} frames, onnx {policy.onnx_sha256[:12]}")
  stander = load_stander(cfg, args, threads, say)
  tolerance = float(cfg["safety"].get("entry_max_first_frame_offset", 0.15))

  def span(policy: OnnxMotionPolicy) -> tuple:
    """Frames the controller will play: without a stand policy the whole clip."""
    if stander is None:
      return 0, policy.spec.num_frames - 1
    return motion_span(policy, policy.spec.default_q, tolerance)

  loader = None
  music_of = {}  # clip name -> music file, for clips loaded from the menu
  if menu is not None:
    # One ONNX thread: a pool's workers would be made by the loader thread and keep its normal priority.
    loader = Loader(lambda spec: load_clip(spec, 1, args.entry, sound_dir, span))
    if not clips and stander is None:  # nothing to stand with yet: the robot is not touched until a policy is loaded
      say("home menu: press l to pick a project and a policy")
      while not clips:
        for command in menu.take():
          if command[0] == "load":
            loader.request(command[1])
            menu.status.loading = command[1]
          elif command[0] == "quit":
            loader.close()
            return 0
        for spec, clip, music, notes, error in loader.take():
          menu.status.loading = None
          for note in notes:
            say(note)
          if error:
            say(f"{spec} not loaded: {error}")
          else:
            clips.append(clip)
            if music:
              music_of[clip.name] = music
        time.sleep(0.05)

  if not clips and stander is None:
    p.error("no clip and no stand policy: nothing to run")
  spec = (clips[0] if clips else stander).policy.spec  # the menu and test.sh may run the stand policy alone
  names = spec.joint_names
  q_low, q_high = config_mod.joint_limits(cfg, names)
  stand_kp, stand_kd = config_mod.stand_gains(cfg, names)
  safety = SafetyMonitor(config_mod.safety(cfg), q_low, q_high)
  clip_end = str(cfg["control"].get("clip_end", "pd"))
  if clip_end not in ("pd", "stand_policy"):
    p.error(f"control.clip_end must be pd or stand_policy, not {clip_end!r}")
  ctrl = Controller(clips, stand_kp, stand_kd, safety, timing, stander=stander, pd_after_clip=clip_end == "pd")

  def describe(i: int) -> None:
    first, last = ctrl.spans[i]
    clip = ctrl.clips[i]
    speed, joint, frame = fastest_step(clip.policy.reference, clip.policy.spec.control_dt, first, last)
    if speed > FAST_REFERENCE:
      say(f"WARNING clip {clip.name}: reference {clip.policy.spec.joint_names[joint]} moves at {speed:.0f} rad/s "
          f"at frame {frame} ({frame * clip.policy.spec.control_dt:.1f} s), an IK branch jump that the joint cannot "
          "follow; on the robot it ends in DAMP (target error). Regenerate the motion and retrain")
    ends = [w for w, ok in (("before", ctrl.still_start[i]), ("after", ctrl.still_end[i])) if ok]
    then = (f", after it the PD stance for {timing.balance_delay_s:g} s, then the stand policy"
            if ctrl.pd_after_clip and ctrl.still_start[i] else "")
    say(f"clip {clip.name}: plays frames {first}-{last} of {clip.policy.spec.num_frames}; "
        + (f"the stand policy {ctrl.stander.name} keeps the robot standing " + " and ".join(ends) + " it" + then
           if ends else "PD stance around it (does not balance)"))

  net = "" if args.fake else (args.net or cfg["robot"]["net"])
  if not args.fake and not net:
    p.error("--net is required (interface cabled to the robot)")
  sound = None
  try:
    by_name = {c.name: i for i, c in enumerate(clips)}
    requests, durations = {}, {}
    for name, _, rest in (item.partition("=") for item in args.sound):
      if name in by_name:
        i = by_name[name]
        requests[i], durations[i] = played(rest, clips[i].policy, ctrl.spans[i])
    music = config_mod.sound(cfg)
    speaker = None if args.fake or args.listen_only else speaker_command(net, int(cfg["robot"]["domain_id"]), music["app_name"], music["volume"])
    sound = prepare_sound(requests, durations, sound_dir, say, speaker, music["latency_s"])
    if sound is None and menu is not None and speaker is not None:
      sound = Sound({}, speaker, music["latency_s"])  # clips loaded from the menu may bring music
  except Exception as error:  # the policy runs with or without music
    say(f"sound off: {error}")
  for i in range(len(clips)):
    describe(i)
    if sound is not None and clips[i].name in music_of:
      sound.files[i] = music_of[clips[i].name]
  buttons = config_mod.button_map(cfg)
  auto = AutoRun(ctrl, config_mod.auto_timing(cfg)) if args.auto else None

  if args.fake:
    io = FakeG1Interface(len(names), q0=np.clip(np.zeros(len(names)), q_low, q_high), limits=(q_low, q_high))
  else:
    io = G1Interface(
      net, motor_indices(names), int(cfg["robot"]["domain_id"]),
      "skip" if args.listen_only else cfg["robot"]["motion_mode"],
    )
    io.say = say
  try:
    io.start(publish=not args.listen_only)
  except RuntimeError as error:  # someone else commands the motors; nothing of ours was sent
    if menu is not None:
      menu.stop()
    if sound is not None:
      sound.close()
    print(f"[deploy] not started: {error}", file=sys.stderr)
    return 2

  stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
  out_dir = args.log_dir or os.path.join(config_mod.repo_path(cfg["log_dir"]), stamp + ("-fake" if args.fake else ""))
  rec = Recorder(out_dir, len(names))
  rec.report = say

  deadline = time.monotonic() + 5.0
  while io.latest() is None:
    if time.monotonic() > deadline:
      say("no rt/lowstate within 5 s - check --net and the cable")
      if menu is not None:
        menu.stop()
      if sound is not None:
        sound.close()
      print("[deploy] no rt/lowstate within 5 s - check --net and the cable", file=sys.stderr)
      return 2
    time.sleep(0.01)

  stop = {"at": None}

  def on_sigint(signum, frame):
    if stop["at"] is None:
      ctrl.request("shutdown")
      stop["at"] = time.monotonic() + 1.0

  signal.signal(signal.SIGINT, on_sigint)
  edges = ButtonEdges()
  script = parse_script(args.script) if args.fake else []
  dt = timing.dt
  t_start = time.monotonic()
  next_tick = time.perf_counter()
  shown = 0
  tick = 0
  rec.event(0.0, f"start: {'fake' if args.fake else 'listen-only' if args.listen_only else 'robot'}, log {out_dir}")
  t_link = time.monotonic()
  try:
    while True:
      tick_start = time.perf_counter()
      now = time.monotonic()
      elapsed = now - t_start
      if args.fake:
        for name in ("start", "A", "B", "select", "up", "down"):
          set_button(io.remote, name, False)
        while script and script[0][0] <= elapsed:
          set_button(io.remote, script.pop(0)[1], True)
      state = io.latest()
      pressed = edges.update(state.remote) if state is not None else set()
      events = {buttons[b] for b in pressed if b in buttons}
      if args.listen_only:  # nothing is sent: report the buttons instead of acting on them
        ctrl.messages.extend(f"remote: {b} pressed" + (f" -> {buttons[b]}" if b in buttons else " (no event)")
                             for b in sorted(pressed))
        events = set()
      if auto is not None:
        events |= auto.events()
      if menu is not None:
        for command in menu.take():
          if command[0] == "event":
            events.add(command[1])
          elif command[0] == "select":
            ctrl.select(command[1])
          elif command[0] == "load":
            if ctrl.mode == Mode.TRACK:
              ctrl.messages.append("no loading while a clip plays")
            else:
              loader.request(command[1])
          elif command[0] == "quit" and stop["at"] is None:
            ctrl.request("shutdown")
            stop["at"] = now + 1.0
          elif command[0] == "note":
            ctrl.messages.append(command[1])
        for spec_name, clip, music, notes, error in loader.take():
          ctrl.messages.extend(notes)
          if error:
            ctrl.messages.append(f"{spec_name} not loaded: {error}")
            continue
          try:
            i = ctrl.add_clip(clip)
          except ValueError as problem:
            ctrl.messages.append(f"{spec_name} not loaded: {problem}")
            continue
          if sound is not None and music:
            sound.files[i] = music
          describe(i)
          ctrl.select(i)
      cmd, info = ctrl.step(state, now, events)
      if not args.listen_only:
        io.send(cmd)
      if sound is not None:
        sound.follow(info.clip, info.mode == Mode.TRACK)
        while sound.messages:
          ctrl.messages.append(sound.messages.pop(0))
      compute = time.perf_counter() - tick_start
      lateness = tick_start - next_tick
      fault = safety.note_timing(lateness > dt)
      if fault:
        ctrl.request("damp")
      age = max(0.0, now - state.stamp) if state is not None else np.nan  # both time.monotonic()
      rec.append(elapsed, state, cmd, info, {"state_age": age, "compute_s": compute, "lateness_s": lateness})
      while shown < len(ctrl.messages):
        rec.event(elapsed, ctrl.messages[shown])
        shown += 1
      if menu is not None and tick % 5 == 0:
        menu.status = menu_status(ctrl, info, state, loader)
      tick += 1
      if stop["at"] is not None and now >= stop["at"]:
        break
      if args.max_seconds and elapsed >= args.max_seconds and stop["at"] is None:
        if ctrl.mode in (Mode.ZERO_TORQUE, Mode.DAMP):
          break
        ctrl.request("shutdown")  # leave the robot damped for one second, then exit
        stop["at"] = now + 1.0
      next_tick += dt
      sleep = next_tick - time.perf_counter()
      if sleep > 0:
        time.sleep(sleep)
      else:
        next_tick = time.perf_counter()  # do not try to catch up missed ticks
  except BaseException:
    if not args.listen_only:  # the loop broke: leave the robot damped, not on its last command
      n = len(names)
      damp = JointCommand(q=np.zeros(n), kp=np.zeros(n), kd=np.full(n, timing.damp_kd))
      for _ in range(25):
        try:
          io.send(damp)
        except Exception:
          break
        time.sleep(dt)
    raise
  finally:
    if menu is not None:
      menu.stop()  # give the terminal back before the summary is printed
      rec.report = lambda text: print(f"[deploy] {text}", flush=True)
    if loader is not None:
      loader.close()
    if sound is not None:
      sound.close()
    summary = link_summary(rec, io, time.monotonic() - t_link)
    for line in summary:
      rec.event(time.monotonic() - t_start, line)
    path = rec.save({
      "config": cfg,
      "mode": "fake" if args.fake else "listen-only" if args.listen_only else "robot",
      "clips": [{"name": c.name, "onnx": c.policy.path, "onnx_sha256": c.policy.onnx_sha256} for c in ctrl.clips],
      "stand_policy": {"name": ctrl.stander.name, "onnx": ctrl.stander.policy.path,
                       "onnx_sha256": ctrl.stander.policy.onnx_sha256} if ctrl.stander else None,
      "final": ctrl.status(),
    })
    print(f"[deploy] log saved to {path}", flush=True)
  return 0


def menu_status(ctrl: Controller, info, state, loader):
  return Status(
    started=True,
    mode=ctrl.mode.name,
    clips=[c.name for c in ctrl.clips],
    stands=list(zip(ctrl.still_start, ctrl.still_end)),
    clip=ctrl.clip_index,
    seconds=[(last - first) * c.policy.spec.control_dt for c, (first, last) in zip(ctrl.clips, ctrl.spans)],
    frame=info.frame - ctrl.spans[ctrl.clip_index][0] if ctrl.clips and info.frame >= 0 else -1,
    stand=ctrl.stander.name if ctrl.stander else "",
    fault=ctrl.fault,
    pd_only=ctrl.pd_only,
    tilt=tilt_deg(state.imu_quat) if state is not None else float("nan"),
    temp=float(state.temp.max()) if state is not None else float("nan"),
    temp_warn=state is not None and float(state.temp.max()) >= ctrl.safety.cfg.warn_motor_temp_c,
    loading=loader.busy,
  )


if __name__ == "__main__":
  sys.exit(main())
