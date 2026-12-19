"""Run SuperMimic motion policies on a Unitree G1 over DDS.

Normally started by ./run.sh <policy>, which finds the network interface and checks the machine first.
By hand, on the PC cabled to the robot:

  envs/deploy/bin/python -m deploy.run --net enp3s0 --clip reze/stable=policies/reze/stable/checkpoint-009001

  --clip NAME=DIR a checkpoint folder with policy_motion.onnx; give it several times to switch with up/down
  --sound NAME=FILE@SECONDS  music for that clip; SECONDS is the time in the file at the clip's first frame

  --listen-only   receive lowstate and run everything except publishing
                  (stage 0: check the link, rates and remote buttons)
  --fake          no robot; a first-order joint model stands in, and
                  --script "1:start,5:A" presses remote buttons at given seconds
  --auto          unattended: stand up, settle, play the first clip once,
                  then hold the stance until Ctrl+C / SELECT

Remote: START stand up, A play clip, B abort to stance, up/down pick clip,
SELECT damp; START in damp stands up again if the robot is upright and the state is
sane. Ctrl+C damps for good, then exits after one second.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import tempfile
import time
from datetime import datetime

import numpy as np

from deploy import config as config_mod
from deploy.joint_map import motor_indices
from deploy.policy import OnnxMotionPolicy
from deploy.recorder import Recorder
from deploy.remote import ButtonEdges, set_button
from deploy.robot_io import FakeG1Interface, G1Interface
from deploy.safety import SafetyMonitor, tilt_deg
from deploy.sound import prepare as prepare_sound
from deploy.state_machine import AutoRun, Clip, Controller, Mode


def parse_script(text: str):
  steps = []
  for item in filter(None, (s.strip() for s in text.split(","))):
    at, button = item.split(":")
    steps.append((float(at), button.strip()))
  return sorted(steps)


def link_summary(rec: Recorder, io, seconds: float) -> list:
  """One-line health report of the DDS link and control loop, printed at exit."""
  def ms(key):
    v = np.asarray(rec.rows.get(key, []), dtype=np.float64) * 1e3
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
  temp = np.asarray(rec.rows.get("temp", []), dtype=np.float64)
  quats = rec.rows.get("imu_quat", [])
  if temp.size and np.isfinite(temp).any() and quats:
    lines.append(f"robot: max motor temp {np.nanmax(temp):.0f} C, pelvis tilt {tilt_deg(np.asarray(quats[-1])):.1f} deg at exit")
  foreign = getattr(io, "foreign_cmd_count", -1)
  if foreign >= 0:
    lines.append(f"rt/lowcmd from other programs: {foreign} msgs" + ("" if foreign == 0 else "  <- something else is commanding the motors"))
  return lines


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--config", default=config_mod.repo_path("configs/deploy.yaml"))
  p.add_argument("--clip", action="append", required=True, metavar="NAME=DIR", help="checkpoint folder to load")
  p.add_argument("--sound", action="append", default=[], metavar="NAME=FILE@SECONDS")
  p.add_argument("--entry", choices=("default", "first_frame"), default="default",
                 help="first_frame: also move to the clip's frame 0 before playing (clips that do not start in the "
                      "stance; gantry only)")
  p.add_argument("--net", help="network interface cabled to the robot")
  mode = p.add_mutually_exclusive_group()
  mode.add_argument("--listen-only", action="store_true")
  mode.add_argument("--fake", action="store_true")
  p.add_argument("--auto", action="store_true", help="stand up, play the first clip once, hold the stance")
  p.add_argument("--script", default="", help="--fake only: 'seconds:button,...'")
  p.add_argument("--max-seconds", type=float, default=0.0, help="stop after this long (0 = until Ctrl+C)")
  p.add_argument("--log-dir", help="default: <log_dir>/<timestamp>")
  args = p.parse_args()

  cfg = config_mod.load(args.config)
  timing = config_mod.timing(cfg)
  clips = []
  for item in args.clip:
    name, _, folder = item.rpartition("=")
    if not name:
      p.error(f"--clip takes NAME=DIR, not {item!r}")
    policy = OnnxMotionPolicy(
      os.path.join(config_mod.repo_path(folder), "policy_motion.onnx"), threads=int(cfg["control"].get("onnx_threads", 2))
    )
    clips.append(Clip(name=name, policy=policy, entry=args.entry))
    print(f"[deploy] clip {name}: {policy.spec.num_frames} frames, onnx {policy.onnx_sha256[:12]}", flush=True)
  sound, sound_dir = None, None
  try:
    by_name = {c.name: i for i, c in enumerate(clips)}
    requests = {by_name[name]: rest for name, _, rest in (item.partition("=") for item in args.sound) if name in by_name}
    sound_dir = tempfile.TemporaryDirectory(prefix="g1-sound-")  # removed at exit
    sound = prepare_sound(requests, {i: c.policy.spec.num_frames * c.policy.spec.control_dt for i, c in enumerate(clips)},
                          sound_dir.name, lambda text: print(f"[deploy] {text}", flush=True))
  except Exception as error:  # the policy runs with or without music
    print(f"[deploy] sound off: {error}", flush=True)
  spec = clips[0].policy.spec
  names = spec.joint_names
  q_low, q_high = config_mod.joint_limits(cfg, names)
  stand_kp, stand_kd = config_mod.stand_gains(cfg, names)
  safety = SafetyMonitor(config_mod.safety(cfg), q_low, q_high)
  ctrl = Controller(clips, stand_kp, stand_kd, safety, timing)
  buttons = config_mod.button_map(cfg)
  auto = AutoRun(ctrl, config_mod.auto_timing(cfg)) if args.auto else None

  if args.fake:
    io = FakeG1Interface(len(names), q0=np.clip(np.zeros(len(names)), q_low, q_high), limits=(q_low, q_high))
  else:
    net = args.net or cfg["robot"]["net"]
    if not net:
      p.error("--net is required (interface cabled to the robot)")
    io = G1Interface(
      net, motor_indices(names), int(cfg["robot"]["domain_id"]),
      "skip" if args.listen_only else cfg["robot"]["motion_mode"],
    )
  io.start(publish=not args.listen_only)

  stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
  out_dir = args.log_dir or os.path.join(config_mod.repo_path(cfg["log_dir"]), stamp + ("-fake" if args.fake else ""))
  rec = Recorder(out_dir, len(names), spec.obs_dim)

  deadline = time.monotonic() + 5.0
  while io.latest() is None:
    if time.monotonic() > deadline:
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
      if auto is not None:
        events |= auto.events()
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
  finally:
    if sound is not None:
      sound.close()
    summary = link_summary(rec, io, time.monotonic() - t_link)
    for line in summary:
      rec.event(time.monotonic() - t_start, line)
    path = rec.save({
      "config": cfg,
      "mode": "fake" if args.fake else "listen-only" if args.listen_only else "robot",
      "clips": [{"name": c.name, "onnx": c.policy.path, "onnx_sha256": c.policy.onnx_sha256} for c in clips],
      "final": ctrl.status(),
    })
    print(f"[deploy] log saved to {path}", flush=True)
  return 0


if __name__ == "__main__":
  sys.exit(main())
