"""Unit tests for the libraries, the two commands and the sound (no GPU, no robot, no model files, nothing is heard).

  PYTHONPATH=src envs/deploy/bin/python -m unittest discover -s tests
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

import library as lib
from cli import policies, resources, robot_test, run, train
from cli.common import COMMANDS, pad, width
from deploy import sound, speaker
from library import LibraryError

IP = """1: lo    inet 127.0.0.1/8 scope host lo
2: enp3s0    inet 192.168.123.222/24 brd 192.168.123.255 scope global enp3s0
3: wlp2s0    inet 192.168.1.5/24 scope global wlp2s0"""


class LibraryCase(unittest.TestCase):
  """A small project in a temporary folder."""

  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.root = Path(tmp.name).resolve()
    for name, value in (("ROOT", self.root), ("RESOURCES", self.root / "resources"), ("POLICIES", self.root / "policies")):
      patch = mock.patch.object(lib, name, value)
      patch.start()
      self.addCleanup(patch.stop)
    self.folder = self.root / "resources" / "dance"
    (self.folder / "versions").mkdir(parents=True)
    (self.folder / "versions" / "ready.npz").write_bytes(b"motion")
    lib.write_yaml(self.folder / "resource.yaml", {"title": "舞", "default_version": None, "versions": {}})
    lib.Resource("dance").add_version("ready", self.folder / "versions" / "ready.npz", frames=1279, lead_s=3.5, offset_s=0.0)

  def policy(self, name, iterations=(6001,), default=False, sound=False):
    folder = self.root / "policies" / "dance" / name
    for n in iterations:
      ck = folder / f"checkpoint-{n:06d}"
      ck.mkdir(parents=True)
      (ck / "policy_motion.onnx").write_bytes(b"onnx")
      (ck / "actor.pt").write_bytes(b"weights")
    (folder / "policy.yaml").write_text(policies.policy_yaml('说明 "x": 1', "ready", "stable", "2026-12-19", default, sound), encoding="utf-8")
    return folder


class NamesTest(LibraryCase):
  def test_resource_versions(self):
    self.assertEqual(lib.resource_version("dance")[1], "ready")
    self.assertEqual(lib.resource_version("dance/ready")[1], "ready")
    for wrong in ("nothing", "dance/other", "a/b/c", "dance//ready"):
      with self.assertRaises(LibraryError):
        lib.resource_version(wrong)

  def test_default_policy(self):
    self.policy("one")
    self.assertEqual(lib.policy("dance").name, "one")  # the only one
    self.policy("two")
    with self.assertRaisesRegex(LibraryError, "dance/one, dance/two"):
      lib.policy("dance")
    self.policy("three", default=True)
    self.assertEqual(lib.policy("dance").name, "three")
    self.policy("four", default=True)
    with self.assertRaisesRegex(LibraryError, "dance/four, dance/three"):
      lib.policy("dance")

  def test_policy_file_reads_back(self):
    self.policy("one", default=True, sound=True)
    self.assertEqual(lib.policy("dance/one").data, {
      "note": '说明 "x": 1', "default": True, "sound": True, "motion": "ready", "recipe": "stable", "trained": "2026-12-19"})

  def test_checkpoint_by_name_iteration_and_path(self):
    folder = self.policy("one", (3001, 6001))
    self.assertEqual(lib.checkpoint("dance/one").dir.name, "checkpoint-006001")
    self.assertEqual(lib.checkpoint("dance/one", 3001).dir.name, "checkpoint-003001")
    with self.assertRaisesRegex(LibraryError, "3001, 6001"):
      lib.checkpoint("dance/one", 5)
    for path in (folder / "checkpoint-003001", folder / "checkpoint-003001" / "actor.pt", folder / "checkpoint-003001" / "policy_motion.onnx"):
      found = lib.checkpoint(str(path))
      self.assertEqual((found.dir.name, found.policy.name), ("checkpoint-003001", "one"))
    self.assertEqual(lib.checkpoint(str(folder)).dir.name, "checkpoint-006001")

  def test_checkpoint_outside_the_library(self):
    folder = self.root / "usb" / "checkpoint-012001"
    folder.mkdir(parents=True)
    (folder / "policy_motion.onnx").write_bytes(b"1")
    found = lib.checkpoint(str(folder / "policy_motion.onnx"))
    self.assertIsNone(found.policy)
    self.assertEqual(found.label, "usb-checkpoint-012001")
    (folder / "policy_motion.onnx").rename(folder / "actor.pt")
    with self.assertRaisesRegex(LibraryError, "policy_motion.onnx"):
      lib.checkpoint(str(folder)).onnx
    with self.assertRaises(LibraryError):
      lib.checkpoint(str(self.root / "usb" / "missing.onnx"))

  def test_versions_in_use_are_protected(self):
    resource = lib.Resource("dance")
    resources.writable(resource, "ready")
    self.policy("one")
    with self.assertRaisesRegex(LibraryError, "dance/one"):
      resources.writable(resource, "ready")


def write_wav(path, seconds=2.0, rate=8000):
  """A mono ramp: every sample tells its own time."""
  with wave.open(str(path), "wb") as f:
    f.setnchannels(1)
    f.setsampwidth(2)
    f.setframerate(rate)
    f.writeframes((np.arange(int(seconds * rate)) % 30000 + 1).astype("<i2").tobytes())


def read_wav(path):
  with wave.open(str(path), "rb") as f:
    return np.frombuffer(f.readframes(f.getnframes()), "<i2")


class SoundSettingTest(LibraryCase):
  def ask(self, name="dance/one"):
    with mock.patch.object(run, "say") as said:
      return run.sound_of(lib.checkpoint(name)), " ".join(c.args[0] for c in said.call_args_list)

  def test_off_or_missing_means_silent(self):
    self.policy("one", sound=False)
    write_wav(self.folder / "audio.wav")
    self.assertEqual(self.ask(), ("", ""))
    self.policy("two", sound=True)
    (self.folder / "audio.wav").unlink()
    argument, said = self.ask("dance/two")
    self.assertEqual(argument, "")
    self.assertIn("静音运行", said)

  def test_resource_folder_may_be_absent(self):  # the robot side with a policy folder only
    self.policy("one", sound=True)
    (self.folder / "resource.yaml").unlink()
    self.assertEqual(self.ask()[0], "")

  def test_music_starts_with_the_dance(self):
    self.policy("one", sound=True)
    write_wav(self.folder / "audio.wav")
    self.assertEqual(self.ask()[0], f"{self.folder / 'audio.wav'}@-3.500")  # 3.5 s of stance first
    resource = lib.Resource("dance")
    resource.data["audio"] = {"file": "audio.wav", "start_s": -3.5}  # a file that includes the stance
    resource.save()
    self.assertEqual(self.ask()[0], f"{self.folder / 'audio.wav'}@0.000")


STAND_IN_SPEAKER = """
import sys
log = open(sys.argv[1], "a")
print("sound: robot speaker ready", flush=True)
for line in sys.stdin:
    log.write(line); log.flush()
    if line.startswith("play"): print("sound: start (robot speaker)", flush=True)
    if line.strip() == "stop": print("sound: stop", flush=True)
    if line.strip() == "quit": break
"""


class SoundTest(unittest.TestCase):
  """With a stand-in for the robot speaker process (deploy.speaker)."""

  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.dir = Path(tmp.name)
    self.audio = self.dir / "music.wav"
    write_wav(self.audio, rate=sound.RATE)
    self.said = []

  def speaker(self, script=STAND_IN_SPEAKER):
    return [sys.executable, "-c", script, str(self.dir / "lines")]

  def prepare(self, requests, command, seconds=4.0, latency=0.0):
    return sound.prepare(requests, {i: seconds for i in range(3)}, str(self.dir), self.said.append, command, latency)

  def wait(self, player, text):
    for _ in range(100):
      if any(text in m for m in player.messages):
        return
      time.sleep(0.03)
    self.fail(f"no {text!r} in {player.messages}")

  def test_cut_is_aligned_to_the_clip(self):
    whole, out = read_wav(self.audio), self.dir / "out.wav"
    sound.cut(str(self.audio), str(out), -0.5, 2.0)  # silence first, then cut at the clip's end
    got = read_wav(out)
    self.assertEqual(len(got), 32000)
    self.assertFalse(got[:8000].any())
    np.testing.assert_array_equal(got[8000:], whole[:24000])
    sound.cut(str(self.audio), str(out), 0.5, 1.0)  # a clip from the middle of the dance
    np.testing.assert_array_equal(read_wav(out), whole[8000:24000])
    sound.cut(str(self.audio), str(out), -9.0, 2.0)  # the music begins after the clip
    self.assertFalse(read_wav(out).any())
    with self.assertRaises(RuntimeError):
      sound.cut(str(self.audio), str(out), 5.0, 1.0)

  def test_cut_converts_to_the_robot_speaker_format(self):
    stereo, out = self.dir / "cd.wav", self.dir / "out.wav"
    t = np.arange(48000) / 48000.0
    tone = (0.5 * 32767 * np.sin(2 * np.pi * 440 * t)).astype("<i2")
    with wave.open(str(stereo), "wb") as f:
      f.setnchannels(2)
      f.setsampwidth(2)
      f.setframerate(48000)
      f.writeframes(np.stack([tone, tone], axis=1).tobytes())
    sound.cut(str(stereo), str(out), 0.0, 1.0)
    with wave.open(str(out), "rb") as f:
      self.assertEqual((f.getframerate(), f.getnchannels(), f.getsampwidth()), (16000, 1, 2))
    got = read_wav(out).astype(float)
    self.assertEqual(len(got), 16000)
    self.assertEqual(int(np.abs(np.fft.rfft(got)).argmax()), 440)  # 1 s: bin = Hz, the pitch is kept
    self.assertAlmostEqual(np.abs(got).max() / 32767, 0.5, delta=0.02)

  def test_plays_while_tracking_only(self):
    player = self.prepare({1: f"{self.audio}@-0.5"}, self.speaker(), latency=0.25)
    self.wait(player, "robot speaker ready")
    player.follow(1, False)
    player.follow(1, True)
    self.wait(player, "sound: start")
    for _ in range(5):
      player.follow(1, True)
    player.follow(1, False)
    self.wait(player, "sound: stop")
    player.follow(0, True)  # a clip without music
    player.close()
    lines = (self.dir / "lines").read_text().splitlines()
    self.assertEqual(lines, [f"play 0.250 {self.dir / 'clip1.wav'}", "stop", "quit"])

  def test_failures_are_messages(self):
    broken = self.speaker("import sys; print('sound: robot speaker not available: no DDS', flush=True); sys.exit(1)")
    bad = self.dir / "bad.mp3"
    bad.write_bytes(b"not music")
    player = self.prepare({0: f"{bad}@0", 1: f"{self.dir}/missing.wav@0", 2: f"{self.audio}@0"}, broken)
    self.assertEqual(len([t for t in self.said if "sound off" in t]), 2)
    self.wait(player, "not available")
    self.wait(player, "process ended")
    player.follow(2, True)  # nobody listens any more: nothing happens
    player.close()
    self.assertIsNone(self.prepare({0: f"{bad}@0"}, broken))
    self.assertIsNone(self.prepare({}, broken))
    self.assertIsNone(self.prepare({2: f"{self.audio}@0"}, None))  # --fake: no robot, no speaker
    self.assertTrue(any("there is no robot" in t for t in self.said))


class FakeVoice:
  """Stands in for unitree_sdk2py's AudioClient."""

  def __init__(self, clock=None, code=0):
    self.clock, self.code = clock, code
    self.sent, self.stops = [], []

  def PlayStream(self, app, stream_id, pcm):
    self.sent.append((self.clock[0] if self.clock else 0.0, app, stream_id, bytes(pcm)))
    return self.code, None

  def PlayStop(self, app):
    self.stops.append(app)
    return 0


class SpeakerTest(unittest.TestCase):
  """deploy.speaker sends the music to the robot a little ahead of time, never far ahead."""

  def stream(self, pcm, client, clock, stop=None, stop_after=None):
    stop = stop or threading.Event()

    def wait(seconds):
      clock[0] += seconds
      if stop_after is not None and len(client.sent) >= stop_after:
        stop.set()
      return stop.is_set()

    return speaker.stream(client, pcm, "app", "id", stop, now=lambda: clock[0], wait=wait)

  def test_paced_a_little_ahead_of_the_music(self):
    clock = [0.0]
    client = FakeVoice(clock)
    pcm = bytes(range(256)) * 250  # 64000 bytes: 2 s
    self.assertEqual(self.stream(pcm, client, clock), "end")
    self.assertEqual(b"".join(c[3] for c in client.sent), pcm)
    sent_s = np.cumsum([len(c[3]) for c in client.sent]) / speaker.BYTES_PER_S
    lead = sent_s - np.array([c[0] for c in client.sent])
    self.assertLessEqual(lead.max(), speaker.LEAD_S + 1e-9)
    self.assertEqual(len(client.sent), 4)

  def test_stop_and_refusal(self):
    clock = [0.0]
    client = FakeVoice(clock)
    self.assertEqual(self.stream(bytes(320000), client, clock, stop_after=3), "stopped")
    self.assertEqual(len(client.sent), 3)
    refused = FakeVoice([0.0], code=3104)
    self.assertIn("3104", self.stream(bytes(64000), refused, [0.0]))
    self.assertEqual(len(refused.sent), 1)

  def test_play_and_stop_on_the_robot(self):
    folder = Path(tempfile.mkdtemp())
    self.addCleanup(lambda: [p.unlink() for p in folder.iterdir()] and folder.rmdir())
    good, wrong = folder / "good.wav", folder / "wrong.wav"
    write_wav(good, seconds=3.0, rate=16000)
    write_wav(wrong, seconds=1.0, rate=8000)
    client, said = FakeVoice(), []
    with mock.patch.object(speaker, "say", said.append):
      player = speaker.Speaker(client, "synapse")
      player.play(0.5, str(wrong))
      player.play(0.5, str(good))
      time.sleep(0.1)
      player.halt()
    self.assertTrue(any("cannot read" in t for t in said))
    self.assertEqual(said[-2:], ["sound: start (robot speaker)", "sound: stop"])
    self.assertEqual(client.stops, ["synapse"])
    self.assertEqual(client.sent[0][3], read_wav(good)[8000:16000].tobytes())  # 0.5 s skipped for the latency


class NetworkTest(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.sys_net = Path(tmp.name)
    self.add("enp3s0", "1")

  def add(self, name, carrier, wireless=False):
    (self.sys_net / name).mkdir()
    (self.sys_net / name / "carrier").write_text(carrier + "\n")
    if wireless:
      (self.sys_net / name / "wireless").mkdir()

  def test_choice(self):
    found = run.robot_interfaces(IP)
    self.assertEqual(found, {"enp3s0": "192.168.123.222"})
    self.assertEqual(run.choose_interface(found, ""), "enp3s0")
    self.assertEqual(run.choose_interface(found, "eth9"), "eth9")
    for wrong in ({}, {"a": "192.168.123.2", "b": "192.168.123.3"}):
      with self.assertRaises(LibraryError):
        run.choose_interface(wrong, "")

  def test_checks(self):
    good = {"enp3s0": "192.168.123.222"}
    run.check_interface("enp3s0", good, self.sys_net)
    self.add("down0", "0")
    self.add("wlan0", "1", wireless=True)
    for net, found, message in (("eth9", good, "不存在"), ("wlan0", good, "无线"), ("down0", good, "没有链路"), ("enp3s0", {}, "没有 192"),
                                ("enp3s0", {"enp3s0": run.ROBOT_IP}, "运动控制板")):
      with self.assertRaisesRegex(LibraryError, message):
        run.check_interface(net, found, self.sys_net)


class TrainingTest(unittest.TestCase):
  def test_recipes_are_complete_and_inherit(self):
    for name in lib.read_yaml(policies.RECIPES)["recipes"]:
      self.assertTrue(policies.recipe(name)["description"])
      self.assertEqual(policies.recipe(name)["options"]["num-envs"], 512)
    self.assertEqual(policies.recipe()["name"], "stable")
    self.assertEqual(policies.recipe("stable")["options"], {
      **policies.recipe("mild")["options"], "foot-flat-weight": 10, "foot-tilt-limit": 20, "foot-shrink": 0.01})
    self.assertNotIn("robust", policies.recipe("base")["options"])  # inheriting must not leak back
    with self.assertRaisesRegex(LibraryError, "stable"):
      policies.recipe("nothing")

  def test_trainer_arguments(self):
    self.assertEqual(policies.trainer_args({"robust": True, "x": False, "y": None, "seed": 4}), ["--robust", "--seed", "4"])

  def test_cases(self):
    self.assertEqual(policies.stress_args("baseline"), [])
    self.assertEqual(policies.stress_args("gain0.85+push0.5"), ["--stress-gain", "0.85", "--stress-push", "0.5"])
    self.assertEqual(policies.stress_args("sole0.5"), ["--stress-foot-shrink", "0.005"])
    self.assertEqual(policies.stress_args("delay1-3"), ["--stress-delay", "1", "3"])
    for wrong in ("gain", "kick1", "delay2", "gain0.8-1", ""):
      with self.assertRaises(LibraryError):
        policies.stress_args(wrong)


class CommandLineTest(unittest.TestCase):
  def test_train_is_the_default_command(self):
    for argv, command in ((["reze", "--dry-run"], "train"), (["reze/ready"], "train"), (["prepare", "reze"], "prepare"), (["eval", "reze"], "eval")):
      with mock.patch.object(train, "parser") as parser:
        self.assertEqual(train.main(list(argv)), 0)
        self.assertEqual(parser.return_value.parse_args.call_args[0][0][0], command)

  def test_commands_cannot_be_resource_names(self):
    for name in COMMANDS:
      with self.assertRaisesRegex(LibraryError, "命令名"):
        resources.new(argparse.Namespace(name=name))

  def test_run_modes(self):
    args = run.parser().parse_args(["a/b", "c/d", "--manual", "--ckpt", "x.onnx"])
    self.assertEqual((args.policy, args.ckpt, args.manual), (["a/b", "c/d"], ["x.onnx"], True))
    with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
      run.parser().parse_args(["a/b", "--listen"])  # the checks moved to ./test.sh

  def test_robot_checks(self):
    def argv(*words):
      args = robot_test.parser().parse_args(list(words))
      args.net = "eth9"
      return robot_test.command(args)[1:]

    self.assertEqual(argv("link"), ["-m", "deploy.run", "--net", "eth9", "--listen-only", "--max-seconds", "10"])
    self.assertEqual(argv("buttons", "30")[-3:], ["--listen-only", "--max-seconds", "30"])
    self.assertEqual(argv("stand"), ["-m", "deploy.run", "--net", "eth9", "--auto"])  # no clip: stand only
    self.assertEqual(argv("stand", "60", "--stand-policy", "stand/ppo")[-4:], ["--max-seconds", "60", "--stand-policy", "stand/ppo"])


class TextTest(unittest.TestCase):
  def test_chinese_columns_line_up(self):
    self.assertEqual(width("脚倾斜°"), 7)
    self.assertEqual(width(pad("策略", 10)), 10)


if __name__ == "__main__":
  unittest.main()
