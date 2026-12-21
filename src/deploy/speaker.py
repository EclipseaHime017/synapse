"""Robot speaker: plays 16 kHz mono WAVs on the G1's own speaker through its voice service (AudioClient.PlayStream).

  envs/deploy/bin/python -m deploy.speaker --net enp3s0 [--domain 0] [--app synapse] [--volume 80]

deploy.run starts it once as its own process (deploy.sound.Sound), so the DDS calls never hold up the control loop.
stdin, one command per line:  play SKIP_S PATH  |  stop  |  quit
stdout: one line per event, which deploy.sound passes on as messages.

The audio goes out in CHUNK_S pieces, at most LEAD_S ahead of the music's own clock: enough to ride out a late
RPC, little enough that PlayStop does not leave a long tail queued on the robot.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import wave

RATE = 16000
CHUNK_S = 0.5
LEAD_S = 1.0
BYTES_PER_S = 2 * RATE


def say(text: str) -> None:
  print(text, flush=True)


def read_pcm(path: str) -> bytes:
  with wave.open(path, "rb") as f:
    if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
      raise ValueError(f"{path}: needs 16 kHz mono 16-bit, got {f.getframerate()} Hz, {f.getnchannels()} channels")
    return f.readframes(f.getnframes())


def stream(client, pcm: bytes, app: str, stream_id: str, stop: threading.Event,
           now=time.monotonic, wait=None) -> str:
  """Send pcm to the voice service in CHUNK_S pieces, never more than LEAD_S ahead; 'end', 'stopped' or an error."""
  wait = wait or stop.wait
  chunk = int(CHUNK_S * BYTES_PER_S)
  start, sent = now(), 0
  while sent < len(pcm):
    ahead = sent / BYTES_PER_S - (now() - start)  # seconds of music already on the robot, not yet heard
    if ahead > LEAD_S - CHUNK_S:
      if wait(ahead - (LEAD_S - CHUNK_S)):
        return "stopped"
      continue
    if stop.is_set():
      return "stopped"
    code, _ = client.PlayStream(app, stream_id, pcm[sent:sent + chunk])
    if code != 0:
      return f"the robot speaker refused the audio (PlayStream code {code})"
    sent += chunk
  return "end"


class Speaker:
  def __init__(self, client, app: str):
    self.client, self.app = client, app
    self.stop = threading.Event()
    self.thread = None

  def play(self, skip_s: float, path: str) -> None:
    self.halt(quiet=True)
    try:
      pcm = read_pcm(path)
    except (OSError, ValueError, wave.Error) as error:
      say(f"sound: cannot read {path}: {error}")
      return
    skip = int(max(skip_s, 0.0) * RATE) * 2
    self.stop = threading.Event()
    stream_id = str(time.time_ns())

    def run(stop=self.stop):
      result = stream(self.client, pcm[skip:], self.app, stream_id, stop)
      if result not in ("end", "stopped"):
        say(f"sound: {result}")

    self.thread = threading.Thread(target=run, daemon=True)
    self.thread.start()
    say("sound: start (robot speaker)")

  def halt(self, quiet: bool = False) -> None:
    if self.thread is None:
      return
    self.stop.set()
    self.thread.join(5.0)
    self.thread = None
    self.client.PlayStop(self.app)
    if not quiet:
      say("sound: stop")


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--net", required=True, help="network interface cabled to the robot")
  p.add_argument("--domain", type=int, default=0)
  p.add_argument("--app", default="synapse", help="app_name of the stream (PlayStream / PlayStop)")
  p.add_argument("--volume", type=int, help="set the robot speaker volume (0-100) first")
  args = p.parse_args()
  try:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

    ChannelFactoryInitialize(args.domain, args.net)
    client = AudioClient()
    client.SetTimeout(2.0)
    client.Init()
    if args.volume is not None:
      code = client.SetVolume(args.volume)
      if code != 0:
        say(f"sound: SetVolume({args.volume}) returned code {code}")
    code, volume = client.GetVolume()
  except Exception as error:  # no SDK, no DDS: the dance goes on without music
    say(f"sound: robot speaker not available: {error}")
    return 1
  if code == 0 and isinstance(volume, dict):
    volume = volume.get("volume", volume)
  say("sound: robot speaker ready" + (f", volume {volume}" if code == 0 else f" (GetVolume code {code}: is the voice service up?)"))
  speaker = Speaker(client, args.app)
  for line in sys.stdin:
    command, _, rest = line.strip().partition(" ")
    if command == "play":
      skip, _, path = rest.partition(" ")
      speaker.play(float(skip), path)
    elif command == "stop":
      speaker.halt()
    elif command == "quit":
      break
  speaker.halt(quiet=True)
  return 0


if __name__ == "__main__":
  sys.exit(main())
