"""Music for the clips: played by a system player, started with a clip's first frame and stopped with its last.

Every clip gets a WAV cut beforehand so that its first sample belongs to the clip's first frame (silence in front
when the music starts later), so starting it needs no timing. Nothing here may stop or slow down the robot: the
player is started and watched by its own thread, and every failure becomes a message while the policy runs on.
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import wave
from typing import Dict, List, Optional

PLAYERS = (("aplay", ["-q"]), ("pw-play", []), ("paplay", []), ("ffplay", ["-nodisp", "-autoexit", "-loglevel", "error"]))


def cut(source: str, out: str, first_s: float, duration_s: float) -> None:
  """Write duration_s of source to out, from first_s on; a negative first_s puts silence in front."""
  try:
    with wave.open(source, "rb") as f:
      params, data = f.getparams(), f.readframes(f.getnframes())
  except (wave.Error, EOFError):  # not a PCM WAV
    if shutil.which("ffmpeg") is None:
      raise RuntimeError(f"{os.path.basename(source)} is not a PCM WAV and there is no ffmpeg to convert it")
    plain = out + ".pcm.wav"
    done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", source, "-vn", "-c:a", "pcm_s16le", plain], capture_output=True, text=True)
    if done.returncode:
      raise RuntimeError(f"ffmpeg cannot read {os.path.basename(source)}: {done.stderr.strip()[-200:]}")
    with wave.open(plain, "rb") as f:
      params, data = f.getparams(), f.readframes(f.getnframes())
    os.remove(plain)
  size = params.sampwidth * params.nchannels
  begin, total = int(round(first_s * params.framerate)), int(round(duration_s * params.framerate))
  quiet = (b"\x80" if params.sampwidth == 1 else b"\x00") * size  # 8-bit WAV is unsigned
  body = quiet * min(max(-begin, 0), total) + data[max(begin, 0) * size:]
  if begin * size >= len(data):
    raise RuntimeError(f"{os.path.basename(source)} ends before this clip begins")
  with wave.open(out, "wb") as f:
    f.setparams(params._replace(nframes=0))
    f.writeframes(body[:total * size])


def player_command() -> Optional[List[str]]:
  for name, options in PLAYERS:
    if shutil.which(name):
      command = [name] + options
      # the control loop may run with real-time priority, which the player would inherit
      if os.sched_getscheduler(0) != os.SCHED_OTHER and shutil.which("chrt"):
        command = ["chrt", "-o", "0"] + command
      return command
  return None


class Sound:
  """Plays the file of the clip being tracked. follow() is called once per control tick and only looks at flags."""

  def __init__(self, files: Dict[int, str], command: List[str]):
    self.files, self.command = files, command
    self.messages: List[str] = []
    self._playing = False
    self._jobs: "queue.Queue" = queue.Queue()
    self._thread = threading.Thread(target=self._work, daemon=True)
    self._thread.start()

  def follow(self, clip: int, tracking: bool) -> None:
    if tracking and not self._playing:
      self._playing = True
      if clip in self.files:
        self._jobs.put(self.files[clip])
    elif not tracking and self._playing:
      self._playing = False
      self._jobs.put(None)

  def close(self) -> None:
    self._jobs.put("")
    self._thread.join(2.0)

  def _work(self) -> None:
    process = None
    while True:
      try:
        job = self._jobs.get(timeout=0.2)
      except queue.Empty:
        if process is not None and process.poll() is not None:  # ended by itself: the end of the music, or an error
          if process.returncode:
            error = (process.stderr.read() or b"").decode("utf-8", "replace").strip()
            self.messages.append(f"sound: player failed: {error[-200:] or process.returncode}")
          process.stderr.close()
          process = None
        continue
      if process is not None:
        if process.poll() is None:
          process.terminate()
          process.wait()
          self.messages.append("sound: stop")
        process.stderr.close()
        process = None
      if job == "":
        return
      if job is not None:
        try:
          process = subprocess.Popen(self.command + [job], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
          self.messages.append("sound: start")
        except OSError as error:
          self.messages.append(f"sound: cannot start {self.command[0]}: {error}")


def cut_clip(text: str, duration_s: float, out: str) -> str:
  """'file@seconds' (the time in the file at the clip's first frame) -> the clip's own WAV at out; a message."""
  path, _, seconds = text.rpartition("@")
  cut(path, out, float(seconds), duration_s)
  begins = max(-float(seconds), 0.0)
  return f"sound: {os.path.basename(path)}" + (f", starts {begins:.1f} s into the clip" if begins else "")


def prepare(requests: Dict[int, str], durations: Dict[int, float], folder: str, report) -> Optional[Sound]:
  """Sound for {clip index: 'file@seconds'} (the time in the file at the clip's first frame), or None."""
  if not requests:
    return None
  command = player_command()
  if command is None:
    report(f"sound off: none of {', '.join(name for name, _ in PLAYERS)} is installed")
    return None
  files = {}
  for clip, text in requests.items():
    try:
      files[clip] = os.path.join(folder, f"clip{clip}.wav")
      report(cut_clip(text, durations[clip], files[clip]))
    except Exception as error:  # whatever is wrong with the music, the policy has to run
      files.pop(clip, None)
      report(f"sound off for this clip: {error}")
  return Sound(files, command) if files else None
