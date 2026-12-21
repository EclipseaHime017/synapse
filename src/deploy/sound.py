"""Music for the clips, on the G1's own speaker: started with a clip's first frame and stopped with its last.

Every clip gets a WAV cut beforehand, in the speaker's format (16 kHz mono 16-bit), so that its first sample
belongs to the clip's first frame (silence in front when the music starts later); starting it needs no timing.
The robot's voice service plays it (PlayStream): a separate process, deploy.speaker, talks to it over DDS, so
neither the audio nor its RPC calls can stop or slow down the control loop. The computer running the policy
plays nothing itself. Every failure becomes a message while the policy runs on.
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import threading
import wave
from typing import Dict, List, Optional

import numpy as np

RATE = 16000  # what the G1 voice service plays: 16 kHz, mono, 16-bit little-endian


def _read(source: str, out: str):
  """(samples as float, -1..1, shape (n, channels), sample rate) of a WAV, or of anything ffmpeg reads."""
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
  if params.sampwidth == 1:  # 8-bit WAV is unsigned
    x = (np.frombuffer(data, np.uint8).astype(np.float64) - 128.0) / 128.0
  elif params.sampwidth in (2, 4):
    x = np.frombuffer(data, f"<i{params.sampwidth}").astype(np.float64) / float(2 ** (8 * params.sampwidth - 1))
  else:
    raise RuntimeError(f"{os.path.basename(source)}: {8 * params.sampwidth}-bit samples are not supported")
  return x[:len(x) - len(x) % params.nchannels].reshape(-1, params.nchannels), params.framerate


def resample(x: np.ndarray, n: int) -> np.ndarray:
  """x (mono) at n samples over the same time: band-limited (FFT), so nothing above the new Nyquist folds back."""
  if n == len(x) or len(x) == 0:
    return x.copy() if len(x) == n else np.zeros(n)
  spectrum = np.fft.rfft(x)
  keep = min(len(spectrum), n // 2 + 1)
  return np.fft.irfft(spectrum[:keep], n) * (n / len(x))


def cut(source: str, out: str, first_s: float, duration_s: float) -> None:
  """Write duration_s of source to out (16 kHz mono 16-bit), from first_s on; a negative first_s puts silence in front."""
  x, rate = _read(source, out)
  begin, total = int(round(first_s * rate)), int(round(duration_s * rate))
  if begin >= len(x):
    raise RuntimeError(f"{os.path.basename(source)} ends before this clip begins")
  mono = x.mean(axis=1)
  body = np.concatenate([np.zeros(min(max(-begin, 0), total)), mono[max(begin, 0):]])[:total]
  body = np.concatenate([body, np.zeros(total - len(body))])  # the music may end before the clip
  pcm = np.clip(np.round(resample(body, int(round(duration_s * RATE))) * 32768.0), -32768, 32767).astype("<i2")
  with wave.open(out, "wb") as f:
    f.setnchannels(1)
    f.setsampwidth(2)
    f.setframerate(RATE)
    f.writeframes(pcm.tobytes())


def speaker_command(net: str, domain: int, app: str, volume: Optional[int]) -> List[str]:
  """argv of the robot speaker process (deploy.speaker), at normal priority even under a real-time control loop."""
  command = [sys.executable, "-m", "deploy.speaker", "--net", net, "--domain", str(domain), "--app", app]
  if volume is not None:
    command += ["--volume", str(int(volume))]
  if os.sched_getscheduler(0) != os.SCHED_OTHER and shutil.which("chrt"):
    command = ["chrt", "-o", "0"] + command
  return command


class Sound:
  """Plays the file of the clip being tracked on the robot. follow() is called once per control tick and only looks at flags.

  One speaker process lives as long as this object: it joins DDS once, so starting a clip's music costs one line
  on a pipe. latency_s skips that much of each file, for the speaker's own delay (sound.latency_s).
  """

  def __init__(self, files: Dict[int, str], command: List[str], latency_s: float = 0.0):
    self.files, self.command, self.latency_s = files, command, latency_s
    self.messages: List[str] = []
    self._playing = False
    self._jobs: "queue.Queue" = queue.Queue()
    self._process: Optional[subprocess.Popen] = None
    self._thread = threading.Thread(target=self._work, daemon=True)
    self._thread.start()

  def follow(self, clip: int, tracking: bool) -> None:
    if tracking and not self._playing:
      self._playing = True
      if clip in self.files:
        self._jobs.put(f"play {self.latency_s:.3f} {self.files[clip]}")
    elif not tracking and self._playing:
      self._playing = False
      self._jobs.put("stop")

  def close(self) -> None:
    self._jobs.put("")
    self._thread.join(3.0)

  def _listen(self, process: subprocess.Popen) -> None:
    for line in process.stdout:
      text = line.decode("utf-8", "replace").strip()
      if text:
        self.messages.append(text if text.startswith("sound") else f"sound: {text[-200:]}")
    code = process.wait()
    if code:
      self.messages.append(f"sound: the robot speaker process ended ({code}); no music from here on")

  def _work(self) -> None:
    try:
      self._process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except OSError as error:
      self.messages.append(f"sound: cannot start the robot speaker process: {error}")
      return
    threading.Thread(target=self._listen, args=(self._process,), daemon=True).start()
    while True:
      job = self._jobs.get()
      try:
        self._process.stdin.write(((job or "quit") + "\n").encode("utf-8"))
        self._process.stdin.flush()
      except (BrokenPipeError, OSError):
        pass  # _listen reports the end of the process
      if job == "":
        try:
          self._process.wait(2.0)
        except subprocess.TimeoutExpired:
          self._process.kill()
        return


def cut_clip(text: str, duration_s: float, out: str) -> str:
  """'file@seconds' (the time in the file at the clip's first frame) -> the clip's own WAV at out; a message."""
  path, _, seconds = text.rpartition("@")
  cut(path, out, float(seconds), duration_s)
  begins = max(-float(seconds), 0.0)
  return f"sound: {os.path.basename(path)}" + (f", starts {begins:.1f} s into the clip" if begins else "")


def prepare(requests: Dict[int, str], durations: Dict[int, float], folder: str, report,
            command: Optional[List[str]], latency_s: float = 0.0) -> Optional[Sound]:
  """Sound for {clip index: 'file@seconds'} (the time in the file at the clip's first frame), or None.

  command: the robot speaker process (speaker_command), None when there is no robot (--fake)."""
  if not requests:
    return None
  if command is None:
    report("sound off: the music plays on the robot's speaker, and there is no robot")
    return None
  files = {}
  for clip, text in requests.items():
    try:
      files[clip] = os.path.join(folder, f"clip{clip}.wav")
      report(cut_clip(text, durations[clip], files[clip]))
    except Exception as error:  # whatever is wrong with the music, the policy has to run
      files.pop(clip, None)
      report(f"sound off for this clip: {error}")
  return Sound(files, command, latency_s) if files else None
