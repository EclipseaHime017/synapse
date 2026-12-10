"""Check the released arrays and WAV together, on CPU. Requires only NumPy."""
import argparse
import json
import wave
from pathlib import Path

import numpy as np


def verify(folder):
    m = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    with wave.open(str(folder / "reply.wav"), "rb") as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        rate, samples = f.getframerate(), f.getnframes()
        pcm = np.frombuffer(f.readframes(samples), dtype="<i2").astype(np.float64) / 32768
    assert abs(np.sqrt(np.mean(pcm ** 2)) - m["audio_rms"]) < 1 / 32768
    with np.load(folder / "hidden_states.npz", allow_pickle=False) as a:
        n, steps = len(a["codec_ids"]), a["talker_condition_index"]
        native, control = a["thinker_reply"], a["thinker_eos_pad"]
        condition, last = a["thinker_condition_per_codec"], a["talker_hidden"]
        assert native.shape == (1, m["thinker_reply_count"], 2048)
        assert last.shape == (1, n, 896) and condition.shape == (1, n, 2048)
        assert steps.shape == (n,) and np.all(steps >= -2)
        assert np.isfinite(native).all() and np.isfinite(last).all()
        assert len(a["thinker_reply_ids"]) == native.shape[1]
        assert np.array_equal(a["thinker_reply_ids"], m["thinker_text_ids_with_stop"][:-1])
        assert np.array_equal(condition[:, steps >= 0], native[:, steps[steps >= 0]])
        for marker, col in ((-1, 0), (-2, 1)):
            assert np.all(condition[:, steps == marker] == control[:, col:col + 1])
        start, stop = a["wav_sample_start"], a["wav_sample_stop"]
        assert n == m["talker_code_count"] and rate == m["wav_rate"] == int(a["wav_rate"])
        assert np.array_equal(start[1:], stop[:-1]) and start[0] == 0 and stop[-1] == samples
        assert np.all(stop - start == m["samples_per_code"])
        assert m["talker_terminator"] not in a["codec_ids"]
        assert np.all(np.diff(a["codec_emit_s"]) > 0)
        for clock, latency in (("dac_start_s", "emit_to_dac_s"), ("acoustic_start_s", "emit_to_acoustic_s")):
            if clock in a:
                assert np.all(np.diff(a[clock]) > 0)
                assert np.allclose(a[clock] - a["codec_emit_s"], a[latency]) and np.all(a[latency] > 0)
        if m["playback"].get("acoustic", {}).get("method") == "two acoustic markers":
            assert "acoustic_start_s" in a
            assert any(channel["usable"] for channel in m["playback"]["calibration"])
            assert m["playback"]["route"]["level_after"] == m["playback"]["route"]["level_before"]
        if (folder / "timing_unmarked.npz").exists():
            other = json.loads((folder / "metrics_unmarked.json").read_text(encoding="utf-8"))
            assert m["fp32_wav_sha256"] == other["fp32_wav_sha256"]
            with np.load(folder / "timing_unmarked.npz", allow_pickle=False) as unmarked:
                assert np.array_equal(a["codec_ids"], unmarked["codec_ids"])
                assert np.array_equal(start, unmarked["wav_sample_start"])
                assert np.allclose(unmarked["dac_start_s"] - unmarked["codec_emit_s"], unmarked["emit_to_dac_s"])
        print(f"{native.shape} thinker, {last.shape} talker; {n} codes, {samples} samples, "
              f"{rate} Hz, {samples / rate:.3f} s; NPZ and WAV agree.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    verify(p.parse_args().folder)

