"""Time one returned waveform on the playback clock and, optionally, at the microphone."""
import contextlib
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy import signal

DEVICE_RATE = 48_000
BLOCK = 480
PRE = 0.12
TAIL = 0.52


def wp(*args):
    return subprocess.check_output(["wpctl", *args], text=True).strip()


@contextlib.contextmanager
def analog_dsp_path(enabled, state):
    # This ThinkPad's SOF topology routes PCM0P through PGA30.0 and then PGA1.0.
    # At raw zero these stages mute PCM even after WirePlumber unmutes the speaker.
    card = Path("/proc/asound/card1/id")
    if not enabled or not card.exists() or card.read_text().strip() != "sofhdadsp":
        yield
        return
    changes = {}
    def read(control):
        text = subprocess.check_output(["amixer", "-c", "1", "cget", "name=" + control], text=True)
        return re.search(r"^\s*: values=([\d,]+)", text, re.M).group(1)
    def write(control, value):
        subprocess.run(["amixer", "-q", "-c", "1", "cset", "name=" + control, value], check=True)
    try:
        for control in ("PGA30.0 30 Playback Volume", "PGA1.0 1 Master Playback Volume"):
            old = read(control)
            if old == "0,0":
                changes[control] = {"before": old}
                write(control, "32,32")  # unity gain; the physical speaker is still at -29.25 dB
                changes[control]["during"] = read(control)
        yield
    finally:
        for control, values in reversed(list(changes.items())):
            write(control, values["before"])
            values["after"] = read(control)
        state["dsp_controls"] = changes


@contextlib.contextmanager
def speaker_level(acoustic, calibrated):
    if not acoustic:
        yield {}
        return
    # Pin the current sink ID so restoration still targets the same device.
    info = wp("inspect", "@DEFAULT_AUDIO_SINK@")
    sink = re.search(r"\bid (\d+),", info).group(1)
    before = wp("get-volume", sink)
    previous_level = re.search(r"Volume:\s*([\d.]+)", before).group(1)
    was_muted = "[MUTED]" in before
    state = {"sink": info.split('node.description = "')[-1].split('"')[0],
             "source": wp("inspect", "@DEFAULT_AUDIO_SOURCE@").split('node.description = "')[-1].split('"')[0],
             "level_before": before, "sink_id": sink}
    try:
        wp("set-volume", sink, "0.32" if calibrated else "0.28")
        wp("set-mute", sink, "0")
        state["level_during"] = wp("get-volume", sink)
        if calibrated:
            state["hardware_mixers"] = {
                k: subprocess.run(["amixer", "-c", "1", "sget", k], capture_output=True,
                                  text=True).stdout.strip().splitlines()[-2:]
                for k in ("Speaker", "Master")}
        with analog_dsp_path(calibrated, state):
            yield state
    finally:
        # For an initially muted sink, mute before restoring its old volume.
        if was_muted:
            wp("set-mute", sink, "1")
        wp("set-volume", sink, previous_level)
        if not was_muted:
            wp("set-mute", sink, "0")
        state["level_after"] = wp("get-volume", sink)


def match_voice(reference, capture, preroll, adc_time):
    """Estimate waveform time zero from multiple speech windows with independent matches."""
    fs = DEVICE_RATE
    filt = signal.butter(4, [400, 5000], btype="bandpass", fs=fs, output="sos")
    ref = signal.sosfilt(filt, reference)
    mic = signal.sosfilt(filt, capture)
    energy = np.r_[0., np.cumsum(mic * mic)]
    win = round(0.20 * fs)
    observations = []
    for start in range(0, len(ref) - win + 1, round(0.22 * fs)):
        snippet = ref[start:start + win]
        power = np.dot(snippet, snippet)
        if power < win * max(1.e-12, np.mean(ref ** 2) * 0.06):
            continue
        lo = max(0, preroll + start - round(0.12 * fs))
        hi = min(len(mic), preroll + start + round(0.47 * fs) + win)
        if hi - lo < win:
            continue
        cross = signal.correlate(mic[lo:hi], snippet, mode="valid", method="fft")
        norm = np.sqrt(np.maximum(energy[lo + win:hi + 1] - energy[lo:hi - win + 1], 1.e-16) * power)
        corr = np.abs(cross) / norm
        offset = int(np.argmax(corr))
        mic_index = lo + offset
        observations.append({"ref_s": start / fs, "mic_index": mic_index, "abs_ncc": float(corr[offset]),
                             "sample_lag": mic_index - (preroll + start),
                             "origin_s": adc_time(mic_index) - start / fs})
    strong = [o for o in observations if o["abs_ncc"] >= 0.16]
    result = {"windows": observations, "accepted": 0, "mic_peak": float(np.max(np.abs(capture))),
              "origin_s": None, "correlation_threshold": 0.16}
    if len(strong) < 3:
        return result
    # A periodic speech segment can yield a false peak. Require cross-window agreement.
    middle = np.median([x["sample_lag"] for x in strong])
    consistent = [x for x in strong if abs(x["sample_lag"] - middle) <= 0.005 * fs]
    if len(consistent) < 3 or len(consistent) < len(strong) / 2:
        return result
    origins = np.array([x["origin_s"] for x in consistent])
    origin = float(np.median(origins))
    result.update(accepted=len(consistent), origin_s=origin,
                  median_abs_ncc=float(np.median([x["abs_ncc"] for x in consistent])),
                  origin_residual_p95_ms=float(np.percentile(np.abs(origins - origin), 95) * 1000))
    return result


def marker_signal(reverse):
    time_axis = np.arange(round(0.28 * DEVICE_RATE)) / DEVICE_RATE
    lo, hi = (5200, 850) if reverse else (850, 5200)
    sweep = signal.chirp(time_axis, f0=lo, t1=0.28, f1=hi, method="logarithmic")
    return (0.68 * sweep * signal.windows.tukey(len(sweep), alpha=0.14)).astype("float32")


def locate_marker(mic, marker, at, adc_time, dac_time):
    fs = DEVICE_RATE
    lo = max(0, at - round(0.13 * fs))
    hi = min(len(mic), at + len(marker) + round(0.50 * fs))
    filt = signal.butter(4, [660, 6000], btype="bandpass", fs=fs, output="sos")
    piece = signal.sosfilt(filt, mic[lo:hi])
    template = signal.sosfilt(filt, marker)
    power = np.r_[0., np.cumsum(piece ** 2)]
    norm = np.sqrt(np.maximum(power[len(template):] - power[:-len(template)], 1.e-14) * (template @ template))
    scores = np.abs(signal.correlate(piece, template, mode="valid", method="fft")) / norm
    peak = int(np.argmax(scores))
    rest = scores[np.abs(np.arange(len(scores)) - peak) > 0.008 * fs]
    median = np.median(rest)
    ncc = float(scores[peak])
    z = float((ncc - median) / max(1.e-8, 1.4826 * np.median(np.abs(rest - median))))
    ratio = float(ncc / max(1.e-8, rest.max()))
    return dict(source_sample=at, mic_sample=lo + peak, abs_ncc=ncc, robust_z=z,
                peak_over_next=ratio, dac_s=dac_time(at), mic_s=adc_time(lo + peak),
                valid=bool(ncc >= 0.03 and z >= 10 and ratio >= 1.3))


def play(wave, rate, t0, acoustic=False, calibrated=False):
    """Return session-relative DAC timestamps. Capture only this short playback in RAM."""
    assert DEVICE_RATE % rate == 0
    ref = signal.resample_poly(wave, DEVICE_RATE // rate, 1).astype("float32")
    pre = round(PRE * DEVICE_RATE)
    markers = []
    if calibrated:
        first = marker_signal(False)
        at = pre
        pre = at + len(first) + round(0.10 * DEVICE_RATE)
        markers = [(at, first), (pre + len(ref) + round(0.09 * DEVICE_RATE), marker_signal(True))]
    last = markers[-1][0] + len(markers[-1][1]) if markers else pre + len(ref)
    total = last + round(TAIL * DEVICE_RATE)
    output = np.zeros(total, dtype="float32")
    for at, marker in markers:
        output[at:at + len(marker)] = marker
    output[pre:pre + len(ref)] = np.clip(ref, -1, 1)
    channels = 2 if calibrated else 1
    capture = np.zeros((total, channels), dtype="float32") if acoustic else None
    cursor = 0
    blocks, statuses = [], []
    done = threading.Event()

    def transfer(indata, outdata, frames, ti, status):
        nonlocal cursor
        wall = time.perf_counter() - t0
        n = min(frames, total - cursor)
        blocks.append((cursor, ti.currentTime, ti.outputBufferDacTime, ti.inputBufferAdcTime, wall))
        if status:
            statuses.append([cursor, str(status)])
        outdata.fill(0)
        outdata[:n] = output[cursor:cursor + n, None]
        if acoustic:
            capture[cursor:cursor + n] = indata[:n]
        cursor += n
        if cursor == total:
            raise sd.CallbackStop

    with speaker_level(acoustic, calibrated) as route:
        options = dict(samplerate=DEVICE_RATE, channels=channels, dtype="float32", blocksize=BLOCK,
                       latency=0.035, finished_callback=done.set)
        if acoustic:
            stream = sd.Stream(callback=transfer, **options)
        else:
            def output_callback(outdata, frames, ti, status):
                transfer(None, outdata, frames, ti, status)
            stream = sd.OutputStream(callback=output_callback, **options)
        samples = []
        try:
            stream.start()
            for _ in range(20):
                a = time.perf_counter() - t0
                port_time = stream.time
                b = time.perf_counter() - t0
                samples.append((b - a, (a + b) / 2 - port_time))
            if not done.wait(total / DEVICE_RATE + 6):
                raise RuntimeError("playback did not finish")
        finally:
            stream.stop()
            stream.close()
    assert cursor == total and blocks
    starts = np.array([row[0] for row in blocks])
    clock_offset = min(samples)[1]
    # currentTime on ALSA is the callback's position on PortAudio's clock.
    # Some ALSA plug-ins return an incompatible epoch. Detect that case explicitly.
    residual = np.array([row[4] - (row[1] + clock_offset) for row in blocks])
    if np.max(np.abs(residual)) > 0.2:
        raise RuntimeError("PortAudio callback and stream clocks disagree")
    def clock_at(indices, field):
        idx = np.asarray(indices)
        k = np.searchsorted(starts, idx, side="right") - 1
        clocks = np.array([row[field] for row in blocks])
        if np.any(np.abs(clocks[k] - np.array([row[1] for row in blocks])[k]) > 2):
            raise RuntimeError("audio driver returned invalid ADC/DAC timestamps")
        val = clocks[k] + clock_offset + (idx - starts[k]) / DEVICE_RATE
        return float(val) if val.ndim == 0 else val

    result = {"rate": DEVICE_RATE, "block_samples": BLOCK, "pre_roll_s": pre / DEVICE_RATE, "tail_s": TAIL,
              "device": str(sd.query_devices(kind="output")["name"]), "route": route,
              "callback_flags": statuses, "clock_offset_calibration_rtt_us": min(samples)[0] * 1e6,
              "callback_clock_residual_abs_p95_ms": float(np.percentile(np.abs(residual), 95) * 1000),
              "dac_first_sample_s": clock_at(pre, 2)}
    if acoustic:
        result["acoustic"] = match_voice(output[pre:pre + len(ref)], capture[:, 0], pre, lambda i: clock_at(i, 3))
    if calibrated:
        measurements = []
        for channel in range(channels):
            pair = [locate_marker(capture[:, channel], marker, at, lambda i: clock_at(i, 3),
                                  lambda i: clock_at(i, 2)) for at, marker in markers]
            lags = [(m["mic_sample"] - m["source_sample"]) / DEVICE_RATE for m in pair]
            usable = all(m["valid"] for m in pair) and abs(lags[1] - lags[0]) < 0.006
            measurements.append(dict(channel=channel, markers=pair, usable=usable))
        result["calibration"] = measurements
        good = [entry for entry in measurements if entry["usable"]]
        if good:
            best = max(good, key=lambda entry: min(m["abs_ncc"] for m in entry["markers"]))
            a, b = best["markers"]
            slope = (b["mic_s"] - a["mic_s"]) / ((b["source_sample"] - a["source_sample"]) / DEVICE_RATE)
            origin = a["mic_s"] + slope * (pre - a["source_sample"]) / DEVICE_RATE
            result["acoustic_voice_only"] = result["acoustic"]
            result["acoustic"] = dict(method="two acoustic markers", channel=best["channel"],
                                      origin_s=origin, seconds_per_wav_second=slope,
                                      dac_to_mic_ms=[(m["mic_s"] - m["dac_s"]) * 1000 for m in (a, b)])
    return result, lambda source_samples: clock_at(pre + np.asarray(source_samples) * (DEVICE_RATE // rate), 2)

