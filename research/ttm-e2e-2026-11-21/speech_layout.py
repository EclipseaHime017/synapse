"""Place native Qwen audio and hidden states on a published sample-based pause schedule."""
from shutil import copyfile
import wave

import numpy as np

from runtime import read, sha

RATE = 24000
HOP = 480


def check_layout(layout, lines, seed):
    if (layout["schema"] != "amanda-qwen-pause-layout-v1" or layout["sample_rate"] != RATE
            or layout["seed"] != seed or [line["text"] for line in layout["lines"]] != lines
            or any(line["seed"] != seed for line in layout["lines"])):
        raise ValueError("The speech layout must match every input line and its Qwen seed")
    samples, frames = layout["samples"], layout["frames"]
    if not (frames-1)*HOP < samples <= frames*HOP:
        raise ValueError("The layout duration is inconsistent with the 50 Hz clock")
    spans = sorted((p["start_sample"],p["end_sample"]) for p in layout["pieces"]+layout["pauses"])
    end = 0
    for start, stop in spans:
        if start != end or stop <= start:
            raise ValueError("Overlapping or missing regions in the speech clock")
        end = stop
    if end != samples:
        raise ValueError("The speech clock does not cover its full duration")


def read_pcm(path):
    with wave.open(str(path),"rb") as f:
        if (f.getnchannels(),f.getsampwidth(),f.getframerate()) != (1,2,RATE):
            raise ValueError("Expected a mono 24 kHz PCM16 take")
        return np.frombuffer(f.readframes(f.getnframes()),dtype="<i2")


def assemble(layout, folders):
    """Work only from native speech, the word clock and the input script."""
    n = layout["frames"]
    clock = HOP*np.arange(n)
    pcm = np.zeros(n*HOP,dtype="<i2")
    talker = np.zeros((n,896),dtype=np.float32)
    speaking = np.zeros(n,dtype=bool)
    native_row = np.full(n,-1,dtype=np.int32)
    line_index = np.full(n,-1,dtype=np.int16)
    thinker, ids = [], []
    for i, (line,folder) in enumerate(zip(layout["lines"],folders,strict=True),1):
        if sha(folder/"reply.wav") != line["native_wav_sha256"]:
            raise ValueError(f"Line {i}: Qwen audio differs from its aligned take; its word clock cannot be reused")
        m = read(folder/"metrics.json")
        if m["requested_reply"] != line["text"] or m["reply"] != line["text"] or m["seed"] != line["seed"]:
            raise ValueError(f"Line {i}: native Qwen script or seed differs")
        raw = read_pcm(folder/"reply.wav")
        with np.load(folder/"hidden_states.npz",allow_pickle=False) as z:
            timing = z["talker_hidden"][0]
            text = z["thinker_reply"][0]
            tokens = z["thinker_reply_ids"]
        if timing.shape != (len(raw)//HOP,896) or len(raw)%HOP or text.shape != (len(tokens),2048):
            raise ValueError(f"Line {i}: native frame or token clock differs")
        thinker.append(text)
        ids.append(tokens)
        for piece in (p for p in layout["pieces"] if p["line"] == i):
            start,stop = piece["start_sample"],piece["end_sample"]
            a,b = piece["native_start_sample"],piece["native_end_sample"]
            if not 0 <= a < b <= len(raw) or b-a != stop-start:
                raise ValueError(f"Line {i}: invalid native audio cut")
            pcm[start:stop] = raw[a:b]
            mask = (clock>=start) & (clock<stop)
            rows = (clock[mask]-start+a)//HOP
            talker[mask] = timing[rows]
            native_row[mask] = rows
            line_index[mask] = i-1
        for word in line["words"]:
            speaking |= (clock >= word["start_sample"]) & (clock < word["end_sample"])
    if (speaking & (native_row < 0)).any():
        raise ValueError("Word intervals extend outside the aligned native speech")
    return pcm,dict(thinker_reply=np.concatenate(thinker),thinker_reply_ids=np.concatenate(ids),
                    talker_hidden=talker,is_speaking=speaking,native_talker_row=native_row,
                    sentence_index=line_index,fps=50,wav_rate=RATE)


def place_on_clock(out, layout_path, stats):
    layout = read(layout_path)
    check_layout(layout,[u["text"] for u in stats["utterances"]],stats["seed"])
    pcm,features = assemble(layout,[out/f"line-{i:03d}" for i in range(1,len(layout["lines"])+1)])
    with wave.open(str(out/"speech.wav"),"wb") as f:
        f.setparams((1,2,RATE,0,"NONE","not compressed"))
        f.writeframes(pcm.tobytes())
    np.savez_compressed(out/"features.npz",**features)
    copyfile(layout_path,out/"speech-layout.json")
    stats.update(native_concatenated_frames=stats["frames"],frames=layout["frames"],
                 samples=len(pcm),seconds=len(pcm)/RATE,speaking_frames=int(features["is_speaking"].sum()),
                 mask_method="Half-open WhisperX word sample intervals at the start of each 20 ms frame",
                 clock="Published word cuts in sample units; per-line frame_start/stop refer to native concatenation",
                 layout_seed=layout["seed"], layout_sha256=sha(layout_path),
                 artificial_pause_samples=sum(p["end_sample"]-p["start_sample"] for p in layout["pauses"]),
                 end_pad_samples=len(pcm)-layout["samples"],
                 wave_sha256=sha(out/"speech.wav"), features_sha256=sha(out/"features.npz"))
