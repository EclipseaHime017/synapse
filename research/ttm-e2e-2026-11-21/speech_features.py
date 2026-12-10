"""Teacher-force each input line, preserving its native Talker rows and PCM on one 50 Hz clock."""
import argparse
import os
from pathlib import Path
import subprocess
import time
import wave

import numpy as np
from runtime import configuration, gpu, read, save, sha


def activity(pcm):
    # Same relative amplitude threshold as the validated Qwen probe; bridge brief within-word gaps.
    frames = pcm.astype(np.float64).reshape(-1,480)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    if not rms.max():
        return np.zeros(len(rms),bool)
    mask = rms >= rms.max() * 10**(-30/20)
    active = np.flatnonzero(mask)
    for left,right in zip(active[:-1], active[1:]):
        if 1 < right-left <= 5:
            mask[left+1:right] = True
    return mask


def generate(cfg, text, out, seed, layout=None):
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Supply at least one nonempty line of dialogue")
    if layout is not None:
        from speech_layout import check_layout
        check_layout(read(layout), lines, seed)
    out.mkdir()
    all_text, all_ids, all_timing, masks, records = [], [], [], [], []
    text_index = frame_index = 0
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="0")
    t0 = time.perf_counter()
    with wave.open(str(out/"speech.wav"), "wb") as combined:
        combined.setparams((1,2,24000,0,"NONE","not compressed"))
        for index, line in enumerate(lines,1):
            folder=out/f"line-{index:03d}"
            folder.mkdir()
            requested=folder/"script.txt"
            requested.write_bytes(line.encode("utf-8"))
            start=time.perf_counter()
            snapshot=gpu()
            args=[cfg["qwen_python"], "-u", cfg["qwen_probe"], "--input", cfg["qwen_input"], "--script-file", requested,
                  "--out", folder, "--seed", str(seed), "--playback", "none"]
            if "qwen_model" in cfg:
                args.extend(["--model", cfg["qwen_model"]])
            with (folder/"probe.log").open("w") as log:
                subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT,check=True)
            wall=time.perf_counter()-start
            m=read(folder/"metrics.json")
            if (m["mode"]!="scripted" or m["requested_reply"]!=m["reply"] or m["reply"]!=line
                    or m["seed"]!=seed or m["forced_text_ids_with_stop"]!=m["thinker_text_ids_with_stop"]):
                raise ValueError(f"Teacher-forced reply verification failed on line {index}")
            with np.load(folder/"hidden_states.npz",allow_pickle=False) as z:
                text_states, timing=z["thinker_reply"][0],z["talker_hidden"][0]
                ids=z["thinker_reply_ids"]
                q,n=len(text_states),len(timing)
                assert text_states.shape==(q,2048) and timing.shape==(n,896)
                assert n==len(z["codec_ids"]) and q==len(ids) and q and n
                np.testing.assert_array_equal(ids,m["forced_text_ids_with_stop"][:-1])
                np.testing.assert_array_equal(z["wav_sample_start"],np.arange(n)*480)
                np.testing.assert_array_equal(z["wav_sample_stop"],np.arange(1,n+1)*480)
                assert np.isfinite(timing).all() and np.isfinite(text_states).all()
            with wave.open(str(folder/"reply.wav"),"rb") as wav:
                assert (wav.getframerate(),wav.getsampwidth(),wav.getnchannels(),wav.getnframes())==(24000,2,1,n*480)
                raw=wav.readframes(n*480)
            mask=activity(np.frombuffer(raw,dtype="<i2"))
            combined.writeframesraw(raw)
            all_text.append(text_states)
            all_ids.append(ids)
            all_timing.append(timing)
            masks.append(mask)
            records.append(dict(line=index,text=line,seed=seed,frame_start=frame_index,frame_stop=frame_index+n,
                                pcm_sample_start=480*frame_index,pcm_sample_stop=480*(frame_index+n),
                                thinker_start=text_index,thinker_stop=text_index+q,speaking_frames=int(mask.sum()),
                                gpu_before=snapshot, probe_wall_s=wall, probe_times_s=m["times"],
                                wave_sha256=sha(folder/"reply.wav"), checkpoint_revision=m["checkpoint_revision"]))
            text_index+=q
            frame_index+=n
    np.savez_compressed(out/"features.npz",thinker_reply=np.concatenate(all_text),thinker_reply_ids=np.concatenate(all_ids),
                        talker_hidden=np.concatenate(all_timing),is_speaking=np.concatenate(masks),
                        fps=50,wav_rate=24000)
    stats=dict(seed=seed, frames=frame_index, text_tokens=text_index, samples=frame_index*480,seconds=frame_index/50,
               speaking_frames=int(sum(mask.sum() for mask in masks)), utterances=records,
               mask_method="20 ms PCM RMS, per line -30 dB from peak RMS, bridge internal gaps <=80 ms",
               text_memory="all forced text tokens from all input lines", artificial_pause_samples=0,
               probe_and_generation_s=sum(v["probe_wall_s"] for v in records), stage_body_s=time.perf_counter()-t0,
               wave_sha256=sha(out/"speech.wav"), features_sha256=sha(out/"features.npz"))
    if layout is not None:
        from speech_layout import place_on_clock
        place_on_clock(out,layout,stats)
        stats["stage_body_s"]=time.perf_counter()-t0
    save(out/"timeline.json",stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--speech-layout", type=Path, help="Sample-based native word cuts and pauses for this exact script and seed")
    a=p.parse_args()
    generate(configuration(a.config),a.input.read_text(encoding="utf-8-sig"),a.out,a.seed,a.speech_layout)
