"""50 Hz motion on a sample-exact edited WAV, with fixed pauses and bounded motion warp."""

import argparse
import json
import math
from pathlib import Path
import tempfile
import wave

import numpy as np
import torch

from .data import frame_times, speaking_mask
from .motion import FIELD_WIDTHS, FPS, G1_JOINT_NAMES, MotionFields
from .pair_recording import digest, read_json, save_json
from .real_data import CONTACT_HEIGHT_M, CONTACT_SPEED_M_S, load_g1
from .timewarp import SentenceTake, TimeWarp, normalized_word


RATE = 24000
ORIGINAL_SEEDS = (20261121, 20261122, 20261123)
SLOTS = ((20261121, "s12"), (20261122, "s06"), (20261122, "s15"), (20261123, "s15"))
LOW, HIGH = 0.5, 2.0
MOTION_SOURCES = {"v2": "amanda_04_g1_50hz.npz",
                  "v3": "../e3-amanda-2026-11-21/reference/amanda_04_g1_50hz_smoothed.npz"}


def word_blocks(words):
    cuts = [0]
    for i in range(1, len(words)):
        if words[i]["start"] - words[i-1]["end"] >= .3 - 1e-9:
            cuts.append(i)
    cuts.append(len(words))
    return list(zip(cuts, cuts[1:]))


def block_ratios(sentence, take_words):
    original = sentence["words"]
    if [normalized_word(w["word"]) for w in take_words] != [normalized_word(w["word"]) for w in original]:
        raise ValueError(f"{sentence['id']}: word sequences differ")
    for words in (original, take_words):
        last = 0.
        for w in words:
            if not last <= w["start"] < w["end"] or not math.isfinite(w["end"]):
                raise ValueError("invalid aligned word interval")
            last = w["end"]
    return [(take_words[j-1]["end"] - take_words[i]["start"]) / (original[j-1]["end"] - original[i]["start"])
            for i, j in word_blocks(original)]


def feasible(ratios):
    return all(LOW - 1e-9 <= r <= HIGH + 1e-9 for r in ratios)


def bounded_anchors(source, desired):
    """Keep the two endpoints, satisfying each rate while staying near the next word boundary."""
    x, wanted = np.asarray(source, dtype=np.float64), np.asarray(desired, dtype=np.float64)
    if len(x) < 2 or len(x) != len(wanted) or np.any(np.diff(x) <= 0) or np.any(np.diff(wanted) < 0):
        raise ValueError("invalid anchors")
    if not feasible([(wanted[-1] - wanted[0]) / (x[-1] - x[0])]):
        raise ValueError("speech block duration cannot satisfy rate limits")
    y = wanted.copy()
    for k in range(1, len(x) - 1):
        dx, remaining = x[k] - x[k-1], x[-1] - x[k]
        lower = max(y[k-1] + LOW * dx, y[-1] - HIGH * remaining)
        upper = min(y[k-1] + HIGH * dx, y[-1] - LOW * remaining)
        y[k] = np.clip(wanted[k], lower, upper)
    if not feasible(np.diff(y) / np.diff(x)):
        raise ArithmeticError("bounded redistribution failed")
    return y


def _word_knots(src, dst):
    x, y = [src[0]["start"]], [dst[0]["start"]]
    for i in range(1, len(src)):
        a, b = src[i-1]["end"], src[i]["start"]
        c, d = dst[i-1]["end"], dst[i]["start"]
        if b - a < 1e-9:
            x.append(a)
            y.append((c + d) / 2)
        else:
            x.extend((a, b))
            y.extend((c, d))
    x.append(src[-1]["end"])
    y.append(dst[-1]["end"])
    return x, y


def spike_stats(q, previous=None):
    joints = np.asarray(q, dtype=np.float64)
    if previous is not None:
        joints = np.concatenate((np.asarray(previous)[None], joints))
    speed = np.abs(np.diff(joints, axis=0)) * FPS
    i, j = np.unravel_index(speed.argmax(), speed.shape)
    return dict(max_rad_s=float(speed[i, j]), joint=G1_JOINT_NAMES[j], peak_frame=int(i) + int(previous is None),
                frames_over_8=int((speed > 8).any(axis=1).sum()), intervals=len(speed))


def build_version(root, out, original, recording, slot, selections, version="v2"):
    folder = out / f"seed-{slot}"
    folder.mkdir(parents=True, exist_ok=True)
    audio_parts, pieces, pauses, sentences, texts = [], [], [], [], []
    knots = [(0., 0.)]
    sources = {}
    sample_count = 0
    previous_source = 0.
    input_states = {}
    token_end = 0
    deviations = []

    def pause(end, kind, before):
        nonlocal previous_source, sample_count
        count = round((end - previous_source) * RATE)
        if count < 0:
            raise ValueError("overlapping source pieces")
        if count:
            audio_parts.append(np.zeros(count, dtype="<i2"))
            pauses.append(dict(kind=kind, before=before, source_start=previous_source, source_end=end,
                               start=sample_count/RATE, end=(sample_count+count)/RATE, samples=count))
            sample_count += count
            knots.append((end, sample_count/RATE))
        previous_source = end

    for sid_idx, s in enumerate(original["sentences"]):
        sid = s["id"]
        selected = selections.get(f"{slot}-{sid}", dict(used_seed=slot, status="original", replaced_seed=None))
        used = selected["used_seed"]
        if selected["status"] == "resynthesized":
            native = root / "scripted-speech-replacements" / sid / f"seed-{used}"
            alignment = native / "words.json"
        else:
            native = root / "scripted-speech" / sid / f"seed-{used}"
            alignment = root / "adapter/paired" / f"seed-{used}/words/{sid}.json"
        a = read_json(alignment)
        if a["audio_sha256"] != digest(native / "reply.wav") or (native/"reply.txt").read_text(encoding="utf-8") != s["text"]:
            raise ValueError(f"{sid}/{used}: native WAV or script mismatch")
        take = SentenceTake.from_npz(native / "hidden_states.npz", a["words"])
        ratios = block_ratios(s, take.words)
        if not feasible(ratios):
            raise ValueError(f"{sid}/{used}: infeasible pause-separated blocks {ratios}")
        with wave.open(str(native/"reply.wav"), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (
                RATE, 1, 2, len(take.talker_hidden) * (RATE//FPS)
            ):
                raise ValueError("native WAV/codec mismatch")
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")
        texts.append(take.thinker_reply)
        input_states[sid_idx] = take.talker_hidden
        words = []
        for block_no, (i, j) in enumerate(word_blocks(s["words"])):
            src, generated = s["words"][i:j], take.words[i:j]
            start, end = src[0]["start"], src[-1]["end"]
            pause(start, "within_sentence" if block_no else ("leading" if sid_idx == 0 else "between_sentences"), sid)
            first, last = round(generated[0]["start"]*RATE), round(generated[-1]["end"]*RATE)
            offset = (sample_count - first)/RATE
            placed = [dict(w, start=round(w["start"]*RATE)/RATE+offset, end=round(w["end"]*RATE)/RATE+offset)
                      for w in generated]
            x, desired = _word_knots(src, placed)
            bounded = bounded_anchors(x, desired)
            deviations.extend(np.abs(bounded - desired).tolist())
            knots.extend(zip(x[1:], bounded[1:].tolist()))
            audio_parts.append(pcm[first:last])
            pieces.append(dict(sentence_id=sid, sentence_index=sid_idx, native_seed=used, native_start_sample=first,
                               native_end_sample=last, start_sample=sample_count, end_sample=sample_count+last-first,
                               source_start=start, source_end=end))
            sample_count += last - first
            previous_source = end
            words.extend(placed)
        sentences.append(dict(id=sid, text=s["text"], words=words, start=words[0]["start"], end=words[-1]["end"],
                              native_seed=used, token_start=token_end, token_end=token_end+len(take.thinker_reply)))
        token_end += len(take.thinker_reply)
        sources[sid] = dict(original_seed=slot, used_seed=used, replaced_seed=selected["replaced_seed"],
                            status=selected["status"], native_folder=native.relative_to(root).as_posix(),
                            audio_sha256=a["audio_sha256"], hidden_sha256=digest(native/"hidden_states.npz"),
                            block_ratios=ratios)
    pause(original["duration"], "trailing", None)
    x, y = np.asarray(knots).T
    slopes = np.diff(y) / np.diff(x)
    if not feasible(slopes) or np.any(np.diff(x) <= 0):
        raise ValueError("assembled time map violates rate constraints")
    warp = TimeWarp(x, y, sentences)
    times = frame_times(sample_count/RATE)
    sample_at_frame = np.arange(len(times)) * (RATE//FPS)
    native_row = np.full(len(times), -1, np.int32)
    sentence_index = np.full(len(times), -1, np.int16)
    timing = torch.zeros(len(times), 896)
    for p in pieces:
        mask = (sample_at_frame >= p["start_sample"]) & (sample_at_frame < p["end_sample"])
        rows = (sample_at_frame[mask] - p["start_sample"] + p["native_start_sample"]) // (RATE//FPS)
        native_row[mask], sentence_index[mask] = rows, p["sentence_index"]
        timing[mask] = input_states[p["sentence_index"]][rows]
    speech = speaking_mask(sentences, times)
    if speech[native_row < 0].any():
        raise ValueError("speech inside inserted silence")
    clip = warp.resample(recording).to_clip(torch.cat(texts), timing, is_speaking=speech)
    pcm = np.concatenate(audio_parts)
    if len(pcm) != sample_count:
        raise ValueError("edited audio clock mismatch")
    spikes = spike_stats(clip.motion[:, :29])
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        tmp = Path(staging)
        with wave.open(str(tmp/"paired.wav"), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm.tobytes())
        np.savez_compressed(tmp/"clip.npz", fps=FPS, seed=slot, joint_names=G1_JOINT_NAMES,
                            field_names=MotionFields._fields, field_widths=FIELD_WIDTHS,
                            motion=clip.motion.numpy(), foot_contacts=clip.foot_contacts.numpy(), is_speaking=speech.numpy(),
                            talker_hidden=timing.numpy(), thinker_reply=clip.thinker_reply.numpy(),
                            source_time_s=warp.source_times(times).numpy(), native_talker_row=native_row,
                            sentence_index=sentence_index, initial_root_position=recording.positions[0, 0].numpy(),
                            initial_root_quat_wxyz=recording.quaternions[0, 0].numpy(), foot_order=["left", "right"],
                            height_limit_m=CONTACT_HEIGHT_M, speed_limit_m_s=CONTACT_SPEED_M_S)
        save_json(tmp/"timeline.json", dict(fps=FPS, duration=sample_count/RATE, sentences=sentences,
                  pauses=pauses, source_knots=x.tolist(), target_knots=y.tolist(), audio_pieces=pieces))
        for filename in ("paired.wav", "clip.npz", "timeline.json"):
            (tmp/filename).replace(folder/filename)
    save_json(folder/"manifest.json", dict(schema=f"amanda-bounded-pair-{version}", audio="paired.wav", clip="clip.npz",
              timeline="timeline.json", original_seed=slot, source_motion=MOTION_SOURCES[version],
              source_motion_sha256=digest(root/MOTION_SOURCES[version]),
              source_transcript_sha256=digest(root/"transcript/transcript.json"), sentences=sources))
    return dict(seed=slot, frames=clip.frames, duration_s=sample_count/RATE, spike_stats=spikes,
                min_rate=float(slopes.min()), max_rate=float(slopes.max()),
                max_adjusted_word_anchor_s=max(deviations), clip=f"{folder.name}/clip.npz",
                wav=f"{folder.name}/paired.wav", timeline=f"{folder.name}/timeline.json", manifest=f"{folder.name}/manifest.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--version", choices=MOTION_SOURCES, default="v2")
    args = p.parse_args()
    torch.set_num_threads(2)
    root = args.root.resolve()
    out = root / f"adapter/paired-bounded-{args.version}"
    selected = read_json(root/"scripted-speech-replacements/selections.json")
    if set(selected) != {f"{seed}-{sid}" for seed, sid in SLOTS}:
        raise ValueError("four completed candidate selections are required")
    source = read_json(root/"transcript/transcript.json")
    rec = load_g1(root/MOTION_SOURCES[args.version])
    versions = [build_version(root, out, source, rec, seed, selected, args.version) for seed in ORIGINAL_SEEDS]
    timeline = read_json(out / versions[0]["timeline"])
    long = [p for p in timeline["pauses"] if p["kind"] == "within_sentence"]
    index = dict(schema=f"amanda-bounded-pair-{args.version}", long_pauses=len(long), long_pause_seconds=sum(p["samples"] for p in long)/RATE,
                 protected_between_sentence_pauses=sum(p["kind"] == "between_sentences" for p in timeline["pauses"]),
                 selections=selected, versions=versions)
    save_json(out/"index.json", index)
    print(json.dumps(versions, indent=2))


if __name__ == "__main__":
    main()
