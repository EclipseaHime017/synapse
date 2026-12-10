"""Align all three published Qwen takes per sentence and assemble training clips on CPU."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import wave
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .data import frame_times
from .motion import FIELD_WIDTHS, FPS, G1_JOINT_NAMES, MotionFields
from .real_data import CONTACT_HEIGHT_M, CONTACT_SPEED_M_S, load_g1
from .timewarp import SentenceTake, assemble_paired_clip, normalized_word
from .transcribe import pause_intervals


ALIGNER = "WAV2VEC2_ASR_BASE_960H"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        stage = Path(folder) / "out.json"
        stage.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        stage.replace(path)


def align_take(wav, sentence, aligner, metadata):
    """Force-align the prescribed words on the take-local WAV clock, retaining CTC confidence."""
    import whisperx
    from scipy.signal import resample_poly

    with wave.open(str(wav), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (24000, 1, 2):
            raise ValueError(f"{wav}: expected mono 24 kHz PCM16 Qwen output")
        samples = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768
    audio = resample_poly(samples, 2, 3)
    duration = len(samples)/24000
    # Speak the English number spellings to the CTC dictionary; the published words stay verbatim.
    spellings = {"40s": "forties", "50s": "fifties", "60": "sixty"}
    text = re.sub(r"\b(?:40s|50s|60)\b", lambda m: spellings[m[0]], sentence["text"])
    result = whisperx.align([dict(text=text, start=0., end=duration)], aligner, metadata, audio, "cpu")
    words = result["word_segments"]
    if [normalized_word(w["word"]) for w in words] != [normalized_word(w) for w in text.split()]:
        raise ValueError(f"{wav}: alignment lost or changed prescribed words")
    last = 0.
    aligned = []
    for source, w in zip(sentence["words"], words, strict=True):
        if not last <= w.get("start", -1) < w.get("end", -1) <= duration + 1e-6 or "score" not in w:
            raise ValueError(f"{wav}: missing or overlapping aligned interval {w}")
        aligned.append(dict(w, word=source["word"]))
        last = w["end"]
    return dict(sentence_id=sentence["id"], text=sentence["text"], duration=duration, sample_rate=24000,
                timebase="seconds from start of this synthesized WAV", alignment_model=ALIGNER,
                whisperx=version("whisperx"), ctc_text=text, words=aligned)


def collect_alignments(root, output, original, transcript_hash, align_dir, wait):
    import whisperx

    model = None
    entries = {}
    for sentence in original["sentences"]:
        sid = sentence["id"]
        folder = root / "scripted-speech" / sid
        ready = folder / "variants.json"
        if wait and not ready.exists():
            print(f"Waiting for {sid} variants", flush=True)
            while not ready.exists():
                time.sleep(5)
        variants = read_json(ready)
        if variants["source_transcript_sha256"] != transcript_hash or variants["text"] != sentence["text"]:
            raise ValueError(f"{sid}: takes belong to a different transcript")
        versions = variants["versions"]
        seeds = {v["seed"] for v in versions}
        if len(seeds) != 3 or len(versions) != 3 or (entries and seeds != set(entries)):
            raise ValueError(f"{sid}: expected the same three distinct seeds for each sentence")
        for v in versions:
            seed = v["seed"]
            source = folder / f"seed-{seed}"
            wav, hidden = source / "reply.wav", source / "hidden_states.npz"
            if digest(wav) != v["files"]["reply.wav"] or digest(hidden) != v["files"]["hidden_states.npz"]:
                raise ValueError(f"{source}: publication hashes do not match the WAV and hidden states")
            words_path = output / f"seed-{seed}" / "words" / f"{sid}.json"
            cached = read_json(words_path) if words_path.exists() else {}
            expected = dict(audio_sha256=v["files"]["reply.wav"], text=sentence["text"], sentence_id=sid,
                            seed=seed, alignment_model=ALIGNER, whisperx=version("whisperx"))
            if any(cached.get(field) != value for field, value in expected.items()):
                if model is None:
                    model, metadata = whisperx.load_align_model("en", "cpu", model_name=ALIGNER, model_dir=align_dir)
                cached = align_take(wav, sentence, model, metadata)
                if abs(cached["duration"] - v["codec_tokens"]/FPS) > 1e-6:
                    raise ValueError(f"{source}: WAV and Talker do not cover the same clock")
                cached.update(expected)
                save_json(words_path, cached)
            entries.setdefault(seed, {})[sid] = (hidden, words_path)
        print(f"Aligned {sid} for all three seeds", flush=True)
    return entries


def assemble_seed(recording, original, entries, motion_path, transcript_path, folder, seed):
    takes = {sid: SentenceTake.from_npz(hidden, read_json(alignment)["words"])
             for sid, (hidden, alignment) in entries.items()}
    clip, warp = assemble_paired_clip(recording, original, takes)
    pauses = pause_intervals(warp.sentences, warp.duration)
    paired_gaps = [p for p in pauses if p["kind"] == "between_sentences"]
    original_gaps = [p for p in original["pauses"] if p["kind"] == "between_sentences"]
    if ([(p["after"], p["before"]) for p in paired_gaps] != [(p["after"], p["before"]) for p in original_gaps]
            or not np.allclose([p["duration"] for p in paired_gaps], [p["duration"] for p in original_gaps],
                               rtol=0, atol=1e-6)):
        raise ValueError("assembled inter-sentence pauses differ from the original")
    timeline = dict(seed=seed, duration=warp.duration, fps=FPS, frames=clip.frames, sentences=warp.sentences,
                    pauses=pauses, source_knots=warp.source_knots.tolist(), target_knots=warp.target_knots.tolist())
    save_json(folder / "timeline.json", timeline)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        archive = Path(tmp) / "clip.npz"
        np.savez_compressed(archive, fps=FPS, seed=seed, joint_names=G1_JOINT_NAMES,
                            field_names=MotionFields._fields, field_widths=FIELD_WIDTHS,
                            motion=clip.motion.numpy(), foot_contacts=clip.foot_contacts.numpy(),
                            is_speaking=clip.is_speaking.numpy(), talker_hidden=clip.talker_hidden.numpy(),
                            thinker_reply=clip.thinker_reply.numpy(), foot_order=["left", "right"],
                            height_limit_m=CONTACT_HEIGHT_M, speed_limit_m_s=CONTACT_SPEED_M_S,
                            initial_root_position=recording.positions[0, 0].numpy(),
                            initial_root_quat_wxyz=recording.quaternions[0, 0].numpy(),
                            source_time_s=warp.source_times(frame_times(warp.duration)).numpy())
        archive.replace(folder / "clip.npz")
    def relative(path):
        try:
            return Path(os.path.relpath(path, folder)).as_posix()
        except ValueError:  # Distinct Windows drive letters.
            return str(path.resolve())
    manifest = dict(seed=seed, motion=relative(motion_path), transcript=relative(transcript_path),
                    sentences={sid: dict(hidden_states=relative(hidden), alignment=relative(alignment))
                               for sid, (hidden, alignment) in entries.items()})
    save_json(folder / "manifest.json", manifest)
    print(f"Paired {seed}: {clip.frames} frames, {len(paired_gaps)} preserved pauses", flush=True)
    return dict(seed=seed, duration_s=warp.duration, frames=clip.frames, speaking_frames=int(clip.is_speaking.sum()),
                contact_frames_lr=clip.foot_contacts.sum(0).tolist(), between_sentence_pauses=len(paired_gaps),
                clip=f"{folder.name}/clip.npz", timeline=f"{folder.name}/timeline.json",
                manifest=f"{folder.name}/manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Amanda Task C directory containing scripted-speech/")
    parser.add_argument("--output", type=Path, help="defaults to root/adapter/paired")
    parser.add_argument("--alignment-dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--wait", action="store_true", help="wait for each upstream variants.json before processing it")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root = args.root.resolve()
    out = args.output.resolve() if args.output else root / "adapter/paired"
    transcript_path = root / "transcript/transcript.json"
    motion_path = root / "amanda_04_g1_50hz.npz"
    original = read_json(transcript_path)
    transcript_hash = digest(transcript_path)
    entries = collect_alignments(root, out, original, transcript_hash, args.alignment_dir, args.wait)
    recording = load_g1(motion_path)
    versions = []
    for seed, selected in entries.items():
        versions.append(assemble_seed(recording, original, selected, motion_path, transcript_path, out / f"seed-{seed}", seed))
    save_json(out / "index.json", dict(source_transcript_sha256=transcript_hash, source_motion_sha256=digest(motion_path),
                                       fps=FPS, sentences=len(original["sentences"]),
                                       words_per_version=sum(len(s["words"]) for s in original["sentences"]),
                                       versions=versions))


if __name__ == "__main__":
    main()
