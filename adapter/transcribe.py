"""Transcribe a 16 kHz English PCM WAV and publish word, sentence and pause intervals."""

import argparse
import csv
import gc
import hashlib
import json
import tempfile
import wave
from importlib.metadata import version
from pathlib import Path

import numpy as np


def read_pcm16(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected mono 16 kHz PCM16 WAV")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768


def make_transcript(aligned, recognized, duration):
    from nltk.tokenize import PunktTokenizer

    words = [word for segment in aligned["segments"] for word in segment["words"]]
    if not words:
        raise ValueError("no words aligned")
    text = " ".join(w["word"] for w in words)
    raw_text = " ".join(s["text"] for s in recognized)
    if [c.lower() for c in text if c.isalnum()] != [c.lower() for c in raw_text if c.isalnum()]:
        raise ValueError("forced alignment lost recognized text")
    starts = []
    cursor, last_end = 0, 0.
    for w in words:
        if not (last_end <= w.get("start", -1) < w.get("end", -1) <= duration) or "score" not in w:
            raise ValueError(f"missing, overlapping or unscored word after {last_end}: {w}")
        starts.append(cursor)
        cursor += len(w["word"]) + 1
        last_end = w["end"]
    sentences = []
    for idx, (a, b) in enumerate(PunktTokenizer("english").span_tokenize(text), 1):
        selected = [w for w, start in zip(words, starts) if a <= start < b]
        sentences.append(dict(id=f"s{idx:02}", start=selected[0]["start"], end=selected[-1]["end"],
                              text=text[a:b], words=selected))
    if sum(len(s["words"]) for s in sentences) != len(words):
        raise ValueError("sentence splitting did not assign every word exactly once")
    return sentences, pause_intervals(sentences, duration)


def pause_intervals(sentences, duration):
    pauses = []
    for left, right in zip([None, *sentences], [*sentences, None]):
        start = left["end"] if left else 0.
        end = right["start"] if right else duration
        if start < end:
            kind = "leading" if left is None else "trailing" if right is None else "between_sentences"
            pauses.append(dict(kind=kind, after=left and left["id"], before=right and right["id"],
                               start=start, end=end, duration=round(end - start, 6)))
    return pauses


def publish(out, document):
    out.mkdir(parents=True, exist_ok=True)
    # The JSON is the handoff. Publish it last so readers always see a complete file.
    with tempfile.TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        with (stage / "sentences.tsv").open("w", encoding="utf-8", newline="") as file:
            table = csv.writer(file, delimiter="\t")
            table.writerow(["type", "id", "start_s", "end_s", "text"])
            rows = [(s["start"], "sentence", s["id"], s["end"], s["text"]) for s in document["sentences"]]
            rows += [(p["start"], p["kind"], "", p["end"], "") for p in document["pauses"]]
            for start, kind, name, end, text in sorted(rows):
                table.writerow([kind, name, f"{start:.3f}", f"{end:.3f}", text])
        (stage / "transcript.json").write_text(json.dumps(document, ensure_ascii=False, allow_nan=False,
                                                         indent=2) + "\n", encoding="utf-8")
        for name in ("sentences.tsv", "transcript.json"):
            (stage / name).replace(out / name)


def main():
    import torch
    import whisperx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--asr-model", default="medium.en", help="Whisper name or local CTranslate2 model")
    parser.add_argument("--alignment-dir", type=Path, help="torchaudio model cache")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--raw-json", type=Path, help="optional diagnostic copy of original aligner outputs")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    audio = read_pcm16(args.wav)
    asr = whisperx.load_model(args.asr_model, "cpu", compute_type="int8", language="en",
                             vad_method="silero", threads=args.threads)
    recognized = asr.transcribe(audio, batch_size=2, chunk_size=20)["segments"]
    print(f"ASR produced {len(recognized)} segments", flush=True)
    del asr
    gc.collect()
    align_model = "WAV2VEC2_ASR_BASE_960H"
    model, meta = whisperx.load_align_model("en", "cpu", model_name=align_model, model_dir=args.alignment_dir)
    aligned = whisperx.align(recognized, model, meta, audio, "cpu")
    if args.raw_json:
        args.raw_json.write_text(json.dumps(dict(recognized=recognized, aligned=aligned), ensure_ascii=False),
                                 encoding="utf-8")
    duration = len(audio) / 16000
    sentences, pauses = make_transcript(aligned, recognized, duration)
    with args.wav.open("rb") as wav:
        digest = hashlib.file_digest(wav, "sha256").hexdigest()
    doc = dict(schema_version=1, audio=args.wav.name, audio_sha256=digest, language="en", sample_rate=16000,
               duration=duration, timebase="seconds from start of WAV; half-open intervals",
               whisperx=version("whisperx"), asr_model=Path(args.asr_model).name, alignment_model=align_model,
               vad="silero", sentences=sentences, pauses=pauses)
    publish(args.output, doc)
    print(f"{args.output}: {len(sentences)} sentences, {sum(len(s['words']) for s in sentences)} words", flush=True)


if __name__ == "__main__":
    main()
