"""Retiming Task C motion with word-aligned recordings of the same English sentences."""

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from .data import MotionClip, frame_times, speaking_mask
from .model import TALKER_DIM, THINKER_DIM
from .motion import FPS
from .real_data import G1Recording, load_g1


def normalized_word(word: str) -> str:
    text = unicodedata.normalize("NFKC", word).casefold().replace("’", "'").replace("‘", "'")
    return re.sub(r"^\W+|\W+$", "", text)


def _check_words(words, sentence_id):
    if not words:
        raise ValueError(f"{sentence_id}: empty word sequence")
    previous = 0.
    for w in words:
        if not normalized_word(w["word"]) or not previous <= w["start"] < w["end"] or not math.isfinite(w["end"]):
            raise ValueError(f"{sentence_id}: invalid or overlapping word interval {w}")
        previous = w["end"]


@dataclass
class TimeWarp:
    source_knots: np.ndarray
    target_knots: np.ndarray
    sentences: list[dict]     # word times on the assembled target clock

    @property
    def duration(self) -> float:
        return float(self.target_knots[-1])

    def source_times(self, target_times: Tensor) -> Tensor:
        if (not target_times.isfinite().all() or (target_times < 0).any()
                or (target_times > self.duration + 1e-9).any()):
            raise ValueError("target sample outside the assembled timeline")
        return torch.as_tensor(np.interp(target_times.double().cpu().numpy(), self.target_knots, self.source_knots))

    def resample(self, recording: G1Recording) -> G1Recording:
        if abs(len(recording.joints)/FPS - self.source_knots[-1]) > 1e-6:
            raise ValueError("source motion and transcript durations disagree")
        return recording.resample(self.source_times(frame_times(self.duration)))


def build_time_warp(original: dict, synthesized: Mapping[str, Sequence[dict]]) -> TimeWarp:
    """Each target word list uses seconds relative to its own synthesized sentence WAV."""
    sentences = original["sentences"]
    ids = [s["id"] for s in sentences]
    duration = float(original["duration"])
    if not sentences or len(ids) != len(set(ids)) or set(ids) != set(synthesized):
        raise ValueError("provide exactly one word list per original sentence ID")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("invalid source duration")
    knots = [(0., 0.)]
    placed = []

    def add(source, target):
        x, y = knots[-1]
        if abs(source - x) <= 1e-9 and abs(target - y) <= 1e-9:
            return
        if source <= x or target <= y:
            raise ValueError("word anchors do not form an increasing map")
        knots.append((source, target))

    for s in sentences:
        key = s["id"]
        a, take = s["words"], synthesized[key]
        _check_words(a, key)
        _check_words(take, key)
        if [normalized_word(w["word"]) for w in a] != [normalized_word(w["word"]) for w in take]:
            raise ValueError(f"{key}: synthesized words differ from the source script")
        start, end = a[0]["start"], a[-1]["end"]
        if (abs(start - s["start"]) > 1e-6 or abs(end - s["end"]) > 1e-6
                or start < knots[-1][0] or end > duration):
            raise ValueError(f"{key}: source sentence/word boundaries disagree")
        # Replicate the previous original pause exactly; discard synthesis padding outside the words.
        target_start = knots[-1][1] + (start - knots[-1][0])
        offset = target_start - take[0]["start"]
        b = [dict(w, start=w["start"] + offset, end=w["end"] + offset) for w in take]
        add(start, target_start)
        for i in range(1, len(a)):
            left = (a[i-1]["end"], b[i-1]["end"])
            right = (a[i]["start"], b[i]["start"])
            if min(right[0]-left[0], right[1]-left[1]) <= 1e-9:
                # A zero-length gap on one clock cannot have two distinct anchors.
                # Use its paired midpoint to keep motion continuous on both clocks.
                add((left[0]+right[0])/2, (left[1]+right[1])/2)
            else:
                add(*left)
                add(*right)
        add(end, b[-1]["end"])
        placed.append(dict(id=key, text=s.get("text", " ".join(w["word"] for w in a)),
                           start=target_start, end=b[-1]["end"], words=b))
    add(duration, knots[-1][1] + (duration - knots[-1][0]))
    source, target = np.array(knots, dtype=np.float64).T
    return TimeWarp(source, target, placed)


@dataclass
class SentenceTake:
    words: Sequence[dict]
    thinker_reply: Tensor
    talker_hidden: Tensor

    @classmethod
    def from_npz(cls, path: Path | str, words: Sequence[dict]):
        with np.load(path, allow_pickle=False) as archive:
            def feature(name, width):
                array = archive[name]
                if array.ndim == 3 and array.shape[0] == 1:
                    array = array[0]
                if array.ndim != 2 or array.shape[1] != width or len(array) == 0 or not np.isfinite(array).all():
                    raise ValueError(f"{path}: expected one finite [T,{width}] {name} sequence")
                return torch.from_numpy(array.astype(np.float32, copy=False))
            return cls(words, feature("thinker_reply", THINKER_DIM), feature("talker_hidden", TALKER_DIM))


def assemble_paired_clip(recording: G1Recording, original: dict,
                         takes: Mapping[str, SentenceTake]) -> tuple[MotionClip, TimeWarp]:
    """Assemble one choice of take per sentence. Call separately for the three seed versions."""
    warp = build_time_warp(original, {key: take.words for key, take in takes.items()})
    times = frame_times(warp.duration)
    speaking = speaking_mask(warp.sentences, times)
    timing = torch.zeros(len(times), TALKER_DIM)
    texts = []
    for sentence in warp.sentences:
        take = takes[sentence["id"]]
        if take.words[-1]["end"] > len(take.talker_hidden)/FPS + 1e-6:
            raise ValueError(f"{sentence['id']}: word alignment exceeds its Talker duration")
        if take.talker_hidden.ndim != 2 or take.talker_hidden.shape[1] != TALKER_DIM:
            raise ValueError("each take must contain a single 896-wide Talker sequence")
        # Preserve measured Talker rows throughout the utterance, including internal word gaps.
        # The model applies the speaking mask; only inter-utterance gaps lack a source row.
        interval = (times >= sentence["start"] - 1e-10) & (times < sentence["end"] - 1e-10)
        local = times[interval] - sentence["start"] + take.words[0]["start"]
        frame = (local * FPS + 1e-9).floor().long()
        timing[interval] = take.talker_hidden[frame]
        texts.append(take.thinker_reply)
    clip = warp.resample(recording).to_clip(torch.cat(texts), timing, is_speaking=speaking)
    return clip, warp


def load_paired_manifest(path: Path | str) -> tuple[MotionClip, TimeWarp]:
    """Load one complete seed version. Relative input paths resolve beside the manifest."""
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    base = path.parent
    if manifest.get("schema") in ("amanda-bounded-pair-v2", "amanda-bounded-pair-v3"):
        timeline = json.loads((base / manifest["timeline"]).read_bytes())
        warp = TimeWarp(np.array(timeline["source_knots"]), np.array(timeline["target_knots"]), timeline["sentences"])
        with np.load(base / manifest["clip"], allow_pickle=False) as z:
            clip = MotionClip(*(torch.from_numpy(z[key]) for key in ("thinker_reply", "talker_hidden", "motion")),
                              foot_contacts=torch.from_numpy(z["foot_contacts"]), is_speaking=torch.from_numpy(z["is_speaking"]))
        if clip.frames != len(frame_times(warp.duration)):
            raise ValueError("saved clip and timeline have different frame counts")
        return clip, warp
    original = json.loads((base / manifest["transcript"]).read_text(encoding="utf-8-sig"))
    takes = {}
    for key, item in manifest["sentences"].items():
        alignment = json.loads((base / item["alignment"]).read_text(encoding="utf-8-sig"))
        if alignment.get("sentence_id", key) != key:
            raise ValueError(f"{key}: alignment is for a different sentence")
        if "seed" in alignment and "seed" in manifest and alignment["seed"] != manifest["seed"]:
            raise ValueError(f"{key}: alignment is for a different seed")
        words = alignment.get("words")
        if words is None:
            words = [word for s in alignment["sentences"] for word in s["words"]]
        takes[key] = SentenceTake.from_npz(base / item["hidden_states"], words)
    return assemble_paired_clip(load_g1(base / manifest["motion"]), original, takes)
