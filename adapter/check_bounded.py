"""Audit native PCM, codec rows, text memory, protected pauses and the motion clock of each pair."""

import argparse
from pathlib import Path
import wave

import numpy as np
import torch

from .bounded_pair import MOTION_SOURCES, RATE, ORIGINAL_SEEDS, spike_stats
from .data import frame_times, speaking_mask
from .motion import FPS, G1_JOINT_NAMES
from .pair_recording import digest, read_json, save_json
from .real_data import load_g1
from .timewarp import load_paired_manifest


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def audit(root, version="v2"):
    out = root / f"adapter/paired-bounded-{version}"
    transcript = read_json(root / "transcript/transcript.json")
    intervals = [(s["id"], a["end"], b["start"]) for s in transcript["sentences"]
                 for a, b in zip(s["words"], s["words"][1:]) if b["start"]-a["end"] >= .3-1e-9]
    motion_path = root / MOTION_SOURCES[version]
    rec = load_g1(motion_path)
    index = read_json(out / "index.json")
    original_count = 0
    for s in transcript["sentences"]:
        folder = root / "scripted-speech" / s["id"]
        published = read_json(folder / "variants.json")["versions"]
        assert {p["seed"] for p in published} == set(ORIGINAL_SEEDS)
        for p in published:
            for name, fingerprint in p["files"].items():
                assert digest(folder / f"seed-{p['seed']}" / name) == fingerprint
            original_count += 1
    result = []
    for seed, entry in zip(ORIGINAL_SEEDS, index["versions"], strict=True):
        assert seed == entry["seed"]
        manifest = read_json(out / entry["manifest"])
        assert manifest["source_motion_sha256"] == digest(motion_path) and (root/manifest["source_motion"]).resolve() == motion_path.resolve()
        clip, warp = load_paired_manifest(out / entry["manifest"])
        timeline = read_json(out / entry["timeline"])
        audio = read_pcm(out / entry["wav"])
        covered = np.zeros(len(audio), dtype=np.uint8)
        row_check = np.zeros(clip.frames, dtype=bool)
        word_check = np.zeros(len(clip.thinker_reply), dtype=bool)
        t = np.arange(clip.frames) * (RATE//FPS)
        assert len(audio) == round(timeline["duration"] * RATE)
        assert np.all((np.diff(warp.target_knots)/np.diff(warp.source_knots) >= .5-1e-9) &
                      (np.diff(warp.target_knots)/np.diff(warp.source_knots) <= 2+1e-9))
        long = [(p["before"], p["source_start"], p["source_end"]) for p in timeline["pauses"] if p["kind"] == "within_sentence"]
        assert long == intervals
        between = [(p["source_start"], p["source_end"]) for p in timeline["pauses"] if p["kind"] == "between_sentences"]
        assert between == [(a["end"], b["start"]) for a, b in zip(transcript["sentences"], transcript["sentences"][1:])]
        with np.load(out / entry["clip"], allow_pickle=False) as z:
            if version == "v3":
                old = root/"adapter/paired-bounded-v2"
                assert digest(out/entry["timeline"]) == digest(old/entry["timeline"])
                assert digest(out/entry["wav"]) == digest(old/entry["wav"])
                assert manifest["sentences"] == read_json(old/entry["manifest"])["sentences"]
                with np.load(old/entry["clip"], allow_pickle=False) as z2:
                    assert z.files == z2.files
                    for key in set(z.files) - {"motion","foot_contacts","initial_root_position","initial_root_quat_wxyz"}:
                        np.testing.assert_array_equal(z[key], z2[key])
            assert tuple(z["joint_names"]) == G1_JOINT_NAMES and np.isfinite(z["motion"]).all()
            ids, rows = z["sentence_index"], z["native_talker_row"]
            for p in timeline["pauses"]:
                a, b = round(p["start"]*RATE), round(p["end"]*RATE)
                assert b-a == round((p["source_end"]-p["source_start"])*RATE) == p["samples"]
                assert not np.any(audio[a:b])
                covered[a:b] += 1
                mask = (t >= a) & (t < b)
                assert np.all(ids[mask] == -1) and np.all(rows[mask] == -1)
                assert not clip.is_speaking[mask].any() and not clip.talker_hidden[mask].any()
                row_check[mask] = True
            for i, s in enumerate(timeline["sentences"]):
                source = manifest["sentences"][s["id"]]
                native = root / source["native_folder"]
                pcm = read_pcm(native / "reply.wav")
                assert digest(native/"reply.wav") == source["audio_sha256"]
                assert digest(native/"hidden_states.npz") == source["hidden_sha256"]
                with np.load(native/"hidden_states.npz", allow_pickle=False) as features:
                    a, b = s["token_start"], s["token_end"]
                    np.testing.assert_array_equal(clip.thinker_reply[a:b], features["thinker_reply"].reshape(-1, 2048))
                    word_check[a:b] = True
                    timing = features["talker_hidden"].reshape(-1, 896)
                    for p in [p for p in timeline["audio_pieces"] if p["sentence_id"] == s["id"]]:
                        a, b = p["start_sample"], p["end_sample"]
                        u, v = p["native_start_sample"], p["native_end_sample"]
                        np.testing.assert_array_equal(audio[a:b], pcm[u:v])
                        covered[a:b] += 1
                        mask = (t >= a) & (t < b)
                        source_rows = (t[mask]-a+u) // (RATE//FPS)
                        assert np.all(ids[mask] == i)
                        np.testing.assert_array_equal(rows[mask], source_rows)
                        np.testing.assert_array_equal(clip.talker_hidden[mask], timing[source_rows])
                        row_check[mask] = True
            assert np.all(covered == 1) and row_check.all() and word_check.all()
            times = frame_times(timeline["duration"])
            np.testing.assert_array_equal(speaking_mask(timeline["sentences"], times), clip.is_speaking)
            source_times = warp.source_times(times)
            np.testing.assert_array_equal(z["source_time_s"], source_times)
            expected = rec.resample(source_times).to_clip()
            torch.testing.assert_close(clip.motion, expected.motion)
            assert torch.equal(clip.foot_contacts, expected.foot_contacts)
            assert spike_stats(clip.motion[:, :29]) == entry["spike_stats"]
        result.append(dict(seed=seed, native_pcm_samples_verified=len(audio), native_or_silent_rows_verified=len(t),
                           native_thinker_tokens_verified=len(word_check), protected_within=len(long),
                           protected_between=len(between), sha256={key:digest(out / entry[key]) for key in ("clip","wav","timeline","manifest")}))
    save_json(out / "validation.json", dict(versions=result, source_motion=MOTION_SOURCES[version],
                                            source_motion_sha256=digest(motion_path), original_native_takes_hash_verified=original_count,
                                            original_motion_spikes=spike_stats(rec.joints)))
    print([(r["seed"],r["native_or_silent_rows_verified"]) for r in result], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--version", choices=MOTION_SOURCES, default="v2")
    torch.set_num_threads(2)
    args = p.parse_args()
    audit(args.root, args.version)
