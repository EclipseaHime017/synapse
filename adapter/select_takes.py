"""Try new native Qwen takes in slot order, with up to ten measured trials per replacement."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from .bounded_pair import ORIGINAL_SEEDS, SLOTS, block_ratios, feasible
from .pair_recording import ALIGNER, align_take, digest, read_json, save_json


def main():
    import whisperx
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--host", required=True)
    p.add_argument("--remote-dir", required=True)
    p.add_argument("--python", required=True, help="remote Python with the original Qwen environment")
    p.add_argument("--alignment-dir", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    out = root / "scripted-speech-replacements"
    out.mkdir(exist_ok=True)
    source = {s["id"]: s for s in read_json(root/"transcript/transcript.json")["sentences"]}
    torch.set_num_threads(4)
    model, metadata = whisperx.load_align_model("en", "cpu", model_name=ALIGNER, model_dir=args.alignment_dir)
    selected = {}
    for slot_index, (original_seed, sid) in enumerate(SLOTS):
        attempts = []
        for trial in range(1, 11):
            seed = 31012000 + 100 * slot_index + trial
            folder = out / sid / f"seed-{seed}"
            folder.parent.mkdir(exist_ok=True)
            if not folder.is_dir():
                log = folder.parent / f"seed-{seed}.log"
                with log.open("w", encoding="utf-8") as stream:
                    subprocess.run(["ssh", "-T", "-o", "StrictHostKeyChecking=yes", args.host, args.python,
                                    args.remote_dir + "/retry_qwen_take.py", sid, str(seed)],
                                   stdout=stream, stderr=subprocess.STDOUT, check=True)
                remote = args.remote_dir + f"/{sid}-{seed}"
                with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
                    tmp = Path(temp)
                    subprocess.run(["scp", "-q", "-o", "StrictHostKeyChecking=yes", "-r",
                                    f"{args.host}:{remote}/generated/{sid}/seed-{seed}", str(tmp)], check=True)
                    candidate = tmp / f"seed-{seed}"
                    for remote_file, local_file in (("gpu-check.json", "gpu-check.json"),
                                                   (f"generated/{sid}/variants.json", "native-variants.json")):
                        subprocess.run(["scp", "-q", "-o", "StrictHostKeyChecking=yes", f"{args.host}:{remote}/{remote_file}",
                                        str(candidate/local_file)], check=True)
                    candidate.rename(folder)
            verified = read_json(folder/"native-variants.json")["versions"][0]
            if verified["seed"] != seed or verified["files"] != {
                name: digest(folder/name) for name in ("reply.wav", "reply.txt", "hidden_states.npz", "metrics.json")
            }:
                raise ValueError("native synthesis files do not match publisher fingerprints")
            original_npz = root/"scripted-speech"/sid/f"seed-{original_seed}"/"hidden_states.npz"
            with np.load(original_npz, allow_pickle=False) as old, np.load(folder/"hidden_states.npz", allow_pickle=False) as new:
                for name in ("thinker_reply", "thinker_reply_ids"):
                    np.testing.assert_array_equal(old[name], new[name])
            labels = folder / "words.json"
            if not labels.exists():
                try:
                    aligned = align_take(folder/"reply.wav", source[sid], model, metadata)
                except ValueError as exc:
                    attempts.append(dict(seed=seed, accepted=False, alignment_error=str(exc)))
                    print(sid, original_seed, seed, "alignment rejected", str(exc), flush=True)
                    continue
                aligned.update(seed=seed, audio_sha256=verified["files"]["reply.wav"])
                save_json(labels, aligned)
            aligned = read_json(labels)
            if aligned["audio_sha256"] != verified["files"]["reply.wav"]:
                raise ValueError("alignment belongs to different audio")
            ratios = block_ratios(source[sid], aligned["words"])
            accepted = feasible(ratios)
            attempts.append(dict(seed=seed, ratios=ratios, accepted=accepted))
            print(sid, original_seed, seed, "accepted" if accepted else "outside bounds", ratios, flush=True)
            if accepted:
                selected[f"{original_seed}-{sid}"] = dict(status="resynthesized", used_seed=seed,
                                                          replaced_seed=original_seed, attempts=attempts)
                break
        else:
            for donor in ORIGINAL_SEEDS:
                if donor == original_seed:
                    continue
                alignment = root/"adapter/paired"/f"seed-{donor}"/"words"/f"{sid}.json"
                if feasible(block_ratios(source[sid], read_json(alignment)["words"])):
                    selected[f"{original_seed}-{sid}"] = dict(status="borrowed", used_seed=donor,
                                                              replaced_seed=original_seed, attempts=attempts)
                    break
            else:
                raise ValueError(f"{sid}: no eligible alternative")
        save_json(out/"selections.json", selected)
    print(json.dumps({k: v["used_seed"] for k, v in selected.items()}))


if __name__ == "__main__":
    main()
