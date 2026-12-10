"""4090 worker: select one sentence/seed in the published synthesis driver."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentence")
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    home = Path(__file__).resolve().parent
    original = home / "synthesize_sentences.py"
    transcript = home / "transcript.json"
    expected = json.loads((home / "provenance.json").read_bytes())
    probe = Path.home() / "Supermimic/research/qwen-omni-3b-probe-2026-11-21/probe.py"
    for path, key in ((original, "driver"), (transcript, "transcript"), (probe, "probe"),
                      (probe.with_name("input_zh.wav"), "prompt")):
        if sha(path) != expected[key]:
            raise ValueError(f"input fingerprint mismatch for {path}")
    if args.sentence not in {s["id"] for s in json.loads(transcript.read_bytes())["sentences"]}:
        raise ValueError("unknown source sentence")
    job = home / f"{args.sentence}-{args.seed}"
    out = job / "generated"
    job.mkdir(exist_ok=True)
    if (out / "manifest.json").exists():
        print("Using completed candidate", flush=True)
        return
    # The archived driver has no selector. Only narrow its two iterators in a private copy.
    src = original.read_text(encoding="utf-8")
    replacements = {"SEEDS = (20261121, 20261122, 20261123)": f"SEEDS = ({args.seed},)",
                    "    for sentence in sentences:\n": "    for sentence in sentences:\n"
                    f"        if sentence['id'] != {args.sentence!r}: continue\n"}
    for old, new in replacements.items():
        if src.count(old) != 1:
            raise ValueError("unexpected upstream synthesis loop")
        src = src.replace(old, new)
    copy = job / "synthesize_selected.py"
    copy.write_text(src, encoding="utf-8")
    while True:
        rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                        "--format=csv,noheader"], text=True).strip()
        gpu = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name,memory.free",
                                       "--format=csv,noheader,nounits"], text=True).strip()
        if "4090" not in gpu:
            raise RuntimeError(f"unexpected GPU {gpu}")
        if not rows and int(gpu.rsplit(",", 1)[1]) >= 12288:
            break
        print(f"Waiting for the 4090: {gpu}; compute processes: {rows}", flush=True)
        time.sleep(15)
    guard = dict(utc=datetime.now(timezone.utc).isoformat(), gpu_and_free_mib=gpu, compute_processes=rows,
                 sentence=args.sentence, seed=args.seed, driver_sha256=expected["driver"])
    (job / "gpu-check.json").write_text(json.dumps(guard, indent=2))
    print(guard, flush=True)
    subprocess.run([sys.executable, str(copy), "--transcript", str(transcript), "--probe", str(probe),
                    "--out", str(out)], check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})


if __name__ == "__main__":
    main()
