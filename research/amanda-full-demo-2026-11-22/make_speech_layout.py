"""Build the Amanda soundtrack edit list from Window 2's original and Qwen word alignments."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build(root, seed):
    return from_alignments(root/"transcript/transcript.json",root/"adapter/paired"/f"seed-{seed}"/"words",seed)


def from_alignments(transcript, word_dir, seed):
    original = read(transcript)
    rate = 24000
    cursor = 0
    last_source = 0.
    records, pieces, pauses = [], [], []
    for i, sentence in enumerate(original["sentences"]):
        sid = sentence["id"]
        alignment = word_dir/f"{sid}.json"
        aligned = read(alignment)
        src, take = sentence["words"], aligned["words"]
        if (aligned["text"] != sentence["text"] or int(aligned["seed"]) != seed or
                [w["word"].casefold().strip(".,?!") for w in src] !=
                [w["word"].casefold().strip(".,?!") for w in take]):
            raise ValueError(f"Transcript or seed mismatch for {sid}")
        cuts = [0] + [j for j in range(1,len(src)) if src[j]["start"] - src[j-1]["end"] >= .3-1e-9] + [len(src)]
        words = []
        for j,k in zip(cuts,cuts[1:]):
            gap = round((src[j]["start"]-last_source)*rate)
            if gap < 0:
                raise ValueError(f"Source word clock went backwards at {sid}")
            if gap:
                kind = "within_sentence" if j else "between_sentences" if i else "leading"
                pauses.append(dict(kind=kind,start_sample=cursor,end_sample=cursor+gap))
                cursor += gap
            first, last = round(take[j]["start"]*rate), round(take[k-1]["end"]*rate)
            pieces.append(dict(line=i+1,native_start_sample=first,native_end_sample=last,
                               start_sample=cursor,end_sample=cursor+last-first))
            for w in take[j:k]:
                words.append(dict(word=w["word"],start_sample=cursor+round(rate*w["start"])-first,
                                  end_sample=cursor+round(rate*w["end"])-first))
            cursor += last-first
            last_source = src[k-1]["end"]
        records.append(dict(id=sid,text=sentence["text"],seed=seed,words=words,
                            native_wav_sha256=aligned["audio_sha256"],
                            alignment_sha256=hashlib.sha256(alignment.read_bytes()).hexdigest()))
    trailing = round((original["duration"]-last_source)*rate)
    if trailing:
        pauses.append(dict(kind="trailing",start_sample=cursor,end_sample=cursor+trailing))
    samples = cursor+trailing
    return dict(schema="amanda-qwen-pause-layout-v1",sample_rate=rate,seed=seed,
                transcript_sha256=hashlib.sha256(transcript.read_bytes()).hexdigest(),
                lines=records,pieces=pieces,pauses=pauses,samples=samples,frames=(samples+479)//480)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,default=20261121)
    args = p.parse_args()
    layout=build(args.source,args.seed)
    args.out.write_text(json.dumps(layout,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    args.out.with_name("amanda-s01-s15.txt").write_text("\n".join(line["text"] for line in layout["lines"])+"\n",encoding="utf-8")
    print(len(layout["lines"]),layout["frames"],layout["samples"],layout["samples"]/24000)
