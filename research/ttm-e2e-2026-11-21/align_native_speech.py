"""Force-align the generated recording for each existing sentence and restore Amanda's pauses."""
import argparse
import os
from pathlib import Path
import sys

from runtime import HERE, read, save, sha
from speech_layout import place_on_clock

def align(speech, transcript, runtime):
    sys.path.insert(0,str(runtime/"packages"))
    sys.path.insert(0,str(HERE.parents[1]))
    sys.path.insert(0,str(HERE.parent/"amanda-full-demo-2026-11-22"))
    os.environ["NLTK_DATA"]=str(runtime/"nltk")
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    import whisperx
    from adapter.pair_recording import align_take, ALIGNER
    from make_speech_layout import from_alignments
    torch.set_num_threads(2)
    model,metadata=whisperx.load_align_model("en","cpu",model_name=ALIGNER,model_dir=str(runtime/"weights"))
    stats=read(speech/"timeline.json")
    source=read(transcript)
    word_dir=speech/"words"
    word_dir.mkdir(exist_ok=True)
    for i,(sentence,take) in enumerate(zip(source["sentences"],stats["utterances"],strict=True),1):
        wav=speech/f"line-{i:03d}"/"reply.wav"
        if take["text"]!=sentence["text"] or sha(wav)!=take["wave_sha256"]:
            raise ValueError(f"Sentence or PCM differs at {i}")
        alignment=align_take(wav,sentence,model,metadata)
        alignment.update(audio_sha256=take["wave_sha256"],seed=take["seed"])
        save(word_dir/(sentence["id"]+".json"),alignment)
    layout=from_alignments(transcript,word_dir,stats["seed"])
    path=word_dir/"layout.json"
    save(path,layout)
    place_on_clock(speech,path,stats)
    save(speech/"timeline.json",stats)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("speech","transcript","runtime"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    align(a.speech,a.transcript,a.runtime)
