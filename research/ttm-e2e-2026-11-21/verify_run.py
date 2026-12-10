"""Independently check a completed pipeline run and its AAC track against the original synthesized PCM."""
import argparse
from pathlib import Path
import subprocess
import wave

import numpy as np
from runtime import read, save, sha


def pcm(path):
    with wave.open(str(path),"rb") as f:
        if (f.getframerate(),f.getnchannels(),f.getsampwidth()) != (24000,1,2):
            raise ValueError("Expected mono 24 kHz PCM16")
        return np.frombuffer(f.readframes(f.getnframes()),dtype="<i2")


def verify(root):
    job=read(root/"metrics.json")
    shared=root if (root/"speech").is_dir() else root.parent
    speech_dir=shared/"speech"
    timeline=read(speech_dir/"timeline.json")
    lines=[s for s in (shared/"text.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    assert len(lines)==len(timeline["utterances"])
    speech=pcm(speech_dir/"speech.wav")
    layout=read(speech_dir/"speech-layout.json") if "layout_sha256" in timeline else None
    if layout:
        assert sha(speech_dir/"speech-layout.json")==timeline["layout_sha256"]
        grid=np.arange(len(speech)//480)*480
        expected_pcm=np.zeros_like(speech)
        expected_flags=np.zeros(len(grid),dtype=bool)
        expected_rows=np.full(len(grid),-1,dtype=int)
        expected_lines=np.full(len(grid),-1,dtype=int)
    token,frame=0,0
    with np.load(speech_dir/"features.npz",allow_pickle=False) as joined:
        for i,(text,entry) in enumerate(zip(lines,timeline["utterances"]),1):
            folder=speech_dir/f"line-{i:03d}"
            native=read(folder/"metrics.json")
            assert native["requested_reply"]==native["reply"]==text
            assert (folder/"reply.txt").read_bytes()==text.encode("utf-8")
            assert entry["frame_start"]==frame and entry["thinker_start"]==token
            fstop,tstop=entry["frame_stop"],entry["thinker_stop"]
            raw=pcm(folder/"reply.wav")
            if not layout:
                np.testing.assert_array_equal(raw,speech[frame*480:fstop*480])
            with np.load(folder/"hidden_states.npz",allow_pickle=False) as z:
                np.testing.assert_array_equal(z["thinker_reply"][0],joined["thinker_reply"][token:tstop])
                np.testing.assert_array_equal(z["thinker_reply_ids"],joined["thinker_reply_ids"][token:tstop])
                if layout:
                    line=layout["lines"][i-1]
                    assert line["seed"]==native["seed"]==job["speech_seed"] and line["text"]==text
                    assert sha(folder/"reply.wav")==line["native_wav_sha256"]
                    for word in line["words"]:
                        expected_flags |= (grid>=word["start_sample"]) & (grid<word["end_sample"])
                    for piece in (p for p in layout["pieces"] if p["line"]==i):
                        a,b=piece["start_sample"],piece["end_sample"]
                        native_start=piece["native_start_sample"]
                        expected_pcm[a:b]=raw[native_start:piece["native_end_sample"]]
                        dest=np.arange((a+479)//480,(b+479)//480,dtype=int)
                        rows=(dest*480-a+native_start)//480
                        np.testing.assert_array_equal(z["talker_hidden"][0,rows],joined["talker_hidden"][dest])
                        expected_rows[dest]=rows
                        expected_lines[dest]=i-1
                else:
                    np.testing.assert_array_equal(z["talker_hidden"][0],joined["talker_hidden"][frame:fstop])
            token,frame=tstop,fstop
        if layout:
            frame=len(grid)
            np.testing.assert_array_equal(expected_pcm,speech)
            np.testing.assert_array_equal(expected_rows,joined["native_talker_row"])
            np.testing.assert_array_equal(expected_lines,joined["sentence_index"])
            np.testing.assert_array_equal(expected_flags,joined["is_speaking"])
            assert not np.any(joined["talker_hidden"][expected_rows<0])
        assert len(joined["thinker_reply"])==token and len(joined["talker_hidden"])==frame
    with np.load(root/"reference.npz") as ref,np.load(root/"prediction.npz") as pred:
        assert len(ref["joint_pos"])==frame==len(speech)//480
        idx=[pred["joint_names"].tolist().index(k) for k in ref["joint_names"]]
        np.testing.assert_array_equal(ref["joint_pos"],pred["motion"][:,idx])
        ev=job["tracker"]
        if ev["status"]=="tracked":
            with np.load(root/"e3/reference.npz") as crop:
                for k in ("joint_pos","joint_vel","body_pos_w","body_quat_w","body_lin_vel_w","body_ang_vel_w"):
                    np.testing.assert_array_equal(crop[k],ref[k][100:])
            with np.load(root/"e3/tracking-rollout.npz") as roll:
                assert int(roll["checkpoint_iteration"])==6001
                np.testing.assert_array_equal(roll["reference_frame"]+100,np.arange(100,ev["final_source_frame"]+1))
                assert str(roll["evaluation_reference_sha256"].item())==sha(root/"e3/reference.npz")
    correlations={}
    for path in [root/"comparison.mp4", *root.glob("comparison-3panel.mp4")]:
        correlations[path.name]=audio_match(path,speech)
    result=dict(utterances_verified=len(lines),teacher_forced_text_exact=True,all_native_hidden_rows_equal=True,
                all_native_pcm_samples_equal=True,verified_sample_scope="selected word pieces plus scheduled silence" if layout else "whole utterances",
                frames=frame,samples=len(speech),tokens=token,audio_waveform_correlation_at_zero_lag=correlations["comparison.mp4"],
                audio_matches=correlations,video_sha256=sha(root/"comparison.mp4"),source_frame_start=100,
                scored_frames=ev["scored_frames"],prediction_sha256=sha(root/"prediction.npz"))
    save(root/"verification.json",result)
    print(result)


def audio_match(path, speech):
    raw=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",str(path),"-map","0:a:0",
                                 "-f","f32le","-ac","1","-ar","24000","pipe:1"])
    audio=np.frombuffer(raw,dtype="<f4")
    assert len(audio)>=len(speech)
    a=audio[:len(speech)].astype(float)
    b=speech.astype(float)
    corr=float(np.corrcoef(a,b)[0,1])
    if not np.isfinite(corr) or corr<.98:
        raise ValueError(f"The muxed audio does not match the full PCM track: correlation={corr}")
    return corr


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    verify(p.parse_args().run)
