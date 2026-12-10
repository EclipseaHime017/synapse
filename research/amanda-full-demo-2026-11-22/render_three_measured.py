"""Compose the measured half of each verified 50 Hz paired rendering on its original WAV."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ttm-e2e-2026-11-21"))
from runtime import read,save,sha
from verify_run import pcm,audio_match

def compose(root,audio):
    start=time.perf_counter()
    common=sha(audio)
    fps=50
    filters=[]
    cmd=["ffmpeg","-nostdin","-v","error","-y"]
    labels=("A  逐帧实测","B  3 Hz 滤波实测","C  B 样条与因果卷积实测")
    font="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    for i,(arm,title) in enumerate(zip("abc",labels)):
        d=root/arm
        v=read(d/"video.json")
        movie=d/"comparison.mp4"
        check=read(d/"verification.json")
        assert v["fps"]==fps and v["frames"]==3031 and v["actual_panel_first_frame"]==100
        assert v["audio_source_sha256"]==common and sha(movie)==check["video_sha256"]
        assert (v["width"],v["height"])==(1280,400)
        cmd+=["-i",str(movie)]
        filters.append(f"[{i}:v]crop=640:400:640:0,drawbox=x=0:y=0:w=iw:h=44:color=black@1:t=fill,"
                       f"drawtext=fontfile={font}:fontsize=21:fontcolor=white:x=14:y=7:text='{title}'[p{i}]")
    filters.append("[p0][p1][p2]hstack=inputs=3[out]")
    output=root/"three-measured.mp4"
    tmp=root/"three-measured.partial.mp4"
    cmd+=["-i",str(audio),"-filter_complex_threads","2","-filter_complex",";".join(filters),
          "-map","[out]","-map","3:a:0","-c:v","libx264","-threads","3","-crf","19","-preset","veryfast",
          "-pix_fmt","yuv420p","-c:a","aac","-b:a","96k","-movflags","+faststart",str(tmp)]
    subprocess.run(cmd,check=True)
    streams=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(tmp)]))["streams"]
    v,= [s for s in streams if s["codec_type"]=="video"]
    a,= [s for s in streams if s["codec_type"]=="audio"]
    wave=pcm(audio)
    assert int(v["nb_frames"])==3031 and v["avg_frame_rate"]=="50/1" and (v["width"],v["height"])==(1920,400)
    assert abs(float(a["duration"])-len(wave)/24000)<.002
    corr=audio_match(tmp,wave)
    tmp.replace(output)
    save(root/"three-measured.json",dict(labels=labels,frames=3031,fps=fps,first_measured_frame=100,
        video_seconds=float(v["duration"]),audio_seconds=float(a["duration"]),audio_source_sha256=common,
        audio_correlation=corr,sha256=sha(output),elapsed_s=time.perf_counter()-start))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("audio",type=Path)
    args=p.parse_args()
    compose(args.root,args.audio)
