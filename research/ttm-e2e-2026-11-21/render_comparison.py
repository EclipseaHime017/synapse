"""Render the complete synthesized soundtrack. The right panel shows only simulated frames."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import wave

os.environ.setdefault("MUJOCO_GL","egl")
import mujoco
import numpy as np
from runtime import configuration, read, save, sha


def render(cfg, root, *, speech_dir=None, extra_reference=None, follow=False):
    sys.path.insert(0,str(cfg["g1_tools"]))
    import g1_model

    ev=read(root/"e3/metrics.json")
    model=g1_model.load_g1(str(cfg["xml"]),floor=True)
    d=mujoco.MjData(model)
    with np.load(root/"reference.npz",allow_pickle=False) as z:
        names=z["body_names"].tolist()
        joint_names=z["joint_names"].tolist()
        root_id=names.index("pelvis")
        target=(z["joint_pos"],z["body_pos_w"],z["body_quat_w"][:,root_id])
    body_ids=[model.body(name).id for name in names]
    assert joint_names==[model.joint(i).name for i in range(1,model.njnt)]
    n=len(target[0])
    refs=[target]
    if extra_reference is not None:
        with np.load(extra_reference,allow_pickle=False) as z:
            if (z["body_names"].tolist()!=names or z["joint_names"].tolist()!=joint_names
                    or int(z["fps"].item())!=50 or len(z["joint_pos"])!=n):
                raise ValueError("Both references must share the same G1 and frame clock")
            refs.insert(0,(z["joint_pos"],z["body_pos_w"],z["body_quat_w"][:,root_id]))
    start=ev["first_source_frame"]
    observed=None
    if ev["status"]=="tracked":
        with np.load(root/"e3/tracking-rollout.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["reference_frame"],np.arange(ev["scored_frames"]))
            assert names==z["body_names"].tolist() and joint_names==z["joint_names"].tolist()
            observed=(z["joint_pos"],z["body_pos_w"],z["body_quat_w"][:,root_id])
    audio=(speech_dir or root/"speech")/"speech.wav"
    with wave.open(str(audio),"rb") as wav:
        samples=wav.getnframes()
        assert (wav.getframerate(),wav.getnchannels())==(24000,1) and (n-1)*480 < samples <= n*480
    width,height=640,400
    model.vis.global_.offwidth=max(width,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(height,model.vis.global_.offheight)
    paths=[ref[1][:,root_id] for ref in refs]
    if observed is not None:
        paths.append(observed[1][:,root_id])
    lo,hi=np.min(np.concatenate(paths),axis=0),np.max(np.concatenate(paths),axis=0)
    cam=mujoco.MjvCamera()
    cam.lookat[:]=[*(.5*(lo[:2]+hi[:2])),.72]
    cam.elevation=-10
    cam.azimuth=float(np.rad2deg(g1_model.yaw_xyzw(target[2][0,[1,2,3,0]])))+180
    cam.distance=max(2.8,1.13*(np.linalg.norm(hi[:2]-lo[:2])+1.55)/(2*math.tan(math.radians(model.vis.global_.fovy/2))*width/height))
    if follow:
        from scipy.ndimage import gaussian_filter1d
        centers=[gaussian_filter1d(p[:,:2],sigma=15,axis=0,mode="nearest") for p in paths]
        cam.distance=2.9
    style="fontfile=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=5"
    meta_path=root/"adapter.json"
    filter_hz=read(meta_path).get("lowpass_hz",0) if meta_path.is_file() else None
    ref_label="Adapter 运动参考" if filter_hz is None else (
        f"Adapter {filter_hz:g} Hz 参考" if filter_hz else "Adapter 未滤波参考")
    if meta_path.is_file() and read(meta_path).get("model_config",{}).get("control_stride",1)>1:
        ref_label="B 样条运动参考"
    labels=(["Adapter 未滤波参考"] if len(refs)==2 else [])+[ref_label,"E3 仿真实测"]
    filters=[f"drawtext={style}:x={i*width+14}:y=14:text='{label}'" for i,label in enumerate(labels)]
    sim_x=width*len(refs)
    if observed is None:
        filters.append(f"drawtext={style}:x={sim_x+64}:y=h/2:text='片长不足以按第 100 帧口径计分'")
    else:
        filters.append(f"drawtext={style}:x={sim_x+85}:y=h/2:text='仿真从 {start/50:.2f} 秒开始':enable='lt(n,{start})'")
        if start+ev["scored_frames"]<n:
            filters.append(f"drawtext={style}:x={sim_x+70}:y=h/2:text='本次回放已确认摔倒':enable='gte(n,{start+ev['scored_frames']})'")
    output=root/("comparison-3panel.mp4" if len(refs)==2 else "comparison.mp4")
    tmp=output.with_suffix(".partial.mp4")
    ff=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width*len(labels)}x{height}",
        "-r","50","-i","pipe:0","-i",str(audio),"-map","0:v","-map","1:a","-vf",",".join(filters),
        "-c:v","libx264","-threads","3","-crf","19","-preset","veryfast","-pix_fmt","yuv420p","-c:a","aac",
        "-b:a","96k","-movflags","+faststart",str(tmp)]
    errors=[0.]*len(labels)
    blank=np.full((height,width,3),36,dtype=np.uint8)
    with mujoco.Renderer(model,height=height,width=width) as renderer:
        def panel(sequence,i,side):
            q,p,rot=sequence
            d.qpos[:3],d.qpos[3:7],d.qpos[7:]=p[i,root_id],rot[i],q[i]
            mujoco.mj_forward(model,d)
            errors[side]=max(errors[side],float(np.linalg.norm(d.xpos[body_ids]-p[i],axis=1).max()))
            if follow:
                cam.lookat[:2]=centers[side][i]
            renderer.update_scene(d,camera=cam)
            return renderer.render().copy()
        proc=subprocess.Popen(ff,stdin=subprocess.PIPE)
        try:
            for t in range(n):
                panels=[panel(ref,t,i) for i,ref in enumerate(refs)]
                panels.append(panel(observed,t-start,len(refs))
                              if observed is not None and 0<=t-start<ev["scored_frames"] else blank)
                proc.stdin.write(np.concatenate(panels,axis=1).tobytes())
        finally:
            proc.stdin.close()
            rc=proc.wait()
        if rc:
            raise RuntimeError(f"ffmpeg returned {rc}")
    if max(errors)>5e-4:
        raise ValueError(f"Rendered FK differs from recorded positions: {errors}")
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(tmp)]))
    vid,= [s for s in probe["streams"] if s["codec_type"]=="video"]
    aud,= [s for s in probe["streams"] if s["codec_type"]=="audio"]
    assert int(vid["nb_frames"])==n and vid["avg_frame_rate"]=="50/1"
    assert abs(float(aud["duration"])-samples/24000)<=.002
    tmp.replace(output)
    save(root/("video-3panel.json" if len(refs)==2 else "video.json"),dict(frames=n,fps=50,width=width*len(labels),height=height,duration_s=float(vid["duration"]),
        audio_duration_s=float(aud["duration"]),audio_source_sha256=sha(audio),video_sha256=sha(output),
        actual_panel_first_frame=start if observed is not None else None,actual_panel_frames=ev["scored_frames"],
        panels=labels,camera="per-panel pelvis XY follow, fixed shared scale and heading" if follow else "fixed world",
        max_render_fk_position_error_m=dict(reference=errors[-2],simulation=errors[-1] if observed is not None else None),
        panel_fk_errors_m=errors))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--speech-dir",type=Path)
    p.add_argument("--extra-reference",type=Path,help="Add the unfiltered reference as a third panel on the left")
    p.add_argument("--follow",action="store_true",help="Keep full-length walks in view at a fixed camera scale")
    args=p.parse_args()
    render(configuration(args.config),args.run,speech_dir=args.speech_dir,extra_reference=args.extra_reference,follow=args.follow)
