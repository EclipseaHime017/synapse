"""Render the held-out G1 motions against the unedited original Amanda PCM on its own clock."""

import argparse
import hashlib
import math
from pathlib import Path
import subprocess
import tempfile
import wave
from xml.etree import ElementTree as ET

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .motion import FPS, G1_JOINT_NAMES, RootPose, motion_to_world
from .pair_recording import digest, read_json, save_json
from .real_data import G1_XML, _slerp, load_g1, quaternion_matrix


WIDTH, HEIGHT = 640, 448
HEADER, FOOTER = 52, 60


def predictions_on_source(path, times):
    with np.load(path, allow_pickle=False) as z:
        pos, quat = torch.tensor(z["initial_root_position"]).double(), torch.tensor(z["initial_root_quat_wxyz"]).double()
        world = motion_to_world(torch.tensor(z["motion"]).double(), RootPose(pos, quaternion_matrix(quat)))
        pos = torch.cat((pos[None], world.root_position))
        joint = torch.cat((torch.tensor(z["preceding_joints"])[None], world.joints))
        quaternions = np.empty((len(pos), 4))
        quaternions[0] = quat.numpy()
        for i, rot in enumerate(world.root_rotation.numpy(), 1):
            mj.mju_mat2Quat(quaternions[i], np.ascontiguousarray(rot).ravel())
        source = np.r_[z["preceding_source_time_s"], z["source_time_s"]]
    if np.any(np.diff(source) <= 0) or times[0] < source[0] or times[-1] > source[-1]+1/FPS+1e-8:
        raise ValueError("prediction does not cover the original test grid")
    right = np.clip(np.searchsorted(source, times, side="right"), 1, len(source)-1)
    left = right-1
    w = torch.tensor(np.clip((times-source[left])/(source[right]-source[left]), 0, 1))[:, None]
    q = torch.from_numpy(quaternions)
    return torch.lerp(pos[left], pos[right], w).numpy(), _slerp(q[left], q[right], w).numpy(), torch.lerp(joint[left], joint[right], w).numpy()


def stage_model():
    scene = ET.parse(G1_XML)
    scene.find("compiler").set("meshdir", str((G1_XML.parent/"assets").resolve()))
    asset = scene.find("asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", width="256", height="256",
                  rgb1=".32 .41 .48", rgb2=".64 .71 .74")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", width="256", height="256",
                  rgb1=".19 .24 .26", rgb2=".23 .29 .31")
    ET.SubElement(asset, "material", name="floor", texture="grid", texrepeat="1 1", texuniform="true",
                  reflectance=".02", specular=".05")
    body = scene.find("worldbody")
    ET.SubElement(body, "geom", type="plane", size="0 0 .1", material="floor", group="0")
    ET.SubElement(body, "light", pos="-1 -3 4", dir=".1 .5 -1", directional="true", diffuse=".65 .65 .65")
    model = mj.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    model.vis.headlight.ambient[:] = [.38, .38, .38]
    return model


def font(size, bold=False):
    families = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in families:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render(root, prediction, output):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    rec = load_g1(root/"amanda_04_g1_50hz.npz")
    original = read_json(root/"transcript/transcript.json")
    run = read_json(prediction.parent/"run.json")
    with np.load(prediction, allow_pickle=False) as z:
        seed, voice = int(z["training_seed"]), int(z["audio_seed"])
    split = run["split"][str(voice)]["source_boundary_s"]
    first = math.ceil(split*FPS-1e-9)
    times = np.arange(first, len(rec.joints))/FPS
    truth = (rec.positions[first:,0].numpy(), rec.quaternions[first:,0].numpy(), rec.joints[first:].numpy())
    pred = predictions_on_source(prediction, times)
    model = stage_model()
    data = mj.MjData(model)
    address = [model.joint(j).qposadr.item() for j in G1_JOINT_NAMES]
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    all_xy = np.concatenate((truth[0][:,:2], pred[0][:,:2]))
    low, high = all_xy.min(0), all_xy.max(0)
    cam = mj.MjvCamera()
    cam.lookat[:] = [*((low+high)/2), .70]
    R = quaternion_matrix(torch.tensor(truth[1][0])).numpy()
    cam.azimuth = 180 + np.rad2deg(np.arctan2(R[1,0], R[0,0]))
    cam.elevation = -9
    cam.distance = max(2.65, (np.linalg.norm(high-low)+1.55)/(2*np.tan(np.deg2rad(model.vis.global_.fovy/2))*WIDTH/HEIGHT))
    audio_path = root/"amanda_04_speech_16k.wav"
    with wave.open(str(audio_path), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        audio_start = first*(16000//FPS)
        wav.setpos(audio_start)
        pcm = wav.readframes(len(times)*(16000//FPS))
        assert len(pcm) == len(times)*(16000//FPS)*2
    title, small, caption = font(24, True), font(17), font(23)
    canvas = Image.new("RGB", (2*WIDTH, HEADER+HEIGHT+FOOTER), "#15202a")
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 9), "Ground truth", font=title, fill="#ecf2f4")
    draw.text((WIDTH+18, 9), "Full adapter", font=title, fill="#ecf2f4")
    draw.text((2*WIDTH-18, 17), f"Train {seed}   /   Voice {voice}", font=small, fill="#cbd7d9", anchor="ra")
    draw.rectangle((0,HEADER-4,WIDTH-1,HEADER-1), fill="#6bc7b5")
    draw.rectangle((WIDTH,HEADER-4,2*WIDTH-1,HEADER-1), fill="#e9b361")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        wavfile = tmp/"source.wav"
        with wave.open(str(wavfile), "wb") as wav:
            wav.setparams((1,2,16000,0,"NONE","not compressed"))
            wav.writeframes(pcm)
        encoded = tmp/"comparison.mp4"
        cmd = [ffmpeg, "-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",
               f"{canvas.width}x{canvas.height}","-r",str(FPS),"-i","pipe:0","-i",str(wavfile),
               "-map","0:v:0","-map","1:a:0","-c:v","libx264","-preset","veryfast","-crf","19","-threads","4",
               "-pix_fmt","yuv420p","-c:a","alac","-movflags","+faststart",str(encoded)]
        with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            try:
                for i, t in enumerate(times):
                    for side, (xyz, quat, joint) in enumerate((truth, pred)):
                        data.qpos[:3], data.qpos[3:7], data.qpos[address] = xyz[i], quat[i], joint[i]
                        mj.mj_forward(model, data)
                        renderer.update_scene(data, camera=cam, scene_option=opt)
                        canvas.paste(Image.fromarray(renderer.render()), (side*WIDTH, HEADER))
                    draw.line((WIDTH,HEADER,WIDTH,HEADER+HEIGHT-1), fill="#657279", width=2)
                    draw.rectangle((0,HEADER+HEIGHT,2*WIDTH,canvas.height), fill="#15202a")
                    sentence = next((s["text"] for s in original["sentences"] if s["start"] <= t < s["end"]), "")
                    draw.text((18,HEADER+HEIGHT+15), sentence, font=caption, fill="#edf2f1")
                    draw.text((2*WIDTH-18,HEADER+HEIGHT+21), f"Original audio   {t:.2f} s", font=small, fill="#cbd7d9", anchor="ra")
                    enc.stdin.write(canvas.tobytes())
            finally:
                enc.stdin.close()
            if enc.wait():
                raise RuntimeError("video encode failed")
        decoded = subprocess.check_output([ffmpeg,"-loglevel","error","-i",str(encoded),"-map","0:a:0","-f","s16le","-"])
        if decoded != pcm:
            raise ValueError("decoded audio differs from the original PCM excerpt")
        count, _ = imageio_ffmpeg.count_frames_and_secs(str(encoded))
        if count != len(times):
            raise ValueError(f"encoded video frame count {count} differs from {len(times)}")
        encoded.replace(output)
    report = dict(source_file=audio_path.name, original_wav_sha256=digest(audio_path), original_sample_start=audio_start,
                  original_sample_stop=audio_start+len(pcm)//2, decoded_pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                  decoded_matches_original=True, frames=count, fps=FPS, duration_s=count/FPS,
                  width=canvas.width, height=canvas.height, original_first_frame=first, prediction=str(prediction),
                  prediction_sha256=digest(prediction), training_seed=seed, audio_seed=voice,
                  shared_fixed_camera=True, audio_codec="ALAC", video_codec="H.264", sha256=digest(output))
    save_json(output.with_suffix(".json"), report)
    print(output, report["frames"], report["duration_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "prediction", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    render(args.root, args.prediction, args.output)
