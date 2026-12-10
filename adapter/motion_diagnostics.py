"""Trivial motion predictors, offline zero-phase filtering, and audio/motion event metrics."""

from pathlib import Path
import wave

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
import torch

from .motion import FPS, pack_motion, unpack_motion, yaw_free_rot6d


def mean_training_motion(versions):
    # Each voice gets equal weight, just as in one optimizer update.
    mean = torch.stack([v.clip.motion[:v.split].double().mean(0) for v in versions]).mean(0)
    fields = unpack_motion(mean)
    return pack_motion(fields.joints, yaw_free_rot6d(fields.root_tilt6d), fields.yaw_delta,
                       fields.local_vel_xy, fields.root_height).float()


def baseline_blocks(method, version, start, stop, horizon, mean_pose, source_start=None):
    blocks = []
    for t in range(start,stop,horizon):
        n = min(horizon,stop-t)
        if method == "hold":
            f = unpack_motion(version.clip.motion[t-1])
            pose = pack_motion(f.joints,f.root_tilt6d,torch.zeros_like(f.yaw_delta),
                               torch.zeros_like(f.local_vel_xy),f.root_height)
            blocks.append(pose.expand(n,-1))
        elif method == "mean":
            blocks.append(mean_pose.expand(n,-1))
        elif method == "random":
            if source_start is None or source_start < 0 or source_start+stop-start > version.split:
                raise ValueError("the entire random reference must lie inside training")
            i = source_start+t-start
            blocks.append(version.clip.motion[i:i+n])
        else:
            raise ValueError(method)
    return blocks


def lowpass(motion, cutoff, order=4):
    """Fourth-order forward/reverse Butterworth. Cutoff is -3 dB after BOTH passes."""
    if not 0 < cutoff < FPS/2:
        raise ValueError("cutoff must lie between zero and Nyquist")
    if len(motion) < 2:
        return motion.clone()
    design = FPS/np.pi*np.arctan(np.tan(np.pi*cutoff/FPS)/(np.sqrt(2)-1)**(1/(2*order)))
    sos = butter(order,design,fs=FPS,output="sos")
    values = motion.detach().double().cpu().numpy().copy()
    values[:,35] = np.unwrap(values[:,35])
    y = sosfiltfilt(sos,values,axis=0,padtype="odd",padlen=min(3*(2*len(sos)+1),len(values)-1))
    f = unpack_motion(torch.from_numpy(y.copy()))
    yaw = torch.atan2(f.yaw_delta.sin(),f.yaw_delta.cos())
    return pack_motion(f.joints,yaw_free_rot6d(f.root_tilt6d),yaw,f.local_vel_xy,f.root_height).to(motion)


def audio_flux(pcm, sample_rate):
    """Positive log-spectral change with a centered 40 ms Hann window and 10 ms hop."""
    window,hop = round(.04*sample_rate),round(.01*sample_rate)
    signal = np.pad(np.asarray(pcm,dtype=np.float64),(window//2,window//2))
    frames = np.lib.stride_tricks.sliding_window_view(signal,window)[::hop]
    win = np.hanning(window)
    bins = np.fft.rfftfreq(window,1/sample_rate)
    band = (bins>=80)&(bins<=8000)
    spec = np.log1p(1000*np.abs(np.fft.rfft(frames*win,axis=1)[:,band])/win.sum())
    flux = np.maximum(np.diff(spec,axis=0,prepend=np.zeros_like(spec[:1])),0).mean(1)
    rms = np.sqrt(np.square(frames).mean(1))
    return flux,rms


def acoustic_onsets(wav_path: Path, split_frame):
    with wave.open(str(wav_path),"rb") as w:
        sr = w.getframerate()
        if (w.getnchannels(),w.getsampwidth(),sr) != (1,2,24000):
            raise ValueError("expected the paired 24 kHz mono PCM16 WAV")
        pcm = np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(float)/32768
    cut = split_frame*(sr//FPS)
    train,rms = audio_flux(pcm[:cut],sr)
    threshold = max(1e-6,.35*float(np.quantile(train[rms>1e-4],.90)))
    output = {}
    for split,count,(flux,energy) in (("train",cut,(train,rms)),("test",len(pcm)-cut,audio_flux(pcm[cut:],sr))):
        peaks,_ = find_peaks(np.r_[0.,flux,0.],height=threshold,prominence=threshold,distance=12)
        peaks=peaks-1
        peaks=peaks[(peaks>=0)&(peaks<len(energy))]
        times = peaks[energy[peaks]>1e-4]*.01
        output[split]=times[times < count/sr]
    return output,threshold


def aligned_test_onsets(timeline, split_info):
    """Word starts and restarts after protected >=300 ms source pauses on the scored test clock."""
    boundary=split_info["paired_boundary_s"]
    origin=split_info["first_test_frame"]/FPS
    ids=set(split_info["test_sentences"])
    words=[w["start"] for s in timeline["sentences"] if s["id"] in ids for w in s["words"]]
    restarts=[p["end"] for p in timeline["pauses"] if p["kind"]!="trailing"
              and p["source_end"]-p["source_start"]>=.3-1e-9 and p["end"]>=boundary-1e-9]
    return {key:np.maximum(0.,np.asarray(times,dtype=float)-origin) for key,times in
            (("words",words),("restarts",restarts))}


def internal_rms_speed(q):
    if len(q) < 2:
        return np.zeros(len(q))
    speed = np.sqrt(np.mean((np.diff(q,axis=0)*FPS)**2,axis=1))
    return gaussian_filter1d(np.r_[speed[0],speed],sigma=.04*FPS,mode="nearest")


def peak_prominence(versions):
    train = np.concatenate([internal_rms_speed(v.clip.motion[:v.split,:29].double().numpy()) for v in versions])
    return max(.05,.10*float(np.quantile(train,.90)-np.quantile(train,.10)))


def movement_peaks(blocks,prominence):
    # A true-prefix reset can introduce a large first error without a matching motion event.
    peaks, offset = [],0
    for block in blocks:
        speed = internal_rms_speed(block[:,:29].detach().double().cpu().numpy())
        indices,_ = find_peaks(speed,prominence=prominence,distance=8)
        peaks.extend((int(i+offset),speed[i]) for i in indices)
        offset += len(block)
    selected = []
    for index,_ in sorted(peaks,key=lambda p:p[1],reverse=True):
        if all(abs(index-other)>=8 for other in selected):
            selected.append(index)
    return np.array(sorted(selected),dtype=float)/FPS


def match_events(audio, motion, tolerance):
    """Sorted one-to-one matching: maximize count, then minimize total absolute lag."""
    n,m = len(audio),len(motion)
    count = np.zeros((n+1,m+1),dtype=np.int32)
    cost = np.zeros((n+1,m+1))
    back = np.zeros((n+1,m+1),dtype=np.uint8)
    for i in range(1,n+1):
        for j in range(1,m+1):
            options=[(count[i-1,j],-cost[i-1,j],1),(count[i,j-1],-cost[i,j-1],2)]
            delay = motion[j-1]-audio[i-1]
            if abs(delay) <= tolerance+1e-9:
                options.append((count[i-1,j-1]+1,-cost[i-1,j-1]-abs(delay),3))
            c,negative,direction=max(options)
            count[i,j],cost[i,j],back[i,j]=c,-negative,direction
    i,j=n,m
    matches=[]
    while i and j:
        direction=back[i,j]
        if direction==3:
            matches.append((i-1,j-1))
            i-=1
            j-=1
        elif direction==1:
            i-=1
        else:
            j-=1
    return matches[::-1]


def count_matches(audio,motion,tolerance):
    i,j,count=0,0,0
    while i<len(audio) and j<len(motion):
        lag=motion[j]-audio[i]
        if lag < -tolerance-1e-9:
            j+=1
        elif lag > tolerance+1e-9:
            i+=1
        else:
            count+=1
            i+=1
            j+=1
    return count


def alignment(audio,motion,duration):
    tolerance=.12
    pairs=match_events(audio,motion,tolerance)
    denominator=len(audio)+len(motion)
    f1=200*len(pairs)/max(denominator,1)
    # Phase shifts preserve both event counts. Use the same 64 offsets for every method.
    shifts=np.linspace(1.,duration-1.,64) if duration>2 else np.asarray([duration/2])
    null=np.mean([200*count_matches(np.sort((audio+x)%duration),motion,tolerance)/max(denominator,1) for x in shifts])
    lags=np.array([motion[j]-audio[i] for i,j in pairs])
    return dict(onset_f1_pct=f1,onset_null_f1_pct=float(null),onset_excess_pp=float(f1-null),
                onset_precision_pct=100*len(pairs)/max(len(motion),1),onset_recall_pct=100*len(pairs)/max(len(audio),1),
                onset_matches=len(pairs),onset_count=len(audio),peak_count=len(motion),
                mean_abs_lag_ms=float(np.abs(lags).mean()*1000) if len(lags) else None)


def distribution_metrics(blocks,clip,start,onsets,prominence):
    pred_vel,truth_vel=[],[]
    offset=start
    for block in blocks:
        end=offset+len(block)
        before=clip.motion[offset-1:offset,:29]
        pred_vel.append(torch.cat((before,block[:,:29])).double().diff(dim=0)*FPS)
        truth_vel.append(clip.motion[offset-1:end,:29].double().diff(dim=0)*FPS)
        offset=end
    a,b=(torch.cat(x).numpy() for x in (pred_vel,truth_vel))
    signed=np.abs(np.sort(a,axis=0)-np.sort(b,axis=0)).mean(axis=0)
    mag=np.abs(np.sort(np.abs(a),axis=0)-np.sort(np.abs(b),axis=0)).mean(axis=0)
    peaks=movement_peaks(blocks,prominence)
    timing=alignment(onsets,peaks,len(a)/FPS)
    return dict(joint_velocity_w1=float(signed.mean()),joint_speed_w1=float(mag.mean()),**timing),dict(
        signed_w1_per_joint=signed.tolist(),speed_w1_per_joint=mag.tolist(),motion_peak_seconds=peaks.tolist())
