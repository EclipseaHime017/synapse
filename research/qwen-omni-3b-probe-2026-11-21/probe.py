"""Instrument the official Qwen2.5-Omni 4.52.3 generate path for a single audio turn."""
import argparse
import hashlib
import inspect
import json
import math
import platform
import random
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pynvml as nv
import soundfile as sf
import torch
import transformers
from transformers import LogitsProcessor, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from playback import play
from restore_cache import ensure_local_shard

REVISION = "f75b40e3da2003cdd6e1829b1f420ca70797c34e"
SEED = 20261121
RATE = 24_000
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text and speech.")


class ForceReply(LogitsProcessor):
    """Allow exactly one next Thinker token at each step, including the turn terminator."""
    def __init__(self, prompt_length, token_ids):
        self.prompt_length = prompt_length
        self.token_ids = token_ids

    def __call__(self, input_ids, scores):
        step = input_ids.shape[-1] - self.prompt_length
        scores = torch.full_like(scores, -torch.inf)
        scores[:, self.token_ids[step]] = 0
        return scores


class TokenTimes:
    """GenerationMixin calls put(prompt.cpu()) once, then put(next_tokens.cpu()) after sampling."""
    def __init__(self, elapsed, on_token=None):
        self.elapsed = elapsed
        self.on_token = on_token
        self.prompt = None
        self.ids = []
        self.times = []

    def put(self, value):
        now = self.elapsed()
        if self.prompt is None:
            self.prompt = value.clone()
            return
        assert value.numel() == 1
        self.ids.append(int(value.item()))
        self.times.append(now)
        if self.on_token is not None:
            self.on_token(self.ids[-1], now)

    def end(self):
        pass


class Capture:
    def __init__(self, elapsed, on_text_state=None, on_codec_step=None):
        self.time = elapsed
        self.on_text_state = on_text_state
        self.on_codec_step = on_codec_step
        self.check_sums = []
        self.check_ids = []
        self.used = []
        self.head = []
        self.times = {}
        self.text = TokenTimes(elapsed)
        self.codec = TokenTimes(elapsed, self.publish_codec if on_codec_step is not None else None)

    def publish_codec(self, token_id, when):
        if token_id not in (8292, 8294):
            self.on_codec_step(len(self.codec.ids) - 1, token_id, self.used[-1], self.head[-1], when)

    def mark(self, name):
        torch.cuda.synchronize()
        self.times[name] = self.time()

    def thinker_post(self, module, args, kwargs, out):
        if kwargs["input_ids"].shape[-1] == 1:
            self.check_sums.append(out.hidden_states[0] + out.hidden_states[-1])
            self.check_ids.append(kwargs["input_ids"][:, -1].clone())
            if self.on_text_state is not None:
                self.on_text_state(len(self.check_ids) - 1, self.check_ids[-1], self.check_sums[-1])

    def talker_pre(self, module, args, kwargs):
        queue = kwargs["thinker_reply_part"]
        if not self.used:
            self.mark("talker_prefill_start_s")
            x = kwargs["inputs_embeds"]
            # clone before Talker.forward adds codec PAD and BOS to the last two positions in place
            self.prompt = x[:, :-2, :].clone()
            self.speaker_bos = x[:, -2:-1, :].clone()
            head = x[:, -1:, :].clone()
            self.reply = torch.cat((head, queue[:, :-2, :]), dim=1)
            self.eos_pad = queue[:, -2:, :].clone()
        else:
            assert kwargs.get("inputs_embeds") is None
            head = queue[:, :1, :].clone()
        self.used.append(head)

    def head_pre(self, module, args):
        self.head.append(args[0][:, -1:, :].detach().clone())

    def t2w_pre(self, module, args):
        self.mark("token2wav_start_s")
        self.actual_codes = args[0].detach().clone()

    def vocoder_pre(self, module, args):
        self.mark("bigvgan_start_s")
        self.mel_shape = list(args[0].shape)

    def t2w_post(self, module, args, out):
        self.mark("token2wav_end_s")

    def register(self, m, stack):
        hooks = [m.thinker.register_forward_hook(self.thinker_post, with_kwargs=True),
                 m.talker.register_forward_pre_hook(self.talker_pre, with_kwargs=True),
                 m.talker.codec_head.register_forward_pre_hook(self.head_pre),
                 m.token2wav.register_forward_pre_hook(self.t2w_pre),
                 m.token2wav.code2wav_bigvgan_model.register_forward_pre_hook(self.vocoder_pre),
                 m.token2wav.register_forward_hook(self.t2w_post)]
        for hook in hooks:
            stack.callback(hook.remove)


class GpuMemory:
    def __init__(self):
        nv.nvmlInit()
        self.gpu = nv.nvmlDeviceGetHandleByIndex(0)
        self.stop_event = threading.Event()
        self.baseline = self.used()
        self.samples = [self.baseline]
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()

    def used(self):
        return nv.nvmlDeviceGetMemoryInfo(self.gpu).used

    def poll(self):
        while not self.stop_event.wait(0.01):
            self.samples.append(self.used())

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        return dict(device_baseline_bytes=self.baseline, device_sampled_peak_bytes=max(self.samples),
                    nvml_sample_count=len(self.samples), nvml_poll_interval_s=0.01,
                    pytorch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    pytorch_peak_reserved_bytes=torch.cuda.max_memory_reserved())


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path.home() / ".cache" / "supermimic-wp1" / REVISION)
    p.add_argument("--input", type=Path, default=Path(__file__).with_name("input_zh.wav"))
    p.add_argument("--out", type=Path, help="output directory for this run")
    script_args = p.add_mutually_exclusive_group()
    script_args.add_argument("--script", help="exact assistant reply to speak")
    script_args.add_argument("--script-file", type=Path, help="read the exact reply from a UTF-8 text file")
    p.add_argument("--seed", type=int, default=SEED, help="RNG seed for speech generation")
    p.add_argument("--talker-max-new-tokens", type=int, help="speech token budget, including the stop token")
    p.add_argument("--playback", choices=["none", "clock", "acoustic", "calibrated"], default="none",
                   help="acoustic uses 28%% sink volume; calibrated uses stereo, two timing tones and 32%%; both restore the sink")
    a = p.parse_args()
    if a.script_file is not None:
        a.script = a.script_file.read_bytes().decode("utf-8-sig")
    if a.script is not None and not a.script.strip():
        p.error("the scripted reply must contain text")
    if a.talker_max_new_tokens is not None and a.talker_max_new_tokens < 2:
        p.error("--talker-max-new-tokens must allow at least one code and a stop token")
    if a.out is None:
        parent = Path(__file__).resolve().parent
        a.out = parent / "replay" if a.script is None else parent / "scripted-replay" / f"seed-{a.seed}"
    return a


def arr(x):
    return x.detach().float().cpu().numpy()


@torch.inference_mode()
def main(on_text_state=None, on_codec_step=None):
    a = get_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name()
    supported = {"NVIDIA GeForce RTX 4090 Laptop GPU", "NVIDIA GeForce RTX 5090"}
    if gpu not in supported or transformers.__version__ != "4.52.3":
        raise RuntimeError(f"Expected a probe GPU and transformers 4.52.3, found {gpu}, {transformers.__version__}")
    ensure_local_shard(a.model)
    mtime = time.perf_counter()
    mem = GpuMemory()
    torch.cuda.reset_peak_memory_stats()
    proc = Qwen2_5OmniProcessor.from_pretrained(a.model, local_files_only=True)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        a.model, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
    assert {str(p.device) for p in model.parameters()} == {"cuda:0"}
    voice, sr = sf.read(a.input, dtype="float32")
    assert sr == 16000 and voice.ndim == 1
    chat = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "audio", "audio": a.input.name}]}]
    random.seed(a.seed)
    np.random.seed(a.seed % (2**32))
    torch.manual_seed(a.seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()  # the complete input PCM is in RAM and the model is resident
    cap = Capture(lambda: time.perf_counter() - t0, on_text_state, on_codec_step)
    prompt = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    batch = proc(text=prompt, audio=[voice], return_tensors="pt", padding=True).to("cuda:0").to(torch.bfloat16)
    prompt_length = batch["input_ids"].shape[-1]
    forced_ids = None
    generation = {"thinker_max_new_tokens": 96, "talker_max_new_tokens": 640}
    if a.script is not None:
        text_ids = proc.tokenizer.encode(a.script, add_special_tokens=False)
        decoded = proc.tokenizer.decode(text_ids, clean_up_tokenization_spaces=False)
        if decoded != a.script or set(text_ids).intersection(proc.tokenizer.all_special_ids):
            raise ValueError("The reply must round-trip through the tokenizer as ordinary assistant text.")
        stop_id = model.thinker.generation_config.eos_token_id
        forced_ids = [*text_ids, stop_id]
        if prompt_length + len(forced_ids) > model.thinker.config.text_config.max_position_embeddings:
            raise ValueError("The audio prompt and scripted text exceed the Thinker context length.")
        # Omitting the Talker cap here selects the upstream 4.52.3 speech budget (4096).
        generation = {"thinker_max_new_tokens": len(forced_ids),
                      "thinker_logits_processor": [ForceReply(prompt_length, forced_ids)]}
    if a.talker_max_new_tokens is not None:
        generation["talker_max_new_tokens"] = a.talker_max_new_tokens
    with ExitStack() as stack:
        cap.register(model, stack)
        cap.mark("generate_start_s")
        seq, wave = model.generate(**batch, speaker="Chelsie", thinker_do_sample=False,
                                   thinker_streamer=cap.text, talker_streamer=cap.codec, **generation)
        cap.mark("generate_return_s")
        wave = arr(wave.reshape(-1))
        cap.times["host_pcm_s"] = cap.time()
    memory = mem.finish()
    assert np.isfinite(wave).all() and np.sqrt(np.mean(wave ** 2)) > 1e-5
    if cap.codec.ids[-1] not in (8292, 8294):
        raise RuntimeError("Speech token budget exhausted before Talker EOS. Increase --talker-max-new-tokens.")
    if forced_ids is not None and len(cap.codec.ids) < len(forced_ids):
        raise RuntimeError("Talker stopped before consuming the entire scripted reply.")
    # Play directly from the returned PCM. File writing and all offline alignment follow playback.
    playback, dac_at, play_error = {}, None, None
    if a.playback != "none":
        try:
            playback, dac_at = play(wave, RATE, t0, acoustic=a.playback in ("acoustic", "calibrated"),
                                    calibrated=a.playback == "calibrated")
        except Exception as exc:
            play_error = repr(exc)
    ids = seq[0, prompt_length:].tolist()
    if forced_ids is None:
        answer = proc.tokenizer.decode(ids, skip_special_tokens=True)
    else:
        answer = proc.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if ids != forced_ids or answer != a.script:
            raise RuntimeError("Thinker output did not exactly match the specified text and its terminator.")
    assert ids == cap.text.ids
    assert ids[-1] in proc.tokenizer.all_special_ids
    reply_ids = torch.cat(cap.check_ids).cpu().numpy()
    assert np.array_equal(reply_ids, ids[:-1])
    assert torch.equal(torch.cat(cap.check_sums, 1), cap.reply)
    codes = cap.actual_codes[0].cpu().numpy()
    n = len(codes)
    assert cap.codec.ids[-1] in (8292, 8294) and np.array_equal(codes, cap.codec.ids[:-1])
    assert len(cap.head) == len(cap.used) == n + 1
    assert n and int(codes.min()) >= 0 and int(codes.max()) < model.token2wav.config.dit_config.num_embeds
    used = torch.cat(cap.used[:n], 1)
    index = np.arange(n, dtype=np.int64)
    nr = cap.reply.shape[1]
    index[index == nr] = -1  # text EOS embedding
    index[index > nr] = -2   # text PAD embedding, repeated until the codec terminates
    for j, i in enumerate(index):
        expected = cap.reply[:, i, :] if i >= 0 else cap.eos_pad[:, (-i) - 1, :]
        assert torch.equal(used[:, j, :], expected)
    stop = cap.codec.ids[-1]
    repeats = model.token2wav.config.dit_config.repeats
    upsample = list(model.token2wav.config.bigvgan_config.upsample_rates)
    stride = repeats * math.prod(upsample)
    assert len(wave) == n * stride and cap.mel_shape[-1] == n * repeats
    starts = np.arange(n, dtype=np.int64) * stride
    emitted = np.array(cap.codec.times[:-1])
    data = dict(thinker_reply=arr(cap.reply), thinker_reply_ids=reply_ids,
                thinker_prompt=arr(cap.prompt), prompt_ids=batch["input_ids"][0].cpu().numpy(),
                thinker_speaker_bos=arr(cap.speaker_bos), thinker_eos_pad=arr(cap.eos_pad),
                thinker_condition_per_codec=arr(used), talker_condition_index=index,
                talker_hidden=arr(torch.cat(cap.head[:n], 1)), codec_ids=codes,
                codec_emit_s=emitted, thinker_text_emit_s=np.array(cap.text.times[:-1]),
                thinker_reply_ready_by_s=np.array(cap.text.times[1:]),
                wav_sample_start=starts, wav_sample_stop=starts + stride, wav_rate=np.int64(RATE))
    if dac_at is not None:
        data["dac_start_s"] = dac_at(starts)
        data["emit_to_dac_s"] = data["dac_start_s"] - emitted
    origin = playback.get("acoustic", {}).get("origin_s")
    if origin is not None:
        scale = playback["acoustic"].get("seconds_per_wav_second", 1.0)
        data["acoustic_start_s"] = origin + scale * starts / RATE
        data["emit_to_acoustic_s"] = data["acoustic_start_s"] - emitted
    frame_rms = np.sqrt(np.mean(wave.reshape(-1, RATE // 100) ** 2, axis=1))
    active_s = float(np.flatnonzero(frame_rms >= frame_rms.max() * 0.0316228)[0] / 100)
    src = Path(inspect.getsourcefile(type(model)))
    summary = dict(host=platform.node(), python=platform.python_version(), gpu=gpu,
                   gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                   driver=nv.nvmlSystemGetDriverVersion(), torch=torch.__version__, cuda=torch.version.cuda,
                   transformers=transformers.__version__, source_file=str(src),
                   source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), checkpoint_revision=REVISION,
                   model_dir=str(a.model), seed=a.seed, speaker="Chelsie", attention="sdpa",
                   dtype={k: str(getattr(model, k).dtype) for k in ("thinker", "talker", "token2wav")},
                   quantization=False, cpu_offload=False, model_and_processor_load_s=t0-mtime,
                   input_samples=len(voice), input_rate=sr, prompt_positions=int(batch["input_ids"].shape[-1]),
                   reply=answer, thinker_reply_count=int(nr), thinker_terminator=ids[-1],
                   thinker_text_ids_with_stop=ids, talker_code_count=n, talker_terminator=stop,
                   thinker_terminator_emit_s=cap.text.times[-1], talker_terminator_emit_s=cap.codec.times[-1],
                   mel_shape=cap.mel_shape, mel_repeats=repeats, upsample_rates=upsample,
                   wav_samples=len(wave), wav_rate=RATE, samples_per_code=stride, first_active_reference_s=active_s,
                   audio_rms=float(np.sqrt(np.mean(wave ** 2))), audio_peak=float(np.abs(wave).max()),
                   fp32_wav_sha256=hashlib.sha256(wave.tobytes()).hexdigest(),
                   times=cap.times, memory=memory, playback=playback, playback_error=play_error,
                   shapes={k: list(v.shape) for k, v in data.items()})
    summary["mode"] = "free" if forced_ids is None else "scripted"
    if forced_ids is not None:
        summary["requested_reply"] = a.script
        summary["forced_text_ids_with_stop"] = forced_ids
    sf.write(a.out / "reply.wav", wave, RATE, subtype="PCM_16")
    (a.out / "reply.txt").write_text(answer if forced_ids is not None else answer + "\n", encoding="utf-8")
    np.savez_compressed(a.out / "hidden_states.npz", **data)
    (a.out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("reply", "dtype", "talker_code_count", "times", "memory", "playback_error")},
                     ensure_ascii=False), flush=True)
    if play_error or (a.playback in ("acoustic", "calibrated") and origin is None):
        raise RuntimeError(f"Playback evidence incomplete: {play_error or 'insufficient acoustic matches'}")


if __name__ == "__main__":
    main()

