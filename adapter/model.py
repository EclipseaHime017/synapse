"""Causal regression from executed motion, text memory and codec-rate features."""

import math

import torch
from torch import Tensor, nn

from .motion import FPS, MOTION_DIM, PREFIX_FRAMES, pack_motion, unpack_motion, wrap_angle, yaw_free_rot6d
from .temporal import STRIDE, cubic_basis, render_controls, seed_control_history, smooth_talker


THINKER_DIM = 2048
TALKER_DIM = 896


class MotionAdapter(nn.Module):
    def __init__(
        self,
        *,
        width: int = 64,
        heads: int = 4,
        layers: int = 2,
        use_semantic: bool = True,
        use_timing: bool = True,
        control_stride: int = 1,
        talker_filter: str = "none",
    ):
        super().__init__()
        if min(width, heads, layers) < 1 or width % 2 or width % heads:
            raise ValueError("use positive dimensions and an even width divisible by heads")
        if control_stride not in (1, STRIDE) or talker_filter not in ("none","mean5","conv5"):
            raise ValueError("unsupported control stride or timing filter")
        if not use_timing and talker_filter != "none":
            raise ValueError("a Talker filter requires the timing branch")
        self.control_stride = control_stride
        self.talker_filter = talker_filter
        self.heads = heads
        self.prefix_proj = nn.Linear(MOTION_DIM, width)
        self.talker_proj = nn.Linear(TALKER_DIM + 1, width) if use_timing else None
        self.silence_hidden = nn.Parameter(torch.zeros(TALKER_DIM)) if use_timing else None
        self.thinker_proj = nn.Linear(THINKER_DIM, width) if use_semantic else None
        self.text_attention = nn.MultiheadAttention(width, heads, batch_first=True) if use_semantic else None
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(layers)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, MOTION_DIM))
        freq = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
        self.register_buffer("position_frequencies", freq, persistent=False)
        if control_stride == STRIDE:
            self.register_buffer("spline_basis", cubic_basis(), persistent=False)
        self.talker_kernel_logits = (nn.Parameter(torch.zeros(TALKER_DIM,STRIDE)) if talker_filter == "conv5" else None)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Pre-mask 39-channel checkpoints used only the 896 Talker columns.
        key = prefix + "talker_proj.weight"
        if self.talker_proj is not None and key in state_dict and state_dict[key].shape[1] == TALKER_DIM:
            old = state_dict[key]
            state_dict[key] = torch.cat((old, old.new_zeros(old.shape[0], 1)), dim=1)
            state_dict.setdefault(prefix + "silence_hidden", torch.zeros_like(self.silence_hidden))
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _positions(self, length: int) -> Tensor:
        freq = self.position_frequencies
        phase = torch.arange(length, dtype=freq.dtype, device=freq.device)[:, None] * freq
        return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)

    def forward(
        self,
        thinker_reply: Tensor | None,
        talker_hidden: Tensor | None,
        action_prefix: Tensor,
        *,
        num_frames: int | None = None,
        available_text: Tensor | None = None,
        is_speaking: Tensor | None = None,
        talker_history: Tensor | None = None,
        history_speaking: Tensor | None = None,
        spline_history: Tensor | None = None,
        spline_phase: int = 0,
        return_controls: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return [T,39] for a single clip or [B,T,39] for a batch of clips."""
        single_clip = action_prefix.ndim == 2
        if single_clip:
            action_prefix = action_prefix.unsqueeze(0)
            thinker_reply = None if thinker_reply is None else thinker_reply.unsqueeze(0)
            talker_hidden = None if talker_hidden is None else talker_hidden.unsqueeze(0)
            available_text = None if available_text is None else available_text.unsqueeze(0)
            is_speaking = None if is_speaking is None else is_speaking.unsqueeze(0)
            talker_history = None if talker_history is None else talker_history.unsqueeze(0)
            history_speaking = None if history_speaking is None else history_speaking.unsqueeze(0)
            spline_history = None if spline_history is None else spline_history.unsqueeze(0)
        if action_prefix.ndim != 3 or action_prefix.shape[1:] != (PREFIX_FRAMES, MOTION_DIM):
            raise ValueError(f"expected action_prefix [B,{PREFIX_FRAMES},{MOTION_DIM}]")
        batch = action_prefix.shape[0]
        if talker_hidden is not None:
            if (talker_hidden.ndim != 3 or talker_hidden.shape[0] != batch
                    or talker_hidden.shape[-1] != TALKER_DIM):
                raise ValueError(f"expected talker_hidden [B,T,{TALKER_DIM}]")
            if num_frames is not None and num_frames != talker_hidden.shape[1]:
                raise ValueError("num_frames must match the Talker time axis")
            num_frames = talker_hidden.shape[1]
        if num_frames is None or num_frames < 1 or batch < 1:
            raise ValueError("a positive output length is required (supply num_frames without Talker)")

        pos = self._positions(PREFIX_FRAMES + num_frames)
        history = self.prefix_proj(action_prefix) + pos[:PREFIX_FRAMES]
        frames = pos[PREFIX_FRAMES:].expand(batch, -1, -1)
        if self.talker_proj is not None:
            if talker_hidden is None:
                raise ValueError("the timing branch needs talker_hidden")
            if is_speaking is None:
                is_speaking = torch.ones((batch, num_frames), device=talker_hidden.device, dtype=torch.bool)
            if is_speaking.shape != (batch, num_frames) or is_speaking.dtype != torch.bool:
                raise ValueError("is_speaking must be a bool mask aligned to Talker frames")
            flag = is_speaking.unsqueeze(-1)
            silence = self.silence_hidden.to(talker_hidden.dtype)
            timing = torch.where(flag, talker_hidden, silence)
            if self.talker_filter != "none":
                expected = (batch, STRIDE-1, TALKER_DIM)
                if talker_history is None and history_speaking is None:
                    past = silence.expand(expected)
                elif (talker_history is None or talker_history.shape != expected or history_speaking is None
                      or history_speaking.shape != expected[:2] or history_speaking.dtype != torch.bool):
                    raise ValueError("a timing filter needs four aligned past features and speaking flags")
                else:
                    past = torch.where(history_speaking[...,None], talker_history, silence)
                timing = torch.where(flag, smooth_talker(timing, past, self.talker_kernel_logits), silence)
            frames = frames + self.talker_proj(torch.cat((timing, flag.to(timing.dtype)), dim=-1))

        if self.text_attention is not None:
            if (thinker_reply is None or thinker_reply.ndim != 3
                    or thinker_reply.shape[0] != batch or thinker_reply.shape[-1] != THINKER_DIM):
                raise ValueError(f"the semantic branch needs thinker_reply [B,N,{THINKER_DIM}]")
            tokens = thinker_reply.shape[1]
            memory = self.thinker_proj(thinker_reply) + self._positions(tokens)
            # Key 0 stays visible, including when no real text token has arrived.
            memory = torch.cat((memory.new_zeros((batch, 1, memory.shape[-1])), memory), dim=1)
            blocked = None
            if available_text is not None:
                if (available_text.shape != (batch, num_frames)
                        or available_text.dtype not in (torch.int32, torch.int64)):
                    raise ValueError("available_text must be an integer [B,T] tensor of token counts")
                if (available_text < 0).any() or (available_text > tokens).any():
                    raise ValueError("available_text counts must lie in [0,N]")
                if (available_text[:, 1:] < available_text[:, :-1]).any():
                    raise ValueError("available_text counts must be nondecreasing")
                key = torch.arange(tokens + 1, device=memory.device)
                blocked = (key > available_text.unsqueeze(-1)).repeat_interleave(self.heads, dim=0)
            context, _ = self.text_attention(frames, memory, memory, attn_mask=blocked, need_weights=False)
            frames = frames + context

        sequence = torch.cat((history, frames), dim=1)
        size = sequence.shape[1]
        causal_mask = torch.ones(size, size, dtype=torch.bool, device=sequence.device).triu(1)
        for layer in self.layers:
            sequence = layer(sequence, src_mask=causal_mask, is_causal=True)
        latent = sequence[:, PREFIX_FRAMES:]
        if self.control_stride == STRIDE:
            offset = (-spline_phase) % STRIDE
            controls = self.output(latent[:,offset::STRIDE])
            if spline_history is None:
                spline_history = seed_control_history(action_prefix)
            raw, tape = render_controls(spline_history, controls, spline_phase, num_frames, self.spline_basis)
        else:
            if return_controls or spline_history is not None or spline_phase:
                raise ValueError("framewise output does not use a spline history")
            raw = self.output(latent)
        head = unpack_motion(raw)
        # Each replan predicts absolute poses. Adding the last committed pose at
        # every seam would repeatedly integrate joint and height offsets.
        upright = head.root_tilt6d.new_tensor([1., 0., 0., 0., 1., 0.])
        output = pack_motion(
            head.joints, yaw_free_rot6d(upright + head.root_tilt6d),
            wrap_angle(head.yaw_delta / FPS), head.local_vel_xy, head.root_height,
        )
        if return_controls:
            return (output[0],tape[0]) if single_clip else (output,tape)
        return output[0] if single_clip else output
