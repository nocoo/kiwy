from __future__ import annotations

from dataclasses import dataclass
import glob
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np  # type: ignore[import-not-found]
import mlx.core as mx  # type: ignore[import-not-found]
import mlx.nn as nn  # type: ignore[import-not-found]
from mlx.utils import tree_flatten  # type: ignore[import-not-found]

from audio_mel import (
    CHUNK_FRAMES,
    CHUNK_OVERHANG_SAMPLES,
    CHUNK_SAMPLES,
    MelCalibration,
    SAMPLE_RATE,
    StreamingLogMel,
    chunk_available_at_samples,
)
from decode_chain import (
    AggregatorParams,
    BACKGROUND_TOKENS,
    BG_SILENT,
    BG_SPEAK,
    CHUNK_MS,
    EV_BACKCHANNEL,
    EV_EAGER,
    EV_RESUMED,
    EV_TAKEN,
    EV_TURN_END,
    SHORT_NAME,
    SessionReset,
    SessionResetPolicy,
    TURN_TOKEN_ORDER,
    TurnEvents,
    TurnStateMachine,
    TwoChunkAggregator,
    VOICE_TOKENS,
)

STATE_PLAYING = "<|asst_playing|>"
STATE_IDLE = "<|asst_idle|>"
PROBS_DECIMALS = 5


def _out_len(n_frames: int) -> int:
    leave = n_frames % 100
    if leave == 0:
        return (n_frames // 100) * 13
    f = (leave - 1) // 2 + 1
    return (((f - 1) // 2 + 1 - 1) // 2 + 1) + (n_frames // 100) * 13


def _rope_tables(seq_len: int, head_dim: int = 64, base: float = 10000.0) -> tuple[mx.array, mx.array]:
    freqs = 1.0 / (base ** (np.arange(0, head_dim, 2)[: head_dim // 2].astype(np.float32) / head_dim))
    ang = np.outer(np.arange(seq_len), freqs)
    cos = mx.array(np.cos(ang).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32)
    sin = mx.array(np.sin(ang).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32)
    return cos, sin


def _apply_rope(x: mx.array, cos: mx.array, sin: mx.array, head_dim: int = 64) -> mx.array:
    xf = x.astype(mx.float32).reshape(x.shape[0], x.shape[1], head_dim // 2, 2)
    x0 = xf[..., 0]
    x1 = xf[..., 1]
    c = cos[:, None, :]
    s = sin[:, None, :]
    o0 = x0 * c - x1 * s
    o1 = x1 * c + x0 * s
    return mx.stack([o0, o1], axis=-1).reshape(x.shape).astype(x.dtype)


class AtdEncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.self_attn.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.self_attn.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.self_attn.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.final_layer_norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, mask: mx.array) -> mx.array:
        seq_len = x.shape[0]
        h = self.self_attn_layer_norm(x)
        attn = self.self_attn
        q = _apply_rope(attn.q_proj(h).reshape(seq_len, self.num_heads, self.head_dim), cos, sin, self.head_dim)
        k = _apply_rope(attn.k_proj(h).reshape(seq_len, self.num_heads, self.head_dim), cos, sin, self.head_dim)
        v = attn.v_proj(h).reshape(seq_len, self.num_heads, self.head_dim)
        o = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None],
            k.transpose(1, 0, 2)[None],
            v.transpose(1, 0, 2)[None],
            scale=self.head_dim**-0.5,
            mask=mask,
        )
        o = o[0].transpose(1, 0, 2).reshape(seq_len, self.d_model)
        x = x + attn.out_proj(o)
        h = self.final_layer_norm(x)
        return x + self.fc2(nn.gelu(self.fc1(h)))


class AtdAudioEncoder(nn.Module):
    """Fixed 300-frame causal Conv2d + 32-layer RoPE Transformer encoder emitting 4 chunk embeddings."""

    def __init__(self, enc_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.d_model = int(enc_cfg.get("d_model", 1280))
        self.num_heads = int(enc_cfg.get("encoder_attention_heads", 20))
        self.head_dim = self.d_model // self.num_heads
        self.ffn_dim = int(enc_cfg.get("encoder_ffn_dim", 5120))
        self.num_layers = int(enc_cfg.get("encoder_layers", 32))
        self.ds = int(enc_cfg.get("downsample_hidden_size", 480))
        self.output_dim = int(enc_cfg.get("output_dim", 2560))
        self.chunk_frames = int(enc_cfg.get("chunk_frames", 300))
        frame_lo, frame_hi = enc_cfg.get("chunk_encoder_frames", [35, 39])
        self.slice_lo = int(frame_lo)
        self.slice_hi = int(frame_hi)
        self.rope_base = float(enc_cfg.get("rope_base", 10000.0))
        window = enc_cfg.get("attention_window_size", [255, 0])
        self.window_left = int(window[0]) if window else 255

        self.conv2d1 = nn.Conv2d(1, self.ds, 3, 2, 1)
        self.conv2d2 = nn.Conv2d(self.ds, self.ds, 3, 2, 1)
        self.conv2d3 = nn.Conv2d(self.ds, self.ds, 3, 2, 1)
        self.conv_out = nn.Linear(self.ds * 16, self.d_model, bias=False)
        self.layers = [AtdEncoderLayer(self.d_model, self.num_heads, self.ffn_dim) for _ in range(self.num_layers)]
        self.ln_post = nn.LayerNorm(self.d_model)
        self.proj1 = nn.Linear(self.d_model, self.d_model)
        self.proj2 = nn.Linear(self.d_model, self.output_dim)

        # Precompute fixed 39-token RoPE tables and causal mask for 300-frame window
        seq_len = _out_len(self.chunk_frames)
        cos, sin = _rope_tables(seq_len, self.head_dim, self.rope_base)
        idx = mx.arange(seq_len)
        mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= idx[:, None] - self.window_left)
        self._fixed_cos = cos
        self._fixed_sin = sin
        self._fixed_mask = mask

    def __call__(self, mel_300: mx.array) -> mx.array:
        # mel_300: [128, 300] -> reshape into 3 contiguous 100-frame blocks [3, 128, 100, 1]
        x = mel_300.reshape(128, 3, 100).transpose(1, 0, 2)[..., None].astype(self.conv2d1.weight.dtype)
        x = nn.gelu(self.conv2d1(x))
        x = nn.gelu(self.conv2d2(x))
        x = nn.gelu(self.conv2d3(x))
        batch, freq, frames, ch = x.shape
        x = x.transpose(0, 2, 3, 1).reshape(batch, frames, ch * freq)
        h = self.conv_out(x).reshape(-1, self.d_model)  # [39, 1280]
        for layer in self.layers:
            h = layer(h, self._fixed_cos, self._fixed_sin, self._fixed_mask)
        # Only project the 4 target audio slots [35:39] into 2560-dim LM space
        h_slice = self.ln_post(h[self.slice_lo : self.slice_hi])
        return self.proj2(nn.gelu(self.proj1(h_slice)))  # [4, 2560]


def _load_all_safetensors(model_dir: Path) -> dict[str, mx.array]:
    files = sorted(glob.glob(str(model_dir / "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    weights: dict[str, mx.array] = {}
    for path in files:
        weights.update(mx.load(path))
    return weights


def _build_qwen3_5_backbone(text_cfg: dict[str, Any]) -> Any:
    from mlx_lm.models.qwen3_5 import Model as Qwen35Model, ModelArgs as Qwen35Args  # type: ignore[import-not-found]

    args = Qwen35Args.from_dict({"model_type": "qwen3_5", "text_config": text_cfg})
    return Qwen35Model(args)


@dataclass
class AtdTurnSpec:
    turn_names: tuple[str, ...]
    turn_ids: list[int]
    state_playing_id: int
    state_idle_id: int
    turn_slot_id: int
    audio_start_id: int
    audio_pad_id: int
    audio_end_id: int
    enc_frames: int
    agg_params: AggregatorParams
    k_confirm: int
    max_silent_chunks: int
    confirm_extra_chunks: int
    soft_reset_chunks: int
    hard_reset_chunks: int
    quiet_reset_chunks: int
    calibration: MelCalibration

    @property
    def special_token_ids(self) -> list[int]:
        ids = [
            *self.turn_ids,
            self.state_playing_id,
            self.state_idle_id,
            self.turn_slot_id,
            self.audio_start_id,
            self.audio_pad_id,
            self.audio_end_id,
        ]
        # Preserve deterministic order without duplicates
        seen: set[int] = set()
        out: list[int] = []
        for tid in ids:
            if tid not in seen:
                seen.add(tid)
                out.append(tid)
        return out


def parse_turn_spec(config: dict[str, Any], model_dir: Path) -> AtdTurnSpec:
    td = dict(config.get("turn_detection") or {})
    turn_names = tuple(td.get("turn_token_names", TURN_TOKEN_ORDER))
    turn_ids = [int(x) for x in td["turn_token_ids"]]
    state_ids = td["state_token_ids"]
    dd = dict(td.get("decode_defaults") or {})
    cal_path = model_dir / "mel_calibration.json"
    if cal_path.is_file():
        calibration = MelCalibration.load(cal_path)
    elif "mel_calibration" in td:
        calibration = MelCalibration.from_dict(td["mel_calibration"])
    else:
        calibration = MelCalibration()

    return AtdTurnSpec(
        turn_names=turn_names,
        turn_ids=turn_ids,
        state_playing_id=int(state_ids["playing"]),
        state_idle_id=int(state_ids["idle"]),
        turn_slot_id=int(td["turn_slot_token_id"]),
        audio_start_id=int(td["audio_start_token_id"]),
        audio_pad_id=int(td["audio_pad_token_id"]),
        audio_end_id=int(td["audio_end_token_id"]),
        enc_frames=int(td.get("chunk_frames", 300)),
        agg_params=AggregatorParams(
            theta=float(dd.get("theta", 0.6)),
            theta_ev=float(dd.get("theta_ev", 0.2)),
            tol=int(dd.get("tol", 2)),
            voice_rearm=tuple(dd.get("voice_rearm", (EV_EAGER,))),
        ),
        k_confirm=int(dd.get("k_confirm", 2)),
        max_silent_chunks=int(dd.get("max_silent_chunks", 6)),
        confirm_extra_chunks=int(dd.get("confirm_extra_chunks", 1)),
        soft_reset_chunks=int(dd.get("soft_reset_chunks", 906)),
        hard_reset_chunks=min(int(dd.get("hard_reset_chunks", 2000)), int(td.get("max_chunks", 2000)), 2000),
        quiet_reset_chunks=int(dd.get("reset_quiet_chunks", 6)),
        calibration=calibration,
    )


class MlxAtdModel:
    """Loaded native MLX ATD model (32L causal audio encoder + 32L Qwen3.5-4B backbone).

    Drops the full 252k-row embedding table after extracting the 14 special token vectors and
    8-way turn classification head, saving ~1.29 GB of unified memory and 99.997% of lm_head FLOPs.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        compile_encoder: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.spec = parse_turn_spec(self.config, self.model_dir)

        weights = _load_all_safetensors(self.model_dir)
        mlx_meta = self.config.get("mlx_atd_quantization") or {}

        # 1. Audio Encoder
        self.audio_encoder = AtdAudioEncoder(self.config["audio_encoder_config"])
        enc_weights: dict[str, mx.array] = {}
        for k, v in weights.items():
            if not k.startswith("audio_encoder."):
                continue
            clean = k[len("audio_encoder.") :]
            if clean.startswith("conv2d") and clean.endswith(".weight") and v.ndim == 4 and v.shape[1] in (1, self.audio_encoder.ds) and v.shape[-1] == 3:
                # PyTorch [out, in, kH, kW] -> MLX [out, kH, kW, in]
                v = v.transpose(0, 2, 3, 1)
            enc_weights[clean] = v
        enc_bits = mlx_meta.get("encoder_bits")
        if enc_bits:
            enc_group = int(mlx_meta.get("group_size", 64))
            nn.quantize(
                self.audio_encoder,
                group_size=enc_group,
                bits=int(enc_bits),
                class_predicate=lambda p, m: hasattr(m, "to_quantized") and f"{p}.scales" in enc_weights,
            )
        self.audio_encoder.load_weights(list(enc_weights.items()), strict=True)
        mx.eval(
            self.audio_encoder.parameters(),
            self.audio_encoder._fixed_cos,
            self.audio_encoder._fixed_sin,
            self.audio_encoder._fixed_mask,
        )

        # 2. Language Model Backbone (Qwen3.5-4B)
        lm_wrapper = _build_qwen3_5_backbone(self.config["text_config"])
        self._lm_wrapper = lm_wrapper
        self.lm_model = lm_wrapper.language_model.model

        # Extract compact special token embeddings (either pre-extracted or sliced from full 252k table)
        if "special_embeddings" in weights and "special_token_ids" in mlx_meta:
            sp_ids = [int(x) for x in mlx_meta["special_token_ids"]]
            sp_table = weights["special_embeddings"].astype(mx.bfloat16)
            self._token_embed_map = {tid: sp_table[i] for i, tid in enumerate(sp_ids)}
        else:
            full_emb_key = None
            for cand in (
                "model.language_model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
                "embed_tokens.weight",
            ):
                if cand in weights:
                    full_emb_key = cand
                    break
            if full_emb_key is None:
                raise KeyError("embed_tokens.weight not found in checkpoint")
            full_emb = weights[full_emb_key]
            sp_ids = self.spec.special_token_ids
            sliced = full_emb[mx.array(sp_ids)].astype(mx.bfloat16)
            mx.eval(sliced)
            self._token_embed_map = {tid: sliced[i] for i, tid in enumerate(sp_ids)}

        # Build 8-way turn classification head [8, 2560] in float32
        self.turn_head = mx.stack([self._token_embed_map[tid] for tid in self.spec.turn_ids], axis=0).astype(
            mx.float32
        )
        # Pre-stack constant body embeddings: [audio_start, pad*4, audio_end]
        self._emb_audio_start = self._token_embed_map[self.spec.audio_start_id][None, :]  # [1, D]
        self._emb_audio_end = self._token_embed_map[self.spec.audio_end_id][None, :]
        self._emb_state = {
            False: self._token_embed_map[self.spec.state_idle_id][None, :],
            True: self._token_embed_map[self.spec.state_playing_id][None, :],
        }
        self._emb_turn_slot = self._token_embed_map[self.spec.turn_slot_id][None, :]
        self._turn_to_emb = {
            name: self._token_embed_map[tid][None, :]
            for name, tid in zip(self.spec.turn_names, self.spec.turn_ids)
        }

        # Filter and load LM layer weights (discarding 252k embed_tokens and audio_encoder)
        lm_raw: dict[str, mx.array] = {}
        for k, v in weights.items():
            if k.startswith("audio_encoder.") or k == "special_embeddings" or k == "lm_head.weight":
                continue
            if "embed_tokens." in k:
                continue
            lm_raw[k] = v

        # Sanitize through qwen3_5.Model.sanitize (handles conv1d transpose & norm/key remapping)
        lm_sanitized = lm_wrapper.sanitize(lm_raw)
        # Drop placeholder embed_tokens from lm_model so strict load skips the 252k table
        self.lm_model.embed_tokens = None

        lm_bits = mlx_meta.get("lm_bits")
        if lm_bits:
            lm_group = int(mlx_meta.get("group_size", 64))
            nn.quantize(
                lm_wrapper,
                group_size=lm_group,
                bits=int(lm_bits),
                class_predicate=lambda p, m: hasattr(m, "to_quantized") and f"{p}.scales" in lm_sanitized,
            )

        lm_wrapper.load_weights(list(lm_sanitized.items()), strict=True)
        mx.eval(
            lm_wrapper.parameters(),
            self.turn_head,
            self._emb_audio_start,
            self._emb_audio_end,
            *self._emb_state.values(),
            self._emb_turn_slot,
            *self._turn_to_emb.values(),
        )

        if compile_encoder:
            self._encode_fn = mx.compile(self.audio_encoder)
        else:
            self._encode_fn = self.audio_encoder

    def make_cache(self) -> Any:
        return self._lm_wrapper.make_cache()

    def forward_chunk(
        self,
        mel_300: np.ndarray,
        prefix_emb: mx.array,
        playing: bool,
        cache: Any,
    ) -> np.ndarray:
        """Run one 320 ms chunk forward pass and return 8-way float32 logits as numpy array."""
        audio_4 = self._encode_fn(mx.array(mel_300))  # [4, 2560]
        seq_emb = mx.concatenate(
            [
                prefix_emb,
                self._emb_audio_start,
                audio_4,
                self._emb_audio_end,
                self._emb_state[playing],
            ],
            axis=0,
        )[None, :, :]  # [1, 8, 2560]
        # Pass dummy token ids [1, 8] (never embedded since input_embeddings is provided)
        hidden = self.lm_model(None, cache=cache, input_embeddings=seq_emb)  # [1, 8, 2560]
        last_hidden = hidden[0, -1, :].astype(mx.float32)  # [2560]
        turn_logits = last_hidden @ self.turn_head.T  # [8]
        mx.eval(turn_logits)
        return np.asarray(turn_logits.tolist(), dtype=np.float32)


@dataclass
class AtdChunkTick:
    chunk: int
    engine_chunk: int
    ctx_chunk: int
    end_ms: int
    state: str
    raw_token: str
    raw_short: str
    aggregated_token: str
    decoded_token: str
    decoded_short: str
    aggregator_rule: str | None
    state_machine_rule: str | None
    p_eot: float
    p_speak: float
    probs: tuple[float, ...]
    logits: tuple[float, ...]
    step_ms: float
    events: list[dict[str, Any]]
    reset_due: SessionReset | None = None

    def to_ws_payload(self) -> dict[str, Any]:
        return {
            "type": "tick",
            "k": self.chunk,
            "end_ms": self.end_ms,
            "raw": self.raw_short,
            "token": self.decoded_short,
            "rule": self.state_machine_rule,
            "p_eot": self.p_eot,
            "p_speak": self.p_speak,
            "ms": self.step_ms,
            "events": self.events,
            "agg": SHORT_NAME.get(self.aggregated_token, self.aggregated_token),
            "agg_rule": self.aggregator_rule,
        }


class MlxAtdSession:
    """Single-call streaming ATD session maintaining mel buffer, hybrid KV/GDN cache, and decode chain."""

    def __init__(
        self,
        model: MlxAtdModel,
        *,
        preroll_chunks: int = 4,
        initial_state: str = BG_SILENT,
        auto_reset: bool = True,
    ) -> None:
        self.model = model
        self.spec = model.spec
        self.preroll_chunks = int(preroll_chunks)
        self.initial_state = initial_state
        self.auto_reset = bool(auto_reset)
        self._eot_indices = [
            i for i, n in enumerate(self.spec.turn_names) if n in (EV_EAGER, EV_TURN_END)
        ]
        self._speak_indices = [
            i for i, n in enumerate(self.spec.turn_names) if n in VOICE_TOKENS
        ]
        self.reset()

    def reset(self) -> None:
        self.mel = StreamingLogMel(self.spec.calibration)
        self._cache = self.model.make_cache()
        self._prefix_emb = self.model._turn_to_emb[self.initial_state]
        self._engine_chunk = 0
        self._ctx_chunk = 0
        self._ctx_start_chunk = 0
        self._session_chunk = 0
        self._n_no_onset = 0
        self._preroll_fed = 0
        self._preroll_head_done = False
        self._preroll_tail_done = self.preroll_chunks == 0
        self.preroll_tokens: list[str] = []
        self._pending_pcm = np.zeros(0, dtype=np.float32)
        self.aggregator = TwoChunkAggregator(self.spec.turn_names, self.spec.agg_params)
        self.state_machine = TurnStateMachine(
            self.spec.k_confirm, self.spec.max_silent_chunks, self.spec.confirm_extra_chunks
        )
        self.reset_policy = SessionResetPolicy(
            hard_limit=self.spec.hard_reset_chunks,
            soft_limit=self.spec.soft_reset_chunks,
            quiet_chunks=self.spec.quiet_reset_chunks,
            initial_state=self.initial_state,
        )
        self.event_tracker = TurnEvents()

    def reset_context(self, prefix: str) -> None:
        self._cache = self.model.make_cache()
        self._prefix_emb = self.model._turn_to_emb[prefix]
        self._ctx_start_chunk = self._engine_chunk
        self._ctx_chunk = 0
        self.reset_policy.reset(initial_state=prefix)
        if not self.state_machine.turn:
            self.aggregator.reset()
            self.state_machine.reset()

    def _forward_one_chunk(
        self, pcm_new: np.ndarray, playing: bool
    ) -> tuple[str, tuple[float, ...], tuple[float, ...], float]:
        if pcm_new.size:
            self.mel.append(pcm_new)
        window = self.mel.history_window(
            self._engine_chunk,
            self.spec.enc_frames,
            start_frame=self._ctx_start_chunk * CHUNK_FRAMES,
        )
        if window is None:
            raise RuntimeError(
                f"engine chunk {self._engine_chunk}: insufficient mel frames ({self.mel.frames_final})"
            )
        t0 = time.perf_counter()
        logits_np = self.model.forward_chunk(window, self._prefix_emb, playing, self._cache)
        step_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        shifted = logits_np - float(np.max(logits_np))
        exps = np.exp(shifted)
        probs_np = exps / float(np.sum(exps))
        idx = int(np.argmax(logits_np))
        raw_tok = self.spec.turn_names[idx]
        probs = tuple(round(float(v), PROBS_DECIMALS) for v in probs_np.tolist())
        logits_tuple = tuple(float(v) for v in logits_np.tolist())

        self._prefix_emb = self.model._emb_turn_slot
        self._engine_chunk += 1
        self._ctx_chunk += 1
        return raw_tok, logits_tuple, probs, step_ms

    def _run_preroll_head(self) -> None:
        if self._preroll_head_done or self.preroll_chunks == 0:
            return
        fed = 0
        for j in range(self.preroll_chunks - 1):
            need = chunk_available_at_samples(j)
            raw, *_ = self._forward_one_chunk(np.zeros(need - fed, dtype=np.float32), False)
            self.preroll_tokens.append(raw)
            fed = need
        self._preroll_fed = fed
        self._preroll_head_done = True

    def _run_preroll_tail(self, caller_head_240: np.ndarray) -> None:
        if self._preroll_tail_done:
            return
        if not self._preroll_head_done:
            self._run_preroll_head()
        n_zeros = self.preroll_chunks * CHUNK_SAMPLES - self._preroll_fed
        samples = np.concatenate([np.zeros(n_zeros, dtype=np.float32), caller_head_240])
        raw, *_ = self._forward_one_chunk(samples, False)
        self.preroll_tokens.append(raw)
        self.reset_policy.ctx_chunks = self._ctx_chunk
        self._preroll_tail_done = True

    def step(self, pcm_new: np.ndarray, playing: bool = False) -> AtdChunkTick:
        needs_preroll = self.preroll_chunks > 0 and not self._preroll_tail_done
        arr = np.asarray(pcm_new, dtype=np.float32).reshape(-1)
        if needs_preroll:
            self._run_preroll_tail(arr[:CHUNK_OVERHANG_SAMPLES])
            arr = arr[CHUNK_OVERHANG_SAMPLES:]

        engine_chunk_before = self._engine_chunk
        ctx_chunk_before = self._ctx_chunk
        raw_tok, logits, probs, step_ms = self._forward_one_chunk(arr, playing)
        agg_tok, agg_rule = self.aggregator.step(raw_tok, probs)
        dec_tok, sm_rule = self.state_machine.step(agg_tok)

        self._n_no_onset = (
            0 if (dec_tok in VOICE_TOKENS or dec_tok == EV_TURN_END) else self._n_no_onset + 1
        )
        reset_due = self.reset_policy.check_after_chunk(
            raw_tok, not self.state_machine.turn, self._n_no_onset
        )

        k = self._session_chunk
        self._session_chunk += 1
        raw_short = SHORT_NAME.get(raw_tok, raw_tok)
        dec_short = SHORT_NAME.get(dec_tok, dec_tok)
        events = self.event_tracker.step(k, dec_short, sm_rule, playing)

        if reset_due is not None and self.auto_reset:
            self.reset_context(reset_due.prefix)
            events.append(self.event_tracker.context_reset(reset_due.reason, reset_due.ctx_chunks))

        p_eot = round(sum(probs[i] for i in self._eot_indices), 4)
        p_speak = round(sum(probs[i] for i in self._speak_indices), 4)

        return AtdChunkTick(
            chunk=k,
            engine_chunk=engine_chunk_before,
            ctx_chunk=ctx_chunk_before,
            end_ms=(k + 1) * CHUNK_MS,
            state=STATE_PLAYING if playing else STATE_IDLE,
            raw_token=raw_tok,
            raw_short=raw_short,
            aggregated_token=agg_tok,
            decoded_token=dec_tok,
            decoded_short=dec_short,
            aggregator_rule=agg_rule,
            state_machine_rule=sm_rule,
            p_eot=p_eot,
            p_speak=p_speak,
            probs=probs,
            logits=logits,
            step_ms=step_ms,
            events=events,
            reset_due=reset_due,
        )

    def feed_pcm(self, pcm_slice: np.ndarray, playing: bool = False) -> list[AtdChunkTick]:
        """Accept arbitrary-length 16 kHz float32 PCM slice and emit all newly ready 320 ms ticks."""
        arr = np.asarray(pcm_slice, dtype=np.float32).reshape(-1)
        if arr.size:
            self._pending_pcm = np.concatenate([self._pending_pcm, arr])
        ticks: list[AtdChunkTick] = []
        while True:
            needs_preroll = self.preroll_chunks > 0 and not self._preroll_tail_done
            needed = (
                CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES
                if needs_preroll
                else chunk_available_at_samples(self._engine_chunk) - self.mel.samples_seen
            )
            if self._pending_pcm.size < needed:
                break
            chunk_pcm = self._pending_pcm[:needed]
            self._pending_pcm = self._pending_pcm[needed:].copy()
            ticks.append(self.step(chunk_pcm, playing=playing))
        return ticks


def quantize_atd_checkpoint(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    lm_bits: int = 8,
    encoder_bits: int | None = None,
    group_size: int = 64,
) -> dict[str, Any]:
    """Convert official BF16 ATD checkpoint into a compact MLX quantized checkpoint.

    Strips the unused 252k-row embedding table (keeping only the 14 special token vectors in BF16)
    and quantizes LM backbone layers (and optionally audio encoder linear layers).
    """
    src = Path(src_dir).resolve()
    dst = Path(dst_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)

    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    spec = parse_turn_spec(config, src)
    raw_weights = _load_all_safetensors(src)

    # 1. Special token embeddings [14, 2560] in BF16
    emb_key = "model.language_model.embed_tokens.weight"
    sp_ids = spec.special_token_ids
    special_embs = raw_weights[emb_key][mx.array(sp_ids)].astype(mx.bfloat16)
    mx.eval(special_embs)

    # 2. Audio encoder
    enc = AtdAudioEncoder(config["audio_encoder_config"])
    enc_w: dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        if not k.startswith("audio_encoder."):
            continue
        clean = k[len("audio_encoder.") :]
        if clean.startswith("conv2d") and clean.endswith(".weight") and v.ndim == 4:
            v = v.transpose(0, 2, 3, 1)
        enc_w[clean] = v.astype(mx.bfloat16)
    enc.load_weights(list(enc_w.items()), strict=True)
    if encoder_bits:
        nn.quantize(
            enc,
            group_size=group_size,
            bits=int(encoder_bits),
            class_predicate=lambda _p, m: isinstance(m, nn.Linear) and m.weight.shape[-1] % group_size == 0,
        )
    mx.eval(enc.parameters())

    # 3. Language model backbone (Qwen3.5-4B, no 252k embed_tokens)
    lm_wrapper = _build_qwen3_5_backbone(config["text_config"])
    lm_raw = {
        k: v
        for k, v in raw_weights.items()
        if not k.startswith("audio_encoder.") and "embed_tokens." not in k and k != "lm_head.weight"
    }
    lm_sanitized = lm_wrapper.sanitize(lm_raw)
    lm_wrapper.language_model.model.embed_tokens = None
    lm_wrapper.load_weights(list(lm_sanitized.items()), strict=True)
    if lm_bits:
        nn.quantize(
            lm_wrapper,
            group_size=group_size,
            bits=int(lm_bits),
            class_predicate=lambda _p, m: isinstance(m, nn.Linear) and m.weight.shape[-1] % group_size == 0,
        )
    mx.eval(lm_wrapper.parameters())

    # 4. Save weights & metadata
    out_weights: dict[str, mx.array] = {"special_embeddings": special_embs}
    for k, v in tree_flatten(enc.parameters()):
        out_weights[f"audio_encoder.{k}"] = v
    for k, v in tree_flatten(lm_wrapper.parameters()):
        out_weights[k] = v

    out_sf = dst / "model.safetensors"
    mx.save_safetensors(str(out_sf), out_weights)

    new_cfg = dict(config)
    new_cfg["mlx_atd_quantization"] = {
        "lm_bits": lm_bits,
        "encoder_bits": encoder_bits,
        "group_size": group_size,
        "special_token_ids": sp_ids,
    }
    (dst / "config.json").write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")
    for extra in ("mel_calibration.json", "LICENSE", "NOTICE"):
        if (src / extra).is_file():
            shutil.copy2(src / extra, dst / extra)

    size_bytes = out_sf.stat().st_size
    return {
        "dstDir": str(dst),
        "lmBits": lm_bits,
        "encoderBits": encoder_bits,
        "groupSize": group_size,
        "sizeBytes": size_bytes,
        "tensorCount": len(out_weights),
    }
