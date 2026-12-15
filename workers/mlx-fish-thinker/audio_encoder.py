from __future__ import annotations

import numpy as np  # type: ignore[import-not-found]
import mlx.core as mx  # type: ignore[import-not-found]
import mlx.nn as nn  # type: ignore[import-not-found]

D = 1280
H = 20
HD = 64
L = 32
FFN = 5120
DS = 480
OUT = 2048
WINDOW = 255


def out_len(n_frames: int) -> int:
    leave = n_frames % 100
    if leave == 0:
        return (n_frames // 100) * 13
    f = (leave - 1) // 2 + 1
    return (((f - 1) // 2 + 1 - 1) // 2 + 1) + (n_frames // 100) * 13


def rope_tables(seq_len: int, base: float = 10000.0) -> tuple[mx.array, mx.array]:
    freqs = 1.0 / (base ** (np.arange(0, HD, 2)[: HD // 2].astype(np.float32) / HD))
    ang = np.outer(np.arange(seq_len), freqs)
    cos = mx.array(np.cos(ang).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32)
    sin = mx.array(np.sin(ang).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32)
    return cos, sin


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    xf = x.astype(mx.float32).reshape(x.shape[0], x.shape[1], HD // 2, 2)
    x0 = xf[..., 0]
    x1 = xf[..., 1]
    c = cos[:, None, :]
    s = sin[:, None, :]
    o0 = x0 * c - x1 * s
    o1 = x1 * c + x0 * s
    return mx.stack([o0, o1], axis=-1).reshape(x.shape).astype(x.dtype)


class EncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(D, D, bias=True)
        self.self_attn.k_proj = nn.Linear(D, D, bias=True)
        self.self_attn.v_proj = nn.Linear(D, D, bias=True)
        self.self_attn.out_proj = nn.Linear(D, D, bias=True)
        self.self_attn_layer_norm = nn.LayerNorm(D)
        self.final_layer_norm = nn.LayerNorm(D)
        self.fc1 = nn.Linear(D, FFN)
        self.fc2 = nn.Linear(FFN, D)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, mask: mx.array) -> mx.array:
        seq_len = x.shape[0]
        h = self.self_attn_layer_norm(x)
        attn = self.self_attn
        q = apply_rope(attn.q_proj(h).reshape(seq_len, H, HD), cos, sin)
        k = apply_rope(attn.k_proj(h).reshape(seq_len, H, HD), cos, sin)
        v = attn.v_proj(h).reshape(seq_len, H, HD)
        o = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None],
            k.transpose(1, 0, 2)[None],
            v.transpose(1, 0, 2)[None],
            scale=HD**-0.5,
            mask=mask,
        )
        o = o[0].transpose(1, 0, 2).reshape(seq_len, D)
        x = x + attn.out_proj(o)
        h = self.final_layer_norm(x)
        return x + self.fc2(nn.gelu(self.fc1(h)))


class AudioEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv2d1 = nn.Conv2d(1, DS, 3, 2, 1)
        self.conv2d2 = nn.Conv2d(DS, DS, 3, 2, 1)
        self.conv2d3 = nn.Conv2d(DS, DS, 3, 2, 1)
        self.conv_out = nn.Linear(DS * 16, D, bias=False)
        self.layers = [EncoderLayer() for _ in range(L)]
        self.ln_post = nn.LayerNorm(D)
        self.proj1 = nn.Linear(D, D)
        self.proj2 = nn.Linear(D, OUT)

    def cnn(self, blk: mx.array) -> mx.array:
        x = nn.gelu(self.conv2d1(blk))
        x = nn.gelu(self.conv2d2(x))
        x = nn.gelu(self.conv2d3(x))
        batch, freq, frames, ch = x.shape
        x = x.transpose(0, 2, 3, 1).reshape(batch, frames, ch * freq)
        return self.conv_out(x)

    def __call__(self, mel: mx.array) -> mx.array:
        frames = int(mel.shape[1])
        nblk = max(1, (frames + 99) // 100)
        blocks = []
        lens = []
        pad_w = min(100, frames)
        for b in range(nblk):
            seg = mel[:, b * 100 : (b + 1) * 100]
            n = int(seg.shape[1])
            lens.append(n)
            if n < pad_w:
                seg = mx.pad(seg, [(0, 0), (0, pad_w - n)])
            blocks.append(seg)
        x = mx.stack(blocks)[..., None].astype(self.conv2d1.weight.dtype)
        e = self.cnn(x)
        parts = [e[i, : out_len(n)] for i, n in enumerate(lens)]
        h = mx.concatenate(parts, axis=0)
        seq_len = int(h.shape[0])
        cos, sin = rope_tables(seq_len)
        idx = mx.arange(seq_len)
        mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= idx[:, None] - WINDOW)
        for layer in self.layers:
            h = layer(h, cos, sin, mask)
        h = self.ln_post(h)
        return self.proj2(nn.gelu(self.proj1(h)))


def load_encoder(path: str) -> AudioEncoder:
    enc = AudioEncoder()
    weights = mx.load(path)
    mapped = {}
    for k, v in weights.items():
        clean = k.replace("audio_encoder.", "", 1)
        if clean.startswith("conv2d") and clean.endswith("weight"):
            v = v.transpose(0, 2, 3, 1)
        mapped[clean] = v.astype(mx.bfloat16)
    enc.load_weights(list(mapped.items()), strict=True)
    mx.eval(enc.parameters())
    return enc
