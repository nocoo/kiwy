from __future__ import annotations

import io
import math
import wave
from typing import Any

SR = 16000
N_FFT = 400
HOP = 160
N_MELS = 128
FMIN = 0.0
FMAX = 8000.0
FLOOR = -6.558402478694916
OFFSET = 4.0
SCALE = 4.0

_CACHED_FB: Any = None
_CACHED_WIN: Any = None


def slaney_fb(
    n_freqs: int = N_FFT // 2 + 1,
    f_min: float = FMIN,
    f_max: float = FMAX,
    n_mels: int = N_MELS,
    sr: int = SR,
) -> Any:
    import numpy as np  # type: ignore[import-not-found]

    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz2mel(f: float) -> float:
        return min_log_mel + math.log(f / min_log_hz) / logstep if f >= min_log_hz else f / f_sp

    all_freqs = np.linspace(0, sr // 2, n_freqs)
    m_pts = np.linspace(hz2mel(f_min), hz2mel(f_max), n_mels + 2)
    f_pts = f_sp * m_pts
    above = m_pts >= min_log_mel
    f_pts[above] = min_log_hz * np.exp(logstep * (m_pts[above] - min_log_mel))
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    return (fb * enorm[None, :]).astype(np.float32)


def _get_frontend() -> tuple[Any, Any]:
    global _CACHED_FB, _CACHED_WIN
    if _CACHED_FB is None or _CACHED_WIN is None:
        import numpy as np  # type: ignore[import-not-found]

        _CACHED_FB = slaney_fb()
        _CACHED_WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)
    return _CACHED_FB, _CACHED_WIN


def resample_linear(pcm: Any, src_sr: int, dst_sr: int = SR) -> Any:
    if src_sr == dst_sr:
        return pcm
    try:
        import numpy as np  # type: ignore[import-not-found]

        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr
        dst_len = max(1, int(round(arr.size * (dst_sr / float(src_sr)))))
        src_x = np.linspace(0.0, float(arr.size - 1), num=arr.size, dtype=np.float64)
        dst_x = np.linspace(0.0, float(arr.size - 1), num=dst_len, dtype=np.float64)
        return np.interp(dst_x, src_x, arr).astype(np.float32)
    except ImportError:
        seq = list(pcm)
        if not seq:
            return []
        dst_len = max(1, int(round(len(seq) * (dst_sr / float(src_sr)))))
        if dst_len == 1 or len(seq) == 1:
            return [float(seq[0])] * dst_len
        step = (len(seq) - 1) / float(dst_len - 1)
        out: list[float] = []
        for i in range(dst_len):
            pos = i * step
            lo = int(pos)
            hi = min(len(seq) - 1, lo + 1)
            frac = pos - lo
            out.append(float(seq[lo]) * (1.0 - frac) + float(seq[hi]) * frac)
        return out


def decode_audio_bytes(raw_bytes: bytes) -> tuple[Any, float]:
    """Decode WAV or soundfile-readable audio bytes to 16 kHz mono float32 PCM and duration in seconds."""
    import array

    pcm: Any = None
    src_sr = SR
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            src_sr = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
            try:
                import numpy as np  # type: ignore[import-not-found]

                if sampwidth == 2:
                    arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
                elif sampwidth == 4:
                    arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
                elif sampwidth == 1:
                    arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                else:
                    raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
                if channels > 1:
                    arr = arr.reshape(-1, channels).mean(axis=1)
                pcm = arr
            except ImportError:
                if sampwidth != 2:
                    raise ValueError(f"Unsupported WAV sample width without numpy: {sampwidth}")
                ints = array.array("h")
                ints.frombytes(frames)
                if channels > 1:
                    pcm = [
                        sum(ints[i : i + channels]) / (channels * 32768.0)
                        for i in range(0, len(ints), channels)
                    ]
                else:
                    pcm = [v / 32768.0 for v in ints]
    except Exception:
        import numpy as np  # type: ignore[import-not-found]
        import soundfile as sf  # type: ignore[import-not-found]

        arr, src_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if getattr(arr, "ndim", 1) > 1:
            arr = arr.mean(axis=1)
        pcm = np.asarray(arr, dtype=np.float32)

    if src_sr <= 0:
        raise ValueError("Invalid audio sample rate")
    n_samples = int(pcm.size) if hasattr(pcm, "size") else len(pcm)
    duration_sec = float(n_samples) / float(src_sr)
    if src_sr != SR:
        pcm = resample_linear(pcm, src_sr, SR)
    return pcm, duration_sec


def log_mel(pcm: Any) -> Any:
    """Convert 16 kHz mono float32 PCM in [-1, 1] into non-centered normalized log-mel [128, frames]."""
    import numpy as np  # type: ignore[import-not-found]

    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if x.size < N_FFT:
        x = np.pad(x, (0, N_FFT - x.size))
    n = (x.size - N_FFT) // HOP + 1
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    fb, win = _get_frontend()
    frames = x[idx] * win[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    mel = power @ fb
    ls = np.log10(np.maximum(mel, 1e-10))
    ls = np.maximum(ls, FLOOR)
    return ((ls + OFFSET) / SCALE).T.astype(np.float32)
