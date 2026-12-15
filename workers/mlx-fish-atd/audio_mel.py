from __future__ import annotations

import array
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
from typing import Any
import wave

SAMPLE_RATE = 16000
N_FFT = 400
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 128
F_MIN = 0.0
F_MAX = 8000.0
CHUNK_FRAMES = 32
CHUNK_SAMPLES = CHUNK_FRAMES * HOP_LENGTH  # 5120 samples = 320 ms
CHUNK_OVERHANG_SAMPLES = WIN_LENGTH - HOP_LENGTH  # 240 samples = 15 ms


def frames_available(n_samples: int) -> int:
    if n_samples < WIN_LENGTH:
        return 0
    return (int(n_samples) - WIN_LENGTH) // HOP_LENGTH + 1


def samples_needed(n_frames: int) -> int:
    if n_frames <= 0:
        return 0
    return (int(n_frames) - 1) * HOP_LENGTH + WIN_LENGTH


def chunk_available_at_samples(chunk: int) -> int:
    return samples_needed(CHUNK_FRAMES * (int(chunk) + 1))


@dataclass(frozen=True)
class MelCalibration:
    sample_rate: int = SAMPLE_RATE
    n_fft: int = N_FFT
    win_length: int = WIN_LENGTH
    hop_length: int = HOP_LENGTH
    n_mels: int = N_MELS
    f_min: float = F_MIN
    f_max: float = F_MAX
    center: bool = False
    floor: float = -6.558402478694916
    norm_offset: float = 4.0
    norm_scale: float = 4.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MelCalibration":
        return cls(
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
            n_fft=int(data.get("n_fft", N_FFT)),
            win_length=int(data.get("win_length", WIN_LENGTH)),
            hop_length=int(data.get("hop_length", HOP_LENGTH)),
            n_mels=int(data.get("n_mels", N_MELS)),
            f_min=float(data.get("f_min", F_MIN)),
            f_max=float(data.get("f_max", F_MAX)),
            center=bool(data.get("center", False)),
            floor=float(data.get("floor", -6.558402478694916)),
            norm_offset=float(data.get("norm_offset", 4.0)),
            norm_scale=float(data.get("norm_scale", 4.0)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "MelCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_slaney_mel_fbanks(
    n_freqs: int = N_FFT // 2 + 1,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
    n_mels: int = N_MELS,
    sample_rate: int = SAMPLE_RATE,
) -> Any:
    import numpy as np  # type: ignore[import-not-found]

    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(freq: float) -> float:
        return min_log_mel + math.log(freq / min_log_hz) / logstep if freq >= min_log_hz else freq / f_sp

    all_freqs = np.linspace(0.0, sample_rate // 2, n_freqs, dtype=np.float64)
    m_pts = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2, dtype=np.float64)
    f_pts = f_sp * m_pts
    above = m_pts >= min_log_mel
    f_pts[above] = min_log_hz * np.exp(logstep * (m_pts[above] - min_log_mel))

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    return (fb * enorm[None, :]).astype(np.float32)


class StreamingLogMel:
    """Continuous 16 kHz center=False STFT -> 128-bin normalized log-mel with bounded frame history."""

    def __init__(self, calibration: MelCalibration = MelCalibration(), *, keep_frames: int = 400) -> None:
        import numpy as np  # type: ignore[import-not-found]

        self.calibration = calibration
        self._keep_frames = max(300, int(keep_frames))
        self._fb = build_slaney_mel_fbanks(
            n_freqs=calibration.n_fft // 2 + 1,
            f_min=calibration.f_min,
            f_max=calibration.f_max,
            n_mels=calibration.n_mels,
            sample_rate=calibration.sample_rate,
        )
        # Periodic Hann window matching torch.hann_window(400)
        self._window = (
            0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(calibration.win_length, dtype=np.float64) / calibration.win_length)
        ).astype(np.float32)
        self._pcm = np.zeros(0, dtype=np.float32)
        self._pcm_offset = 0
        self._frames_buf = np.zeros((calibration.n_mels, 0), dtype=np.float32)
        self._first_frame_idx = 0
        self._n_frames = 0
        self.samples_seen = 0

    @property
    def frames_final(self) -> int:
        return self._n_frames

    @property
    def chunks_final(self) -> int:
        return self._n_frames // CHUNK_FRAMES

    def append(self, pcm: Any) -> int:
        import numpy as np  # type: ignore[import-not-found]

        c = self.calibration
        samples = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return 0
        self._pcm = np.concatenate([self._pcm, samples])
        self.samples_seen += int(samples.size)
        n_avail = frames_available(self.samples_seen)
        new_count = n_avail - self._n_frames
        if new_count <= 0:
            return 0

        lo = self._n_frames * c.hop_length - self._pcm_offset
        hi = (n_avail - 1) * c.hop_length + c.win_length - self._pcm_offset
        window_pcm = self._pcm[lo:hi]
        idx = np.arange(c.win_length)[None, :] + c.hop_length * np.arange(new_count)[:, None]
        frames = window_pcm[idx] * self._window[None, :]
        spec = np.fft.rfft(frames, n=c.n_fft, axis=1)
        power = (spec.real**2 + spec.imag**2).astype(np.float32)
        mel = power @ self._fb  # [new_count, n_mels]
        log_spec = np.log10(np.maximum(mel, 1e-10)).T.astype(np.float32)  # [n_mels, new_count]

        self._frames_buf = np.concatenate([self._frames_buf, log_spec], axis=1)
        self._n_frames = n_avail

        # Trim old mel frames beyond keep_frames to keep memory O(1) over hour-long calls
        excess = self._frames_buf.shape[1] - self._keep_frames
        if excess > 0:
            self._frames_buf = self._frames_buf[:, excess:].copy()
            self._first_frame_idx += excess

        keep_from = n_avail * c.hop_length - self._pcm_offset
        if keep_from > 0:
            self._pcm = self._pcm[keep_from:].copy()
            self._pcm_offset += keep_from
        return new_count

    def normalize_log10(self, log_spec: Any) -> Any:
        import numpy as np  # type: ignore[import-not-found]

        c = self.calibration
        floored = np.maximum(log_spec, c.floor)
        return ((floored + c.norm_offset) / c.norm_scale).astype(np.float32)

    def history_window(self, chunk: int, frames: int = 300, start_frame: int = 0) -> Any | None:
        import numpy as np  # type: ignore[import-not-found]

        hi = (chunk + 1) * CHUNK_FRAMES
        if hi > self._n_frames:
            return None
        lo = hi - int(frames)
        first = max(lo, int(start_frame))
        rel_first = first - self._first_frame_idx
        rel_hi = hi - self._first_frame_idx
        if rel_first < 0 or rel_hi > self._frames_buf.shape[1]:
            raise ValueError(
                f"frames [{first}, {hi}) outside retained buffer [{self._first_frame_idx}, {self._n_frames})"
            )
        block = self.normalize_log10(self._frames_buf[:, rel_first:rel_hi])
        if first > lo:
            pad = np.zeros((self.calibration.n_mels, first - lo), dtype=np.float32)
            block = np.concatenate([pad, block], axis=1)
        return block


def resample_linear(pcm: Any, src_sr: int, dst_sr: int = SAMPLE_RATE) -> Any:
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
        return [
            float(seq[int(i * step)]) * (1.0 - (i * step - int(i * step)))
            + float(seq[min(len(seq) - 1, int(i * step) + 1)]) * (i * step - int(i * step))
            for i in range(dst_len)
        ]


def decode_audio_bytes_16k(raw_bytes: bytes) -> tuple[Any, float]:
    """Decode WAV or soundfile audio bytes to 16 kHz mono float32 PCM and duration in seconds."""
    src_sr = SAMPLE_RATE
    pcm: Any = None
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
    if src_sr != SAMPLE_RATE:
        pcm = resample_linear(pcm, src_sr, SAMPLE_RATE)
    return pcm, duration_sec
