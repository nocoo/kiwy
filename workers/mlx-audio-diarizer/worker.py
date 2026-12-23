from __future__ import annotations

import argparse
from array import array
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import gc
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Sequence

_WORKER_DIR = str(Path(__file__).resolve().parent)
if _WORKER_DIR not in sys.path:
    sys.path.insert(0, _WORKER_DIR)

from voice_verifier import (  # noqa: E402
    EmbedFn,
    VoiceVerifier,
    load_ecapa_embed_fn,
)

DEFAULT_PRESET = "very_low"
DEFAULT_SOFT_RECYCLE_FRAMES = 240_000  # 40 minutes at 10ms hop (prefer rotating on silence)
DEFAULT_RECYCLE_FRAMES = 300_000  # 50 minutes hard upper bound at 10ms hop
SILENCE_ROTATE_MIN_FRAMES = 40  # 400ms consecutive quiet frames (<480ms feed step) for silence-aware rotation
SILENCE_PCM_RMS_MAX = 0.008
DEFAULT_HOP_SAMPLES = 160  # 10ms at 16 kHz
RING_BUFFER_MAX_SAMPLES = 16_000 * 60  # 60s logical PCM retention window per scored frame
INTERNAL_FEED_CHUNK_SAMPLES = 7_680  # 480ms internal feed step for packet-size invariance
RING_BUFFER_PHYSICAL_SAMPLES = RING_BUFFER_MAX_SAMPLES + INTERNAL_FEED_CHUNK_SAMPLES + 32_000
ACTIVE_THRESHOLD = 0.5
CLEAN_SOLO_THRESHOLD = 0.7
CLEAN_OTHER_MAX = 0.2


def _as_float_list(pcm: Any) -> list[float]:
    if isinstance(pcm, list):
        return pcm
    if hasattr(pcm, "tolist"):
        return [float(x) for x in pcm.tolist()]
    return [float(x) for x in pcm]


@dataclass(frozen=True)
class Batch:
    seq: int
    lo: int
    hi: int
    activity: tuple[tuple[int, int, str], ...]
    assignments: tuple[tuple[str, str | None], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "batch",
            "seq": self.seq,
            "lo": self.lo,
            "hi": self.hi,
            "activity": [[a_lo, a_hi, run] for a_lo, a_hi, run in self.activity],
            "assignments": [[run, voice] for run, voice in self.assignments],
        }


def decode_pcm_binary_frame(payload: bytes) -> tuple[int, list[float]] | None:
    """Decode [uint64 LE startSample][Int16LE PCM] frame into (start_sample, float samples in [-1, 1])."""
    if len(payload) < 10:
        return None
    (start_sample,) = struct.unpack_from("<Q", payload, 0)
    pcm_bytes = payload[8:]
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return None
    samples_i16 = array("h")
    samples_i16.frombytes(pcm_bytes[:usable])
    if sys.byteorder != "little":
        samples_i16.byteswap()
    pcm_f32 = [s / 32768.0 for s in samples_i16]
    return int(start_sample), pcm_f32


def clear_mlx_cache() -> None:
    gc.collect()
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


def current_vram_mb(loaded: bool) -> float:
    if not loaded:
        return 0.0
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        if hasattr(mx, "get_active_memory"):
            mb = float(mx.get_active_memory()) / (1024.0 * 1024.0)
            if mb > 0:
                return round(mb, 1)
    except Exception:
        pass
    return 150.0


class _PcmRingBuffer:
    """Bounded absolute-sample-indexed mono float32 ring for clean ECAPA excerpt slicing."""

    def __init__(self, max_samples: int = RING_BUFFER_PHYSICAL_SAMPLES) -> None:
        self._max_samples = max(16_000, int(max_samples))
        self._start_sample = 0
        self._samples: list[float] = []

    @property
    def start_sample(self) -> int:
        return self._start_sample

    @property
    def end_sample(self) -> int:
        return self._start_sample + len(self._samples)

    def clear(self, next_start: int = 0) -> None:
        self._start_sample = max(0, int(next_start))
        self._samples.clear()

    def append(self, start_sample: int, pcm: Sequence[float]) -> None:
        if len(pcm) == 0:
            return
        pcm_list = _as_float_list(pcm)
        if not self._samples or start_sample != self.end_sample:
            self._start_sample = start_sample
            self._samples = list(pcm_list)
        else:
            self._samples.extend(pcm_list)
        overflow = len(self._samples) - self._max_samples
        if overflow > 0:
            del self._samples[:overflow]
            self._start_sample += overflow

    def slice_range(self, lo: int, hi: int) -> list[float]:
        if hi <= lo or not self._samples:
            return []
        s0 = max(lo, self._start_sample)
        s1 = min(hi, self.end_sample)
        if s1 <= s0:
            return []
        return self._samples[s0 - self._start_sample : s1 - self._start_sample]

    def slice_spans(
        self,
        spans: Sequence[tuple[int, int]],
        max_samples: int,
        *,
        min_sample: int = 0,
        max_sample: int | None = None,
    ) -> list[float]:
        if not spans or max_samples <= 0 or not self._samples:
            return []
        chunks: list[list[float]] = []
        remaining = max_samples
        # Prefer the most recent clean spans inside the exact [min_sample, max_sample] logical window
        for lo, hi in reversed(spans):
            if remaining <= 0:
                break
            eff_lo = max(lo, min_sample)
            eff_hi = min(hi, max_sample) if max_sample is not None else hi
            if eff_hi <= eff_lo:
                continue
            seg = self.slice_range(eff_lo, eff_hi)
            if not seg:
                continue
            if len(seg) > remaining:
                seg = seg[-remaining:]
            chunks.append(seg)
            remaining -= len(seg)
        if not chunks:
            return []
        chunks.reverse()
        out: list[float] = []
        for c in chunks:
            out.extend(c)
        return out


@dataclass
class _NemotronSession:
    state: Any
    sample_rate: int
    hop_samples: int
    epoch: int = 0
    batch_seq: int = 0
    base_sample: int | None = None
    expected_next_sample: int | None = None
    frames_emitted: int = 0
    last_emitted_hi: int = 0
    seen_local_speakers: set[int] = field(default_factory=set)
    subrun_by_slot: dict[int, int] = field(default_factory=dict)
    consecutive_silent_frames: int = 0
    pcm_ring: _PcmRingBuffer = field(default_factory=_PcmRingBuffer)
    clean_spans_by_run: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    clean_samples_by_run: dict[str, int] = field(default_factory=dict)
    next_verify_milestone_by_run: dict[str, int | None] = field(default_factory=dict)
    last_emitted_assignment: dict[str, str | None] = field(default_factory=dict)


def _to_probs_2d(raw_probs: Any) -> list[list[float]]:
    if raw_probs is None:
        return []
    if hasattr(raw_probs, "tolist"):
        rows = raw_probs.tolist()
    else:
        rows = list(raw_probs)
    if not rows:
        return []
    return [[float(v) for v in row] for row in rows]


class NemotronStreamingBackend:
    """Real MLX Nemotron-3-Diarization-8bit streaming & batch backend emitting sample-indexed Batches."""

    def __init__(
        self,
        weight_dir: str,
        model_id: str,
        *,
        preset: str = DEFAULT_PRESET,
        recycle_frames: int = DEFAULT_RECYCLE_FRAMES,
        soft_recycle_frames: int | None = None,
        ecapa_weight_dir: str | None = None,
        loader_fn: Any = None,
        embed_fn: EmbedFn | None = None,
        embed_loader_fn: Callable[[str | None], EmbedFn | None] | None = None,
    ) -> None:
        self.weight_dir = weight_dir
        self.model_id = model_id
        self.preset = preset
        self.recycle_frames = max(1, int(recycle_frames))
        if soft_recycle_frames is not None:
            self.soft_recycle_frames = max(1, min(self.recycle_frames, int(soft_recycle_frames)))
        elif self.recycle_frames == DEFAULT_RECYCLE_FRAMES:
            self.soft_recycle_frames = DEFAULT_SOFT_RECYCLE_FRAMES
        else:
            self.soft_recycle_frames = self.recycle_frames
        self.ecapa_weight_dir = ecapa_weight_dir
        self._loader_fn = loader_fn
        self._explicit_embed_fn = embed_fn
        self._embed_loader_fn = embed_loader_fn or load_ecapa_embed_fn
        self._model: Any = None
        self._loaded_embed_fn: EmbedFn | None = None
        self._embed_attempted = False

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def get_embed_fn(self) -> EmbedFn | None:
        if self._explicit_embed_fn is not None:
            return self._explicit_embed_fn
        if not self._embed_attempted:
            self._embed_attempted = True
            self._loaded_embed_fn = self._embed_loader_fn(self.ecapa_weight_dir)
        return self._loaded_embed_fn

    def ensure_loaded(self, weight_dir: str | None = None) -> Any:
        target = (weight_dir or self.weight_dir).strip()
        if self._model is not None:
            return self._model
        if self._loader_fn is not None:
            self._model = self._loader_fn(target)
            return self._model

        from mlx_audio.vad import load as load_vad  # type: ignore[import-not-found]

        try:
            model = load_vad(target, strict=True, local_files_only=True)
        except TypeError:
            model = load_vad(target, strict=True)

        if hasattr(model, "set_streaming_config"):
            model.set_streaming_config(self.preset)
        else:
            model.config.modules_config.chunk_len = 6
            model.config.modules_config.chunk_right_context = 2
            model.config.modules_config.fifo_len = 264
            model.config.modules_config.spkcache_len = 264
            model.config.modules_config.spkcache_update_period = 222

        self._model = model
        return self._model

    def _hop_samples_for_model(self, model: Any) -> int:
        cfg = getattr(model, "config", None)
        proc = getattr(cfg, "processor_config", None) or getattr(model, "_processor_config", None)
        hop_length = int(getattr(proc, "hop_length", DEFAULT_HOP_SAMPLES))
        out_factor = int(getattr(cfg, "output_subsampling_factor", 1))
        return max(1, hop_length * max(1, out_factor))

    def create_session(
        self, sample_rate: int = 16000, weight_dir: str | None = None
    ) -> _NemotronSession:
        model = self.ensure_loaded(weight_dir)
        state = model.init_streaming_state()
        return _NemotronSession(
            state=state,
            sample_rate=sample_rate,
            hop_samples=self._hop_samples_for_model(model),
        )

    def _probs_to_batch(
        self,
        session: _NemotronSession,
        probs_2d: list[list[float]],
        verifier: VoiceVerifier,
        sent_hi: int,
        *,
        allow_mid_rotate: bool = False,
    ) -> tuple[Batch | None, int | None]:
        delta_frames = len(probs_2d)
        if delta_frames == 0 or session.base_sample is None:
            return None, None

        hop = session.hop_samples
        batch_lo = session.base_sample + session.frames_emitted * hop
        raw_hi = batch_lo + delta_frames * hop
        batch_hi = min(raw_hi, sent_hi) if sent_hi > batch_lo else batch_lo

        if batch_hi <= batch_lo:
            session.frames_emitted += delta_frames
            return None, None

        n_spk = len(probs_2d[0])
        active_runs_open: dict[int, int] = {}
        activity_list: list[tuple[int, int, str]] = []
        active_run_ids: set[str] = set()
        updated_assignments: dict[str, str | None] = {}
        min_req = verifier.min_excerpt_samples
        max_req = verifier.max_excerpt_samples
        emitted_hi = batch_lo
        rotate_at_sample: int | None = None

        def _run_id(spk: int) -> str:
            sub = session.subrun_by_slot.get(spk, 0)
            if sub <= 0:
                return f"e{session.epoch}:s{spk}"
            return f"e{session.epoch}:s{spk}#v{sub}"

        def _flush_active(spk: int, end_sample: int) -> None:
            start_s = active_runs_open.pop(spk, None)
            if start_s is None:
                return
            a_lo = max(batch_lo, start_s)
            a_hi = min(batch_hi, end_sample)
            if a_hi > a_lo:
                rid = _run_id(spk)
                activity_list.append((a_lo, a_hi, rid))
                active_run_ids.add(rid)
                session.seen_local_speakers.add(spk)

        for t, row in enumerate(probs_2d):
            frame_lo = batch_lo + t * hop
            frame_hi = min(batch_hi, frame_lo + hop)
            if frame_hi <= frame_lo:
                continue
            session.frames_emitted += 1
            emitted_hi = frame_hi

            active_spks: list[int] = []
            for spk in range(n_spk):
                if row[spk] >= ACTIVE_THRESHOLD:
                    active_spks.append(spk)
                    if spk not in active_runs_open:
                        active_runs_open[spk] = frame_lo
                elif spk in active_runs_open:
                    _flush_active(spk, frame_lo)

            if len(active_spks) == 0:
                frame_pcm = session.pcm_ring.slice_range(frame_lo, frame_hi)
                if frame_pcm:
                    rms = (sum(v * v for v in frame_pcm) / len(frame_pcm)) ** 0.5
                    if rms <= SILENCE_PCM_RMS_MAX:
                        session.consecutive_silent_frames += 1
                    else:
                        session.consecutive_silent_frames = 0
                else:
                    session.consecutive_silent_frames += 1
            else:
                session.consecutive_silent_frames = 0

            if len(active_spks) >= 2:
                revoked = verifier.record_simultaneous(_run_id(s) for s in active_spks)
                for rid in revoked:
                    updated_assignments[rid] = None
                    # Discard revoked pre-conflict evidence and require a full fresh excerpt before re-evaluation
                    session.clean_spans_by_run.pop(rid, None)
                    session.clean_samples_by_run.pop(rid, None)
                    session.next_verify_milestone_by_run[rid] = min_req

            # Evaluate clean solo spans & ECAPA milestones chronologically for packet-size invariance
            for spk in range(n_spk):
                other_max = max((row[o] for o in range(n_spk) if o != spk), default=0.0)
                if not (row[spk] > CLEAN_SOLO_THRESHOLD and other_max < CLEAN_OTHER_MAX):
                    continue
                rid = _run_id(spk)
                spans = session.clean_spans_by_run.setdefault(rid, [])
                if spans and spans[-1][1] == frame_lo:
                    spans[-1] = (spans[-1][0], frame_hi)
                else:
                    spans.append((frame_lo, frame_hi))
                    if len(spans) > 256:
                        del spans[: len(spans) - 256]
                total_clean = session.clean_samples_by_run.get(rid, 0) + (frame_hi - frame_lo)
                session.clean_samples_by_run[rid] = total_clean

                target = session.next_verify_milestone_by_run.get(rid, min_req)
                if target is not None and total_clean >= target:
                    # Enforce exact logical 60s retention window relative to this scored frame_hi
                    logical_min = max(0, frame_hi - RING_BUFFER_MAX_SAMPLES)
                    excerpt = session.pcm_ring.slice_spans(
                        spans,
                        max_req,
                        min_sample=logical_min,
                        max_sample=frame_hi,
                    )
                    if len(excerpt) >= min_req:
                        voice = verifier.observe_clean_excerpt(rid, excerpt, session.sample_rate)
                        if session.last_emitted_assignment.get(rid) != voice:
                            updated_assignments[rid] = voice
                        if verifier.should_split_slot(rid):
                            # Slot switched speakers mid-epoch: close old run cleanly and open a fresh sub-run
                            if spk in active_runs_open:
                                _flush_active(spk, frame_hi)
                            session.subrun_by_slot[spk] = session.subrun_by_slot.get(spk, 0) + 1
                            new_rid = _run_id(spk)
                            session.clean_spans_by_run.pop(rid, None)
                            session.clean_samples_by_run.pop(rid, None)
                            session.next_verify_milestone_by_run[rid] = None
                            # Immediately verify the triggering clean excerpt under the new sub-run
                            new_voice = verifier.observe_clean_excerpt(
                                new_rid, excerpt, session.sample_rate
                            )
                            updated_assignments[new_rid] = new_voice
                            session.clean_spans_by_run[new_rid] = [(frame_lo, frame_hi)]
                            session.clean_samples_by_run[new_rid] = len(excerpt)
                            session.next_verify_milestone_by_run[new_rid] = (
                                verifier.next_milestone_after(
                                    new_rid, len(excerpt), new_voice is not None
                                )
                            )
                            if spk in active_spks:
                                active_runs_open[spk] = frame_hi
                        else:
                            session.next_verify_milestone_by_run[rid] = (
                                verifier.next_milestone_after(rid, total_clean, voice is not None)
                            )

            if allow_mid_rotate:
                silence_hit = (
                    self.soft_recycle_frames < self.recycle_frames
                    and session.frames_emitted >= self.soft_recycle_frames
                    and session.consecutive_silent_frames >= SILENCE_ROTATE_MIN_FRAMES
                )
                hard_hit = (
                    session.frames_emitted >= self.recycle_frames
                    or len(session.seen_local_speakers) >= 8
                )
                if silence_hit or hard_hit:
                    rotate_at_sample = frame_hi
                    break

        if emitted_hi <= batch_lo:
            return None, rotate_at_sample

        session.last_emitted_hi = max(session.last_emitted_hi, emitted_hi)

        for spk in list(active_runs_open.keys()):
            _flush_active(spk, emitted_hi)

        for rid in active_run_ids:
            voice = verifier.assignment_for(rid)
            if rid not in updated_assignments:
                updated_assignments[rid] = voice

        for rid, voice in updated_assignments.items():
            session.last_emitted_assignment[rid] = voice

        activity_list.sort(key=lambda item: (item[0], item[1], item[2]))
        assignments_tuple = tuple(sorted(updated_assignments.items(), key=lambda pair: pair[0]))

        session.batch_seq += 1
        return (
            Batch(
                seq=session.batch_seq,
                lo=batch_lo,
                hi=emitted_hi,
                activity=tuple(activity_list),
                assignments=assignments_tuple,
            ),
            rotate_at_sample,
        )

    def _reset_epoch_state(self, session: _NemotronSession, next_base_sample: int) -> None:
        session.epoch += 1
        session.state = self._model.init_streaming_state()
        session.frames_emitted = 0
        session.seen_local_speakers.clear()
        session.subrun_by_slot.clear()
        session.consecutive_silent_frames = 0
        session.clean_spans_by_run.clear()
        session.clean_samples_by_run.clear()
        session.next_verify_milestone_by_run.clear()
        session.base_sample = next_base_sample
        session.last_emitted_hi = next_base_sample
        session.expected_next_sample = next_base_sample

    def _drain_and_rotate(
        self,
        session: _NemotronSession,
        verifier: VoiceVerifier,
        *,
        next_base_sample: int | None,
        preserve_tail_remainder: bool,
    ) -> list[Batch]:
        out_batches: list[Batch] = []
        if session.base_sample is not None and not getattr(session.state, "finished", False):
            sent_hi = session.expected_next_sample or session.last_emitted_hi
            out_final, session.state = self._model.feed(
                [],
                session.state,
                sample_rate=session.sample_rate,
                final=True,
                threshold=ACTIVE_THRESHOLD,
                min_duration=0.0,
                merge_gap=0.0,
            )
            probs = _to_probs_2d(getattr(out_final, "speaker_probs", None))
            batch, _ = self._probs_to_batch(session, probs, verifier, sent_hi)
            if batch is not None:
                out_batches.append(batch)

        prev_sent_hi = session.expected_next_sample or session.last_emitted_hi
        drain_hi = session.last_emitted_hi
        remainder: list[float] = []
        if preserve_tail_remainder and prev_sent_hi > drain_hi:
            remainder = session.pcm_ring.slice_range(drain_hi, prev_sent_hi)

        session.epoch += 1
        session.state = self._model.init_streaming_state()
        session.frames_emitted = 0
        session.seen_local_speakers.clear()
        session.subrun_by_slot.clear()
        session.consecutive_silent_frames = 0
        session.clean_spans_by_run.clear()
        session.clean_samples_by_run.clear()
        session.next_verify_milestone_by_run.clear()

        if next_base_sample is not None:
            session.base_sample = next_base_sample
            session.last_emitted_hi = next_base_sample
            session.expected_next_sample = next_base_sample
            session.pcm_ring.clear(next_base_sample)
        elif preserve_tail_remainder and remainder:
            session.base_sample = drain_hi
            session.last_emitted_hi = drain_hi
            # Re-seed the <10ms sub-hop tail so next_batch.lo == prev_batch.hi with zero dropped samples
            out_rem, session.state = self._model.feed(
                remainder,
                session.state,
                sample_rate=session.sample_rate,
                final=False,
                threshold=ACTIVE_THRESHOLD,
                min_duration=0.0,
                merge_gap=0.0,
            )
            rem_probs = _to_probs_2d(getattr(out_rem, "speaker_probs", None))
            rem_batch, _ = self._probs_to_batch(session, rem_probs, verifier, prev_sent_hi)
            if rem_batch is not None:
                out_batches.append(rem_batch)
        else:
            # Flush or empty remainder: restart cleanly at sent_hi so discarded sub-hop tail stays
            # uncovered and subsequent contiguous PCM is never backdated.
            restart_at = max(drain_hi, prev_sent_hi)
            session.base_sample = restart_at
            session.last_emitted_hi = restart_at
            session.expected_next_sample = restart_at

        return out_batches

    def feed_pcm(
        self,
        session: _NemotronSession,
        pcm_samples: Sequence[float],
        start_sample: int,
        verifier: VoiceVerifier,
    ) -> list[Batch]:
        if len(pcm_samples) == 0:
            return []

        pcm_list = _as_float_list(pcm_samples)
        start_sample = max(0, int(start_sample))
        out_batches: list[Batch] = []

        if session.expected_next_sample is not None:
            if start_sample > session.expected_next_sample:
                # Real pause/discontinuity gap: drain lookahead truthfully and leave the gap uncovered
                out_batches.extend(
                    self._drain_and_rotate(
                        session,
                        verifier,
                        next_base_sample=start_sample,
                        preserve_tail_remainder=False,
                    )
                )
            elif start_sample < session.expected_next_sample:
                overlap = session.expected_next_sample - start_sample
                if overlap >= len(pcm_list):
                    return []
                pcm_list = pcm_list[overlap:]
                start_sample = session.expected_next_sample

        if session.base_sample is None:
            session.base_sample = start_sample
            session.last_emitted_hi = start_sample

        hop = session.hop_samples
        pending_segments: list[tuple[int, list[float]]] = [(start_sample, pcm_list)]
        while pending_segments:
            seg_start, seg_pcm = pending_segments.pop(0)
            cursor = 0
            total_len = len(seg_pcm)
            while cursor < total_len:
                frames_now = int(getattr(session.state, "frames_processed", session.frames_emitted))
                remaining_frames = max(1, self.recycle_frames - frames_now)
                base_now = (
                    session.base_sample if session.base_sample is not None else seg_start + cursor
                )
                expected_now = (
                    session.expected_next_sample
                    if session.expected_next_sample is not None
                    else seg_start + cursor
                )
                buffered = max(0, expected_now - (base_now + session.frames_emitted * hop))
                until_rotate = max(hop, remaining_frames * hop - buffered)
                step = min(total_len - cursor, INTERNAL_FEED_CHUNK_SAMPLES, until_rotate)

                sub = seg_pcm[cursor : cursor + step]
                sub_start = seg_start + cursor
                sub_hi = sub_start + len(sub)
                session.expected_next_sample = sub_hi
                if session.pcm_ring.end_sample <= sub_start:
                    session.pcm_ring.append(sub_start, sub)
                elif sub_hi > session.pcm_ring.end_sample:
                    offset = session.pcm_ring.end_sample - sub_start
                    session.pcm_ring.append(session.pcm_ring.end_sample, sub[offset:])

                out, session.state = self._model.feed(
                    sub,
                    session.state,
                    sample_rate=session.sample_rate,
                    final=False,
                    threshold=ACTIVE_THRESHOLD,
                    min_duration=0.0,
                    merge_gap=0.0,
                )
                probs = _to_probs_2d(getattr(out, "speaker_probs", None))
                batch, rotate_at_sample = self._probs_to_batch(
                    session, probs, verifier, sub_hi, allow_mid_rotate=True
                )
                if batch is not None:
                    out_batches.append(batch)

                cursor += step
                if rotate_at_sample is not None:
                    re_feed = (
                        session.pcm_ring.slice_range(rotate_at_sample, sub_hi)
                        if sub_hi > rotate_at_sample
                        else []
                    )
                    self._reset_epoch_state(session, rotate_at_sample)
                    tail_seg = seg_pcm[cursor:]
                    if tail_seg:
                        pending_segments.insert(0, (sub_hi, tail_seg))
                    if re_feed:
                        pending_segments.insert(0, (rotate_at_sample, re_feed))
                    break

        return out_batches

    def flush(self, session: _NemotronSession, verifier: VoiceVerifier) -> list[Batch]:
        if session.base_sample is None or getattr(session.state, "finished", False):
            return []
        return self._drain_and_rotate(
            session,
            verifier,
            next_base_sample=None,
            preserve_tail_remainder=False,
        )

    def unload(self) -> None:
        self._model = None
        self._loaded_embed_fn = None
        self._embed_attempted = False
        clear_mlx_cache()


@dataclass
class MlxAudioDiarizerState:
    weight_dir: str
    model_id: str
    preset: str = DEFAULT_PRESET
    ecapa_weight_dir: str | None = None
    backend: Any = None
    active_sessions: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.backend is None:
            self.backend = NemotronStreamingBackend(
                weight_dir=self.weight_dir,
                model_id=self.model_id,
                preset=self.preset,
                ecapa_weight_dir=self.ecapa_weight_dir,
            )

    def create_verifier(self, prefix: str) -> VoiceVerifier:
        get_embed = getattr(self.backend, "get_embed_fn", None)
        embed_fn = get_embed() if callable(get_embed) else None
        return VoiceVerifier(prefix=prefix, embed_fn=embed_fn)

    def unload(self) -> None:
        self.backend.unload()

    def health_payload(self) -> dict[str, Any]:
        loaded = bool(getattr(self.backend, "loaded", False))
        return {
            "status": "ok",
            "driver": "mlx-audio-diarizer",
            "loadedModels": [self.model_id] if loaded else [],
            "vramMb": current_vram_mb(loaded),
            "activeSessions": len(self.active_sessions),
        }


def _default_load_audio_16k(audio_path: str) -> tuple[list[float], int]:
    from mlx_audio.stt.utils import load_audio  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    samples = load_audio(audio_path, sr=16000)
    return _as_float_list(np.asarray(samples, dtype=np.float32)), 16000


def _merge_activity_intervals(
    raw_activity: Sequence[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    if not raw_activity:
        return []
    by_run: dict[str, list[tuple[int, int]]] = {}
    for lo, hi, run in raw_activity:
        if hi <= lo:
            continue
        spans = by_run.setdefault(run, [])
        spans.append((lo, hi))
    merged: list[tuple[int, int, str]] = []
    for run, spans in by_run.items():
        spans.sort()
        cur_lo, cur_hi = spans[0]
        for s_lo, s_hi in spans[1:]:
            if s_lo <= cur_hi:
                cur_hi = max(cur_hi, s_hi)
            else:
                merged.append((cur_lo, cur_hi, run))
                cur_lo, cur_hi = s_lo, s_hi
        merged.append((cur_lo, cur_hi, run))
    merged.sort(key=lambda item: (item[0], item[1], item[2]))
    return merged


def diarize_audio_file(
    state: MlxAudioDiarizerState,
    audio_path: str,
    *,
    model_id: str | None = None,
    weight_dir: str | None = None,
    prefix: str = "speaker",
    audio_loader_fn: Callable[[str], tuple[Sequence[float], int]] | None = None,
) -> tuple[dict[str, Any], float]:
    raw_samples, sample_rate = (audio_loader_fn or _default_load_audio_16k)(audio_path)
    samples = _as_float_list(raw_samples)
    total_samples = len(samples)
    duration_sec = total_samples / float(sample_rate) if sample_rate > 0 else 0.0

    started = time.perf_counter()
    session = state.backend.create_session(sample_rate=sample_rate, weight_dir=weight_dir)
    verifier = state.create_verifier(prefix or "speaker")

    chunk_size = max(1600, int(round(0.48 * sample_rate)))
    raw_activity: list[tuple[int, int, str]] = []
    final_assignments: dict[str, str | None] = {}

    def _collect(batches: Sequence[Batch]) -> None:
        for batch in batches:
            raw_activity.extend(batch.activity)
            for run, voice in batch.assignments:
                final_assignments[run] = voice

    for offset in range(0, total_samples, chunk_size):
        chunk = samples[offset : offset + chunk_size]
        _collect(state.backend.feed_pcm(session, chunk, offset, verifier))

    _collect(state.backend.flush(session, verifier))

    merged_activity = _merge_activity_intervals(raw_activity)
    # Refresh final verified voice assignments after flush
    for _, _, run in merged_activity:
        final_assignments[run] = verifier.assignment_for(run)

    decode_ms = (time.perf_counter() - started) * 1000.0
    speakers = sorted({v for v in final_assignments.values() if v})

    payload = {
        "task": "diarization",
        "model": (model_id or state.model_id).strip(),
        "duration": round(duration_sec, 3),
        "sampleRate": sample_rate,
        "samples": total_samples,
        "speakers": speakers,
        "activity": [[lo, hi, run] for lo, hi, run in merged_activity],
        "assignments": [[run, voice] for run, voice in sorted(final_assignments.items())],
    }
    return payload, decode_ms


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kiwy standardized MLX-Audio Nemotron Diarization worker"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--weight-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--preset", default=DEFAULT_PRESET)
    parser.add_argument("--ecapa-weight-dir", default=None)
    return parser


def create_app(state: MlxAudioDiarizerState) -> Any:
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse

    app = FastAPI(title="kiwy-mlx-audio-diarizer")
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiwy-diar-mlx")

    async def run_mlx(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(mlx_executor, lambda: fn(*args, **kwargs))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return state.health_payload()

    @app.post("/internal/unload")
    async def unload() -> dict[str, Any]:
        await run_mlx(state.unload)
        return {"status": "unloaded"}

    async def diarize_batch(request: Request) -> JSONResponse:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse(
                {"error": {"code": "invalid_request", "message": "file field is required"}},
                status_code=400,
            )
        model = str(form.get("model") or "").strip() or None
        weight_dir = str(form.get("weight_dir") or "").strip() or None
        prefix = str(form.get("prefix") or "speaker").strip() or "speaker"
        filename = getattr(upload, "filename", None) or "audio.wav"
        suffix = Path(filename).suffix or ".wav"
        data = await upload.read()
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            payload, decode_ms = await run_mlx(
                diarize_audio_file,
                state,
                tmp_path,
                model_id=model,
                weight_dir=weight_dir,
                prefix=prefix,
            )
            return JSONResponse(payload, headers={"X-Decode-Ms": f"{decode_ms:.2f}"})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    diarize_batch.__annotations__ = {"request": Request, "return": JSONResponse}
    app.add_api_route("/v1/audio/diarization", diarize_batch, methods=["POST"])

    async def ws_diarize(websocket: WebSocket) -> None:
        await websocket.accept()
        qp = websocket.query_params
        session_id = qp.get("session_id") or qp.get("meeting_id") or f"sess-{id(websocket)}"
        sample_rate = int(qp.get("sampleRate", "16000"))
        prefix = (qp.get("prefix") or "speaker").strip() or "speaker"
        weight_dir = (qp.get("weight_dir") or "").strip() or None
        session_key = f"{session_id}:{id(websocket)}"

        state.active_sessions.add(session_key)
        try:
            session = await run_mlx(state.backend.create_session, sample_rate, weight_dir)
        except Exception as exc:
            print(
                f"[mlx-audio-diarizer] init failed: {exc}\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            await websocket.send_json({"type": "error", "message": str(exc)})
            await websocket.close(code=1011, reason="diarization init failed")
            state.active_sessions.discard(session_key)
            return

        verifier = state.create_verifier(prefix)

        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break

                raw_bytes = message.get("bytes")
                if raw_bytes is not None:
                    decoded = decode_pcm_binary_frame(raw_bytes)
                    if decoded is None:
                        continue
                    start_sample, pcm_f32 = decoded
                    try:
                        batches = await run_mlx(
                            state.backend.feed_pcm, session, pcm_f32, start_sample, verifier
                        )
                    except Exception as exc:
                        print(
                            f"[mlx-audio-diarizer] feed failed: {exc}\n{traceback.format_exc()}",
                            file=sys.stderr,
                            flush=True,
                        )
                        await websocket.send_json({"type": "error", "message": str(exc)})
                        await websocket.close(code=1011, reason="diarization inference failed")
                        return
                    for batch in batches:
                        await websocket.send_json(batch.to_dict())
                    continue

                raw_text = message.get("text")
                if raw_text is not None:
                    try:
                        ctrl = json.loads(raw_text)
                    except json.JSONDecodeError:
                        continue
                    action = ctrl.get("type")
                    if action == "flush":
                        try:
                            batches = await run_mlx(state.backend.flush, session, verifier)
                        except Exception as exc:
                            await websocket.send_json({"type": "error", "message": str(exc)})
                            await websocket.close(code=1011, reason="diarization flush failed")
                            return
                        for batch in batches:
                            await websocket.send_json(batch.to_dict())
                        await websocket.send_json({"type": "flushed"})
                    elif action == "reset":
                        session = await run_mlx(state.backend.create_session, sample_rate, weight_dir)
                        verifier.reset()
                        await websocket.send_json({"type": "reset_ok"})
        except WebSocketDisconnect:
            pass
        finally:
            state.active_sessions.discard(session_key)

    ws_diarize.__annotations__ = {"websocket": WebSocket, "return": None}
    app.add_api_websocket_route("/v1/audio/diarization/realtime", ws_diarize)

    return app


def main() -> None:
    args = build_arg_parser().parse_args()
    import uvicorn  # type: ignore[import-not-found]

    state = MlxAudioDiarizerState(
        weight_dir=args.weight_dir,
        model_id=args.model_id,
        preset=args.preset,
        ecapa_weight_dir=args.ecapa_weight_dir,
    )
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
