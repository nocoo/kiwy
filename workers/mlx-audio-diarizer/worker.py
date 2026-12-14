from __future__ import annotations

import argparse
from array import array
import asyncio
from collections import OrderedDict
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

from speaker_registry import GlobalSpeakerRegistry  # noqa: E402
from turn_tracker import DiarizationTurnTracker, DiarizedSegment  # noqa: E402

DEFAULT_PRESET = "very_low"
DEFAULT_RECYCLE_FRAMES = 270_000  # 45 minutes at 10ms hop


@dataclass(frozen=True)
class RawDiarSegment:
    start_ms: int
    end_ms: int
    local_speaker: int
    overlap: bool = False


@dataclass(frozen=True)
class SpeakerEmbeddingSample:
    local_speaker: int
    embedding: Sequence[float]
    frame_count: int


@dataclass
class EngineFeedResult:
    segments: list[RawDiarSegment] = field(default_factory=list)
    embeddings: list[SpeakerEmbeddingSample] = field(default_factory=list)
    local_state_reset: bool = False


def mark_segment_overlaps(segments: list[tuple[int, int, int]]) -> list[RawDiarSegment]:
    out: list[RawDiarSegment] = []
    for i, (s1, e1, spk1) in enumerate(segments):
        is_overlap = False
        for j, (s2, e2, spk2) in enumerate(segments):
            if i == j or spk1 == spk2:
                continue
            if min(e1, e2) - max(s1, s2) >= 80:
                is_overlap = True
                break
        out.append(RawDiarSegment(start_ms=s1, end_ms=e1, local_speaker=spk1, overlap=is_overlap))
    return out


def decode_pcm_binary_frame(payload: bytes) -> tuple[int, list[float]] | None:
    """Decode [uint64 LE offsetMs][Int16LE PCM] frame into (offset_ms, float samples in [-1, 1])."""
    if len(payload) < 10:
        return None
    (offset_ms,) = struct.unpack_from("<Q", payload, 0)
    pcm_bytes = payload[8:]
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return None
    samples_i16 = array("h")
    samples_i16.frombytes(pcm_bytes[:usable])
    if sys.byteorder != "little":
        samples_i16.byteswap()
    pcm_f32 = [s / 32768.0 for s in samples_i16]
    return int(offset_ms), pcm_f32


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


def process_engine_result(
    result: EngineFeedResult,
    registry: GlobalSpeakerRegistry,
    tracker: DiarizationTurnTracker,
) -> list[dict[str, Any]]:
    out_events: list[dict[str, Any]] = []
    for emb_sample in result.embeddings:
        _, merge_ev = registry.observe_local_speaker(
            emb_sample.local_speaker,
            emb_sample.embedding,
            emb_sample.frame_count,
        )
        if merge_ev is not None:
            tracker.remap_speaker(merge_ev.from_speaker, merge_ev.into_speaker)
            out_events.append(
                {
                    "type": "speaker_merged",
                    "fromSpeaker": merge_ev.from_speaker,
                    "intoSpeaker": merge_ev.into_speaker,
                    "similarity": merge_ev.similarity,
                }
            )

    diarized = [
        DiarizedSegment(
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            local_speaker=seg.local_speaker,
            global_speaker=registry.resolve_local(seg.local_speaker),
            overlap=seg.overlap,
        )
        for seg in result.segments
    ]
    out_events.extend(tracker.ingest(diarized))

    if result.local_state_reset:
        registry.reset_local_map()

    return out_events


@dataclass
class _NemotronSession:
    state: Any
    sample_rate: int
    step_samples: int
    buffer: Any = None
    base_offset_ms: int | None = None
    latest_offset_ms: int = 0
    seen_local_speakers: set[int] = field(default_factory=set)
    last_extracted_frames: int = 0


class NemotronStreamingBackend:
    """Real MLX Nemotron-3-Diarization-8bit streaming & batch backend."""

    def __init__(
        self,
        weight_dir: str,
        model_id: str,
        *,
        preset: str = DEFAULT_PRESET,
        recycle_frames: int = DEFAULT_RECYCLE_FRAMES,
        loader_fn: Any = None,
    ) -> None:
        self.weight_dir = weight_dir
        self.model_id = model_id
        self.preset = preset
        self.recycle_frames = recycle_frames
        self._loader_fn = loader_fn
        self._model: Any = None
        self._mx: Any = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self, weight_dir: str | None = None) -> Any:
        target = (weight_dir or self.weight_dir).strip()
        if self._model is not None:
            return self._model
        if self._loader_fn is not None:
            self._model = self._loader_fn(target)
            return self._model

        import mlx.core as mx  # type: ignore[import-not-found]
        from mlx_audio.vad import load as load_vad  # type: ignore[import-not-found]

        self._mx = mx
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

    def create_session(
        self, sample_rate: int = 16000, weight_dir: str | None = None
    ) -> _NemotronSession:
        import numpy as np  # type: ignore[import-not-found]

        model = self.ensure_loaded(weight_dir)
        chunk_len = int(model.config.modules_config.chunk_len)
        step_samples = int(round((chunk_len * 0.08) * sample_rate))
        state = model.init_streaming_state()
        return _NemotronSession(
            state=state,
            sample_rate=sample_rate,
            step_samples=max(1600, step_samples),
            buffer=np.zeros(0, dtype=np.float32),
        )

    def _extract_embeddings(self, state: Any) -> list[SpeakerEmbeddingSample]:
        import numpy as np  # type: ignore[import-not-found]

        mx = self._mx
        chunks_arr: list[Any] = []
        chunks_preds: list[Any] = []

        if state.spkcache.shape[1] > 0:
            chunks_arr.append(np.array(state.spkcache[0].astype(mx.float32)))
            chunks_preds.append(np.array(state.spkcache_preds[0].astype(mx.float32)))
        if state.fifo.shape[1] > 0:
            chunks_arr.append(np.array(state.fifo[0].astype(mx.float32)))
            chunks_preds.append(np.array(state.fifo_preds[0].astype(mx.float32)))

        if not chunks_arr:
            return []

        arr = np.concatenate(chunks_arr, axis=0)
        preds = np.concatenate(chunks_preds, axis=0)
        n_spk = preds.shape[1]
        samples: list[SpeakerEmbeddingSample] = []

        for spk in range(n_spk):
            if n_spk > 1:
                other_max = np.delete(preds, spk, axis=1).max(axis=1)
                mask = (preds[:, spk] > 0.7) & (other_max < 0.2)
            else:
                mask = preds[:, spk] > 0.7
            count = int(mask.sum())
            if count >= 12:
                vec = arr[mask].mean(axis=0).tolist()
                samples.append(
                    SpeakerEmbeddingSample(local_speaker=spk, embedding=vec, frame_count=count)
                )
        return samples

    def feed_pcm(
        self, session: _NemotronSession, pcm_samples: Sequence[float], offset_ms: int
    ) -> EngineFeedResult:
        import numpy as np  # type: ignore[import-not-found]

        pcm_f32 = np.asarray(pcm_samples, dtype=np.float32)
        if pcm_f32.size == 0:
            return EngineFeedResult()

        if session.base_offset_ms is None:
            session.base_offset_ms = offset_ms
        session.latest_offset_ms = offset_ms + int(round((pcm_f32.size / session.sample_rate) * 1000))
        session.buffer = (
            np.concatenate([session.buffer, pcm_f32]) if session.buffer.size > 0 else pcm_f32.copy()
        )

        collected_raw: list[tuple[int, int, int]] = []
        embeddings: list[SpeakerEmbeddingSample] = []
        local_reset = False

        while session.buffer.size >= session.step_samples:
            chunk = session.buffer[: session.step_samples]
            session.buffer = session.buffer[session.step_samples :]
            out, session.state = self._model.feed(
                chunk,
                session.state,
                sample_rate=session.sample_rate,
                threshold=0.5,
                min_duration=0.0,
                merge_gap=0.0,
            )
            for seg in out.segments:
                start_ms = session.base_offset_ms + int(round(float(seg.start) * 1000))
                end_ms = session.base_offset_ms + int(round(float(seg.end) * 1000))
                if end_ms > start_ms:
                    collected_raw.append((start_ms, end_ms, int(seg.speaker)))

        segments = mark_segment_overlaps(collected_raw)
        frames_now = int(getattr(session.state, "frames_processed", 0))
        if frames_now - session.last_extracted_frames >= 120 or segments:
            embeddings = self._extract_embeddings(session.state)
            session.last_extracted_frames = frames_now
            for sample in embeddings:
                session.seen_local_speakers.add(sample.local_speaker)

        if frames_now >= self.recycle_frames or len(session.seen_local_speakers) >= 8:
            session.state = self._model.init_streaming_state()
            session.base_offset_ms = session.latest_offset_ms
            session.seen_local_speakers.clear()
            session.last_extracted_frames = 0
            local_reset = True

        return EngineFeedResult(
            segments=segments,
            embeddings=embeddings,
            local_state_reset=local_reset,
        )

    def flush(self, session: _NemotronSession) -> EngineFeedResult:
        import numpy as np  # type: ignore[import-not-found]

        if session.base_offset_ms is None:
            return EngineFeedResult()

        raw_tuples: list[tuple[int, int, int]] = []
        if session.buffer.size > 0:
            out, session.state = self._model.feed(
                session.buffer,
                session.state,
                sample_rate=session.sample_rate,
                threshold=0.5,
                min_duration=0.0,
                merge_gap=0.0,
            )
            session.buffer = np.zeros(0, dtype=np.float32)
            for seg in out.segments:
                s = session.base_offset_ms + int(round(float(seg.start) * 1000))
                e = session.base_offset_ms + int(round(float(seg.end) * 1000))
                if e > s:
                    raw_tuples.append((s, e, int(seg.speaker)))

        out_final, session.state = self._model.feed(
            [],
            session.state,
            sample_rate=session.sample_rate,
            final=True,
            threshold=0.5,
            min_duration=0.0,
            merge_gap=0.0,
        )
        for seg in out_final.segments:
            s = session.base_offset_ms + int(round(float(seg.start) * 1000))
            e = session.base_offset_ms + int(round(float(seg.end) * 1000))
            if e > s:
                raw_tuples.append((s, e, int(seg.speaker)))

        embs = self._extract_embeddings(session.state)
        return EngineFeedResult(segments=mark_segment_overlaps(raw_tuples), embeddings=embs)

    def unload(self) -> None:
        self._model = None
        self._mx = None
        clear_mlx_cache()


@dataclass
class MlxAudioDiarizerState:
    weight_dir: str
    model_id: str
    preset: str = DEFAULT_PRESET
    backend: Any = None
    active_sessions: set[str] = field(default_factory=set)
    registries: OrderedDict[str, GlobalSpeakerRegistry] = field(default_factory=OrderedDict)

    def __post_init__(self) -> None:
        if self.backend is None:
            self.backend = NemotronStreamingBackend(
                weight_dir=self.weight_dir,
                model_id=self.model_id,
                preset=self.preset,
            )

    def get_or_create_registry(self, key: str, prefix: str) -> GlobalSpeakerRegistry:
        existing = self.registries.get(key)
        if existing is not None:
            self.registries.move_to_end(key)
            existing.reset_local_map()
            return existing
        reg = GlobalSpeakerRegistry(prefix=prefix)
        self.registries[key] = reg
        while len(self.registries) > 16:
            self.registries.popitem(last=False)
        return reg

    def unload(self) -> None:
        self.backend.unload()
        self.registries.clear()

    def health_payload(self) -> dict[str, Any]:
        loaded = bool(getattr(self.backend, "loaded", False))
        return {
            "status": "ok",
            "driver": "mlx-audio-diarizer",
            "loadedModels": [self.model_id] if loaded else [],
            "vramMb": current_vram_mb(loaded),
            "activeSessions": len(self.active_sessions),
        }


def _default_load_audio_16k(audio_path: str) -> tuple[Any, int]:
    from mlx_audio.stt.utils import load_audio  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    samples = load_audio(audio_path, sr=16000)
    return np.asarray(samples, dtype=np.float32), 16000


def diarize_audio_file(
    state: MlxAudioDiarizerState,
    audio_path: str,
    *,
    model_id: str | None = None,
    weight_dir: str | None = None,
    prefix: str = "speaker",
    audio_loader_fn: Callable[[str], tuple[Sequence[float], int]] | None = None,
) -> tuple[dict[str, Any], float]:
    samples, sample_rate = (audio_loader_fn or _default_load_audio_16k)(audio_path)
    total_samples = len(samples)
    duration_sec = total_samples / float(sample_rate) if sample_rate > 0 else 0.0

    started = time.perf_counter()
    session = state.backend.create_session(sample_rate=sample_rate, weight_dir=weight_dir)
    registry = GlobalSpeakerRegistry(prefix=prefix or "speaker")
    tracker = DiarizationTurnTracker(min_switch_ms=450)

    chunk_size = max(1600, int(round(0.48 * sample_rate)))
    raw_segments: list[dict[str, Any]] = []
    remap_pairs: list[tuple[str, str]] = []

    def _collect(events: list[dict[str, Any]]) -> None:
        for ev in events:
            if ev["type"] == "speaker_merged":
                remap_pairs.append((ev["fromSpeaker"], ev["intoSpeaker"]))
            elif ev["type"] == "diar_segment":
                raw_segments.append(
                    {
                        "startMs": ev["startMs"],
                        "endMs": ev["endMs"],
                        "localSpeaker": ev["localSpeaker"],
                        "speaker": ev["globalSpeaker"],
                        "overlap": ev["overlap"],
                    }
                )

    for offset in range(0, total_samples, chunk_size):
        chunk = samples[offset : offset + chunk_size]
        offset_ms = int(round((offset / float(sample_rate)) * 1000))
        res = state.backend.feed_pcm(session, chunk, offset_ms)
        _collect(process_engine_result(res, registry, tracker))

    flush_res = state.backend.flush(session)
    _collect(process_engine_result(flush_res, registry, tracker))

    for from_spk, into_spk in remap_pairs:
        for seg in raw_segments:
            if seg["speaker"] == from_spk:
                seg["speaker"] = into_spk

    decode_ms = (time.perf_counter() - started) * 1000.0
    speakers = sorted({seg["speaker"] for seg in raw_segments})
    payload = {
        "task": "diarization",
        "model": (model_id or state.model_id).strip(),
        "duration": round(duration_sec, 3),
        "speakers": speakers,
        "segments": raw_segments,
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
        min_switch_ms = int(qp.get("minSwitchMs", "450"))
        weight_dir = (qp.get("weight_dir") or "").strip() or None
        session_key = f"{session_id}:{id(websocket)}"

        state.active_sessions.add(session_key)
        try:
            session = await run_mlx(state.backend.create_session, sample_rate, weight_dir)
        except Exception as exc:
            print(f"[mlx-audio-diarizer] init failed: {exc}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            await websocket.send_json({"type": "error", "message": str(exc)})
            await websocket.close(code=1011, reason="diarization init failed")
            state.active_sessions.discard(session_key)
            return

        registry = state.get_or_create_registry(f"{session_id}:{prefix}", prefix)
        tracker = DiarizationTurnTracker(min_switch_ms=min_switch_ms)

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
                    offset_ms, pcm_f32 = decoded
                    try:
                        result = await run_mlx(state.backend.feed_pcm, session, pcm_f32, offset_ms)
                    except Exception as exc:
                        print(f"[mlx-audio-diarizer] feed failed: {exc}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
                        await websocket.send_json({"type": "error", "message": str(exc)})
                        await websocket.close(code=1011, reason="diarization inference failed")
                        return
                    for ev in process_engine_result(result, registry, tracker):
                        await websocket.send_json(ev)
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
                            result = await run_mlx(state.backend.flush, session)
                        except Exception as exc:
                            await websocket.send_json({"type": "error", "message": str(exc)})
                            await websocket.close(code=1011, reason="diarization flush failed")
                            return
                        for ev in process_engine_result(result, registry, tracker):
                            await websocket.send_json(ev)
                        await websocket.send_json({"type": "flushed"})
                    elif action == "reset":
                        session = await run_mlx(state.backend.create_session, sample_rate, weight_dir)
                        registry.reset_local_map()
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
    )
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
