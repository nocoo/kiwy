from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import struct
import sys
import time
import traceback
from typing import Any, Callable

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from audio_mel import CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, SAMPLE_RATE, decode_audio_bytes_16k  # noqa: E402
from decode_chain import SHORT_NAME  # noqa: E402


class AtdHttpError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.extra = extra or {}

    def to_payload(self) -> dict[str, Any]:
        err: dict[str, Any] = {"code": self.code, "message": self.message}
        err.update(self.extra)
        return {"error": err}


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
    return 4800.0


def decode_pcm16_bytes(data: bytes) -> list[float]:
    """Decode raw 16 kHz mono Int16LE PCM bytes to float samples in [-1, 1]."""
    n = len(data) // 2
    if n == 0:
        return []
    ints = struct.unpack(f"<{n}h", data[: n * 2])
    return [v / 32768.0 for v in ints]


@dataclass
class MlxFishAtdState:
    weight_dir: str
    model_id: str
    loaded_models: dict[str, Any] = field(default_factory=dict)
    loaded_keys: set[str] = field(default_factory=set)
    active_sessions: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def ensure_loaded(
        self,
        *,
        weight_dir: str | None = None,
        model_id: str | None = None,
        loader_fn: Any = None,
    ) -> Any:
        target_dir = (weight_dir or self.weight_dir).strip()
        target_id = (model_id or self.model_id).strip()
        model = self.loaded_models.get(target_dir)
        if model is None:
            if loader_fn is None:
                from atd_mlx import MlxAtdModel  # type: ignore[import-not-found]

                model = MlxAtdModel(target_dir)
            else:
                model = loader_fn(target_dir)
            self.loaded_models[target_dir] = model
            self.loaded_keys.add(target_id)
        return model

    def create_session(
        self,
        *,
        weight_dir: str | None = None,
        model_id: str | None = None,
        preroll_chunks: int = 4,
        loader_fn: Any = None,
        session_factory: Any = None,
    ) -> Any:
        model = self.ensure_loaded(weight_dir=weight_dir, model_id=model_id, loader_fn=loader_fn)
        if session_factory is not None:
            return session_factory(model, preroll_chunks=preroll_chunks)
        from atd_mlx import MlxAtdSession  # type: ignore[import-not-found]

        return MlxAtdSession(model, preroll_chunks=preroll_chunks)

    def unload(self) -> None:
        self.loaded_models.clear()
        self.loaded_keys.clear()
        clear_mlx_cache()

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "driver": "mlx-fish-atd",
            "loadedModels": sorted(self.loaded_keys),
            "vramMb": current_vram_mb(bool(self.loaded_models)),
            "activeStreams": self.active_sessions,
        }


def analyze_turn_detection_bytes(
    state: MlxFishAtdState,
    raw_audio_bytes: bytes,
    *,
    model_id: str | None = None,
    weight_dir: str | None = None,
    preroll_chunks: int = 4,
    playing: bool = False,
    loader_fn: Any = None,
    session_factory: Any = None,
) -> tuple[dict[str, Any], float]:
    try:
        pcm, duration_sec = decode_audio_bytes_16k(raw_audio_bytes)
    except Exception as exc:
        raise AtdHttpError(400, "invalid_audio", f"Failed to decode audio: {exc}") from exc

    session = state.create_session(
        weight_dir=weight_dir,
        model_id=model_id,
        preroll_chunks=preroll_chunks,
        loader_fn=loader_fn,
        session_factory=session_factory,
    )
    started = time.perf_counter()
    ticks = session.feed_pcm(pcm, playing=playing)
    total_ms = (time.perf_counter() - started) * 1000.0

    chunk_items: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []
    for tick in ticks:
        item = {
            "chunk": tick.chunk,
            "endMs": tick.end_ms,
            "raw": tick.raw_short,
            "token": tick.decoded_short,
            "rule": tick.state_machine_rule,
            "pEot": tick.p_eot,
            "pSpeak": tick.p_speak,
            "stepMs": tick.step_ms,
            "events": tick.events,
        }
        chunk_items.append(item)
        for ev in tick.events:
            all_events.append({"chunk": tick.chunk, "endMs": tick.end_ms, **ev})

    step_times = [float(t.step_ms) for t in ticks]
    median_step_ms = round(sorted(step_times)[len(step_times) // 2], 2) if step_times else 0.0

    payload = {
        "task": "turn_detection",
        "model": model_id or state.model_id,
        "duration": round(duration_sec, 3),
        "chunkMs": 320,
        "prerollChunks": preroll_chunks,
        "medianStepMs": median_step_ms,
        "chunks": chunk_items,
        "events": all_events,
    }
    return payload, total_ms


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kiwy Fish Realtime1-Mini-ATD MLX worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--weight-dir", required=True)
    parser.add_argument("--model-id", required=True)
    return parser


def create_app(state: MlxFishAtdState) -> Any:
    from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse

    app = FastAPI(title="kiwy-mlx-fish-atd")
    # Pin MLX Metal GPU execution to a single OS thread so thread-local streams stay valid.
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiwy-atd-mlx")

    async def run_mlx(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(mlx_executor, lambda: fn(*args, **kwargs))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return state.health_payload()

    @app.post("/internal/unload")
    async def unload() -> dict[str, Any]:
        async with state.lock:
            if state.active_sessions == 0:
                await run_mlx(state.unload)
        return {"status": "unloaded"}

    async def turn_detection_batch(
        file: UploadFile = File(...),
        model: str = Form(default=""),
        weight_dir: str = Form(default=""),
        preroll_chunks: int = Form(default=4),
        playing: str = Form(default="false"),
    ) -> JSONResponse:
        raw_bytes = await file.read()
        is_playing = playing.strip().lower() in {"1", "true", "yes"}
        try:
            async with state.lock:
                payload, decode_ms = await run_mlx(
                    analyze_turn_detection_bytes,
                    state,
                    raw_bytes,
                    model_id=model.strip() or None,
                    weight_dir=weight_dir.strip() or None,
                    preroll_chunks=max(0, int(preroll_chunks)),
                    playing=is_playing,
                )
        except AtdHttpError as exc:
            return JSONResponse(status_code=exc.status_code, content=exc.to_payload())
        return JSONResponse(
            content=payload,
            headers={"X-Decode-Ms": f"{decode_ms:.2f}"},
        )

    turn_detection_batch.__annotations__ = {
        "file": UploadFile,
        "model": str,
        "weight_dir": str,
        "preroll_chunks": int,
        "playing": str,
        "return": JSONResponse,
    }
    app.add_api_route("/v1/audio/turn-detection", turn_detection_batch, methods=["POST"])

    async def turn_detection_realtime(websocket: WebSocket) -> None:
        sr = int(websocket.query_params.get("sr") or websocket.query_params.get("sampleRate") or SAMPLE_RATE)
        if sr != SAMPLE_RATE:
            await websocket.close(code=1008, reason=f"unsupported_rate: expected {SAMPLE_RATE} Hz")
            return
        preroll = max(0, int(websocket.query_params.get("preroll_chunks") or 4))
        weight_dir_q = websocket.query_params.get("weight_dir") or None
        model_id_q = websocket.query_params.get("model") or None

        await websocket.accept()
        state.active_sessions += 1
        playing = False
        try:
            try:
                async with state.lock:
                    session = await run_mlx(
                        state.create_session,
                        weight_dir=weight_dir_q,
                        model_id=model_id_q,
                        preroll_chunks=preroll,
                    )
            except Exception as exc:
                print(
                    f"[mlx-fish-atd] init failed: {exc}\n{traceback.format_exc()}",
                    file=sys.stderr,
                    flush=True,
                )
                await websocket.send_json({"type": "error", "code": "init_error", "message": str(exc)})
                await websocket.close(code=1011, reason="atd init failed")
                return
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    raw = msg["bytes"]
                    if not raw:
                        continue
                    import numpy as np  # type: ignore[import-not-found]

                    n = len(raw) // 2
                    if n == 0:
                        continue
                    pcm = np.frombuffer(raw[: n * 2], dtype="<i2").astype(np.float32) / 32768.0
                    try:
                        async with state.lock:
                            ticks = await run_mlx(session.feed_pcm, pcm, playing)
                    except Exception as exc:
                        print(
                            f"[mlx-fish-atd] feed failed: {exc}\n{traceback.format_exc()}",
                            file=sys.stderr,
                            flush=True,
                        )
                        await websocket.send_json(
                            {"type": "error", "code": "inference_error", "message": str(exc)}
                        )
                        await websocket.close(code=1011, reason="atd inference failed")
                        return
                    for tick in ticks:
                        await websocket.send_json(tick.to_ws_payload())
                elif msg.get("text") is not None:
                    try:
                        ctrl = json.loads(msg["text"])
                    except Exception:
                        await websocket.send_json(
                            {"type": "error", "code": "bad_request", "message": "Invalid JSON message"}
                        )
                        continue
                    ctype = ctrl.get("type")
                    if ctype == "playing":
                        playing = bool(ctrl.get("value", False))
                    elif ctype == "reset":
                        async with state.lock:
                            await run_mlx(session.reset)
                        playing = False
                        await websocket.send_json({"type": "reset_ok"})
                    elif ctype == "ping":
                        await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        finally:
            state.active_sessions = max(0, state.active_sessions - 1)

    turn_detection_realtime.__annotations__ = {"websocket": WebSocket, "return": None}
    app.add_api_websocket_route("/v1/audio/turn-detection/realtime", turn_detection_realtime)
    # Alias matching fish-realtime/realtime/atd_server path
    app.add_api_websocket_route("/v1/atd/session", turn_detection_realtime)

    return app


def main() -> None:
    args = build_arg_parser().parse_args()
    import uvicorn  # type: ignore[import-not-found]

    state = MlxFishAtdState(weight_dir=args.weight_dir, model_id=args.model_id)
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
