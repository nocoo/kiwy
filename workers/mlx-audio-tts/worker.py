from __future__ import annotations

import argparse
import asyncio
import gc
import io
import struct
import time
import wave
from dataclasses import dataclass, field
from typing import Any, Iterable

DEFAULT_SAMPLE_RATE = 24000


def encode_pcm16_wav(samples: Iterable[float], sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    pcm = bytearray()
    for s in samples:
        clamped = max(-1.0, min(1.0, float(s)))
        pcm.extend(struct.pack("<h", int(round(clamped * 32767.0))))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm))
    return buf.getvalue()


def clear_mlx_cache() -> None:
    gc.collect()
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except Exception:
        pass


@dataclass
class MlxAudioTtsState:
    weight_dir: str
    model_id: str
    model_obj: Any = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def ensure_loaded(self, loader_fn: Any = None) -> Any:
        if self.model_obj is None:
            if loader_fn is None:
                from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

                loader_fn = load_model
            self.model_obj = loader_fn(self.weight_dir)
        return self.model_obj

    def unload(self) -> None:
        self.model_obj = None
        clear_mlx_cache()

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "driver": "mlx-audio-tts",
            "loadedModels": [self.model_id] if self.model_obj is not None else [],
            "vramMb": 1200.0 if self.model_obj is not None else 0.0,
        }


def synthesize_tts(
    state: MlxAudioTtsState,
    payload: dict[str, Any],
    *,
    loader_fn: Any = None,
) -> tuple[bytes, float]:
    model = state.ensure_loaded(loader_fn=loader_fn)
    kwargs: dict[str, Any] = {
        "text": str(payload.get("input", "")).strip(),
        "speed": float(payload.get("speed", 1.0)),
    }
    if payload.get("voice"):
        kwargs["voice"] = str(payload["voice"])
    if payload.get("reference_audio_path"):
        kwargs["ref_audio"] = str(payload["reference_audio_path"])
    if payload.get("reference_text"):
        kwargs["ref_text"] = str(payload["reference_text"])

    started = time.perf_counter()
    chunks = list(model.generate(**kwargs))
    decode_ms = (time.perf_counter() - started) * 1000.0

    samples: list[float] = []
    sample_rate = DEFAULT_SAMPLE_RATE
    for item in chunks:
        sr = getattr(item, "sample_rate", None)
        if isinstance(sr, int) and sr > 0:
            sample_rate = sr
        audio = getattr(item, "audio", item)
        if hasattr(audio, "tolist"):
            audio = audio.tolist()
        samples.extend(float(x) for x in audio)

    return encode_pcm16_wav(samples, sample_rate=sample_rate), decode_ms


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kiwy standardized MLX-Audio TTS worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--weight-dir", required=True)
    parser.add_argument("--model-id", required=True)
    return parser


def create_app(state: MlxAudioTtsState) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.responses import Response

    app = FastAPI(title="kiwy-mlx-audio-tts")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return state.health_payload()

    @app.post("/internal/unload")
    async def unload() -> dict[str, Any]:
        async with state.lock:
            state.unload()
        return {"status": "unloaded"}

    async def speech(request: Request) -> Response:
        body = await request.json()
        async with state.lock:
            wav_bytes, decode_ms = await asyncio.to_thread(synthesize_tts, state, body)
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"X-Decode-Ms": f"{decode_ms:.2f}"},
        )

    speech.__annotations__ = {"request": Request, "return": Response}
    app.add_api_route("/v1/audio/speech", speech, methods=["POST"])

    return app


def main() -> None:
    args = build_arg_parser().parse_args()
    import uvicorn  # type: ignore[import-not-found]

    state = MlxAudioTtsState(weight_dir=args.weight_dir, model_id=args.model_id)
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
