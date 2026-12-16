from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import struct
import time
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

NATIVE_SAMPLE_RATE = 44100
DEFAULT_MAX_TOKENS = 1024


def has_speakable_text(text: str) -> bool:
    return any(unicodedata.category(ch)[0] in ("L", "N") for ch in text)


def seed_mlx_random(seed: int) -> None:
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        mx.random.seed(int(seed))
    except Exception:
        pass


def encode_pcm16_wav(samples: Any, sample_rate: int = NATIVE_SAMPLE_RATE) -> bytes:
    pcm_bytes: bytes
    try:
        import numpy as np  # type: ignore[import-not-found]

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        clipped = np.clip(arr, -1.0, 1.0)
        pcm_bytes = np.rint(clipped * 32767.0).astype("<i2").tobytes()
    except Exception:
        pcm = bytearray()
        for s in samples:
            clamped = max(-1.0, min(1.0, float(s)))
            pcm.extend(struct.pack("<h", int(round(clamped * 32767.0))))
        pcm_bytes = bytes(pcm)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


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


@dataclass
class SynthesisResult:
    wav_bytes: bytes
    decode_ms: float
    hit_max_tokens: bool
    generated_frames: int


@dataclass
class FishDramaState:
    weight_dir: str
    model_id: str
    loaded_models: dict[str, Any] = field(default_factory=dict)
    loaded_keys: set[str] = field(default_factory=set)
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
                from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

                loader_fn = load_model
            model = loader_fn(Path(target_dir))
            self.loaded_models[target_dir] = model
            self.loaded_keys.add(target_id)
        return model

    def unload(self) -> None:
        self.loaded_models.clear()
        self.loaded_keys.clear()
        clear_mlx_cache()

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "driver": "fish-drama",
            "loadedModels": sorted(self.loaded_keys),
            "vramMb": 44000.0 if self.loaded_models else 0.0,
        }


def validate_speech_payload(
    payload: dict[str, Any],
) -> tuple[str, list[str] | None, int | None, int | None]:
    raw_chunks = payload.get("chunks")
    explicit_chunks: list[str] | None = None

    if raw_chunks is not None:
        if (
            not isinstance(raw_chunks, list)
            or len(raw_chunks) == 0
            or not all(isinstance(item, str) for item in raw_chunks)
        ):
            raise ValueError("chunks must be a non-empty list of strings")
        trimmed_chunks: list[str] = []
        for idx, item in enumerate(raw_chunks):
            cleaned = item.strip()
            if not has_speakable_text(cleaned):
                raise ValueError(
                    f"Chunk at index {idx} must contain at least one speakable character (letter or number)"
                )
            trimmed_chunks.append(cleaned)
        explicit_chunks = trimmed_chunks
        joined_text = "\n".join(trimmed_chunks)
    else:
        raw_input = payload.get("input")
        if not isinstance(raw_input, str) or not raw_input.strip():
            raise ValueError("input must be a non-empty string")
        joined_text = raw_input.strip()
        if not has_speakable_text(joined_text):
            raise ValueError(
                "input must contain at least one speakable character (letter or number)"
            )

    raw_seed = payload.get("seed")
    seed: int | None = None
    if raw_seed is not None:
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValueError("seed must be an integer")
        seed = int(raw_seed)

    raw_max_tokens = payload.get("max_tokens")
    max_tokens: int | None = None
    if raw_max_tokens is not None:
        if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int) or raw_max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        max_tokens = int(raw_max_tokens)

    return joined_text, explicit_chunks, seed, max_tokens


def build_generation_kwargs(
    payload: dict[str, Any],
    *,
    text_override: str | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "text": text_override if text_override is not None else str(payload.get("input", "")).strip(),
        "speed": float(payload.get("speed", 1.0)),
    }
    if payload.get("reference_audio_path"):
        kwargs["ref_audio"] = str(payload["reference_audio_path"])
    if payload.get("reference_text"):
        kwargs["ref_text"] = str(payload["reference_text"])
    if payload.get("instructions"):
        kwargs["instruct"] = str(payload["instructions"])
    if max_tokens is not None:
        kwargs["max_tokens"] = int(max_tokens)
    return kwargs


def _to_flat_list(audio: Any) -> list[float]:
    if hasattr(audio, "tolist"):
        raw = audio.tolist()
    else:
        raw = list(audio)
    if raw and isinstance(raw[0], list):
        return [float(x) for sub in raw for x in sub]
    return [float(x) for x in raw]


def _resolve_drama3_module(drama3_module: Any = None) -> Any:
    if drama3_module is not None:
        return drama3_module
    from mlx_audio.tts.models.fish_drama3 import drama3  # type: ignore[import-not-found]

    return drama3


def synthesize_speech(
    state: FishDramaState,
    payload: dict[str, Any],
    *,
    loader_fn: Any = None,
    seed_fn: Any = None,
    drama3_module: Any = None,
) -> SynthesisResult:
    joined_text, explicit_chunks, seed, max_tokens = validate_speech_payload(payload)
    model = state.ensure_loaded(
        weight_dir=payload.get("weight_dir"),
        model_id=payload.get("model"),
        loader_fn=loader_fn,
    )
    if seed is not None:
        (seed_fn or seed_mlx_random)(seed)

    kwargs = build_generation_kwargs(payload, text_override=joined_text, max_tokens=max_tokens)
    effective_max_tokens = max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS

    started = time.perf_counter()
    if explicit_chunks is not None:
        target_mod = _resolve_drama3_module(drama3_module)
        original_split_text = target_mod.split_text

        def _override_split_text(received_text: str, *args: Any, **kwargs_inner: Any) -> list[str]:
            if received_text == joined_text:
                return list(explicit_chunks)
            return original_split_text(received_text, *args, **kwargs_inner)

        target_mod.split_text = _override_split_text
        try:
            chunks = list(model.generate(**kwargs))
        finally:
            target_mod.split_text = original_split_text
    else:
        chunks = list(model.generate(**kwargs))
    decode_ms = (time.perf_counter() - started) * 1000.0

    sample_rate = NATIVE_SAMPLE_RATE
    audio_parts: list[Any] = []
    total_frames = 0
    hit_max_tokens = False
    for item in chunks:
        sr = getattr(item, "sample_rate", None)
        if isinstance(sr, int) and sr > 0:
            sample_rate = sr
        token_count = getattr(item, "token_count", None)
        if isinstance(token_count, int) and token_count >= 0:
            total_frames += token_count
            if token_count >= effective_max_tokens:
                hit_max_tokens = True
        audio = getattr(item, "audio", item)
        audio_parts.append(audio)

    try:
        import numpy as np  # type: ignore[import-not-found]

        arrays = [np.asarray(part, dtype=np.float32).reshape(-1) for part in audio_parts]
        merged: Any = np.concatenate(arrays) if arrays else np.zeros(0, dtype=np.float32)
    except Exception:
        merged_list: list[float] = []
        for part in audio_parts:
            merged_list.extend(_to_flat_list(part))
        merged = merged_list

    return SynthesisResult(
        wav_bytes=encode_pcm16_wav(merged, sample_rate=sample_rate),
        decode_ms=decode_ms,
        hit_max_tokens=hit_max_tokens,
        generated_frames=total_frames,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kiwy standardized Fish Drama 3 worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--weight-dir", required=True)
    parser.add_argument("--model-id", required=True)
    return parser


def create_app(state: FishDramaState) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response

    app = FastAPI(title="kiwy-fish-drama")
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiwy-drama-mlx")

    async def run_mlx(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(mlx_executor, lambda: fn(*args, **kwargs))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return state.health_payload()

    @app.post("/internal/unload")
    async def unload() -> dict[str, Any]:
        async with state.lock:
            await run_mlx(state.unload)
        return {"status": "unloaded"}

    async def speech(request: Request) -> Response:
        body = await request.json()
        try:
            async with state.lock:
                res = await run_mlx(synthesize_speech, state, body)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"code": "invalid_request", "message": str(exc)}},
            )
        return Response(
            content=res.wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Decode-Ms": f"{res.decode_ms:.2f}",
                "X-Hit-Max-Tokens": "true" if res.hit_max_tokens else "false",
                "X-Generated-Frames": str(res.generated_frames),
            },
        )

    speech.__annotations__ = {"request": Request, "return": Response}
    app.add_api_route("/v1/audio/speech", speech, methods=["POST"])

    return app


def main() -> None:
    args = build_arg_parser().parse_args()
    import uvicorn  # type: ignore[import-not-found]

    state = FishDramaState(weight_dir=args.weight_dir, model_id=args.model_id)
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
