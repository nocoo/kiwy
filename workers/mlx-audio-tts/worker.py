from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import os
import struct
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_SAMPLE_RATE = 44100


def encode_pcm16_wav(samples: Any, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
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
    return 7500.0


def load_mlx_audio_tts_model(weight_dir: str) -> Any:
    from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

    path = Path(weight_dir)
    try:
        return load_model(path)
    except ValueError as exc:
        if ".scales" not in str(exc):
            raise
        # mlx-community/fish-audio-s2-pro-8bit (converted with mlx-audio 0.4.0) quantized
        # embeddings and fast_layers, which mlx-audio 0.6.3's model_quant_predicate skips.
        # Clearing the predicate lets apply_quantization follow actual ".scales" keys in weights.
        from mlx_audio.tts.models.fish_qwen3_omni import fish_speech  # type: ignore[import-not-found]

        orig_pred = getattr(fish_speech.Model, "model_quant_predicate", None)
        fish_speech.Model.model_quant_predicate = None
        try:
            return load_model(path)
        finally:
            fish_speech.Model.model_quant_predicate = orig_pred


@dataclass
class MlxAudioTtsState:
    weight_dir: str
    model_id: str
    loaded_models: dict[str, Any] = field(default_factory=dict)
    loaded_keys: set[str] = field(default_factory=set)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def model_obj(self) -> Any:
        return next(iter(self.loaded_models.values()), None)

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
                model = load_mlx_audio_tts_model(target_dir)
            else:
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
            "driver": "mlx-audio-tts",
            "loadedModels": sorted(self.loaded_keys),
            "vramMb": current_vram_mb(bool(self.loaded_models)),
        }


def load_reference_audio(
    ref_path: str,
    sample_rate: int,
    *,
    audio_loader_fn: Any = None,
) -> Any:
    if audio_loader_fn is not None:
        return audio_loader_fn(ref_path, sample_rate)
    if os.path.isfile(ref_path):
        try:
            from mlx_audio.utils import load_audio  # type: ignore[import-not-found]

            return load_audio(ref_path, sample_rate=sample_rate)
        except ImportError:
            pass
    return ref_path


def _to_flat_list(audio: Any) -> list[float]:
    if hasattr(audio, "tolist"):
        raw = audio.tolist()
    else:
        raw = list(audio)
    if raw and isinstance(raw[0], list):
        return [float(x) for sub in raw for x in sub]
    return [float(x) for x in raw]


def synthesize_tts(
    state: MlxAudioTtsState,
    payload: dict[str, Any],
    *,
    loader_fn: Any = None,
    audio_loader_fn: Any = None,
) -> tuple[bytes, float]:
    model = state.ensure_loaded(
        weight_dir=payload.get("weight_dir"),
        model_id=payload.get("model"),
        loader_fn=loader_fn,
    )
    model_sr = getattr(model, "sample_rate", None)
    default_sr = int(model_sr) if isinstance(model_sr, int) and model_sr > 0 else DEFAULT_SAMPLE_RATE

    kwargs: dict[str, Any] = {
        "text": str(payload.get("input", "")).strip(),
        "speed": float(payload.get("speed", 1.0)),
    }
    if payload.get("voice"):
        kwargs["voice"] = str(payload["voice"])
    if payload.get("reference_audio_path"):
        kwargs["ref_audio"] = load_reference_audio(
            str(payload["reference_audio_path"]),
            default_sr,
            audio_loader_fn=audio_loader_fn,
        )
    if payload.get("reference_text"):
        kwargs["ref_text"] = str(payload["reference_text"])
    if payload.get("instructions"):
        kwargs["instruct"] = str(payload["instructions"])
    if payload.get("seed") is not None:
        try:
            import mlx.core as mx  # type: ignore[import-not-found]

            mx.random.seed(int(payload["seed"]))
        except Exception:
            pass

    started = time.perf_counter()
    chunks = list(model.generate(**kwargs))
    decode_ms = (time.perf_counter() - started) * 1000.0

    sample_rate = default_sr
    audio_parts: list[Any] = []
    for item in chunks:
        sr = getattr(item, "sample_rate", None)
        if isinstance(sr, int) and sr > 0:
            sample_rate = sr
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

    return encode_pcm16_wav(merged, sample_rate=sample_rate), decode_ms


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
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiwy-tts-mlx")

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
        async with state.lock:
            wav_bytes, decode_ms = await run_mlx(synthesize_tts, state, body)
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
