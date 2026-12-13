from __future__ import annotations

import argparse
import asyncio
import gc
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

AUTO_LANGUAGES = {"", "auto", "multi", "zh-en", "en-zh", "none"}


def normalize_stt_language(language: str | None) -> str | None:
    if not language:
        return None
    cleaned = language.strip().lower()
    if cleaned in AUTO_LANGUAGES:
        return None
    return cleaned.split("-")[0] or None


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
class MlxAudioSttState:
    weight_dir: str
    model_id: str
    family: str
    model_obj: Any = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def ensure_loaded(self, loader_fn: Any = None) -> Any:
        if self.model_obj is None:
            if loader_fn is None:
                from mlx_audio.stt.utils import load_model  # type: ignore[import-not-found]

                loader_fn = load_model
            self.model_obj = loader_fn(self.weight_dir)
        return self.model_obj

    def unload(self) -> None:
        self.model_obj = None
        clear_mlx_cache()

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "driver": "mlx-audio-stt",
            "family": self.family,
            "loadedModels": [self.model_id] if self.model_obj is not None else [],
            "vramMb": 4200.0 if self.model_obj is not None else 0.0,
        }


def transcribe_audio(
    state: MlxAudioSttState,
    audio_path: str,
    *,
    language: str | None = None,
    prompt: str | None = None,
    loader_fn: Any = None,
) -> tuple[dict[str, Any], float]:
    model = state.ensure_loaded(loader_fn=loader_fn)
    norm_lang = normalize_stt_language(language)
    is_cohere = "cohere" in state.family.lower()

    kwargs: dict[str, Any] = {}
    if norm_lang:
        kwargs["language"] = norm_lang
    if not is_cohere and prompt and prompt.strip():
        kwargs["system_prompt"] = prompt.strip()

    started = time.perf_counter()
    if is_cohere:
        try:
            raw = model.generate(audio_path, word_timestamps=True, **kwargs)
        except Exception:
            # Cohere 2 occasionally errors on ultra-short clips with word timestamps enabled.
            raw = model.generate(audio_path, word_timestamps=False, **kwargs)
    else:
        raw = model.generate(audio_path, **kwargs)
    decode_ms = (time.perf_counter() - started) * 1000.0

    text = str(getattr(raw, "text", raw.get("text", "") if isinstance(raw, dict) else raw)).strip()
    raw_words = getattr(raw, "words", raw.get("words", []) if isinstance(raw, dict) else []) or []
    words: list[dict[str, Any]] = []
    if is_cohere:
        for w in raw_words:
            if isinstance(w, dict):
                words.append(
                    {
                        "word": str(w.get("word", "")).strip(),
                        "start": round(float(w.get("start", 0.0)), 3),
                        "end": round(float(w.get("end", 0.0)), 3),
                    }
                )

    payload = {
        "task": "transcribe",
        "language": norm_lang or "auto",
        "duration": float(words[-1]["end"]) if words else 0.0,
        "text": text,
        "words": words,
    }
    return payload, decode_ms


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kiwy standardized MLX-Audio STT worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--weight-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--family", default="qwen3-asr")
    return parser


def create_app(state: MlxAudioSttState) -> Any:
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import JSONResponse

    app = FastAPI(title="kiwy-mlx-audio-stt")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return state.health_payload()

    @app.post("/internal/unload")
    async def unload() -> dict[str, Any]:
        async with state.lock:
            state.unload()
        return {"status": "unloaded"}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(
        file: UploadFile = File(...),
        language: str | None = Form(default=None),
        prompt: str | None = Form(default=None),
    ) -> JSONResponse:
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        data = await file.read()
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            async with state.lock:
                payload, decode_ms = await asyncio.to_thread(
                    transcribe_audio,
                    state,
                    tmp_path,
                    language=language,
                    prompt=prompt,
                )
            return JSONResponse(payload, headers={"X-Decode-Ms": f"{decode_ms:.2f}"})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    return app


def main() -> None:
    args = build_arg_parser().parse_args()
    import uvicorn  # type: ignore[import-not-found]

    state = MlxAudioSttState(
        weight_dir=args.weight_dir,
        model_id=args.model_id,
        family=args.family,
    )
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
