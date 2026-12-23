from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

AUTO_LANGUAGES = {"", "auto", "multi", "zh-en", "en-zh", "none"}
DEFAULT_MLX_CACHE_LIMIT_BYTES = 512 * 1024 * 1024


def normalize_whisper_language(language: str | None) -> str | None:
    if not language:
        return None
    cleaned = language.strip().lower()
    if cleaned in AUTO_LANGUAGES:
        return None
    return cleaned.split("-")[0] or None


def extract_word_timings(raw_result: dict[str, Any]) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for segment in raw_result.get("segments", []) or []:
        for w in segment.get("words", []) or []:
            token = str(w.get("word", "")).strip()
            if not token:
                continue
            words.append(
                {
                    "word": token,
                    "start": round(float(w.get("start", 0.0)), 3),
                    "end": round(float(w.get("end", 0.0)), 3),
                }
            )
    return words


def _resolve_cache_limit_bytes(limit_bytes: int | None = None) -> int:
    if limit_bytes is not None:
        return max(0, int(limit_bytes))
    raw = os.environ.get("KIWY_MLX_CACHE_LIMIT_MB", "").strip()
    if raw:
        try:
            return max(0, int(raw) * 1024 * 1024)
        except ValueError:
            pass
    return DEFAULT_MLX_CACHE_LIMIT_BYTES


def configure_mlx_cache_limit(limit_bytes: int | None = None) -> None:
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(_resolve_cache_limit_bytes(limit_bytes))
    except Exception:
        pass


def clear_mlx_metal_cache() -> None:
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


def clear_mlx_cache() -> None:
    gc.collect()
    clear_mlx_metal_cache()


@dataclass
class WorkerState:
    weight_dir: str
    model_id: str
    loaded_models: set[str] = field(default_factory=set)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "driver": "mlx-whisper",
            "loadedModels": sorted(self.loaded_models),
            "vramMb": 1800.0 if self.loaded_models else 0.0,
        }

    def unload(self) -> None:
        self.loaded_models.clear()
        transcribe_mod = sys.modules.get("mlx_whisper.transcribe")
        holder = getattr(transcribe_mod, "ModelHolder", None) if transcribe_mod is not None else None
        if holder is not None:
            holder.model = None
            holder.model_path = None
        clear_mlx_cache()


def transcribe_file(
    state: WorkerState,
    audio_path: str,
    *,
    model_id: str | None = None,
    weight_dir: str | None = None,
    language: str | None = None,
    prompt: str | None = None,
    word_timestamps: bool = True,
    backend_fn: Any = None,
) -> tuple[dict[str, Any], float]:
    fn = backend_fn
    if fn is None:
        configure_mlx_cache_limit()
        import mlx_whisper  # type: ignore[import-not-found]

        fn = mlx_whisper.transcribe

    target_weight = (weight_dir or state.weight_dir).strip()
    target_model = (model_id or state.model_id).strip()
    kwargs: dict[str, Any] = {
        "path_or_hf_repo": target_weight,
        "word_timestamps": word_timestamps,
        "verbose": False,
    }
    norm_lang = normalize_whisper_language(language)
    if norm_lang:
        kwargs["language"] = norm_lang
    if prompt and prompt.strip():
        kwargs["initial_prompt"] = prompt.strip()

    started = time.perf_counter()
    try:
        raw = fn(audio_path, **kwargs)
        decode_ms = (time.perf_counter() - started) * 1000.0
        state.loaded_models.add(target_model)
    finally:
        clear_mlx_metal_cache()

    words = extract_word_timings(raw) if word_timestamps else []
    segments = raw.get("segments", []) or []
    duration = float(segments[-1].get("end", 0.0)) if segments else 0.0
    payload = {
        "task": "transcribe",
        "language": str(raw.get("language") or norm_lang or "auto"),
        "duration": round(duration, 3),
        "text": str(raw.get("text") or "").strip(),
        "words": words,
    }
    return payload, decode_ms


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kiwy standardized MLX Whisper worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--weight-dir", required=True)
    parser.add_argument("--model-id", required=True)
    return parser


def create_app(state: WorkerState) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI(title="kiwy-mlx-whisper")
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiwy-whisper-mlx")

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

    async def transcriptions(request: Request) -> JSONResponse:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"error": "missing file"}, status_code=400)
        model = str(form.get("model") or "").strip() or None
        weight_dir = str(form.get("weight_dir") or "").strip() or None
        language = str(form.get("language") or "").strip() or None
        prompt = str(form.get("prompt") or "").strip() or None
        filename = getattr(upload, "filename", None) or "audio.wav"
        suffix = Path(filename).suffix or ".wav"
        data = await upload.read()
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            async with state.lock:
                payload, decode_ms = await run_mlx(
                    transcribe_file,
                    state,
                    tmp_path,
                    model_id=model,
                    weight_dir=weight_dir,
                    language=language,
                    prompt=prompt,
                    word_timestamps=True,
                )
            return JSONResponse(payload, headers={"X-Decode-Ms": f"{decode_ms:.2f}"})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    transcriptions.__annotations__ = {"request": Request, "return": JSONResponse}
    app.add_api_route("/v1/audio/transcriptions", transcriptions, methods=["POST"])

    return app


def main() -> None:
    args = build_arg_parser().parse_args()
    import uvicorn  # type: ignore[import-not-found]

    state = WorkerState(weight_dir=args.weight_dir, model_id=args.model_id)
    configure_mlx_cache_limit()
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
