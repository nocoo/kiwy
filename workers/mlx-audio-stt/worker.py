from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import os
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

AUTO_LANGUAGES = {"", "auto", "multi", "zh-en", "en-zh", "none"}
COHERE_LANGUAGES = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)


def normalize_stt_language(language: str | None) -> str | None:
    if not language:
        return None
    cleaned = language.strip().lower().replace("_", "-")
    if cleaned in AUTO_LANGUAGES:
        return None
    return cleaned.split("-")[0] or None


def normalize_cohere_language(language: str | None) -> str:
    norm = normalize_stt_language(language)
    if norm and norm in COHERE_LANGUAGES:
        return norm
    return "auto"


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


def audio_duration_sec(audio_path: str) -> float:
    try:
        with wave.open(audio_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return frames / float(rate)
    except Exception:
        pass
    return 0.0


def extract_segments_words(result: Any) -> tuple[list[dict[str, Any]], float]:
    words: list[dict[str, Any]] = []
    max_end = 0.0
    segments = getattr(result, "segments", None)
    if segments is None and isinstance(result, dict):
        segments = result.get("segments")
    for seg in segments or []:
        if isinstance(seg, dict):
            seg_end = float(seg.get("end") or 0.0)
            seg_words = seg.get("words") or []
        else:
            seg_end = float(getattr(seg, "end", 0.0) or 0.0)
            seg_words = getattr(seg, "words", None) or []
        max_end = max(max_end, seg_end)
        for w in seg_words:
            if isinstance(w, dict):
                tok = str(w.get("word") or w.get("text") or "").strip()
                w_start = float(w.get("start") or 0.0)
                w_end = float(w.get("end") or w_start)
            else:
                tok = str(getattr(w, "word", None) or getattr(w, "text", None) or "").strip()
                w_start = float(getattr(w, "start", 0.0) or 0.0)
                w_end = float(getattr(w, "end", w_start) or w_start)
            if not tok:
                continue
            max_end = max(max_end, w_end)
            words.append({"word": tok, "start": round(w_start, 3), "end": round(w_end, 3)})
    return words, max_end


@dataclass
class MlxAudioSttState:
    weight_dir: str
    model_id: str
    family: str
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
                from mlx_audio.stt import load as load_stt_model  # type: ignore[import-not-found]

                loader_fn = load_stt_model
            model = loader_fn(target_dir)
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
            "driver": "mlx-audio-stt",
            "family": self.family,
            "loadedModels": sorted(self.loaded_keys),
            "vramMb": 4200.0 if self.loaded_models else 0.0,
        }


def transcribe_audio(
    state: MlxAudioSttState,
    audio_path: str,
    *,
    model_id: str | None = None,
    weight_dir: str | None = None,
    language: str | None = None,
    prompt: str | None = None,
    loader_fn: Any = None,
) -> tuple[dict[str, Any], float]:
    model = state.ensure_loaded(weight_dir=weight_dir, model_id=model_id, loader_fn=loader_fn)
    is_cohere = "cohere" in state.family.lower()

    started = time.perf_counter()
    if is_cohere:
        lang = normalize_cohere_language(language)
        kwargs: dict[str, Any] = {
            "language": lang,
            "transcript_mode": "clean",
            "word_timestamps": True,
            "verbose": False,
        }

        def _invoke(call_kwargs: dict[str, Any]) -> Any:
            try:
                return model.generate(audio_path, **call_kwargs)
            except TypeError:
                trimmed = {k: v for k, v in call_kwargs.items() if k != "verbose"}
                return model.generate(audio_path, **trimmed)

        try:
            raw = _invoke(kwargs)
        except Exception:
            # Cohere 2 occasionally errors on very short clips with word timestamps enabled.
            raw = _invoke({**kwargs, "word_timestamps": False})
    else:
        norm_lang = normalize_stt_language(language)
        kwargs = {"verbose": False}
        if norm_lang:
            kwargs["language"] = norm_lang
        if prompt and prompt.strip():
            kwargs["system_prompt"] = prompt.strip()
        raw = model.generate(audio_path, **kwargs)
        lang = norm_lang or "auto"

    decode_ms = (time.perf_counter() - started) * 1000.0

    text = str(getattr(raw, "text", raw.get("text", "") if isinstance(raw, dict) else raw) or "").strip()
    words, max_end = extract_segments_words(raw)
    if not is_cohere:
        words = []
    if max_end <= 0.0:
        max_end = audio_duration_sec(audio_path)

    raw_lang = getattr(raw, "language", raw.get("language") if isinstance(raw, dict) else None)
    if isinstance(raw_lang, (list, tuple)):
        detected_lang = next((str(x) for x in raw_lang if x), None)
    else:
        detected_lang = str(raw_lang) if raw_lang else None

    payload = {
        "task": "transcribe",
        "language": detected_lang or lang,
        "duration": round(max_end, 3),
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
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI(title="kiwy-mlx-audio-stt")
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiwy-stt-mlx")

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
                    transcribe_audio,
                    state,
                    tmp_path,
                    model_id=model,
                    weight_dir=weight_dir,
                    language=language,
                    prompt=prompt,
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

    state = MlxAudioSttState(
        weight_dir=args.weight_dir,
        model_id=args.model_id,
        family=args.family,
    )
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
