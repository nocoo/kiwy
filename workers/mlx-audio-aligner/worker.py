from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

MAX_DURATION_SEC = 300.0
DEFAULT_RESOLUTION_MS = 80
DEFAULT_SAMPLE_RATE = 16000
RESERVED_CONTROL_TOKENS = (
    "<timestamp>",
    "<|audio_start|>",
    "<|audio_pad|>",
    "<|audio_end|>",
)
AUTO_LANGUAGES = {"", "auto", "multi", "zh-en", "en-zh", "none"}


class AlignerHttpError(Exception):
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


def is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def normalize_align_language(language: str | None) -> str | None:
    if not language:
        return None
    cleaned = language.strip().lower().replace("_", "-")
    if cleaned in AUTO_LANGUAGES:
        return None
    primary = cleaned.split("-")[0]
    if primary in {"zh", "yue", "cmn", "chinese", "cantonese"}:
        return "chinese"
    if primary in {"ja", "jpn", "japanese"}:
        return "japanese"
    if primary in {"ko", "kor", "korean"}:
        return "korean"
    return primary or None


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
    return 1500.0


def probe_audio_duration_sec(audio_path: str) -> float | None:
    try:
        with wave.open(audio_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return frames / float(rate)
    except Exception:
        pass
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                audio_path,
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            val = float(proc.stdout.strip())
            if val > 0:
                return val
    except Exception:
        pass
    return None


def parse_units_json(units_raw: str) -> list[str]:
    try:
        parsed = json.loads(units_raw)
    except Exception as exc:
        raise AlignerHttpError(
            400, "invalid_units", f"Invalid JSON for units field: {exc}"
        ) from exc
    if not isinstance(parsed, list) or len(parsed) == 0:
        raise AlignerHttpError(400, "invalid_units", "units must be a non-empty JSON string array.")
    units: list[str] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, str) or not item.strip():
            raise AlignerHttpError(
                400, "invalid_units", f"units[{idx}] must be a non-empty string."
            )
        for token in RESERVED_CONTROL_TOKENS:
            if token in item:
                raise AlignerHttpError(
                    400,
                    "invalid_units",
                    f"units[{idx}] must not contain reserved token '{token}'.",
                )
        units.append(item)
    return units


def build_aligner_template(units: list[str]) -> str:
    return (
        "<|audio_start|><|audio_pad|><|audio_end|>"
        + "<timestamp><timestamp>".join(units)
        + "<timestamp><timestamp>"
    )


def tokenize_text_units(processor: Any, text: str, language: str | None) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        raise AlignerHttpError(400, "invalid_request", "Either units or non-empty text is required.")

    norm_lang = normalize_align_language(language)
    if norm_lang == "japanese":
        try:
            units = list(processor.tokenize_japanese(cleaned))
        except ImportError as exc:
            raise AlignerHttpError(
                501,
                "tokenizer_dependency_missing",
                "Japanese text tokenization requires optional dependency 'nagisa'. Pass pretokenized 'units' instead.",
            ) from exc
    elif norm_lang == "korean":
        try:
            units = list(processor.tokenize_korean(cleaned))
        except ImportError as exc:
            raise AlignerHttpError(
                501,
                "tokenizer_dependency_missing",
                "Korean text tokenization requires optional dependency 'soynlp'. Pass pretokenized 'units' instead.",
            ) from exc
    elif norm_lang == "chinese" or (norm_lang is None and any(is_cjk_char(ch) for ch in cleaned)):
        units = list(processor.tokenize_chinese_mixed(cleaned))
    else:
        units = list(processor.tokenize_space_lang(cleaned))

    if not units:
        raise AlignerHttpError(
            400,
            "empty_alignment_units",
            "Text produced zero alignable units after tokenization.",
        )
    return units


def build_alignment_result(
    word_list: list[str],
    raw_ms_values: list[int],
    fixed_ms_values: list[int],
    *,
    model_id: str,
    duration_sec: float,
    resolution_ms: int = DEFAULT_RESOLUTION_MS,
) -> dict[str, Any]:
    unit_count = len(word_list)
    if len(raw_ms_values) != 2 * unit_count or len(fixed_ms_values) != 2 * unit_count:
        raise RuntimeError(
            f"Timestamp count mismatch: units={unit_count}, raw={len(raw_ms_values)}, fixed={len(fixed_ms_values)}"
        )

    clamped_count = sum(1 for raw, fixed in zip(raw_ms_values, fixed_ms_values) if raw != fixed)
    words: list[dict[str, Any]] = []
    zero_duration_count = 0
    for idx, unit in enumerate(word_list):
        start_ms = int(fixed_ms_values[idx * 2])
        end_ms = int(fixed_ms_values[idx * 2 + 1])
        if end_ms <= start_ms:
            zero_duration_count += 1
        words.append({"unit": unit, "startMs": start_ms, "endMs": end_ms})

    valid_words = [w for w in words if w["endMs"] > w["startMs"]]
    speech_onset_ms = valid_words[0]["startMs"] if valid_words else None
    speech_offset_ms = valid_words[-1]["endMs"] if valid_words else None

    health_score = round(
        max(0.0, 1.0 - (zero_duration_count + clamped_count) / max(1, 2 * unit_count)),
        4,
    )

    return {
        "task": "align",
        "model": model_id,
        "duration": round(duration_sec, 3),
        "resolutionMs": resolution_ms,
        "speechOnsetMs": speech_onset_ms,
        "speechOffsetMs": speech_offset_ms,
        "words": words,
        "diagnostics": {
            "unitCount": unit_count,
            "zeroDurationCount": zero_duration_count,
            "clampedCount": clamped_count,
            "monotonicRepaired": clamped_count > 0,
            "healthScore": health_score,
        },
    }


def _default_load_audio(audio_path: str) -> Any:
    from mlx_audio.stt.utils import load_audio  # type: ignore[import-not-found]

    return load_audio(audio_path)


def _run_mlx_forward(
    aligner: Any,
    audio_samples: Any,
    template: str,
) -> tuple[list[int], list[int], int]:
    import mlx.core as mx  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    if not hasattr(aligner, "_tokenizer") or not hasattr(aligner, "_feature_extractor"):
        raise RuntimeError(
            "Aligner tokenizer/feature_extractor not initialized. Ensure post_load_hook ran."
        )

    audio_np = (
        np.array(audio_samples) if isinstance(audio_samples, mx.array) else np.asarray(audio_samples)
    )
    input_features, feature_attention_mask, num_audio_tokens = aligner._preprocess_audio(audio_np)

    aligner_input_text = template.replace("<|audio_pad|>", "<|audio_pad|>" * num_audio_tokens)
    input_ids_np_raw = aligner._tokenizer.encode(
        aligner_input_text, return_tensors="np", add_special_tokens=False
    )
    input_ids = mx.array(input_ids_np_raw)

    logits = aligner(
        input_ids,
        input_features=input_features,
        feature_attention_mask=feature_attention_mask,
    )
    mx.eval(logits)

    output_ids = mx.argmax(logits, axis=-1)

    timestamp_token_id = aligner.config.timestamp_token_id
    timestamp_segment_time = float(aligner.config.timestamp_segment_time)
    resolution_ms = int(round(timestamp_segment_time))

    input_ids_flat = input_ids[0] if input_ids.ndim > 1 else input_ids
    output_ids_flat = output_ids[0] if output_ids.ndim > 1 else output_ids

    input_ids_np = np.array(input_ids_flat)
    output_ids_np = np.array(output_ids_flat)

    timestamp_mask = input_ids_np == timestamp_token_id
    masked_output = output_ids_np[timestamp_mask]

    raw_timestamp_ms = masked_output * timestamp_segment_time
    raw_ms_values = [int(round(float(x))) for x in raw_timestamp_ms.tolist()]
    fixed_ms_values = [int(x) for x in aligner.aligner_processor.fix_timestamp(raw_timestamp_ms)]

    clear_mlx_cache()
    return raw_ms_values, fixed_ms_values, resolution_ms


@dataclass
class MlxAudioAlignerState:
    weight_dir: str
    model_id: str
    max_duration_sec: float = MAX_DURATION_SEC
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
            "driver": "mlx-audio-aligner",
            "loadedModels": sorted(self.loaded_keys),
            "vramMb": current_vram_mb(bool(self.loaded_models)),
        }


def align_audio(
    state: MlxAudioAlignerState,
    audio_path: str,
    *,
    model_id: str | None = None,
    weight_dir: str | None = None,
    units_raw: str | None = None,
    text: str | None = None,
    language: str | None = None,
    loader_fn: Any = None,
    audio_loader_fn: Callable[[str], Any] | None = None,
    forward_fn: Callable[[Any, Any, str], tuple[list[int], list[int], int]] | None = None,
    probe_duration_fn: Callable[[str], float | None] | None = None,
) -> tuple[dict[str, Any], float]:
    max_sec = state.max_duration_sec
    probe_fn = probe_duration_fn or probe_audio_duration_sec
    probed_duration = probe_fn(audio_path)
    if probed_duration is not None and probed_duration > max_sec:
        raise AlignerHttpError(
            400,
            "audio_too_long",
            f"Audio duration ({probed_duration:.2f}s) exceeds maximum allowed {int(max_sec)}s; split audio into chunks <= {int(max_sec)}s.",
            extra={"maxDurationSec": int(max_sec), "durationSec": round(probed_duration, 3)},
        )

    pretokenized_units: list[str] | None = None
    if units_raw is not None and units_raw.strip():
        pretokenized_units = parse_units_json(units_raw)
    elif not text or not text.strip():
        raise AlignerHttpError(400, "invalid_request", "Either units or text is required.")

    model = state.ensure_loaded(weight_dir=weight_dir, model_id=model_id, loader_fn=loader_fn)
    aligner = getattr(model, "_model", model)
    processor = aligner.aligner_processor

    word_list = (
        pretokenized_units
        if pretokenized_units is not None
        else tokenize_text_units(processor, text or "", language)
    )
    template = build_aligner_template(word_list)

    audio_samples = (audio_loader_fn or _default_load_audio)(audio_path)
    sample_rate = int(getattr(aligner, "sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
    num_samples = len(audio_samples)
    if num_samples <= 0:
        raise AlignerHttpError(400, "invalid_audio", "Audio file contains no samples.")

    actual_duration_sec = num_samples / float(sample_rate)
    if actual_duration_sec > max_sec:
        raise AlignerHttpError(
            400,
            "audio_too_long",
            f"Audio duration ({actual_duration_sec:.2f}s) exceeds maximum allowed {int(max_sec)}s; split audio into chunks <= {int(max_sec)}s.",
            extra={"maxDurationSec": int(max_sec), "durationSec": round(actual_duration_sec, 3)},
        )

    started = time.perf_counter()
    raw_ms_values, fixed_ms_values, resolution_ms = (forward_fn or _run_mlx_forward)(
        aligner, audio_samples, template
    )
    decode_ms = (time.perf_counter() - started) * 1000.0

    payload = build_alignment_result(
        word_list,
        raw_ms_values,
        fixed_ms_values,
        model_id=(model_id or state.model_id).strip(),
        duration_sec=actual_duration_sec,
        resolution_ms=resolution_ms,
    )
    return payload, decode_ms


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kiwy standardized MLX-Audio Forced Aligner worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--weight-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--max-duration-sec", type=float, default=MAX_DURATION_SEC)
    return parser


def create_app(state: MlxAudioAlignerState) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI(title="kiwy-mlx-audio-aligner")
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiwy-aligner-mlx")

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

    async def alignments(request: Request) -> JSONResponse:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse(
                {"error": {"code": "invalid_request", "message": "file field is required"}},
                status_code=400,
            )
        model = str(form.get("model") or "").strip() or None
        weight_dir = str(form.get("weight_dir") or "").strip() or None
        units_raw = form.get("units")
        units_str = str(units_raw) if units_raw is not None else None
        text_raw = form.get("text")
        text_str = str(text_raw) if text_raw is not None else None
        language = str(form.get("language") or "").strip() or None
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
                    align_audio,
                    state,
                    tmp_path,
                    model_id=model,
                    weight_dir=weight_dir,
                    units_raw=units_str,
                    text=text_str,
                    language=language,
                )
            return JSONResponse(payload, headers={"X-Decode-Ms": f"{decode_ms:.2f}"})
        except AlignerHttpError as exc:
            return JSONResponse(exc.to_payload(), status_code=exc.status_code)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    alignments.__annotations__ = {"request": Request, "return": JSONResponse}
    app.add_api_route("/v1/audio/alignments", alignments, methods=["POST"])

    return app


def main() -> None:
    args = build_arg_parser().parse_args()
    import uvicorn  # type: ignore[import-not-found]

    state = MlxAudioAlignerState(
        weight_dir=args.weight_dir,
        model_id=args.model_id,
        max_duration_sec=args.max_duration_sec,
    )
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
