from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import gc
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable
import wave

MAX_DURATION_SEC = 30.0
VALID_TASKS = frozenset({"choice", "noul", "score"})


class JevHttpError(Exception):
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
    return 20500.0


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
        import soundfile as sf  # type: ignore[import-not-found]

        info = sf.info(audio_path)
        if info.samplerate > 0 and info.frames > 0:
            return info.frames / float(info.samplerate)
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


def parse_queries_json(queries_raw: str) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(queries_raw)
    except Exception as exc:
        raise JevHttpError(
            400, "invalid_queries", f"Invalid JSON for queries field: {exc}"
        ) from exc
    if not isinstance(parsed, list) or len(parsed) == 0:
        raise JevHttpError(400, "invalid_queries", "queries must be a non-empty JSON array.")

    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise JevHttpError(400, "invalid_queries", f"queries[{idx}] must be an object.")
        task = str(item.get("task") or "").strip().lower()
        if task not in VALID_TASKS:
            raise JevHttpError(
                400,
                "invalid_queries",
                f"queries[{idx}].task must be one of choice, noul, score.",
            )
        question = str(item.get("question") or "").strip()
        if not question:
            raise JevHttpError(
                400, "invalid_queries", f"queries[{idx}].question must be a non-empty string."
            )
        qid = str(item.get("id") or f"q{idx + 1}").strip() or f"q{idx + 1}"
        entry: dict[str, Any] = {"id": qid, "task": task, "question": question}

        if task == "choice":
            criteria = item.get("criteria")
            if (
                not isinstance(criteria, list)
                or len(criteria) < 2
                or not all(isinstance(c, str) and c.strip() for c in criteria)
            ):
                raise JevHttpError(
                    400,
                    "invalid_queries",
                    f"queries[{idx}].criteria must contain at least 2 non-empty strings for choice task.",
                )
            entry["criteria"] = [c.strip() for c in criteria]
        elif task == "score" and item.get("scoreValues") is not None:
            vals = item.get("scoreValues")
            if (
                not isinstance(vals, list)
                or len(vals) == 0
                or not all(isinstance(v, (int, float)) for v in vals)
            ):
                raise JevHttpError(
                    400,
                    "invalid_queries",
                    f"queries[{idx}].scoreValues must be a non-empty numeric array.",
                )
            entry["scoreValues"] = [float(v) for v in vals]

        validated.append(entry)
    return validated


@dataclass
class MlxAudioJevState:
    weight_dir: str
    model_id: str
    max_duration_sec: float = MAX_DURATION_SEC
    loaded_models: dict[str, Any] = field(default_factory=dict)
    loaded_keys: set[str] = field(default_factory=set)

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
                from mlx_qwen_audio_jev import JevModel  # type: ignore[import-not-found]

                loader_fn = lambda d: JevModel(d, local_files_only=True)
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
            "driver": "mlx-audio-jev",
            "loadedModels": sorted(self.loaded_keys),
            "vramMb": current_vram_mb(bool(self.loaded_models)),
        }


def _normalize_single_answer(query: dict[str, Any], raw_resp: dict[str, Any]) -> dict[str, Any]:
    answers = raw_resp.get("answers") if isinstance(raw_resp, dict) else None
    ans = answers.get("q1") if isinstance(answers, dict) else raw_resp
    if not isinstance(ans, dict):
        ans = {}

    task = query["task"]
    out: dict[str, Any] = {"id": query["id"], "task": task}
    if task == "choice":
        choice = str(ans.get("choice") or "")
        raw_probs = ans.get("probabilities")
        probs = (
            {str(k): round(float(v), 6) for k, v in raw_probs.items()}
            if isinstance(raw_probs, dict)
            else {}
        )
        out["choice"] = choice
        out["probabilities"] = probs
    elif task == "noul":
        out["noul"] = round(float(ans.get("noul", 0.0)), 6)
    elif task == "score":
        raw_score = ans.get("score", ans.get("expected_score", 0.0))
        out["score"] = round(float(raw_score), 6)
        raw_probs = ans.get("probabilities")
        if isinstance(raw_probs, dict):
            out["probabilities"] = {str(k): round(float(v), 6) for k, v in raw_probs.items()}
    return out


def decide_audio(
    state: MlxAudioJevState,
    audio_path: str,
    *,
    queries_raw: str,
    model_id: str | None = None,
    weight_dir: str | None = None,
    loader_fn: Any = None,
    probe_duration_fn: Callable[[str], float | None] | None = None,
) -> tuple[dict[str, Any], float]:
    queries = parse_queries_json(queries_raw)
    max_sec = state.max_duration_sec
    duration = (probe_duration_fn or probe_audio_duration_sec)(audio_path)
    if duration is not None and duration > max_sec:
        raise JevHttpError(
            400,
            "audio_too_long",
            f"Audio duration ({duration:.2f}s) exceeds maximum allowed {int(max_sec)}s.",
            extra={"maxDurationSec": int(max_sec), "durationSec": round(duration, 3)},
        )

    model = state.ensure_loaded(weight_dir=weight_dir, model_id=model_id, loader_fn=loader_fn)
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for query in queries:
        kwargs: dict[str, Any] = {
            "audio": audio_path,
            "task": query["task"],
            "question": query["question"],
        }
        if "criteria" in query:
            kwargs["criteria"] = query["criteria"]
        if "scoreValues" in query:
            kwargs["score_values"] = query["scoreValues"]
        raw = model.predict(**kwargs)
        results.append(_normalize_single_answer(query, raw))
    decode_ms = (time.perf_counter() - started) * 1000.0
    clear_mlx_cache()

    payload = {
        "task": "audio_decision",
        "model": (model_id or state.model_id).strip(),
        "duration": round(duration or 0.0, 3),
        "results": results,
    }
    return payload, decode_ms


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kiwy standardized MLX-Audio Jev decision worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--weight-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--max-duration-sec", type=float, default=MAX_DURATION_SEC)
    return parser


def create_app(state: MlxAudioJevState) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI(title="kiwy-mlx-audio-jev")
    # Pin MLX Metal GPU execution to a single thread for thread-local stream safety.
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiwy-jev-mlx")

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

    async def decisions(request: Request) -> JSONResponse:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse(
                {"error": {"code": "invalid_request", "message": "file field is required"}},
                status_code=400,
            )
        queries_field = form.get("queries")
        queries_raw = str(queries_field) if queries_field is not None else ""
        if not queries_raw.strip():
            return JSONResponse(
                {"error": {"code": "invalid_queries", "message": "queries field is required"}},
                status_code=400,
            )
        model = str(form.get("model") or "").strip() or None
        weight_dir = str(form.get("weight_dir") or "").strip() or None
        filename = getattr(upload, "filename", None) or "clip.wav"
        suffix = Path(filename).suffix or ".wav"
        data = await upload.read()
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            payload, decode_ms = await run_mlx(
                decide_audio,
                state,
                tmp_path,
                queries_raw=queries_raw,
                model_id=model,
                weight_dir=weight_dir,
            )
            return JSONResponse(payload, headers={"X-Decode-Ms": f"{decode_ms:.2f}"})
        except JevHttpError as exc:
            return JSONResponse(exc.to_payload(), status_code=exc.status_code)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    decisions.__annotations__ = {"request": Request, "return": JSONResponse}
    app.add_api_route("/v1/audio/decisions", decisions, methods=["POST"])

    return app


def main() -> None:
    args = build_arg_parser().parse_args()
    import uvicorn  # type: ignore[import-not-found]

    state = MlxAudioJevState(
        weight_dir=args.weight_dir,
        model_id=args.model_id,
        max_duration_sec=args.max_duration_sec,
    )
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
