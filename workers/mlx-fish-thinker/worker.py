from __future__ import annotations

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import gc
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any, Callable, Iterator
import uuid

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from fish_mel import HOP, N_FFT, decode_audio_bytes, log_mel  # noqa: E402

AUDIO_PAD_TOKEN_ID = 248076
EOS_TOKEN_ID = 248046
MAX_AUDIO_DURATION_SEC = 180.0


class ThinkerHttpError(Exception):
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
    return 21500.0


def out_len_for_pcm_len(n_samples: int) -> int:
    frames = max(1, (max(n_samples, N_FFT) - N_FFT) // HOP + 1)
    leave = frames % 100
    if leave == 0:
        return (frames // 100) * 13
    f = (leave - 1) // 2 + 1
    return (((f - 1) // 2 + 1 - 1) // 2 + 1) + (frames // 100) * 13


def register_fish_omni_shim() -> None:
    """Register fish_omni in-memory for mlx_lm without mutating site-packages."""
    mod_name = "mlx_lm.models.fish_omni"
    if mod_name in sys.modules:
        return
    import mlx_lm.models.qwen3_5 as qwen3_5  # type: ignore[import-not-found]
    import mlx_lm.models.qwen3_5_moe as qwen3_5_moe  # type: ignore[import-not-found]

    shim = types.ModuleType(mod_name)
    shim.ModelArgs = qwen3_5.ModelArgs  # type: ignore[attr-defined]

    class FishOmniTextModel(qwen3_5_moe.Model):
        def sanitize(self, weights: dict[str, Any]) -> dict[str, Any]:
            filtered = {
                k: v
                for k, v in weights.items()
                if not (
                    k.startswith("audio_encoder")
                    or k.startswith("mtp.")
                    or k.startswith("language_model.audio")
                )
            }
            return super().sanitize(filtered)

    shim.Model = FishOmniTextModel  # type: ignore[attr-defined]
    sys.modules[mod_name] = shim


def decode_base64_audio(data: str) -> bytes:
    cleaned = data.strip()
    if cleaned.startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1]
    try:
        return base64.b64decode(cleaned)
    except Exception as exc:
        raise ThinkerHttpError(400, "invalid_audio_base64", f"Invalid base64 audio data: {exc}") from exc


def prepare_messages_and_audio(
    raw_messages: Any,
    *,
    max_audio_duration_sec: float = MAX_AUDIO_DURATION_SEC,
) -> tuple[list[dict[str, Any]], list[Any], float]:
    """Normalize OpenAI chat messages, decode any input_audio parts, and replace them with audio pad tokens."""
    if not isinstance(raw_messages, list) or len(raw_messages) == 0:
        raise ThinkerHttpError(400, "invalid_messages", "messages must be a non-empty array")

    normalized_messages: list[dict[str, Any]] = []
    audio_pcms: list[Any] = []
    total_audio_duration = 0.0

    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            raise ThinkerHttpError(400, "invalid_messages", f"messages[{idx}] must be an object")
        role = str(msg.get("role") or "").strip()
        if not role:
            raise ThinkerHttpError(400, "invalid_messages", f"messages[{idx}].role is required")

        content = msg.get("content")
        out_msg: dict[str, Any] = {k: v for k, v in msg.items() if k != "content"}

        if content is None:
            out_msg["content"] = ""
        elif isinstance(content, str):
            out_msg["content"] = content
        elif isinstance(content, list):
            parts_text: list[str] = []
            for p_idx, part in enumerate(content):
                if isinstance(part, str):
                    parts_text.append(part)
                    continue
                if not isinstance(part, dict):
                    raise ThinkerHttpError(
                        400,
                        "invalid_messages",
                        f"messages[{idx}].content[{p_idx}] must be an object or string",
                    )
                p_type = str(part.get("type") or "").strip()
                if p_type == "text":
                    parts_text.append(str(part.get("text") or ""))
                elif p_type == "input_audio":
                    audio_obj = part.get("input_audio")
                    if not isinstance(audio_obj, dict) or not isinstance(audio_obj.get("data"), str):
                        raise ThinkerHttpError(
                            400,
                            "invalid_audio",
                            f"messages[{idx}].content[{p_idx}].input_audio.data must be a base64 string",
                        )
                    raw_bytes = decode_base64_audio(audio_obj["data"])
                    try:
                        pcm, dur_sec = decode_audio_bytes(raw_bytes)
                    except Exception as exc:
                        raise ThinkerHttpError(
                            400, "invalid_audio", f"Failed to decode audio clip: {exc}"
                        ) from exc
                    total_audio_duration += dur_sec
                    if total_audio_duration > max_audio_duration_sec:
                        raise ThinkerHttpError(
                            400,
                            "audio_too_long",
                            f"Total audio duration ({total_audio_duration:.2f}s) exceeds maximum allowed {max_audio_duration_sec:.0f}s.",
                            {
                                "maxDurationSec": max_audio_duration_sec,
                                "durationSec": round(total_audio_duration, 3),
                            },
                        )
                    n_audio_tokens = out_len_for_pcm_len(int(len(pcm)))
                    audio_pcms.append(pcm)
                    parts_text.append(
                        "<|audio_start|>" + ("<|audio_pad|>" * n_audio_tokens) + "<|audio_end|>"
                    )
                else:
                    raise ThinkerHttpError(
                        400,
                        "unsupported_content_part",
                        f"Unsupported content part type: {p_type!r}",
                    )
            out_msg["content"] = "\n".join(p for p in parts_text if p)
        else:
            raise ThinkerHttpError(
                400,
                "invalid_messages",
                f"messages[{idx}].content must be a string, array, or null",
            )

        normalized_messages.append(out_msg)

    return normalized_messages, audio_pcms, total_audio_duration


def extract_enable_thinking(payload: dict[str, Any]) -> bool:
    chat_kwargs = payload.get("chat_template_kwargs")
    if isinstance(chat_kwargs, dict) and "enable_thinking" in chat_kwargs:
        return bool(chat_kwargs["enable_thinking"])
    if "enable_thinking" in payload:
        return bool(payload["enable_thinking"])
    return True


@dataclass
class LoadedThinkerBundle:
    model: Any
    tokenizer: Any
    encoder: Any


@dataclass
class MlxFishThinkerState:
    weight_dir: str
    model_id: str
    max_audio_duration_sec: float = MAX_AUDIO_DURATION_SEC
    loaded_bundles: dict[str, LoadedThinkerBundle] = field(default_factory=dict)
    loaded_keys: set[str] = field(default_factory=set)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def ensure_loaded(
        self,
        *,
        weight_dir: str | None = None,
        model_id: str | None = None,
        loader_fn: Any = None,
    ) -> LoadedThinkerBundle:
        target_dir = (weight_dir or self.weight_dir).strip()
        target_id = (model_id or self.model_id).strip()
        bundle = self.loaded_bundles.get(target_dir)
        if bundle is None:
            if loader_fn is None:
                bundle = load_thinker_bundle(target_dir)
            else:
                bundle = loader_fn(target_dir)
            self.loaded_bundles[target_dir] = bundle
            self.loaded_keys.add(target_id)
        return bundle

    def unload(self) -> None:
        self.loaded_bundles.clear()
        self.loaded_keys.clear()
        clear_mlx_cache()

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "driver": "mlx-fish-thinker",
            "loadedModels": sorted(self.loaded_keys),
            "vramMb": current_vram_mb(bool(self.loaded_bundles)),
        }


def load_thinker_bundle(weight_dir: str) -> LoadedThinkerBundle:
    register_fish_omni_shim()
    from mlx_lm import load as mlx_lm_load  # type: ignore[import-not-found]
    from transformers import AutoTokenizer  # type: ignore[import-not-found]
    from audio_encoder import load_encoder  # type: ignore[import-not-found]

    encoder_path = os.path.join(weight_dir, "audio_encoder.safetensors")
    if not os.path.isfile(encoder_path):
        raise FileNotFoundError(f"audio_encoder.safetensors not found in {weight_dir}")

    tokenizer = AutoTokenizer.from_pretrained(weight_dir, local_files_only=True)
    model, _ = mlx_lm_load(weight_dir)
    encoder = load_encoder(encoder_path)
    return LoadedThinkerBundle(model=model, tokenizer=tokenizer, encoder=encoder)


def _sample_next_token(
    logits: Any,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Any:
    import mlx.core as mx  # type: ignore[import-not-found]

    if temperature <= 0.0:
        return mx.argmax(logits, axis=-1)
    try:
        from mlx_lm.sample_utils import make_sampler  # type: ignore[import-not-found]

        sampler = make_sampler(temp=temperature, top_p=top_p, top_k=max(0, top_k))
        return sampler(logits)
    except Exception:
        return mx.argmax(logits, axis=-1)


def _generate_tokens_mlx(
    bundle: LoadedThinkerBundle,
    prompt_ids: list[int],
    audio_pcms: list[Any],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Iterator[int]:
    import mlx.core as mx  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    from mlx_lm.models.cache import make_prompt_cache  # type: ignore[import-not-found]

    model = bundle.model
    lm = getattr(model, "language_model", model)
    lm_inner = getattr(lm, "model", lm)

    ids_mx = mx.array(prompt_ids)[None]
    emb = lm_inner.embed_tokens(ids_mx)

    if audio_pcms:
        encoded_parts = []
        for pcm in audio_pcms:
            feats = bundle.encoder(mx.array(log_mel(pcm)))
            mx.eval(feats)
            encoded_parts.append(feats)
        all_audio_feats = (
            mx.concatenate(encoded_parts, axis=0) if len(encoded_parts) > 1 else encoded_parts[0]
        )
        ids_np = np.array(prompt_ids)
        mask = ids_np == AUDIO_PAD_TOKEN_ID
        total_audio_tokens = int(all_audio_feats.shape[0])
        if total_audio_tokens > 0 and bool(mask.any()):
            sel = np.clip(np.cumsum(mask) - 1, 0, total_audio_tokens - 1)
            emb = mx.where(mx.array(mask)[None, :, None], all_audio_feats[mx.array(sel)][None], emb)

    cache = make_prompt_cache(model)
    eos_id = getattr(bundle.tokenizer, "eos_token_id", None)
    eos_ids = {EOS_TOKEN_ID}
    if isinstance(eos_id, int):
        eos_ids.add(eos_id)

    logits = model(ids_mx, cache=cache, input_embeddings=emb)[:, -1, :]
    y = _sample_next_token(logits, temperature=temperature, top_p=top_p, top_k=top_k)
    mx.eval(y)

    generated = 0
    while generated < max_tokens:
        tok_id = int(y.item())
        if tok_id in eos_ids:
            break
        yield tok_id
        generated += 1
        if generated >= max_tokens:
            break
        logits = model(y[:, None], cache=cache)[:, -1, :]
        y = _sample_next_token(logits, temperature=temperature, top_p=top_p, top_k=top_k)
        mx.eval(y)


def run_chat_completion(
    state: MlxFishThinkerState,
    payload: dict[str, Any],
    *,
    loader_fn: Any = None,
    generator_fn: Any = None,
) -> tuple[dict[str, Any], float, float]:
    """Execute a non-streaming chat completion request and return (response_json, decode_ms, audio_duration_sec)."""
    messages, audio_pcms, audio_duration_sec = prepare_messages_and_audio(
        payload.get("messages"),
        max_audio_duration_sec=state.max_audio_duration_sec,
    )
    bundle = state.ensure_loaded(
        weight_dir=payload.get("weight_dir"),
        model_id=payload.get("model"),
        loader_fn=loader_fn,
    )

    enable_thinking = extract_enable_thinking(payload)
    max_tokens = max(1, min(8192, int(payload.get("max_tokens") or 512)))
    temperature = float(payload.get("temperature") if payload.get("temperature") is not None else 0.6)
    top_p = float(payload.get("top_p") if payload.get("top_p") is not None else 0.9)
    top_k = int(payload.get("top_k") if payload.get("top_k") is not None else 30)
    tools = payload.get("tools") if isinstance(payload.get("tools"), list) else None

    template_kwargs: dict[str, Any] = {
        "add_generation_prompt": True,
        "tokenize": False,
        "enable_thinking": enable_thinking,
    }
    if tools:
        template_kwargs["tools"] = tools

    try:
        prompt_text = bundle.tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        template_kwargs.pop("enable_thinking", None)
        prompt_text = bundle.tokenizer.apply_chat_template(messages, **template_kwargs)

    prompt_ids: list[int] = list(bundle.tokenizer(prompt_text, add_special_tokens=False)["input_ids"])

    gen = generator_fn or _generate_tokens_mlx
    started = time.perf_counter()
    first_token_ms: float | None = None
    output_ids: list[int] = []

    for tok_id in gen(
        bundle,
        prompt_ids,
        audio_pcms,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    ):
        if first_token_ms is None:
            first_token_ms = (time.perf_counter() - started) * 1000.0
        output_ids.append(tok_id)

    decode_ms = (time.perf_counter() - started) * 1000.0
    content = bundle.tokenizer.decode(output_ids, skip_special_tokens=False)
    finish_reason = "length" if len(output_ids) >= max_tokens else "stop"

    response_model = str(payload.get("model") or state.model_id)
    resp = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:20]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": response_model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(output_ids),
            "total_tokens": len(prompt_ids) + len(output_ids),
        },
        "kiwy": {
            "audioDurationSec": round(audio_duration_sec, 3),
            "ttftMs": round(first_token_ms if first_token_ms is not None else decode_ms, 2),
            "decodeMs": round(decode_ms, 2),
        },
    }
    return resp, decode_ms, audio_duration_sec


def stream_chat_completion(
    state: MlxFishThinkerState,
    payload: dict[str, Any],
    *,
    loader_fn: Any = None,
    generator_fn: Any = None,
) -> Iterator[str]:
    """Yield OpenAI SSE data lines for streaming /v1/chat/completions."""
    messages, audio_pcms, _audio_duration_sec = prepare_messages_and_audio(
        payload.get("messages"),
        max_audio_duration_sec=state.max_audio_duration_sec,
    )
    bundle = state.ensure_loaded(
        weight_dir=payload.get("weight_dir"),
        model_id=payload.get("model"),
        loader_fn=loader_fn,
    )

    enable_thinking = extract_enable_thinking(payload)
    max_tokens = max(1, min(8192, int(payload.get("max_tokens") or 512)))
    temperature = float(payload.get("temperature") if payload.get("temperature") is not None else 0.6)
    top_p = float(payload.get("top_p") if payload.get("top_p") is not None else 0.9)
    top_k = int(payload.get("top_k") if payload.get("top_k") is not None else 30)
    tools = payload.get("tools") if isinstance(payload.get("tools"), list) else None

    template_kwargs: dict[str, Any] = {
        "add_generation_prompt": True,
        "tokenize": False,
        "enable_thinking": enable_thinking,
    }
    if tools:
        template_kwargs["tools"] = tools

    try:
        prompt_text = bundle.tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        template_kwargs.pop("enable_thinking", None)
        prompt_text = bundle.tokenizer.apply_chat_template(messages, **template_kwargs)

    prompt_ids: list[int] = list(bundle.tokenizer(prompt_text, add_special_tokens=False)["input_ids"])

    chat_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
    created = int(time.time())
    response_model = str(payload.get("model") or state.model_id)
    gen = generator_fn or _generate_tokens_mlx

    yield f"data: {json.dumps({'id': chat_id, 'object': 'chat.completion.chunk', 'created': created, 'model': response_model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"

    output_ids: list[int] = []
    emitted_text = ""
    for tok_id in gen(
        bundle,
        prompt_ids,
        audio_pcms,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    ):
        output_ids.append(tok_id)
        decoded = bundle.tokenizer.decode(output_ids, skip_special_tokens=False)
        delta_text = decoded[len(emitted_text) :]
        if delta_text and not delta_text.endswith("\ufffd"):
            emitted_text = decoded
            chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": response_model,
                "choices": [{"index": 0, "delta": {"content": delta_text}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    final_decoded = bundle.tokenizer.decode(output_ids, skip_special_tokens=False)
    tail = final_decoded[len(emitted_text) :]
    if tail:
        chunk = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": response_model,
            "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    finish_reason = "length" if len(output_ids) >= max_tokens else "stop"
    done_chunk = {
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": response_model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    yield f"data: {json.dumps(done_chunk)}\n\n"
    yield "data: [DONE]\n\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kiwy Fish Realtime1-Mini-Thinker MLX worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--weight-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--max-audio-duration-sec", type=float, default=MAX_AUDIO_DURATION_SEC)
    return parser


def create_app(state: MlxFishThinkerState) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI(title="kiwy-mlx-fish-thinker")
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kiwy-thinker-mlx")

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

    async def chat_completions(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"code": "invalid_json", "message": f"Invalid JSON body: {exc}"}},
            )

        if bool(body.get("stream")):
            try:
                # Validate inputs eagerly before opening SSE stream
                prepare_messages_and_audio(
                    body.get("messages"),
                    max_audio_duration_sec=state.max_audio_duration_sec,
                )
            except ThinkerHttpError as exc:
                return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

            async def event_stream():
                async with state.lock:
                    loop = asyncio.get_running_loop()
                    queue: asyncio.Queue[str | None | Exception] = asyncio.Queue()

                    def _produce() -> None:
                        try:
                            for line in stream_chat_completion(state, body):
                                loop.call_soon_threadsafe(queue.put_nowait, line)
                        except Exception as exc:
                            loop.call_soon_threadsafe(queue.put_nowait, exc)
                        finally:
                            loop.call_soon_threadsafe(queue.put_nowait, None)

                    task = asyncio.create_task(run_mlx(_produce))
                    try:
                        while True:
                            item = await queue.get()
                            if item is None:
                                break
                            if isinstance(item, Exception):
                                err_payload = {"error": {"code": "stream_error", "message": str(item)}}
                                yield f"data: {json.dumps(err_payload)}\n\n"
                                break
                            yield item
                    finally:
                        await task

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        try:
            async with state.lock:
                resp, decode_ms, _audio_dur = await run_mlx(run_chat_completion, state, body)
        except ThinkerHttpError as exc:
            return JSONResponse(status_code=exc.status_code, content=exc.to_payload())
        return JSONResponse(
            content=resp,
            headers={"X-Decode-Ms": f"{decode_ms:.2f}"},
        )

    chat_completions.__annotations__ = {"request": Request, "return": Any}
    app.add_api_route("/v1/chat/completions", chat_completions, methods=["POST"])

    return app


def main() -> None:
    args = build_arg_parser().parse_args()
    import uvicorn  # type: ignore[import-not-found]

    state = MlxFishThinkerState(
        weight_dir=args.weight_dir,
        model_id=args.model_id,
        max_audio_duration_sec=args.max_audio_duration_sec,
    )
    uvicorn.run(create_app(state), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
