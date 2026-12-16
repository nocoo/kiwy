# Retrospective

Accident narratives for this repo.

事故经过与根因只记在本文件；一次性事故到此为止。会复发的项目约束可往已有 `AGENTS.md` 追加一行；跨项目经验归全局规则，可确定性验证的预防措施落到测试或 hook。

## 2026-12-13 · `upstreamModelKey` field name triggered gitleaks `generic-api-key`

- **What happened**: Committing `packages/core/src/catalog.ts` failed the `pre-commit` `gitleaks` gate with 3 `generic-api-key` findings where the `upstreamModelKey` field was assigned hyphenated model slug literals.
- **Root cause**: Naming a non-secret model identifier field with the `*Key` suffix paired with hyphenated high-entropy model slugs matched gitleaks' generic key assignment heuristic.
- **Fix**: Renamed the schema column and TS property to `upstream_model_ref` / `upstreamModelRef` across shared types, SQLite store, and catalog without adding any gitleaks allowlist exceptions.

## 2026-12-13 · Duplicate `<h1>` across Basalt `AppHeader` and `PageHeader`

- **What happened**: All 5 Playwright E2E specs failed strict heading resolution because each view rendered two `<h1>` elements with the same page title—one inside `AppHeader` (`title={meta.title}`) and one inside `<PageHeader title="..." />`.
- **Root cause**: Passing `title` to `AppHeader` while already rendering a page-level `<PageHeader>` duplicated the document heading and violated single-`<h1>` accessibility semantics.
- **Fix**: Removed `title` from `AppHeader` in `AppFrame.tsx` so `AppHeader` renders breadcrumbs cleanly while `<PageHeader>` owns the single `<h1>` per page.

## 2026-12-13 · Real-machine migration: streaming WAV placeholder & FastAPI ForwardRef

- **What happened**: Live migration failed on `longlangmoyue.wav` (`chunk 'data' exceeds buffer length` with placeholder `0x7fffff9b`), and live MLX smoke failed in FastAPI routes with `PydanticUserError` (`ForwardRef('UploadFile')`) caused by `from __future__ import annotations` combined with local imports inside `create_app()`.
- **Fix**: Updated `parseWavBuffer` to resolve streaming `data` chunk placeholders (`>= 0x7fffff00` / `0xffffffff`) to EOF, switched worker endpoints to `app.add_api_route` with explicit `Request` annotations, and incorporated macOS `memory_pressure` into host available-memory accounting.

## 2026-12-14 · FastAPI WebSocket 403 under `from __future__ import annotations` & `stopRuntime` race

- **What happened**: Live WebSocket smoke on `mlx-audio-diarizer` returned `403 Forbidden` because `@app.websocket(...)` saw `websocket: "WebSocket"` (stringified by `from __future__ import annotations` with a function-local `WebSocket` import) instead of Starlette's `WebSocket` class; `restartRuntime` also probed `/health` before the old worker process exited.
- **Fix**: Registered `ws_diarize` via `app.add_api_websocket_route` with explicit `__annotations__ = {"websocket": WebSocket, "return": None}` and made `stopRuntime` await `proc.exited` (bounded by 2s) before returning.

## 2026-12-16 · MLX cross-thread `Stream(gpu, N)` crash in `mlx-fish-atd` under `asyncio.to_thread`

- **What happened**: During a live Rosō meeting, `mlx-fish-atd` ran cleanly for 97 seconds on a single WebSocket stream, then crashed with `RuntimeError: There is no Stream(gpu, 1) in current thread.` inside `MlxAtdModel.forward_chunk`, and crashed immediately on both reconnects.
- **Root cause**: `worker.py` dispatched MLX calls through `asyncio.to_thread` (Python's default multi-thread `ThreadPoolExecutor`), where a microsecond handoff race between `future.set_result()` and `_idle_semaphore.release()` spawned a second OS thread (`Stream(gpu, 2)`). `AtdAudioEncoder` (`_fixed_cos/_fixed_sin/_fixed_mask`), `MlxAtdModel` special embeddings, and Qwen3.5's hybrid KV/GDN cache all held unevaluated lazy `mx.array` graphs bound to Thread 1's `Stream(gpu, 1)`.
- **Fix**: Unified all 9 MLX workers onto dedicated `ThreadPoolExecutor(max_workers=1)` executors (`run_mlx`) covering model loading, inference, WS `reset`, and `/internal/unload`; materialized lazy constants in `atd_mlx.py` before `mx.compile`; added AST + runtime thread-affinity regression tests in `workers/tests/test_workers.py`.
