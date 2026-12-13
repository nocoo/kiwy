# Kiwy

Local-first self-hosted STT & TTS platform: unified weight store, isolated workers, OpenAI-compatible loopback API, and Basalt MVVM UI on Bun + React 19.
Docs: [README](README.md) · [Architecture](docs/01-architecture.md) · [Protocols & Weights](docs/02-protocols-drivers-and-weight-lifecycle.md) · [Quality & Roadmap](docs/03-quality-ci-versioning-and-roadmap.md) · [Retrospective](Retrospective.md)

## Commands & Pitfalls

- Dev (M1+): `https://kiwy.dev.hexly.ai` (`:7070`) + daemon `:37070`; weights/state live in `~/.kiwy/`.
- E2E (M2+): build `packages/web/dist` first; serve on `:17070` (`:27070` pre-push) with `KIWY_MOCK_WORKERS=1`.
- Worker venvs: never `mv` `.venv/` across paths; rebuild via `uv sync` under `~/.kiwy/runtimes/`.

## Invariants

- Own weights in `KIWY_HOME/weights/`; never expose host weight/voice paths in `/v1/*` or downstream configs.
- Bind `127.0.0.1` without auth; silently accept `Authorization: Bearer` for OpenAI SDKs.
- Keep Control Plane Bun TS (`bun:sqlite` WAL); isolate backends (`mlx-whisper`, `mlx-audio`, `fish-drama`) in `uv` workers.
- Declare `capabilities` honestly: no fake streaming on batch STT; surface ignored params via `X-Kiwy-Warnings`.
- Keep native TTS sample rate unless requested; guard sync `/v1/audio/speech` and route long scripts to `/api/jobs/tts`.
- Measure disk usage by deduplicated inodes and atomically GC unreferenced HF blobs on weight deletion.
- Enforce MVVM in `packages/web` (`@nocoo/basalt`): zero-DOM `*.state.ts` ViewModels; Views without raw controls or `fetch`.
- Keep root `package.json` `version` (`X.Y.Z`) synced to `/api/live`, Sidebar `vX.Y.Z`, and CLI `--version`.
- Isolate tests from `~/.kiwy/` and dev ports: L1/L3 use `KIWY_HOME=mkdtempSync` + port `0`; L4 uses `KIWY_MOCK_WORKERS=1`.

## Quality Exceptions

Follows `system1-quality` ([Quality & Roadmap](docs/03-quality-ci-versioning-and-roadmap.md); local-only, no CD).

- `L1 Unit`: `90/85` on core + ViewModels (excludes `.tsx`, types, barrels, mock), plus mock Python worker tests.
- `L2 Runtime`: `N/A` (Bun local daemon); real MLX smoke and legacy migration are `manual`.

## Resources & Isolation

| Lane | Endpoint / State | Boundary |
| --- | --- | --- |
| Dev | `:7070` (`kiwy.dev.hexly.ai`), `:37070`, `~/.kiwy/` | Daily weights, DB, voices, jobs |
| Workers | `127.0.0.1:18180–18299`, `~/.kiwy/runtimes/` | Isolated `uv` workers |
| Tests | L1/L3: port `0` + `mkdtempSync`; L4: `:17070`/`:27070` | Synthetic WAV & mock workers |
