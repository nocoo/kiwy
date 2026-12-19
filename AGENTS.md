# Kiwy

Local-first self-hosted audio ML platform (STT, TTS, alignment, diarization, audio decision & chat): unified weight store, isolated workers, OpenAI-compatible loopback API, and Basalt MVVM UI on Bun + React 19.
Docs: [README](README.md) · [Architecture](docs/01-architecture.md) · [Protocols & Weights](docs/02-protocols-drivers-and-weight-lifecycle.md) · [Quality & Roadmap](docs/03-quality-ci-versioning-and-roadmap.md) · [Consumer Migration](docs/04-consumer-migration-guide.md) · [Retrospective](Retrospective.md)

## Commands & Pitfalls

- Dev: `bun run dev` (`https://kiwy.dev.hexly.ai`, `:7070` + daemon `:37070`); hooks: `bun run hooks:install`; runtimes: `bun run runtimes:setup`.
- Fresh setup: run `bun run runtimes:setup`, then use `kiwy-models` skill to fetch HF snapshots and register `BUILTIN_CATALOG` models.
- CLI: `bun run kiwy -- <serve|status|models|weights|voices|smoke|migrate-legacy --dry-run>`.
- E2E order: `bun run build` before `bun run test:e2e`; never build inside E2E (`:17070` / `:27070`, `KIWY_MOCK_WORKERS=1`).
- Worker venvs: never `mv` `.venv/` across paths; rebuild via `bun run runtimes:setup` (or `bash scripts/setup-runtimes.sh <runtime-id>`).

## Invariants

- Own weights in `KIWY_HOME/weights/`; never expose host weight/voice paths in `/v1/*` or downstream configs.
- Bind `127.0.0.1` without auth; silently accept `Authorization: Bearer` for OpenAI SDKs.
- Keep Control Plane Bun TS (`bun:sqlite` WAL); isolate all 10 Python workers (`mlx-*`, `fish-drama`) in `uv` venvs.
- Sync model/runtime changes across `packages/core/src/catalog.ts`, `scripts/setup-runtimes.sh`, `AGENTS.md`, and `kiwy-{models,gateway}` skills.
- Declare `capabilities` honestly: no fake streaming on batch STT; surface ignored params via `X-Kiwy-Warnings`.
- Keep native TTS sample rate unless requested; guard sync `/v1/audio/speech` and route long scripts to `/api/jobs/tts`.
- Measure disk usage by deduplicated inodes and atomically GC unreferenced HF blobs on weight deletion.
- Enforce MVVM in `packages/web` (`@nocoo/basalt`): zero-DOM `*.state.ts` ViewModels; Views without raw controls or `fetch`.
- Keep root `package.json` `version` (`X.Y.Z`) synced to `/api/live`, Sidebar `vX.Y.Z`, and CLI `--version`.
- Isolate tests from `~/.kiwy/` and dev ports: L1/L3 use `KIWY_HOME=mkdtempSync` + port `0`; L4 uses `KIWY_MOCK_WORKERS=1`.

## Quality Exceptions

Follows `system1-quality` ([quality-slots.yml](.github/workflows/quality-slots.yml); local-only, no CD).

- `S2 Lint`: native `bun lint` lacks Biome's `css/*`, `html/*`, `performance/noDelete`, and `security.noSecrets` rules (secret scanning is enforced by G1 `gitleaks`).
- `L1 Unit`: aggregate `90/90` lines/functions via `base-ci` `bun-test` (`lcov_gate.ts`, no `BRF/BRH` branch records in Bun LCOV) on core, shared, and ViewModels (excludes `.tsx`, types, barrels, CLI entrypoint, `mock.ts`, and `services/`), plus mock Python worker tests.
- `L2 Runtime`: `N/A` (Bun local daemon); real MLX smoke and legacy migration are `manual`.

## Skills

- `kiwy-gateway` ([SKILL.md](.agents/skills/kiwy-gateway/SKILL.md)): operate loopback audio gateway, voices, async jobs, and consumer onboarding.
- `kiwy-models` ([SKILL.md](.agents/skills/kiwy-models/SKILL.md)): bootstrap fresh models/weights, view catalog, upgrade/GC weights, add/remove models.
- `kiwy-fish-atd-release` ([SKILL.md](.agents/skills/kiwy-fish-atd-release/SKILL.md)): sync, prune/quantize, verify, and publish Fish ATD MLX to HF.

## Resources & Isolation

| Lane | Endpoint / State | Boundary |
| --- | --- | --- |
| Dev | `:7070` (`kiwy.dev.hexly.ai`), `:37070`, `~/.kiwy/` | Daily weights, DB, voices, jobs |
| Workers | `127.0.0.1:18180–18299`, `~/.kiwy/runtimes/` | 10 isolated `uv` workers |
| Tests | L1/L3: port `0` + `mkdtempSync`; L4: `:17070`/`:27070` | Synthetic WAV & mock workers |
