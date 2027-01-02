# Changelog

All notable changes to Kiwy are documented in this file.

## [0.3.1] - 2027-01-02

### Changed

- **Basalt `3.10.5` Upgrade & Responsive Mobile Shell**: Upgraded `@nocoo/basalt` to `^3.10.5`, switched `AppFrame` from `layout="workspace"` to default responsive `<AppShell>` with `hidden shrink-0 md:flex` desktop rail, persistent `<SidebarDrawer>`, `<AppHeaderMenuButton className="md:hidden" />`, `<SidebarToggle mode="dismiss" />`, direct `<ContentIsland>`, `titleAs="span"`, L0 `html` background / `min-height: 100%`, and light/dark `theme-color` metadata (`a86011c`).
- **Basalt 6-Zone Compliance & Mobile Narrow-Viewport Polish**: Stripped private Basalt CSS overrides, redundant `shrink-0 whitespace-nowrap` and `TabsTrigger` overrides, adopted native `PageHeader`, `Link`, `Button`, and surface `SegmentControl`, and added `min-w-0` / responsive stacking across forms, alias bindings, and telemetry panels for zero overflow down to `320px` (`0a32dfc`, `20ddb28`, `cf6936f`, `961588d`, `522a9af`, `a86011c`).
- **Toolchain & Dependency Updates**: Updated `@playwright/test` (`1.66.1`), `@vitejs/plugin-react` (`6.4.0`), `vite` (`8.4.6`), `@types/react` (`19.3.4`), and `@types/bun` (`^1.5.0`) (`6fc7a3e`–`952d50e`).

## [0.3.0] - 2026-12-23

### Added

- **Continuous ECAPA Centroid Refresh & Anti-Pollution Slot Drift Splitting**: Added voiced-RMS filtering, founding anchor retention, hybrid `0.5 * mean + 0.5 * max_proto` scoring, exponential continuous centroid refresh past initial warmup, and automatic Nemotron slot sub-run splitting (`e{epoch}:s{slot}#v{sub}`) when a slot drifts to a different speaker mid-epoch, calibrated across real multi-speaker meetings (`cbc964a`).
- **Packet-Size Invariant Silence-Aware Epoch Rotation**: Added silence-aware epoch recycling in the 40m–50m window with per-10ms-frame threshold checks and deterministic tail PCM re-feeding so epoch boundaries stay identical across arbitrary incoming packet sizes (`cbc964a`, `469b192`).

### Fixed

- Use macOS physical memory footprint metrics and cap MLX Whisper weight cache growth (`d60c655`).
- Sync Python lint targets with `voice_verifier.py` and bump `base-ci` to `v2026.29` (`f205d7d`, `74facfd`).

## [0.2.0] - 2026-12-22

### Added

- **Sample-Indexed Diarization Batches & ECAPA-TDNN Voice Verifier**: Upgraded `mlx-audio-diarizer` to emit sample-indexed activity intervals (`[lo, hi, run]`) with epoch-qualified slot keys (`e{epoch}:s{slot}`) over both batch (`POST /v1/audio/diarization`) and realtime binary streaming (`WS /v1/audio/diarization/realtime`), paired with an ECAPA-TDNN (`SpeechBrain-ECAPA-VoxCeleb-20M-MLX`) voice verifier for cross-epoch speaker persistence, overlap quarantine, and 3-way conflict resolution (`f2e47bc`, `d49587d`, `7de52a0`).
- **Low-Memory Dual-Port Production Starter**: Added `scripts/start.ts` (`bun --smol scripts/start.ts`) serving both the API daemon (`:37070`) and pre-built Web UI (`:7070`) in a single process (`fe1c330`).
- **Auto-Refresh Runtime State on Unload**: Automatically refresh Web UI runtime status when workers unload (`8e07c3c`).

### Performance

- Cut idle polling frequency and cache runtime disk footprint calculations in `WeightManager` (`fac1105`).

### Fixed

- Reap idle MLX runtimes on a periodic 5-minute sweep timer and expanded HTTP/WebSocket unit test coverage to `99.0%` functions / `98.5%` lines (`a786cbc`).

## [0.1.4] - 2026-12-20

### Changed

- Upgrade `@nocoo/basalt` to `3.7.0` and adopt structured `SidebarItem` and static `SidebarCard` controls in `AppFrame` (`9ffe099`).

## [0.1.3] - 2026-12-19

### Changed

- Migrate formatting, linting, and typechecking from Biome and `tsc` to Bun 1.5 (`bun fmt`, `bun lint`, `bun check`), remove `biome.json`, `@biomejs/biome`, and `typescript`, and format/lint workspace files (`6d01b59`).
- Bump `nocoo/base-ci` from `v2026.27` to `v2026.28` and switch `S1`/`S2`/`L1` CI jobs to `bun-check`, `bun-lint-fmt`, and `bun-test` with `90/90` aggregate lines/functions coverage (`6d01b59`).

## [0.1.2] - 2026-12-19

### Changed

- Bump `nocoo/base-ci` from `v2026.26` to `v2026.27` and CI `NODE_VERSION` to `26.15.1` (CVE-2026-143945).
- Preserve and validate decision criteria in `jev` and refine telemetry charts, colors, and animations since `0.1.1`.

## [0.1.1] - 2026-12-16

### Fixed

- Pin MLX execution (`run_mlx`), WebSocket session resets, and `/internal/unload` across all 9 MLX workers to dedicated `ThreadPoolExecutor(max_workers=1)` executors, resolving `RuntimeError: There is no Stream(gpu, N) in current thread.` under back-to-back streaming requests (`8da3573`).
- Materialize lazy MLX encoder RoPE/mask constants and special token embeddings during `MlxAtdModel` initialization prior to `mx.compile`, and add structured WebSocket error handling in `mlx-fish-atd` (`8da3573`).
- Deduplicate concurrent `RuntimeManager.startRuntime` / `acquireStream` calls per `runtimeId` with a single-flight in-flight lock so dual-track WebSocket handshakes never double-spawn a worker on the same port (`96f11b4`).
- Bound the `Worker Log Stream` container in `ResourcesView` to fill remaining card height without expanding the grid row (`57f1e05`, `1ef6a6c`).
- Prevent memory allocation donut clipping in `ResourcesView` (`860188b`).
- Bind FastAPI WebSocket annotations and await worker process exit cleanly in `mlx-audio-diarizer` (`a38526c`).
- Match short and full Git SHA revisions accurately in weight upgrade detection (`0bfef61`).
- Widen weight upgrade dialog, replace icons in place while loading, refine toast typography/icons, and align table actions/traffic-light badges (`f536287`, `5de3e8f`, `43114aa`, `0419434`, `ec9e316`).

### Added

- Native MLX Fish Realtime1-Mini-ATD worker (`mlx-fish-atd`), batch `/v1/audio/turn-detection` and WebSocket `/v1/audio/turn-detection/realtime` APIs, public Hugging Face MLX catalog wiring, and `kiwy-fish-atd-release` runbook (`8b7b19a`, `45dfcf6`, `8f3d9e9`).
- Fish S2 Pro TTS (`tts/fast`), Fish Thinker audio chat (`/v1/chat/completions` sync + SSE), Qwen3-ForcedAligner (`/v1/audio/alignments`), Audio-Jev (`/v1/audio/decisions`), and streaming/batch diarization (`/v1/audio/diarization`, `/v1/audio/diarization/realtime`) (`556c91d`, `555ceb2`, `005ac60`).
- `/v1/audio/speech` support for `seed`, `max_tokens`, explicit `chunks`, speakable-character guard, and `X-Kiwy-Hit-Max-Tokens` / `X-Kiwy-Generated-Frames` response headers (`e09620f`).
- Local Resources & Telemetry dashboard (`/resources`) with dual-axis RSS/CPU `ComposedChart`, memory allocation donut, active workloads inspector, worker log stream, Basalt default chart palette, and smooth chart update animations (`481acc2`, `e5d1fcd`, `9d0ea3f`, `9ebe5be`).
- Dedicated `/jobs` and `/usage` views, multi-series `Calls by Model` time-series chart, sortable `Models` table with dedicated color-coded `Type` column, weight upgrade dialog with Agent prompt copy, and semantic toast icons (`090d8fd`, `0dafca6`, `3af0b44`, `000f6ac`, `97108ef`, `e6752e2`, `41d3637`).
- Repo-local skills (`kiwy-gateway`, `kiwy-models`, `kiwy-fish-atd-release`) and Kiwy brand logo/favicon assets (`2f20710`, `03e265b`, `ea658c4`).

### Changed

- Derive Web UI fallback version directly from root `package.json` and synchronize workspace/worker manifest versions to `0.1.1`.

## [0.1.0] - 2026-12-13

- Initial Kiwy local-first self-hosted audio ML platform scaffold: Bun control plane (`bun:sqlite` WAL), weight store with deduplicated disk accounting and atomic GC, isolated `uv` workers, OpenAI-compatible loopback `/v1/*` API, Basalt MVVM web dashboard, CLI, and quality-slots CI.
