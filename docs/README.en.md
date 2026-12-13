<p align="center">
  <img src="../assets/brand/icon-rounded.png" alt="Kiwy" width="128" height="128" />
</p>
<h1 align="center">Kiwy</h1>
<p align="center">Local-first self-hosted STT &amp; TTS model management platform and unified loopback gateway.</p>
<p align="center"><a href="../README.md">简体中文</a></p>

## What it does

Kiwy is a local-only, loopback (`127.0.0.1`) control plane and OpenAI-compatible audio gateway designed as an "audio Magpie" for self-hosted speech models. It unifies heterogeneous local inference backends (`mlx-whisper`, `mlx-audio` for Qwen3-ASR / Cohere Transcribe 2, Fish Audio Drama 3, and future lightweight TTS or streaming STT engines) under a single weight registry, disk accounting ledger, voice profile store, and usage audit console—replacing scattered per-project glue scripts.

## Features

- **Unified weight store with zero path leakage**: Manages weights exclusively under `~/.kiwy/weights/` with atomic install, legacy migration, verification, revision/quantization upgrades, clean deletion, and orphan blob GC. Callers address models solely by logical IDs or aliases (`stt/default`, `tts/default`) and never see host filesystem paths.
- **Multi-kind coexistence with isolated workers**: Co-hosts lightweight pinned models and heavy exclusive models on the same machine. A pure-TypeScript control plane orchestrates isolated per-engine `uv` worker subprocesses to prevent dependency conflicts, backed by idle TTL unloading and pre-launch memory guards.
- **OpenAI-compatible data plane with honest capabilities**: Exposes `GET /v1/models`, `POST /v1/audio/transcriptions`, and `POST /v1/audio/speech` with `X-Decode-Ms` telemetry and explicit capability declarations—never faking streaming on batch models—for seamless integration with `speedo`, `magpie`, `roso`, and local agents.
- **Voice profile library and long-form async jobs**: Centralizes reference cloning audio and SHA-256-verified transcripts (with one-click local STT draft transcription), plus resumable long-form TTS pipelines with post-processing and local ASR diff checks.
- **Disk accounting and usage analytics dashboard**: Built with `@nocoo/basalt` MVVM to track deduplicated disk usage across weights, runtimes, voices, and job artifacts alongside per-model invocation history, RTFx, and cold-model visibility.

## Quick Start

```bash
bun install
bun run hooks:install
bun run dev
```

Open the local dashboard at `https://kiwy.dev.hexly.ai` (`127.0.0.1:7070`); the OpenAI-compatible loopback API listens on `http://127.0.0.1:37070/v1`.

Common CLI and verification commands:

```bash
bun run kiwy -- status
bun run kiwy -- migrate-legacy --dry-run
bun run check && bun run test:unit && bun run test:workers && bun run test:integration
bun run build && bun run test:package && bun run test:e2e
```

## Stack

- **Control plane & gateway**: Bun + TypeScript + `bun:sqlite` (WAL)
- **Web dashboard**: React 19 + Vite + Tailwind CSS v4 + `@nocoo/basalt` (strict MVVM) + Recharts
- **Local inference workers**: Standardized isolated Python (`uv`, `mlx-whisper`, `mlx-audio`) and extensible native binary drivers
- **Local HTTPS reverse proxy**: Caddy (`https://kiwy.dev.hexly.ai` → `127.0.0.1:7070`, daemon `127.0.0.1:37070`)

## Documentation

- [Architecture, Unified Weight Store, and Dashboard Design](01-architecture.md)
- [Protocols, Heterogeneous Drivers, and Weight Lifecycle](02-protocols-drivers-and-weight-lifecycle.md)
- [Quality Slots, CI/Versioning, and Phased Roadmap](03-quality-ci-versioning-and-roadmap.md)
- [Local Migration Ledger & Consumer Migration Guide](04-consumer-migration-guide.md)
- [Project Engineering Handbook (AGENTS.md)](../AGENTS.md)
- [Accident Log (Retrospective.md)](../Retrospective.md)

## License

Licensed under the [MIT License](../LICENSE). Third-party model weights managed by Kiwy remain governed by their respective upstream licenses (e.g., Apache-2.0, MIT, Fish Audio Community License), which are displayed explicitly in the model registry.
