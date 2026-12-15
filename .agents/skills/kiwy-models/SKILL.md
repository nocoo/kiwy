---
name: kiwy-models
description: "Install, verify, upgrade, delete, and GC local STT/TTS model weights and isolated uv workers in Kiwy."
---

# Kiwy Weights, Runtimes & Model Onboarding

Kiwy owns all local STT/TTS model weights under `~/.kiwy/weights/` and isolates each Python inference engine in its own `uv` virtual environment under `~/.kiwy/runtimes/`.

## Storage & Residency Architecture

- **Weights (`~/.kiwy/weights/`)**: Immutable SHA-256-verified snapshots and deduplicated HF blobs. Disk usage is measured by deduplicated inodes; deleting a model or snapshot previews reclaimable bytes and atomically GCs unreferenced blobs.
- **Runtimes (`~/.kiwy/runtimes/<runtime-id>/.venv`)**: Isolated Python 3.12 `uv` environments listening on `127.0.0.1:18180–18299`, spawned and supervised by the Bun TypeScript Control Plane.
- **Residency policies**:
  - `pinned`: Lightweight STT runtime kept warm (e.g. `mlx-whisper` on `:18180`).
  - `ondemand`: Started on first request and reaped after idle TTL (e.g. `mlx-audio-qwen3` on `:18181`, `mlx-audio-cohere` on `:18182`, `mlx-audio-aligner` on `:18184`, `mlx-audio-jev` on `:18185`, `mlx-audio-diarizer` on `:18186`, `mlx-audio-tts` on `:18187`, `mlx-fish-thinker` on `:18188`; active WS streams protect `mlx-audio-diarizer` from eviction).
  - `exclusive`: Heavy TTS runtime (`fish-drama` on `:18183`, ~44 GiB RAM) that evicts idle `ondemand` workers and checks macOS `memory_pressure` before launch.

## Daily Weight & Runtime Maintenance

Run from `/Users/nocoo/workspace/personal/kiwy`:

```sh
bun run kiwy -- status                       # Summary of models, weights, voices, and reclaimable space
bun run kiwy -- weights list                 # Inspect weight assets, revisions, and verified status
bun run kiwy -- weights verify <asset-id>    # Re-verify SHA-256 manifest integrity
bun run kiwy -- weights gc                   # Atomically GC orphan blobs and aborted staging dirs
bun run runtimes:setup                       # Idempotently create or rebuild ~/.kiwy/runtimes/* .venvs
```

Critical runtime pitfall:
- **Never `mv` a `.venv/` across directories** (shebangs hardcode the original path). Always rebuild in place via `uv sync` or `bun run runtimes:setup`.

## SOP — Onboard a New Local Model or Worker Backend

1. **Reuse an existing worker or add a new one under `workers/<backend>/`**:
   - Implement the standardized loopback worker HTTP contract (`GET /health`, `POST /transcribe` or `POST /synthesize`) and add mock contract tests in `workers/tests/test_workers.py`.
   - Register the runtime setup in `scripts/setup-runtimes.ts` (`bun run runtimes:setup`).
2. **Register catalog metadata & driver**:
   - Add model definition, logical aliases, honest `capabilities` (`batch`, `streaming`, `wordTimestamps`, `hotwords`, `nativeSampleRate`), and residency policy in `packages/core/src/catalog.ts` and `packages/core/src/drivers/`.
   - Keep `packages/core` and `packages/web` ViewModels (`*.state.ts`) at `90/85` per-file coverage.
3. **Verify before committing**:
   ```sh
   bun run check && bun run test:unit && bun run test:workers && bun run test:integration
   bun run build && bun run test:e2e
   bun run kiwy -- smoke <model-id>
   ```

## Safety & Isolation Rules

- Never expose host weight or voice paths in `/v1/*` responses, logs, or downstream configs.
- Keep tests isolated from `~/.kiwy/` and daily ports (`:7070` / `:37070`): L1/L3 use `mkdtempSync` + port `0`; L4 uses `KIWY_MOCK_WORKERS=1` on `:17070` / `:27070`.
- Protocol, driver, and weight lifecycle spec: [docs/02-protocols-drivers-and-weight-lifecycle.md](../../../docs/02-protocols-drivers-and-weight-lifecycle.md).
