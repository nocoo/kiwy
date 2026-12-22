---
name: kiwy-models
description: "Bootstrap, inventory, upgrade, verify, delete, and GC Kiwy local models, weights, and isolated uv runtimes."
---

# Kiwy Models, Weights & Runtimes

Kiwy owns all local audio ML model weights under `~/.kiwy/weights/` and isolates each Python inference engine in its own Python 3.12 `uv` virtual environment under `~/.kiwy/runtimes/<runtime-id>/.venv`.

The single source of truth for built-in models, runtimes, ports, capabilities, and default aliases is `packages/core/src/catalog.ts` (`BUILTIN_CATALOG`), paired with `scripts/setup-runtimes.sh`.

## Onboarded Model & Runtime Catalog (12 Models / 10 Runtimes)

| Task | Model ID | Default Alias | Weight Asset ID | Upstream HF Repo | Quant | Runtime (`Port` / Policy) | Size |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `stt` | `whisper-large-v3-turbo` | `stt/default` | `mlx-whisper-large-v3-turbo` | `mlx-community/whisper-large-v3-turbo` | `fp16` | `mlx-whisper` (`:18180` / `pinned`) | ~1.50 GiB |
| `stt` | `whisper-small-mlx` | — | `mlx-whisper-small` | `mlx-community/whisper-small-mlx` | `fp16` | `mlx-whisper` (`:18180` / `pinned`) | ~459 MiB |
| `stt` | `qwen3-asr-1.7b` | — | `mlx-qwen3-asr-1.7b-bf16` | `mlx-community/Qwen3-ASR-1.7B-bf16` | `bf16` | `mlx-audio-qwen3` (`:18181` / `ondemand`) | ~3.80 GiB |
| `stt` | `cohere-transcribe-2.0` | — | `mlx-cohere-transcribe-2.0-bf16` | `mlx-community/cohere-transcribe-2.0-bf16` | `bf16` | `mlx-audio-cohere` (`:18182` / `ondemand`) | ~4.04 GiB |
| `stt` | `cohere-transcribe-2.0-nano` | `stt/fast` | `mlx-cohere-transcribe-2.0-nano-bf16` | `mlx-community/cohere-transcribe-2.0-nano-bf16` | `bf16` | `mlx-audio-cohere` (`:18182` / `ondemand`) | ~899 MiB |
| `tts` | `fish-drama-3` | `tts/default` | `mlx-fish-drama-3-8bit` | `mlx-community/fish-audio-drama-3-8bit` | `8bit` | `fish-drama` (`:18183` / `exclusive`) | ~39.3 GiB |
| `tts` | `fish-s2-pro` | `tts/fast` | `mlx-fish-audio-s2-pro-8bit` | `mlx-community/fish-audio-s2-pro-8bit` | `8bit` | `mlx-audio-tts` (`:18187` / `ondemand`) | ~6.27 GiB |
| `alignment` | `qwen3-forced-aligner-0.6b` | `alignment/default` | `mlx-qwen3-forced-aligner-0.6b-bf16` | `mlx-community/Qwen3-ForcedAligner-0.6B-bf16` | `bf16` | `mlx-audio-aligner` (`:18184` / `ondemand`) | ~1.71 GiB |
| `audio_decision` | `qwen-audio-3.1-jev-4bit` | `audio-decision/default` | `mlx-qwen-audio-3.1-jev-4bit` | `vanch007/Qwen-Audio-3.1-Jev-MLX-4bit` | `4bit` | `mlx-audio-jev` (`:18185` / `ondemand`) | ~19.9 GiB |
| `diarization` | `nemotron-3-diarization-8bit` | `diarization/default` | `mlx-nemotron-3-diarization-8bit` | `mlx-community/Nemotron-3-Diarization-8bit` | `8bit` | `mlx-audio-diarizer` (`:18186` / `ondemand`) | ~102 MiB |
| `audio_chat` | `realtime1-mini-thinker-4bit` | `audio-chat/default` | `mlx-realtime1-mini-thinker-4bit` | `pratikgx/realtime1-mini-thinker-mlx-4bit` | `4bit` | `mlx-fish-thinker` (`:18188` / `ondemand`) | ~19.4 GiB |
| `turn_detection` | `realtime1-mini-atd-8bit` | `turn-detection/default` | `mlx-realtime1-mini-atd-8bit` | `nocooo/realtime1-mini-atd-mlx-8bit` | `8bit-lm-bf16-enc` | `mlx-fish-atd` (`:18189` / `ondemand`) | ~4.74 GiB |

Residency policies:
- `pinned`: Kept warm (`mlx-whisper`).
- `ondemand`: Started on first request and reaped by the server's 5-minute periodic sweep once idle for `idleUnloadSec` (300s; worst-case ~10m).
- `exclusive`: Heavy runtime (`fish-drama`, ~44 GiB RAM) that evicts idle `ondemand` workers and checks macOS `memory_pressure` before launch.

## Fresh-Machine Bootstrap SOP

Run from `/Users/nocoo/workspace/personal/kiwy` (requires Apple Silicon macOS, `bun`, `uv`, and `ffmpeg` for TTS transcoding):

1. **Install JS deps & Git hooks**:
   ```sh
   bun install
   bun run hooks:install
   ```
2. **Provision isolated Python 3.12 runtimes** (`~/.kiwy/runtimes/<runtime-id>/.venv`):
   ```sh
   bun run runtimes:setup                        # All 10 runtimes
   bash scripts/setup-runtimes.sh <runtime-id>   # Or a single runtime
   ```
   - `mlx-audio-cohere` and `mlx-audio-jev` install from GitHub (`git+https://github.com/...`); prefix with proxy if GitHub is unreachable.
   - **Never `mv` a `.venv/` across directories** (shebangs hardcode the original path). Always rebuild in place via `scripts/setup-runtimes.sh`.
3. **Ingest weights & register models/runtimes/aliases**:
   - **Path A (Existing local HF/legacy caches)**:
     ```sh
     bun run kiwy -- migrate-legacy --dry-run
     bun run kiwy -- migrate-legacy --execute --mode copy
     ```
   - **Path B (Clean machine — download from Hugging Face & register from `BUILTIN_CATALOG`)**:
     Use global `hf` or `~/.kiwy/runtimes/mlx-whisper/.venv/bin/hf` (available after step 2). Note that `POST /api/weights/install` only creates the `weight_assets` row; on a fresh machine, register the weight, runtime, model, and default aliases together from `BUILTIN_CATALOG`:
     ```sh
     ASSET_ID="mlx-whisper-large-v3-turbo"
     REPO="mlx-community/whisper-large-v3-turbo"
     TMP_DIR="/tmp/kiwy-setup-${ASSET_ID}"
     HF_BIN="${HF_BIN:-$HOME/.kiwy/runtimes/mlx-whisper/.venv/bin/hf}"

     rm -rf "$TMP_DIR"
     "$HF_BIN" download "$REPO" --local-dir "$TMP_DIR"
     REV=$(curl -sf "https://huggingface.co/api/models/${REPO}/revision/main" | bun -e 'const d = JSON.parse(await Bun.stdin.text()); console.log(d.sha ?? "main")')

     bun -e '
     import { findCatalogSpecByAssetId } from "./packages/core/src/catalog.ts"
     import { KiwyApp } from "./packages/core/src/server/server.ts"
     const [assetId, sourceDir, revision] = process.argv.slice(1)
     const spec = findCatalogSpecByAssetId(assetId)
     if (!spec) throw new Error(`Unknown catalog asset: ${assetId}`)
     const app = new KiwyApp()
     try {
       app.weights.installFromLocalDirectory({
         id: spec.assetId, displayName: spec.displayName, sourceKind: "huggingface",
         sourceRepo: spec.sourceRepo, sourceDir, revision,
         quantization: spec.quantization, license: spec.license,
       })
       const now = new Date().toISOString()
       app.db.upsertRuntime({
         id: spec.runtime.id, displayName: spec.runtime.displayName, driver: spec.runtime.driver,
         kind: spec.runtime.kind, venvRelPath: spec.runtime.id, host: "127.0.0.1",
         port: spec.runtime.port, residency: spec.runtime.residency,
         idleUnloadSec: spec.runtime.idleUnloadSec, estResidentMb: spec.runtime.estResidentMb,
         estPeakMb: spec.runtime.estPeakMb, config: spec.runtime.config,
         enabled: true, createdAt: now, updatedAt: now,
       })
       app.db.upsertModel({
         id: spec.modelId, displayName: spec.displayName, task: spec.task, family: spec.family,
         vendor: spec.vendor, runtimeId: spec.runtime.id, weightAssetId: spec.assetId,
         upstreamModelRef: spec.upstreamModelRef, capabilities: spec.capabilities,
         defaults: spec.defaults, enabled: true, createdAt: now, updatedAt: now,
       })
       for (const alias of spec.defaultAliases) {
         app.db.setAlias(alias, spec.modelId, `Default alias for ${spec.modelId}`)
       }
     } finally { await app.close() }
     ' "$ASSET_ID" "$TMP_DIR" "$REV"

     rm -rf "$TMP_DIR"
     ```
     Repeat for each desired model from the catalog table above (all 12 weights total ~102.0 GiB).
4. **Verify integrity & live MLX inference**:
   ```sh
   bun run kiwy -- status
   bun run kiwy -- weights verify <asset-id>
   bun run kiwy -- smoke <model-id>              # Or --all (note fish-drama-3 needs ~44 GiB RAM)
   ```

## Upgrading an Existing Weight Revision

With the Kiwy daemon running (`:37070`):

```sh
ASSET_ID="<asset-id>"
MODEL_ID="<model-id>"
REPO="<org/repo>"
NEW_REV="<40-char-sha>"
TMP_DIR="/tmp/kiwy-upgrade-${ASSET_ID}"
HF_BIN="${HF_BIN:-$HOME/.kiwy/runtimes/mlx-whisper/.venv/bin/hf}"

rm -rf "$TMP_DIR"
"$HF_BIN" download "$REPO" --revision "$NEW_REV" --local-dir "$TMP_DIR"

curl -sf -X POST "http://127.0.0.1:37070/api/weights/${ASSET_ID}/upgrade" \
  -H "Content-Type: application/json" \
  -d "{\"newRevision\":\"${NEW_REV}\",\"sourceDir\":\"${TMP_DIR}\"}"

bun run kiwy -- weights verify "$ASSET_ID"
bun run kiwy -- smoke "$MODEL_ID"
bun run kiwy -- weights gc
rm -rf "$TMP_DIR"
```

If the new snapshot requires newer Python packages, update `scripts/setup-runtimes.sh`, rebuild with `bash scripts/setup-runtimes.sh <runtime-id>`, and re-run `bun run check && bun run test:unit && bun run test:workers`.

## Daily Maintenance & Deletion

```sh
bun run kiwy -- status                        # Summary of models, weights, voices, reclaimable space
bun run kiwy -- models                        # Registered models and aliases
bun run kiwy -- weights list                  # Installed weight assets, revisions, sizes
bun run kiwy -- weights verify <asset-id>     # Re-verify SHA-256 manifest integrity
bun run kiwy -- weights delete <asset-id>     # Remove weight & atomically GC unreferenced blobs
bun run kiwy -- weights gc                    # GC orphan blobs and aborted staging dirs
```

## SOP — Adding, Updating, or Removing a Model

Whenever you onboard a new model, change a runtime/alias/port, or remove a model, update **all** of these in the same change:

1. **Worker & Runtime**:
   - Add/update worker under `workers/<backend>/` (`GET /health` + task endpoint), add mock contract tests in `workers/tests/test_workers.py`, and keep `package.json` `lint:python` file list updated.
   - Add/update the runtime venv block in `scripts/setup-runtimes.sh`.
2. **Catalog & Driver**:
   - Update `BUILTIN_CATALOG` and `seedMockCatalog` in `packages/core/src/catalog.ts`, plus driver logic under `packages/core/src/drivers/`.
   - Keep `packages/core` and `packages/web` ViewModels (`*.state.ts`) at `90/85` per-file coverage.
3. **Sync Repo Docs & Skills (Mandatory)**:
   - Update the catalog table, counts, and residency/port notes in `.agents/skills/kiwy-models/SKILL.md`.
   - Update endpoints, aliases, or usage examples in `.agents/skills/kiwy-gateway/SKILL.md` if API surfaces or aliases changed.
   - Update `AGENTS.md` if runtime count, port range, commands, or invariants changed.
4. **Verify before committing**:
   ```sh
   bun run check && bun run lint:python && bun run test:unit && bun run test:workers && bun run test:integration
   bun run build && bun run test:e2e
   bun run kiwy -- smoke <model-id>
   ```

## Safety & Isolation Rules

- Never expose host weight or voice paths in `/v1/*` responses, logs, or downstream configs.
- Keep tests isolated from `~/.kiwy/` and daily ports (`:7070` / `:37070`): L1/L3 use `mkdtempSync` + port `0`; L4 uses `KIWY_MOCK_WORKERS=1` on `:17070` / `:27070`.
- Protocol, driver, and weight lifecycle spec: [docs/02-protocols-drivers-and-weight-lifecycle.md](../../../docs/02-protocols-drivers-and-weight-lifecycle.md).
