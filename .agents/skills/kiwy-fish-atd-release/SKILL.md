---
name: kiwy-fish-atd-release
description: "Sync upstream fishaudio/realtime1-mini-atd, prune/quantize to MLX, verify 133-chunk parity, and publish to HF."
---

# Fish Realtime1-Mini-ATD MLX Release Workflow

Maintainer runbook for tracking upstream `fishaudio/realtime1-mini-atd`, rebuilding the vocab-pruned mixed-precision MLX derivative (`lm8-enc16`), verifying 100% parity against upstream fixtures, publishing to `nocooo/realtime1-mini-atd-mlx-8bit`, and upgrading Kiwy's local snapshot.

## Source of Truth & Design Decisions

| Item | Location / Value |
| --- | --- |
| Upstream BF16 repo | `fishaudio/realtime1-mini-atd` |
| Published MLX repo | `nocooo/realtime1-mini-atd-mlx-8bit` |
| Worker & converter code | `workers/mlx-fish-atd/{atd_mlx.py,audio_mel.py,decode_chain.py,worker.py}` |
| Kiwy catalog & asset ID | `packages/core/src/catalog.ts` (`mlx-realtime1-mini-atd-8bit` / `realtime1-mini-atd-8bit`) |
| Isolated Python & `hf` CLI | `~/.kiwy/runtimes/mlx-fish-atd/.venv/bin/{python,hf}` |

Key optimization choices (do not regress unless re-benchmarked on Apple Silicon):
- **Vocab pruning**: Strip the unused 252,288-row `embed_tokens` / `lm_head` table and store only `special_embeddings` (`[14, 2560]` BF16, 71 KB) plus the 8-way `turn_head` (`[8, 2560]`). Saves ~1.29 GiB and 99.997% of `lm_head` FLOPs with zero accuracy loss.
- **Mixed precision (`lm8-enc16`)**: Quantize the 32-layer Qwen3.5-4B backbone to 8-bit (`lm_bits=8`, `group_size=64`) while keeping the 32-layer causal audio encoder in BF16 (`encoder_bits=None`). On 39-token encoder windows, 8-bit dequantization slows inference by ~2x (`61.9 ms` vs `28.9 ms` on M5 Max) with higher logit drift.

## Upstream Update & Release SOP

### 1. Check Upstream Revision & Diff

```sh
UPSTREAM="fishaudio/realtime1-mini-atd"
PUBLISHED="nocooo/realtime1-mini-atd-mlx-8bit"
HF="$HOME/.kiwy/runtimes/mlx-fish-atd/.venv/bin/hf"

curl -sf "https://huggingface.co/api/models/${UPSTREAM}/revision/main" | bun -e 'const d = JSON.parse(await Bun.stdin.text()); console.log("upstream:", d.sha)'
curl -sf "https://huggingface.co/api/models/${PUBLISHED}/revision/main" | bun -e 'const d = JSON.parse(await Bun.stdin.text()); console.log("published:", d.sha)'
```

Download the new upstream snapshot into a temporary directory:

```sh
UP_DIR="/tmp/kiwy-atd-upstream"
REL_DIR="/tmp/kiwy-atd-release"
rm -rf "$UP_DIR" "$REL_DIR"
"$HF" download "$UPSTREAM" --local-dir "$UP_DIR"
```

Inspect upstream changes before converting:
- Diff `config.json` (especially `audio_encoder_config`, `text_config`, `turn_detection`), `mel_calibration.json`, `decode_chain.py`, `audio_mel.py`, `audio_encoder_fish_atd.py`, `LICENSE`, and `NOTICE`.
- If architecture, mel calibration, or decode chain logic changed, port the updates into `workers/mlx-fish-atd/` first and run `bun run lint:python && bun run test:workers`.

### 2. Prune & Quantize to MLX (`lm8-enc16`)

Run the converter directly from `workers/mlx-fish-atd/atd_mlx.py` and drop the PyTorch-only `auto_map` block:

```sh
PY="$HOME/.kiwy/runtimes/mlx-fish-atd/.venv/bin/python"
PYTHONPATH=/Users/nocoo/workspace/personal/kiwy/workers/mlx-fish-atd \
"$PY" - "$UP_DIR" "$REL_DIR" <<'PY'
import json, sys
from pathlib import Path
from atd_mlx import quantize_atd_checkpoint

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
res = quantize_atd_checkpoint(src, dst, lm_bits=8, encoder_bits=None, group_size=64)
cfg_path = dst / "config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
cfg.pop("auto_map", None)
cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
print(json.dumps(res, indent=2))
PY
```

### 3. Assemble Standalone Release Files

Pull the existing standalone scaffolding (`README.md`, `NOTICE`, `convert.py`, `infer.py`, `requirements.txt`) from `nocooo/realtime1-mini-atd-mlx-8bit` as baseline, then refresh the 3 core modules from Kiwy:

```sh
BASE_DIR="/tmp/kiwy-atd-base"
rm -rf "$BASE_DIR"
"$HF" download "$PUBLISHED" \
  --include "README.md" --include "NOTICE" --include "convert.py" \
  --include "infer.py" --include "requirements.txt" \
  --local-dir "$BASE_DIR"

cp "$BASE_DIR"/{README.md,NOTICE,convert.py,infer.py,requirements.txt} "$REL_DIR/"
for f in atd_mlx.py audio_mel.py decode_chain.py; do
  cp "/Users/nocoo/workspace/personal/kiwy/workers/mlx-fish-atd/$f" "$REL_DIR/$f"
done
```

Before verifying:
- Ensure `atd_mlx.py`, `audio_mel.py`, `decode_chain.py`, `convert.py`, and `infer.py` start with `# SPDX-License-Identifier: Apache-2.0`.
- Update the upstream revision SHA (and any architecture/benchmark deltas) in `NOTICE` and `README.md`.
- Keep `LICENSE` copied verbatim from `$UP_DIR/LICENSE` (check if upstream bumped license version).
- Do **not** copy `$UP_DIR/examples/*.wav` into `$REL_DIR` (avoids bundling LibriSpeech CC BY 4.0 audio assets).

### 4. Verify 133/133 Parity & Cleanliness (Mandatory Gate)

```sh
cd "$REL_DIR"
"$PY" infer.py \
  --wav "$UP_DIR/examples/sample_speech.wav" \
  --verify-fixture "$UP_DIR/examples/reference_chunks_preroll4.jsonl"

"$PY" infer.py \
  --wav "$UP_DIR/examples/sample_multiturn.wav" \
  --soft-reset-chunks 45 --hard-reset-chunks 50 \
  --verify-fixture "$UP_DIR/examples/reference_chunks_multiturn_reset.jsonl"

"$PY" convert.py --help
rm -rf "$REL_DIR/__pycache__"
```

Both commands must report exact parity (**26/26** and **107/107** = **133/133**). Do not upload if any chunk mismatches.

### 5. License & Compliance Checklist (FACL v1.1 + Apache-2.0)

Verify every item before uploading:
- **Personal non-commercial identity**: Publish strictly as personal account `nocooo`, never on behalf of an employer/company entity (FACL v1.1 Section I & III(a)).
- **Unmodified `LICENSE`**: Exact upstream Fish Audio Community License v1.1 file included.
- **Compliant `NOTICE`**: Retains verbatim `"These Fish Audio Materials are licensed under the Fish Audio Community License, Version 1.1. Copyright © 39 AI, INC. All Rights Reserved."`, upstream Qwen3.5 / Qwen3-Omni Apache-2.0 attributions, and explicit description of our modifications + upstream SHA.
- **Model Card (`README.md`)**: YAML frontmatter has `base_model: fishaudio/realtime1-mini-atd`, `license: other`, `license_name: fish-audio-community-license-v1.1`, `license_link: LICENSE`; body prominently displays **`Built with Fish Audio`** and states it is a community conversion (no Fish Audio logos or implied endorsement).
- **No license washing**: Never re-label weights as MIT/Apache-2.0; keep Apache-2.0 headers strictly on the standalone Python scripts matching upstream code conventions.

### 6. Publish to Hugging Face (Confirm Before Uploading)

Always get explicit user confirmation before executing the external upload.

```sh
"$HF" auth whoami   # Must be nocooo; run `"$HF" auth login` if needed

"$HF" upload "$PUBLISHED" "$REL_DIR" . \
  --exclude "__pycache__/**" --exclude ".DS_Store" \
  --commit-message "Sync upstream fishaudio/realtime1-mini-atd (<short-sha>): MLX lm8-enc16"

# Verify anonymous public availability and capture new revision SHA
NEW_REV=$(curl -sf "https://huggingface.co/api/models/${PUBLISHED}/revision/main" | bun -e 'const d = JSON.parse(await Bun.stdin.text()); console.log(d.sha)')
echo "Published revision: $NEW_REV"
```

### 7. Upgrade Local Kiwy Snapshot & Clean Up

With Kiwy daemon running on `:37070` (or via `kiwy-models` upgrade SOP):

```sh
curl -sf -X POST "http://127.0.0.1:37070/api/weights/mlx-realtime1-mini-atd-8bit/upgrade" \
  -H "Content-Type: application/json" \
  -d "{\"newRevision\":\"${NEW_REV}\",\"sourceDir\":\"${REL_DIR}\"}"

bun run kiwy -- weights verify mlx-realtime1-mini-atd-8bit
bun run kiwy -- smoke realtime1-mini-atd-8bit
bun run kiwy -- weights gc

# Reclaim ~14 GiB of temporary upstream + staging files
rm -rf "$UP_DIR" "$REL_DIR" "$BASE_DIR"
```
