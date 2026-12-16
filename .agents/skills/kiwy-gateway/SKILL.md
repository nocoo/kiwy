---
name: kiwy-gateway
description: "Operate Kiwy loopback audio gateway, call /v1/* and /api/jobs/tts, manage voices, and onboard consumers."
---

# Kiwy Loopback STT & TTS Gateway

Kiwy is a local-only, loopback (`127.0.0.1`) OpenAI-compatible STT & TTS gateway and control plane. All callers address models and reference voices exclusively by logical IDs or aliases and never see host filesystem paths.

## Endpoints & Auth

| Surface | URL | Purpose |
| --- | --- | --- |
| OpenAI Data Plane | `http://127.0.0.1:37070/v1` | `/v1/models`, `/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/audio/alignments`, `/v1/audio/decisions`, `/v1/audio/diarization`, `WS /v1/audio/diarization/realtime`, `/v1/audio/turn-detection`, `WS /v1/audio/turn-detection/realtime`, `/v1/chat/completions` |
| Control Plane & Jobs | `http://127.0.0.1:37070/api` | `/api/live`, `/api/voices/*`, `/api/jobs/tts`, `/api/weights/*`, `/api/usage/*` |
| Web Dashboard | `https://kiwy.dev.hexly.ai` (`:7070`) | Storage accounting, models, playground, voices, jobs, usage |

- Loopback-only (`127.0.0.1`) with no auth; `Authorization: Bearer <placeholder>` is silently accepted for OpenAI SDK compatibility.
- Always attach `X-Kiwy-Caller: <app-name>` (e.g. `speedo`, `roso`, `fish-drama-podcast`, `magpie`) so usage analytics and 30-day cold-model detection attribute traffic accurately.

## Daily Gateway Operations

Run from `/Users/nocoo/workspace/personal/kiwy`:

```sh
bun run dev                                   # Start daemon (:37070) + Web UI (https://kiwy.dev.hexly.ai)
bun run kiwy -- serve --port 37070            # Headless daemon only
bun run kiwy -- status                        # Managed models, weights, voices, reclaimable disk
bun run kiwy -- models                        # Registered logical models, aliases, runtime status
bun run kiwy -- voices                        # Managed reference voices and transcript verification status
bun run kiwy -- smoke whisper-large-v3-turbo  # Live local MLX smoke check on a specific model
```

Quick HTTP probes:

```sh
curl -sf http://127.0.0.1:37070/api/live
curl -sf http://127.0.0.1:37070/v1/models | jq '.data[] | {id, task: .kiwy.task, status: .kiwy.runtimeStatus, capabilities: .kiwy.capabilities}'
```

## Core API Flows

### 1. Batch STT (`POST /v1/audio/transcriptions`)

```sh
curl -sf -X POST http://127.0.0.1:37070/v1/audio/transcriptions \
  -H "X-Kiwy-Caller: my-app" \
  -F "file=@sample.wav" \
  -F "model=stt/default" \
  -F "response_format=verbose_json" \
  -F "timestamp_granularities[]=word"
```

- Logical aliases: `stt/default` (`whisper-large-v3-turbo`), `stt/fast` (`cohere-transcribe-2.0-nano`), or any model ID from `GET /v1/models`.
- Response headers: `X-Decode-Ms` (engine decode time), optional `X-Kiwy-Queue-Ms` (cold-start wait), and `X-Kiwy-Warnings` (e.g. `prompt_ignored` or `word_timestamps_unsupported`).
- Batch STT models declare `streaming: false`; never emulate streaming with sliding windows.

### 2. Short Sync TTS (`POST /v1/audio/speech`)

```sh
curl -sf -X POST http://127.0.0.1:37070/v1/audio/speech \
  -H "Content-Type: application/json" \
  -H "X-Kiwy-Caller: my-app" \
  -d '{"model":"tts/default","voice":"lizheng","input":"Hello from Kiwy.","response_format":"wav"}' \
  --output out.wav
```

- Preserves native `44100 Hz` mono PCM16 WAV by default (`X-Audio-Sample-Rate: 44100`); transcoding via `ffmpeg` runs only when `response_format` or `sample_rate` explicitly requests it.
- Logical aliases: `tts/default` (`fish-drama-3`, exclusive ~44 GiB) and `tts/fast` (`fish-s2-pro`, lightweight on-demand ~7.5 GiB).
- Inputs exceeding the sync token guard (160 tokens) return `400 input_too_long_for_sync` — route long scripts to `/api/jobs/tts`.

### 3. Longform Async TTS (`POST /api/jobs/tts`)

```sh
# Submit resumable longform job with optional local STT verification
curl -sf -X POST http://127.0.0.1:37070/api/jobs/tts \
  -H "Content-Type: application/json" \
  -H "X-Kiwy-Caller: my-app" \
  -d '{"model":"fish-drama-3","voice":"lizheng","verifySttModel":"stt/default","preset":"podcast-target-v2","input":"..."}'

# Stream progress, resume after interruption, download master audio & STT diff report
curl -N  http://127.0.0.1:37070/api/jobs/<job_id>/events
curl -sf -X POST http://127.0.0.1:37070/api/jobs/<job_id>/resume
curl -sf -o master.wav http://127.0.0.1:37070/api/jobs/<job_id>/artifacts/master.wav
curl -sf http://127.0.0.1:37070/api/jobs/<job_id>/artifacts/verify.json | jq .
```

### 4. Forced Alignment (`POST /v1/audio/alignments`)

```sh
curl -sf -X POST http://127.0.0.1:37070/v1/audio/alignments \
  -H "X-Kiwy-Caller: speedo" \
  -F "file=@sample.wav" \
  -F "model=alignment/default" \
  -F 'units=["hello","speedo","世","界"]'
```

- Logical alias `alignment/default` resolves to `qwen3-forced-aligner-0.6b` (`resolutionMs: 80`, `maxDurationSec: 300`, `supportsPretokenizedUnits: true`).
- Pass `units` (JSON `string[]`) to bypass language-specific tokenizers (essential for Japanese/Korean and Speedo MER units) and guarantee strict 1:1 output order; or pass `text` (+ optional `language`) for built-in tokenization.
- Audio longer than `300s` returns `400 audio_too_long` (`maxDurationSec: 300`) instead of silently truncating.

### 5. Audio Decision (`POST /v1/audio/decisions`)

```sh
curl -sf -X POST http://127.0.0.1:37070/v1/audio/decisions \
  -H "X-Kiwy-Caller: roso" \
  -F "file=@turn.wav" \
  -F "model=audio-decision/default" \
  -F 'queries=[
    {"id":"emotion","task":"choice","question":"Emotion?","criteria":["Neutral","Happy","Frustrated"]},
    {"id":"intent","task":"choice","question":"Intent?","criteria":{"ask":"Asking a question","inform":null}},
    {"id":"conflict","task":"noul","question":"Is there conflict or tension?","criteria":{"true":"Speakers argue or sound tense","false":"Speakers sound calm and cooperative"}},
    {"id":"clarity","task":"score","question":"How clear is the speech?","criteria":["Unintelligible","Muffled","Acceptable","Clear","Crisp"],"scoreValues":[1,2,3,4,5]}
  ]'
```

- Logical alias `audio-decision/default` resolves to `qwen-audio-3.1-jev-4bit` (`tasks: ['choice', 'noul', 'score']`, `maxDurationSec: 30`, `supportsBatchQueries: true`).
- Query `criteria` contract (invalid queries return `400 invalid_queries`):
  - `choice`: required `criteria` as 2–10 distinct non-empty strings OR an object mapping 2–10 distinct non-empty keys to descriptions (`string | null`).
  - `noul`: optional `criteria` — omitted / `[0, 1]` (default) OR `{"true":"<non-empty>","false":"<non-empty>"}`.
  - `score`: required `criteria` as 2–10 distinct non-empty ordered level descriptions (low to high); optional `scoreValues` of strictly increasing finite numbers matching `criteria.length`.
- Audio longer than `30s` returns `400 audio_too_long` (`maxDurationSec: 30`).

### 6. Speaker Diarization (`POST /v1/audio/diarization` & `WS /v1/audio/diarization/realtime`)

```sh
# Batch diarization
curl -sf -X POST http://127.0.0.1:37070/v1/audio/diarization \
  -H "X-Kiwy-Caller: roso" \
  -F "file=@meeting.wav" \
  -F "model=diarization/default" \
  -F "prefix=speaker"
```

- Logical alias `diarization/default` resolves to `nemotron-3-diarization-8bit` (`streaming: true`, `maxSpeakers: 8`, `supportsOverlap: true`).
- Realtime WebSocket endpoint `ws://127.0.0.1:37070/v1/audio/diarization/realtime?model=diarization/default&session_id=<id>&sampleRate=16000&prefix=speaker&minSwitchMs=450` accepts binary `[uint64 LE offsetMs][Int16LE PCM]` frames and JSON `{"type":"flush"}`/`{"type":"reset"}` controls, emitting `diar_segment`, `speaker_active`, `speaker_merged`, `flushed`, and `reset_ok` events. Active WebSocket streams protect `mlx-audio-diarizer` from idle reaping and eviction.

### 7. Native Audio Reasoning & Chat (`POST /v1/chat/completions`)

```sh
AUDIO_B64=$(base64 < sample.wav | tr -d '\n')
curl -sf -X POST http://127.0.0.1:37070/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Kiwy-Caller: roso" \
  -d "{\"model\":\"audio-chat/default\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"$AUDIO_B64\",\"format\":\"wav\"}},{\"type\":\"text\",\"text\":\"Summarize what was said.\"}]}],\"chat_template_kwargs\":{\"enable_thinking\":false}}"
```

- Logical alias `audio-chat/default` resolves to `realtime1-mini-thinker-4bit` (`streaming: true`, `thinking: true`, `toolCalling: true`, `multiTurnAudio: true`, `maxAudioDurationSec: 180`).
- Supports both non-streaming JSON and SSE `stream: true` OpenAI Chat Completions (compatible with `fish-realtime/realtime/fish_duplex`).

### 8. Streaming Turn Detection (`POST /v1/audio/turn-detection` & `WS /v1/audio/turn-detection/realtime`)

```sh
# Batch turn detection on a WAV recording
curl -sf -X POST http://127.0.0.1:37070/v1/audio/turn-detection \
  -H "X-Kiwy-Caller: roso" \
  -F "file=@sample.wav" \
  -F "model=turn-detection/default"
```

- Logical alias `turn-detection/default` resolves to `realtime1-mini-atd-8bit` (native MLX 8-bit LM + BF16 causal encoder, ~4.7 GiB VRAM, 320 ms tick).
- Realtime WebSocket `ws://127.0.0.1:37070/v1/audio/turn-detection/realtime?model=turn-detection/default&sr=16000&preroll_chunks=4` accepts raw 16 kHz mono Int16LE PCM binary frames and JSON `{"type":"playing","value":true|false}` / `{"type":"reset"}` controls, emitting one JSON `tick` per 320 ms with `raw`, `token`, `p_eot`, `p_speak`, and agent `events` (`turn_start`, `eager`, `resumed`, `turn_end`, `context_reset`). Active sessions hold a stream lease preventing eviction.

### 9. Reference Voices (`/api/voices`)

- List voices: `GET /api/voices` (currently `lizheng`, `liufei`, `shuangkuaisisi`, `longlangmoyue`, `longyingdielin`).
- Upload WAV via `POST /api/voices`, auto-draft transcript via `POST /api/voices/:id/transcribe` (uses local STT), and verify in `https://kiwy.dev.hexly.ai/voices` to lock SHA-256 integrity.

## Consumer Onboarding Rules

- Reference models/voices strictly by logical ID or alias; never leak `~/.kiwy/` or host paths into consumer configs.
- Handle `503 memory_budget_exceeded` gracefully when heavy `exclusive` models (e.g. `fish-drama-3`) contend with other local workloads.
- Full per-consumer migration guide: [docs/04-consumer-migration-guide.md](../../../docs/04-consumer-migration-guide.md).
- When adding, renaming, or removing models, aliases, or `/v1/*` endpoints, keep this skill, `.agents/skills/kiwy-models/SKILL.md`, and `AGENTS.md` in sync.
