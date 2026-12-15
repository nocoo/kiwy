# 04 · 本机存量迁移实录与下游消费方迁移指南

> 本文档面向 **Speedo**、**Roso**、**his.fm / `fish-drama-podcast`**、**Magpie** 以及 `workflow` 等消费方仓库，提供从散落本地语音脚本（`asr-study`、`fish-drama-3`、`~/.cache/huggingface`）全面切换到 **Kiwy 统一回环网关** 的完整接口规范、逐仓改造清单与旧资产退场 SOP。

---

## 1. 本机实机迁移台账（2026-12-13 已完成并真机验收）

本机原有散落管理的 **6 套本地 STT/TTS 模型（50.0 GiB）** 与 **5 个去重后的唯一参考音色（6.91 MiB）** 已通过 APFS Copy-on-Write 原子迁入 `~/.kiwy/`，并完成 4 个物理隔离 Python 3.12 运行环境构建（`~/.kiwy/runtimes/`，2.6 GiB）与 Apple Silicon MLX 全模型真机推理冒烟验收。

### 1.1 统一入口（纯回环，零认证，零路径暴露）

| 入口 | 地址 | 用途 |
| :--- | :--- | :--- |
| **OpenAI 兼容数据面** | `http://127.0.0.1:37070/v1` | `/v1/models`、`/v1/audio/transcriptions`、`/v1/audio/speech` |
| **Control Plane / 作业面** | `http://127.0.0.1:37070/api` | `/api/live`、`/api/voices/*`、`/api/jobs/tts`、`/api/weights/*`、`/api/usage/*` |
| **Web 工作台（Caddy）** | `https://kiwy.dev.hexly.ai` (`:7070`) | 磁盘核算、模型启停/升级/删除、Playground、音色库、作业与用量审计 |

- **认证约定**：仅监听 `127.0.0.1`，不强制鉴权；若使用 OpenAI SDK，传入任意占位符 `apiKey: "kiwy"`（`Authorization: Bearer kiwy`）会被静默接受。
- **调用方标识（强烈建议）**：所有下游请求均附加请求头 `X-Kiwy-Caller: <app-name>`（如 `speedo`、`roso`、`his.fm`、`magpie`、`workflow`），供 Kiwy 用量看板按调用方归因并识别 30 天冷模型。
- **红线不变量**：下游代码与配置文件中**严禁再出现 `~/.kiwy/`、`~/workspace/references/` 或任何权重/音色绝对路径**，一律只引用逻辑模型 ID、逻辑别名或音色 ID。

### 1.2 已纳管模型与实机 MLX 验收基线

| 逻辑模型 ID | 逻辑别名 | 任务 | 体积 | 隔离 Runtime（端口 / 驻留策略） | 核心能力声明 | 实机 MLX 冒烟（2026-12-13） |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| `whisper-large-v3-turbo` | `stt/default` | STT | 1.50 GiB | `mlx-whisper` (`:18180`, `pinned`, `mlx-whisper==0.4.3`) | Batch；词时间戳；`initial_prompt` (≤224 tok) | PASS（5.4s 中文音频 26 词时间戳） |
| `whisper-small-mlx` | — | STT | 459 MiB | `mlx-whisper` (`:18180`, 共享进程动态切换) | Batch；词时间戳；`initial_prompt` (≤224 tok) | PASS（decode `803 ms`，26 词） |
| `qwen3-asr-1.7b` | — | STT | 3.80 GiB | `mlx-audio-qwen3` (`:18181`, `ondemand`, `mlx-audio==0.6.10`) | Batch；**无词时间戳**；`system_prompt` | PASS（透出 `word_timestamps_unsupported`） |
| `cohere-transcribe-2.0` | — | STT | 4.04 GiB | `mlx-audio-cohere` (`:18182`, `ondemand`, `mlx-audio@git`) | Batch；词时间戳；**不支持热词**；14 语种 LID | PASS（30 词；透出 `prompt_ignored`） |
| `cohere-transcribe-2.0-nano` | `stt/fast` | STT | 899 MiB | `mlx-audio-cohere` (`:18182`, 共享进程动态切换) | Batch；词时间戳；**不支持热词**；超低延迟 | PASS（decode `284 ms`，30 词） |
| `fish-drama-3` | `tts/default` | TTS | 39.3 GiB | `fish-drama` (`:18183`, `exclusive`, `mlx-audio==0.6.3`) | 零样本克隆；原生 `44100 Hz`；同步 ≤160 tok；支持异步长任务 | PASS（4.92s `44100 Hz` WAV，decode `14.5s`，STT 回译闭环通过） |

### 1.3 已纳管参考音色库（`~/.kiwy/voices/`）

| 音色 ID | 采样率 | 时长 | 逐字稿状态 | 原来源说明 |
| :--- | ---: | ---: | :--- | :--- |
| `lizheng` | 48000 Hz | 36.95s | 已校验（`transcriptVerified: true`） | `references/tts/lizheng.wav`（`lizheng-v3.wav` SHA-256 完全一致，已自动去重） |
| `liufei` | 24000 Hz | 31.16s | 已校验（`transcriptVerified: true`） | `references/tts/liufei.wav` + `liufei.txt` |
| `shuangkuaisisi` | 24000 Hz | 34.23s | 已校验（`transcriptVerified: true`） | `references/tts/shuangkuaisisi.wav` + `shuangkuaisisi.txt` |
| `longlangmoyue` | 22050 Hz | 7.33s | 已由本机 Whisper 自动起草（待人工核验） | `references/tts/longlangmoyue.wav` |
| `longyingdielin` | 22050 Hz | 5.41s | 已由本机 Whisper 自动起草（待人工核验） | `references/tts/longyingdielin.wav` |

---

## 2. 消费方迁移方案

### 2.1 Speedo（`~/workspace/personal/speedo`）

**现状问题**：Speedo 目前在 `packages/core/src/adapters/registry.ts`、`.env.example` 和 `data/app.sqlite` 中分别配置了 `127.0.0.1:18080`（Whisper）、`127.0.0.1:18081`（Qwen3-ASR）和 `127.0.0.1:18082`（Cohere 2 / Nano），依赖 `~/workspace/references/asr-study/asrctl` 手工维护 3 个独立端口。

**改造清单**：

1. **收敛本地引擎端点到单一 Kiwy 网关**：
   - 文件：`packages/core/src/adapters/registry.ts`（`local-whisper-http`、`qwen3-asr`、`cohere-transcribe-2`、`cohere-transcribe-2-nano`，以及可选新增 `whisper-small-mlx`）
   - 将全部本地引擎的默认 `baseUrl` 从 `18080`/`18081`/`18082` 统一改为 **`http://127.0.0.1:37070/v1`**，保持 `model` 字段为 Kiwy 的逻辑模型 ID（`whisper-large-v3-turbo`、`qwen3-asr-1.7b`、`cohere-transcribe-2.0`、`cohere-transcribe-2.0-nano`、`whisper-small-mlx`）。
   - 如需动态发现新纳管的本地模型，可直接拉取 `GET http://127.0.0.1:37070/v1/models`，每条模型已内置 `kiwy.capabilities`（`wordTimestamps`、`hotwords`、`streaming`、`batch`）。
2. **携带调用方遥测并透传诚实警告头**：
   - 文件：`packages/core/src/adapters/openai-whisper-http.ts`
   - 请求头增加 `X-Kiwy-Caller: speedo`。
   - 继续读取响应头 `X-Decode-Ms` 计算 `RTFx_engine`（Kiwy 已原生对齐该头）；可选记录 `X-Kiwy-Queue-Ms`（按需冷启动唤醒耗时）和 `X-Kiwy-Warnings`（如对 Cohere 2 传了 `prompt` 时返回 `prompt_ignored`）。
3. **更新配置模板与仓内技能**：
   - `.env.example`：将 `LOCAL_WHISPER_BASE_URL` 改为 `http://127.0.0.1:37070/v1`（或统一使用 `KIWY_BASE_URL=http://127.0.0.1:37070/v1`），并同步更新本地 `speedo/data/app.sqlite` 中的 `localEngines` URL。
   - `.agents/skills/speedo-asr-runtimes/SKILL.md`：将引擎运维入口从 `asr-study/asrctl` 切换为 Kiwy（`bun run kiwy -- status|models|smoke` 与 `https://kiwy.dev.hexly.ai/models`）。

**验证命令（Speedo 切换后执行）**：
```bash
curl -s http://127.0.0.1:37070/v1/models | jq '.data[] | {id, task: .kiwy.task, status: .kiwy.runtimeStatus}'
```

---

### 2.2 Roso（`~/workspace/personal/roso`）

**架构边界（先厘清，避免误迁移）**：
- **实时会议流式 STT**：Roso 当前的实时双轨转写依赖云端流式接口（Azure MAI `mai-transcribe-2-streaming` / Gemini Live）。Kiwy 当前纳管的 5 个本地 STT 模型**均为 Batch 模型（`streaming: false`）**，向 `/v1/audio/transcriptions/realtime` 发起连接会被诚实拒绝（`400 streaming_not_supported`），绝不通过伪滑窗冒充流式。
- **Roso `apps/audio-intel`（`:57068`）**：`Nemotron-3-Diarization-8bit`（0.10 GiB）与 `Qwen-Audio-3.1-Jev-MLX-4bit`（19.91 GiB）负责实时说话人分离与情绪/冲突分析，首期**保持在 Roso 原位运行**，不迁入 Kiwy。

**Roso 推荐接入 Kiwy 的两个增量场景**：

1. **会后本地高精度精转 / 离线重转写（零云端成本）**：
   - 文件：`apps/web/src/server/providers.ts`（新增 `KiwyBatchSttProvider`）及 `apps/web/src/server/appSettings.ts`（默认 `kiwyBaseUrl = "http://127.0.0.1:37070/v1"`）。
   - 会议录音落盘后，将 `audio/*.wav` 提交至 `POST http://127.0.0.1:37070/v1/audio/transcriptions`：
     - `model`: `"stt/default"`（默认 Whisper Turbo）或 `"cohere-transcribe-2.0"`
     - `response_format`: `"verbose_json"` + `timestamp_granularities[]`: `"word"`
     - Header: `X-Kiwy-Caller: roso`
   - 即可获得带词级时间戳的离线高精度转写文本，且不暴露任何模型路径。
2. **会后语音简报 / 摘要播报（可选 TTS）**：
   - 短摘要调 `POST http://127.0.0.1:37070/v1/audio/speech`（`model: "tts/default"`、`voice: "lizheng"`）；长纪要播报调 `POST http://127.0.0.1:37070/api/jobs/tts`。
3. **统一内存共存注意**：
   - Roso `audio-intel`（加载 Audio-Jev 时 ~20 GiB）与 Kiwy `fish-drama-3`（~44 GiB）同时工作时，Kiwy 的 `memory_pressure` 护栏会自动先卸载自身空闲 `ondemand` Worker，并在宿主机内存水位不足时返回 `503 memory_budget_exceeded`（含当前活跃占用清单），Roso 消费方对 `503` 做好友好提示或重试即可。

---

### 2.3 his.fm & `fish-drama-podcast` 播客流水线

**现状问题**：
- `system/system2/grok/skills/fish-drama-podcast/scripts/{run.sh,podcast.py,common.py}` 与 `his.fm` 音色清单直接硬编码 `~/workspace/references/tts/fish-drama-3/{.venv,model,references}` 及 `~/workspace/references/tts/lizheng.wav`。
- `podcast.py` 中的本地 ASR 质检步骤仍硬编码已删除的 `~/workspace/references/whisper.cpp/build/bin/whisper-cli` + `ggml-large-v3.bin`，导致质检断链。

**改造清单**：

1. **短句试听 / 显式预切分多块合成 → 同步 `/v1/audio/speech`（推荐播客业务侧直接调用）**：
   - **架构边界**：Kiwy 保持为纯中立推理网关，不负责中文语义切分、长句改写、静音裁剪、播客停顿编排或坏段重抽；这些业务逻辑留在 `fish-drama-podcast` 侧。
   - **单句 / 预切分块数组 + `seed` + `max_tokens`**：
     - `input`（`string`）与 `chunks`（`string[]`）**二选一互斥**；传 `chunks` 时，Fish Drama 3 跳过内部 `split_text` 二次盲切，按调用方给定的有序块列表直接生成，保留原生 `pinned + latest` 跨块音色一致性。
     - 协议级防呆：`input` 或 `chunks` 任一元素在剔除空白与标点后必须包含至少一个可发音字符（Unicode Letter/Number `\p{L}|\p{N}`），否则返回 `400 invalid_request`，避免送入孤立标点触发复读参考音频。
     - `seed`（可选整数）在推理前调用 `mx.random.seed(seed)`；`max_tokens`（可选正整数，默认 `1024` frames）控制单块帧上限；响应头透出 `X-Kiwy-Hit-Max-Tokens: true|false`、`X-Kiwy-Generated-Frames`（任一内部块顶满上限时 `X-Kiwy-Hit-Max-Tokens` 为 `true` 并附带 `X-Kiwy-Warnings: hit_max_tokens`）。
   ```bash
   curl -X POST http://127.0.0.1:37070/v1/audio/speech \
     -H "Content-Type: application/json" \
     -H "X-Kiwy-Caller: fish-drama-podcast" \
     -d '{
       "model": "tts/default",
       "voice": "lizheng",
       "chunks": ["大家好，欢迎收听今天的节目。", "这一段由业务侧按语义预切分。"],
       "seed": 42,
       "max_tokens": 1024,
       "response_format": "wav"
     }' \
     --output segment.wav
   ```
   - Kiwy 默认**原样保留 `44100 Hz` 单声道 PCM16 WAV**（响应头带 `X-Audio-Sample-Rate: 44100`、`X-Audio-Duration-Ms`、`X-Decode-Ms`）。仅当显式传 `"response_format": "mp3"` 或 `"sample_rate": 24000` 时才触发 `ffmpeg` 转换。
   - 若单条 `input` 或 `chunks` 中任一块超过同步安全上限（160 tokens），Kiwy 返回 `400 input_too_long_for_sync`。
2. **长播客批量合成（整期稿件）→ 异步 `/api/jobs/tts`（彻底修复断链质检）**：
   ```bash
   # 1) 提交长播客任务（自动按句分段、写 seg-NNN.wav 断点、拼合 master.wav、用本机 STT 自动质检）
   curl -X POST http://127.0.0.1:37070/api/jobs/tts \
     -H "Content-Type: application/json" \
     -H "X-Kiwy-Caller: his.fm" \
     -d '{
       "model": "fish-drama-3",
       "voice": "lizheng",
       "verifySttModel": "stt/default",
       "preset": "podcast-target-v2",
       "input": "<完整播客讲稿>"
     }'

   # 2) SSE 订阅进度
   curl -N http://127.0.0.1:37070/api/jobs/<job_id>/events

   # 3) 失败/取消后断点续跑（自动复用已完成 seg-NNN.wav）
   curl -X POST http://127.0.0.1:37070/api/jobs/<job_id>/resume

   # 4) 下载母带与本地 STT 质检报告
   curl -O http://127.0.0.1:37070/api/jobs/<job_id>/artifacts/master.wav
   curl -s http://127.0.0.1:37070/api/jobs/<job_id>/artifacts/verify.json | jq .
   ```
3. **参考音色管理**：
   - 不再在仓库里维护 `lizheng.wav` 绝对路径与 `.txt` 文本文件；所有音色通过 `voice: "lizheng" | "liufei" | "shuangkuaisisi" | "longlangmoyue" | "longyingdielin"` 引用。
   - 新增音色时通过 `POST /api/voices` 上传 WAV，再调用 `POST /api/voices/:id/transcribe` 用本机 STT 起草逐字稿，在 `https://kiwy.dev.hexly.ai/voices` 核验后自动受 SHA-256 完整性保护。
4. **更新 `fish-drama-podcast` 技能脚本**：
   - 删除对 `~/workspace/references/tts/fish-drama-3/.venv` 和 `whisper-cli` 的直接调用，改为请求 `http://127.0.0.1:37070/api/jobs/tts`（或调用 `/v1/audio/speech` 逐段合成 + `/v1/audio/transcriptions` 做逐字 diff 质检）。

---

### 2.4 Magpie（`127.0.0.1:3425`）与 `workflow` 脚本

1. **Magpie**：
   - 将 Kiwy 注册为一个本地 OpenAI-compatible 上游 Provider：
     - `baseUrl`: `http://127.0.0.1:37070/v1`
     - `apiKey`: `kiwy`（任意非空占位符即可）
     - 暴露模型：`stt/default`、`stt/fast`、`tts/default`（或具体模型 ID）
   - 接入后，所有经 Magpie 的本地 Agent 与 CLI 工具无需感知底层引擎差异即可统一调用本机 STT / TTS。
2. **`workflow` 视频脚本（替换 `transcribe-check.py` 等 PEP 723 脚本）**：
   - 移除 `# dependencies = ["mlx-whisper==0.4.3"]` 与本地加载 `~/.cache/huggingface/hub/models--mlx-community--whisper-small-mlx` 的代码，改为标准 HTTP 请求：
     ```bash
     curl -X POST http://127.0.0.1:37070/v1/audio/transcriptions \
       -H "X-Kiwy-Caller: workflow" \
       -F "file=@narration.wav" \
       -F "model=whisper-small-mlx" \
       -F "response_format=verbose_json" \
       -F "timestamp_granularities[]=word"
     ```
3. **OpenAI Python / TypeScript SDK 通用接入示例**：
   ```typescript
   import OpenAI from 'openai'

   const kiwy = new OpenAI({
     baseURL: 'http://127.0.0.1:37070/v1',
     apiKey: 'kiwy',
     defaultHeaders: { 'X-Kiwy-Caller': 'my-local-app' },
   })

   // STT
   const transcript = await kiwy.audio.transcriptions.create({
     file: audioFile,
     model: 'stt/default',
     response_format: 'verbose_json',
   })

   // TTS
   const speech = await kiwy.audio.speech.create({
     model: 'tts/default',
     voice: 'lizheng',
     input: '你好，这是来自 Kiwy 的本地语音合成。',
     response_format: 'wav',
   })
   ```

---

## 3. 日常运维与旧松散资产退场 SOP

### 3.1 启动与日常维护

```bash
# 在 ~/workspace/personal/kiwy 目录：
bun run dev                                   # 并行拉起 Daemon (:37070) + Web UI (https://kiwy.dev.hexly.ai)
bun run kiwy -- serve --port 37070            # 仅拉起无头 Daemon API
bun run kiwy -- status                        # 查看模型、权重、音色与可回收空间
bun run kiwy -- weights verify <asset-id>     # 核验权重清单 SHA-256
bun run kiwy -- weights gc                    # 清理孤儿 blobs 与中断 staging
bun run runtimes:setup                        # 幂等初始化或重建 ~/.kiwy/runtimes/* 隔离 .venv
```

### 3.2 旧松散进程与目录退场清单（全部消费方切换验收完成后再执行）

本次迁移采用 **APFS Copy-on-Write (`--mode copy`)**：`~/.kiwy/weights/` 与原目录共享底层数据块（几乎零额外空间占用）但文件系统完全独立。待 Speedo、Roso、his.fm 与 `workflow` 全部切到 `127.0.0.1:37070` 并验证稳定后，按以下顺序安全退场：

1. **停止旧 `asr-study` 三个常驻服务**（释放 ~10 GB 内存与 `:18080-18082` 端口）：
   ```bash
   ~/workspace/references/asr-study/asrctl stop all
   ```
2. **确认 Kiwy 全部模型独立冒烟通过**：
   ```bash
   cd ~/workspace/personal/kiwy && bun run kiwy -- status
   ```
3. **手动清理旧松散目录**（因 APFS 写时复制独立引用，删除旧目录**不会影响 `~/.kiwy/` 中已纳管的权重和音色**）：
   - `~/workspace/references/asr-study/`（原 `asrctl` + 3 套 `.venv` + 旧 `weights/hf/`）
   - `~/workspace/references/tts/fish-drama-3/`（原 39.3 GiB 模型副本 + 旧 `.venv` + `references/`）
   - `~/workspace/references/tts/{lizheng,lizheng-v3,liufei,shuangkuaisisi,longlangmoyue,longyingdielin}.wav`
   - `~/.cache/huggingface/hub/models--mlx-community--whisper-small-mlx`
4. **切勿误删**：
   - `~/.cache/huggingface/hub/models--mlx-community--Nemotron-3-Diarization-8bit`（Roso `audio-intel` 仍在用）
   - `~/.cache/huggingface/hub/models--vanch007--Qwen-Audio-3.1-Jev-MLX-4bit`（Roso `audio-intel` 仍在用）
