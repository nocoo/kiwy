# 02 · 对外接口规范、异构 Driver 抽象与权重全生命周期

> 本文档定义 `kiwy` 的北向数据面与控制面协议、南向异构本地 Worker 抽象（彻底替代现有散落胶水代码）、权重资产的原子安装/升级/删除/GC 状态机，以及本机存量 ~70 GiB 语音权重搬迁与下游应用（`speedo`、`magpie`、`roso`、`his.fm`）切换方案。总体架构见 [01-architecture.md](./01-architecture.md)。

---

## 1. 北向对外接口规范（`http://127.0.0.1:37070`）

全接口仅绑定 `127.0.0.1`，不强制鉴权；若客户端（如 OpenAI SDK、Magpie）携带 `Authorization: Bearer ...` 头则静默接受。所有响应体**严禁包含宿主机 `~/.kiwy/` 绝对路径**。

### 1.1 OpenAI 兼容数据面（`/v1/*`）

#### `GET /v1/models` 与 `GET /v1/models/:id`
返回标准 OpenAI 模型列表，并在每条记录上附带 `kiwy` 扩展字段供内部应用自动发现能力：

```json
{
  "object": "list",
  "data": [
    {
      "id": "cohere-transcribe-2.0",
      "object": "model",
      "owned_by": "cohere",
      "kiwy": {
        "task": "stt",
        "family": "Cohere Transcribe",
        "runtimeId": "mlx-cohere",
        "runtimeStatus": "ready",
        "aliases": ["stt/default"],
        "quantization": "bf16",
        "sizeBytes": 4340921840,
        "license": "Apache-2.0",
        "capabilities": {
          "batch": true,
          "streaming": false,
          "partials": false,
          "wordTimestamps": true,
          "diarization": false,
          "hotwords": { "supported": false },
          "autoLanguage": true,
          "languages": ["ar","de","el","en","es","fr","it","ja","ko","nl","pl","pt","vi","zh"]
        }
      }
    }
  ]
}
```

- 逻辑别名（如 `stt/default`、`tts/default`）也作为一等条目或按 `GET /v1/models/stt/default` 可解析。

#### `POST /v1/audio/transcriptions`
- **请求格式**：`multipart/form-data`
  - 必填：`file`（WAV/MP3/M4A/FLAC/OGG）、`model`（模型 ID 或逻辑别名）
  - 可选：`language`、`prompt`、`response_format`（`json` | `verbose_json` | `text` | `srt` | `vtt`，默认 `json`）、`timestamp_granularities[]`（`word` | `segment`）
  - 可选请求头：`X-Kiwy-Caller`（记录调用来源，缺省回退 `User-Agent`）
- **自动唤醒与归一化行为**：
  1. 若目标 Runtime 当前处于 `stopped` 且为 `ondemand`，Kiwy 自动拉起并等待 `/health` 就绪（记录 `X-Kiwy-Queue-Ms`）；
  2. 多语种约定：`language` 传入 `auto` / `multi` / `zh-en` / `none` 时由对应 Driver 自动省略或归一，避免破坏双语混合识别；
  3. 诚实能力校验：若调用方对 `hotwords.supported === false` 的模型（如 Cohere 2）传入 `prompt`，不静默伪装生效，写入响应头 `X-Kiwy-Warnings: prompt_ignored` 并记入 `usage_events.warnings_json`。
- **响应体（`verbose_json`）**：
  ```json
  {
    "task": "transcribe",
    "language": "zh",
    "duration": 4.21,
    "text": "我们通过 kiwy 统一管理本机语音模型权重。",
    "words": [{ "word": "我们", "start": 0.12, "end": 0.45 }]
  }
  ```
- **标准遥测响应头**：`X-Decode-Ms`（引擎纯推理耗时，供 `speedo` 计算 `RTFx_engine`）、`X-Kiwy-Queue-Ms`、`X-Kiwy-Model`（别名解析后的真实模型 ID）、`X-Kiwy-Runtime`、`X-Kiwy-Request-Id`、`X-Kiwy-Warnings`（如有）。

#### `POST /v1/audio/speech`
- **请求格式**：`application/json`
  ```json
  {
    "model": "fish-drama-3",
    "input": "大家好，欢迎收听今天的节目。",
    "chunks": null,
    "voice": "lizheng",
    "response_format": "wav",
    "speed": 1.0,
    "instructions": "",
    "sample_rate": null,
    "seed": 20261021,
    "max_tokens": 1024
  }
  ```
- **字段校验、预切分透传与边界约束**：
  1. `input`（`string`）与 `chunks`（`string[]`）**二选一互斥**（同时传或均未传返回 `400 invalid_request`）。传入显式 `chunks` 时，Worker 在串行锁保护内临时接管 `drama3.split_text` 跳过二次盲切，直接按调用方给定的有序块列表推理，保留原生 `pinned + latest` 跨块音色连贯性，退出即恢复。
  2. **协议级可发音字符防呆**：`input` 或 `chunks` 中的任一元素在剔除空白与标点后必须包含至少一个 Unicode Letter/Number（`\p{L}|\p{N}`），否则在网关与 Worker 侧均返回 `400 invalid_request`，防止孤立标点触发复读参考音频。
  3. `seed`（可选整数）在推理前调用 `mx.random.seed(int(seed))`；`max_tokens`（可选正整数，缺省由模型默认 `1024` frames）透传给 `model.generate(..., max_tokens=...)`。
  4. `voice` 优先匹配 Kiwy `voice_profiles`（如 `lizheng`）：Kiwy 内部读取受管 WAV 并核验 `audio_sha256` 一致性，将内部路径与 `reference_text` 仅传递给受管 Worker（调用方全程不接触路径）；若模型为预置音色模型，则直接透传 `voice` 名称。
  5. 默认保留模型原生采样率（如 Fish Drama 3 为 `44100 Hz` 单声道 PCM16 WAV），**绝不静默重采样**；仅当调用方显式指定 `response_format: "mp3"|"pcm"` 或 `sample_rate: 24000` 时由 Kiwy 统一调用 `ffmpeg` 转换。
  6. 同步长度护栏：单条 `input` 或 `chunks` 中任一块超过模型同步安全上限（Fish Drama 3 为 `160` tokens）时返回 `400 Bad Request`（错误码 `input_too_long_for_sync`）。语义切分、长句改写、静音裁剪、停顿拼接与坏段重抽均属于业务调用方职责，Kiwy 保持为纯中立底层推理网关。
- **响应头**：
  - Worker → Kiwy：`X-Decode-Ms`、`X-Hit-Max-Tokens`（`true|false`，多块模式下任一内部块顶满 `max_tokens` 即为 `true`）、`X-Generated-Frames`（累计生成帧数）。
  - Kiwy → 外部调用方：`Content-Type`（`audio/wav` / `audio/mpeg` / `audio/pcm`）、`X-Audio-Sample-Rate`、`X-Audio-Duration-Ms`、`X-Decode-Ms`、`X-Kiwy-Queue-Ms`、`X-Kiwy-Model`、`X-Kiwy-Runtime`、`X-Kiwy-Request-Id`、`X-Kiwy-Hit-Max-Tokens`（`true|false`）、`X-Kiwy-Generated-Frames`、`X-Kiwy-Warnings`（命中上限时包含 `hit_max_tokens`）。

#### `WS /v1/audio/transcriptions/realtime`
- 严格遵守能力诚实原则：仅当目标模型 `capabilities.streaming === true` 时建立流式会话；向 Batch 模型（Whisper / Qwen3-ASR / Cohere 2）发起连接时立即返回明确错误（`400 streaming_not_supported`），严禁通过外层滑窗或 VAD 伪造流式。

---

### 1.2 控制面与资产管理面（`/api/*`）

| 分组 | 端点 | 用途 |
| :--- | :--- | :--- |
| **探活与版本** | `GET /api/live` | 返回 `{ ok, version, uptimeSec, homeInitialized }`（`version` 来自根 `package.json` 单一事实源） |
| **系统资源与磁盘** | `GET /api/system/resources` | 宿主机统一内存总量/可用量/Swap、各 Runtime 活跃 VRAM、五类磁盘占用明细与可回收字节数 |
| **权重全生命周期** | `GET /api/weights` · `POST /api/weights/install` · `POST /api/weights/migrate` | 列出权重台账；从 HF 异步下载安装到 `staging/` 后原子落位；或执行存量目录搬迁导入 |
| | `POST /api/weights/:id/check-update` · `POST /api/weights/:id/upgrade` | 探测远端新 revision / 切换量化版本，并行下载并冒烟通过后原子切换 `active_revision` |
| | `POST /api/weights/:id/verify` · `DELETE /api/weights/:id` · `POST /api/weights/gc` | 校验文件清单与哈希；安全停进程并删除权重释放空间；扫描清理孤儿 `blobs/` 与废弃 `staging/` |
| **Runtime 生命周期** | `GET /api/runtimes` · `POST /api/runtimes/:id/{start,stop,restart,unload,smoke}` | 进程状态、一键启停、显存卸载、合成音频冒烟测试（0.5s WAV / 短句合成） |
| | `GET /api/runtimes/:id/logs` | 实时日志查看（支持 `?follow=1` SSE 流式尾随） |
| **模型与别名** | `GET/POST/PATCH/DELETE /api/models` · `GET/PUT/DELETE /api/aliases/:alias` | 管理模型注册、启停开关、默认参数与 `stt/default` / `tts/default` 逻辑别名 |
| **音色资产库** | `GET/POST/PATCH/DELETE /api/voices` · `GET /api/voices/:id/audio` | 管理参考音色 WAV 与逐字稿；支持 HTTP Range 播放试听 |
| | `POST /api/voices/:id/transcribe` | **自举能力**：调用 Kiwy 自身本地 STT 为新上传音色自动生成参考逐字稿草稿 |
| **长文本异步作业** | `POST /api/jobs/tts` · `GET /api/jobs` · `GET /api/jobs/:id` · `GET /api/jobs/:id/events` | 提交长播客合成任务（支持 SSE 实时进度、`resume` 断点续跑、`cancel` 取消、`artifacts/:file` 下载） |
| **用量与审计** | `GET /api/usage/events` · `GET /api/usage/summary` | 分页查询调用日志（按模型/任务/调用方/状态筛选）；按模型聚合总次数、总音频时长、平均 RTFx、最后使用时间（识别冷模型） |

---

## 2. 南向异构 Driver 抽象（消灭胶水代码）

### 2.1 标准化内部 Worker 协议

`kiwy` 用仓内 `workers/` 下的标准化轻量 Worker 全面替代 `asr-study/asrctl` + 三套手写 `server.py`/`run.sh`/`engine.env` 以及 `fish-drama-3` 散落脚本。所有托管 Worker 遵循同一套极简内部契约：

- **启动参数约定**：`--host 127.0.0.1 --port <assigned_port> --weight-dir <internal_abs_path> --model-id <key>`（所有路径由 Kiwy Daemon 进程内部注入，不对外暴露）。
- **必需端点**：
  - `GET /health` → `{"status":"ok","driver":"...","loadedModels":[...],"vramMb":123.4}`
  - `POST /internal/unload` → 释放内存与 Metal 缓存（`gc.collect()` + `mx.clear_cache()`），无法热卸载的后端由 Daemon 直接 `SIGTERM -> SIGKILL` 释放。
  - 任务端点：STT 实现 `POST /v1/audio/transcriptions`；TTS 实现 `POST /v1/audio/speech`（Fish Drama 额外提供 `/internal/podcast/segment` 用于断点续跑分段解码）。

### 2.2 TypeScript `RuntimeDriver` 抽象与首批内置驱动

```typescript
export interface RuntimeDriver {
  readonly kind: DriverKind;
  buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec;
  transcribe?(req: NormalizedSttRequest, ctx: DriverCallContext): Promise<NormalizedSttResult>;
  synthesize?(req: NormalizedTtsRequest, ctx: DriverCallContext): Promise<NormalizedTtsResult>;
  unload?(ctx: DriverCallContext): Promise<void>;
}
```

首批 4 个标准化 Driver 覆盖本机全部现有模型与近期扩展：

| Driver | 对应仓内 Worker | 覆盖模型示例 | 关键方言归一与职责 |
| :--- | :--- | :--- | :--- |
| **`mlx-whisper`** | `workers/mlx-whisper` | `whisper-large-v3-turbo`、`whisper-small-mlx`、`whisper-large-v3` | `asyncio.Lock` 串行 Metal；`language` 裁剪区域码（`zh-CN -> zh`）；`prompt -> initial_prompt`；原生词时间戳 + `X-Decode-Ms` |
| **`mlx-audio-stt`** | `workers/mlx-audio-stt` | `qwen3-asr-1.7b`、`cohere-transcribe-2.0`、`cohere-transcribe-2.0-nano`（及后续 MLX-Audio STT） | **一套代码按配置驱动多个 MLX-Audio STT 家族**（各自保留独立 `runtimes/<id>/.venv` 隔离 `mlx-audio` 版本）；根据模型族声明 `wordTimestamps` 与 `prompt` 支持度 |
| **`fish-drama`** | `workers/fish-drama` | `fish-drama-3`（8-bit MLX） | 钉死 `mlx-audio==0.6.3` 隔离环境；离线运行（`HF_HUB_OFFLINE=1`）；同步短句合成 + 长文本按 `tokenizer.json` 预算分段（句≤100 / 内块≤64 / 外段≤192 tok）+ `.codes.npz` codec 状态重放 + `target-v2` FFmpeg 标准化 |
| **`mlx-audio-tts`** | `workers/mlx-audio-tts` | 未来轻量共存 TTS（如 `kokoro-82m`、`qwen3-tts`、`chatterbox`） | 通用标准 MLX TTS 同步合成接口，支持预置音色或轻克隆，毫秒/秒级响应与重型 `fish-drama-3` 和平共存 |
| **`mock`** | 进程内 / 轻量测试子进程 | `mock-stt`、`mock-tts` | 确定性零 GPU 仿真驱动（`KIWY_MOCK_WORKERS=1`），支撑无 GPU 环境全量 `L1 / L3 / L4 / P1` 自动化验证 |

> 扩展性：新增 C++/ONNX 原生后端（如 `whisper.cpp`、`sherpa-onnx`、`piper`）只需新增一个实现 `RuntimeDriver` 的轻量适配器，复用全部权重仓、磁盘核算、用量审计与 Dashboard 能力。

---

## 3. 权重全生命周期状态机与安全删除

```mermaid
stateDiagram-v2
    [*] --> staging: install / migrate / upgrade
    staging --> verifying: 文件下载或复制完成
    verifying --> installed: 校验通过，原子 rename 落位
    verifying --> failed: 校验失败（清理 staging）
    installed --> upgrading: 触发新 revision / 量化切换
    upgrading --> installed: 新版冒烟通过，原子切指针（可回收旧版）
    upgrading --> installed: 失败自动回滚保留原版
    installed --> deleting: 用户确认删除
    deleting --> [*]: 停 Runtime -> 删快照 -> GC 无引用 blobs
```

1. **原子安装与升级（Zero Half-Written Weights）**：
   - 下载/迁入全部先写入 `~/.kiwy/weights/staging/<op_id>/`，完成文件完整性与清单校验后再原子 `rename` 到 `~/.kiwy/weights/snapshots/<asset_id>/<revision>/` 并更新 `weight_assets.active_revision`。
   - **升级可回滚**：升级时新版本与旧版本并行存放，执行一次快速 `smoke` 验证通过后再切换 `active_revision`；旧版本进入待清理状态（默认可立即回收或一键回退）。
2. **安全删除与空间回收（Clean Delete & GC）**：
   - 删除前 UI 与 CLI 显式展示受影响的 `models`、`model_aliases` 及预计释放的精确 GB 数；
   - 执行删除时按序：停止/卸载使用该权重的 Runtime → 删除对应模型注册或标记解除关联 → 删除快照目录 → 对 `~/.kiwy/weights/hf/hub/blobs/` 执行基于存活快照引用的**精准垃圾回收**，确保 40 GB 级模型删完立刻归还磁盘空间，不留僵尸 blob；
   - `POST /api/weights/gc` 独立扫描并清理中断的 `staging/`、无引用的孤儿 blob 与过期作业缓存。
3. **资源护栏（简单确定，拒绝 Swap）**：
   - 启动 `exclusive`（如 Fish Drama 3）或大型 `ondemand` 模型前，读取宿主机 `vm_stat` 可用内存与已运行 Runtime 占用；内存紧张时按 LRU 自动卸载空闲 `ondemand` Worker，仍不足则返回 `503 Memory budget exceeded` 列出占用清单，绝不把系统拖入 Swap。

---

## 4. 存量 ~70 GiB 权重统一搬迁与下游切换计划

> 迁移动作**绝不自动执行或静默删除源目录**，必须通过幂等 CLI 命令按「演练 → 搬迁校验 → 下游切换 → 确认清理」四步完成。

### 4.1 存量资产搬迁映射表

| 原散落路径 | 真实体积 | 目标 Kiwy 逻辑资产 ID | 目标模型 ID |
| :--- | ---: | :--- | :--- |
| `~/workspace/references/asr-study/weights/hf/.../whisper-large-v3-turbo` | 1.50 GiB | `mlx-whisper-large-v3-turbo` | `whisper-large-v3-turbo` |
| `~/workspace/references/asr-study/weights/hf/.../Qwen3-ASR-1.7B-bf16` | 3.80 GiB | `mlx-qwen3-asr-1.7b-bf16` | `qwen3-asr-1.7b` |
| `~/workspace/references/asr-study/weights/hf/.../cohere-transcribe-2.0-bf16` | 4.04 GiB | `mlx-cohere-transcribe-2.0-bf16` | `cohere-transcribe-2.0` |
| `~/workspace/references/asr-study/weights/hf/.../cohere-transcribe-2.0-nano-bf16` | 0.88 GiB | `mlx-cohere-transcribe-2.0-nano-bf16` | `cohere-transcribe-2.0-nano` |
| `~/.cache/huggingface/hub/.../whisper-small-mlx` | 0.45 GiB | `mlx-whisper-small` | `whisper-small-mlx` |
| `~/workspace/references/tts/fish-drama-3/model/` | 39.28 GiB | `mlx-fish-drama-3-8bit` | `fish-drama-3` |
| `~/workspace/references/tts/{lizheng,liufei,shuangkuaisisi}.wav` + `.txt` | ~7 MiB | Voice Profiles | `lizheng` / `liufei` / `shuangkuaisisi` |

*(注：`roso/apps/audio-intel` 的 `Nemotron-3-Diarization-8bit` 与 `Qwen-Audio-3.1-Jev-MLX-4bit` 属非核心双轨的音频智能模块，首期保持原位不受影响；待未来决定扩展 `diarization`/`audio_decision` 类别时可按同一 `migrate` 流程纳管。)*

### 4.2 迁移与切换 SOP

1. **只读预演**：`bun run kiwy -- migrate-legacy --dry-run`，输出盘点表、去重体积、目标磁盘空间余量与哈希检查。
2. **原子迁入与环境重建**：
   - `bun run kiwy -- migrate-legacy --mode move`（默认优先同卷硬链接/原子移动零额外拷贝，或 `--mode copy` 保守复制校验后再清理）；
   - **严禁直接移动旧 `.venv/`**（shebang 硬编码绝对路径会失效），由 Kiwy 在 `~/.kiwy/runtimes/<id>/` 通过 `uv sync` 全新构建隔离虚拟环境。
3. **冒烟验收**：`bun run kiwy -- smoke --all`，逐一验证 5 个本地 STT 模型与 `fish-drama-3` 同步合成在 Kiwy 下全部绿灯，且 `/v1/*` 响应体零绝对路径泄露。
4. **下游切换与退场**：
   - **Speedo**：将本地引擎端点统一指向 `http://127.0.0.1:37070/v1`（按 `model` 字段路由，无需再维护 18080/18081/18082 多端口）；
   - **Magpie**：新增 local provider `kiwy`（`http://127.0.0.1:37070/v1`），所有接入 Magpie 的 Agent 自动获得本机 STT/TTS；
   - **`his.fm` / 播客工作流**：改调 Kiwy Voice Profile + Longform TTS Job，并将质检 ASR 指向 Kiwy 托管的 `whisper-large-v3-turbo` / `cohere-transcribe-2.0`（彻底修复已断链的 `whisper.cpp`）；
   - 经哥人工确认切换稳定后，停止旧 `asr-study` 进程并清理旧胶水脚本与废弃权重目录。
