# 01 · Kiwy 总体架构、统一权重仓与 Basalt 工作台设计

> 本文档定义 `kiwy` 的产品定位、五大架构不变量、基于 **Bun + React 19 + `@nocoo/basalt`** 的 Monorepo 拓扑、单一权威权重与数据目录（`~/.kiwy/`）、SQLite WAL Schema 以及 Dashboard MVVM 信息架构。配套对外接口规范、异构 Driver 抽象与存量权重搬迁方案见 [02-protocols-drivers-and-weight-lifecycle.md](./02-protocols-drivers-and-weight-lifecycle.md)，TDD、CI 质量槽位、版本控制与实施路线图见 [03-quality-ci-versioning-and-roadmap.md](./03-quality-ci-versioning-and-roadmap.md)。

---

## 1. 产品定位与五大架构不变量

`kiwy` 是面向本机自托管（Apple Silicon 优先，兼顾跨平台 CLI/容器测试）的**统一本地语音模型管理与网关平台**——定位为「**语音领域的 Magpie**」。

与通用 LLM 推理框架不同，`kiwy` 的核心重心**不是高并发调度**，而是彻底解决本地多套 STT / TTS 模型长期演进带来的权重散落、胶水脚手架重复、版本冲突、磁盘失控与用量不可见问题，实现六个直觉目标：

1. **看得到**：所有本地模型、权重版本/量化、真实磁盘占用、许可证与运行态集中呈现；
2. **调得起**：全本机统一通过 `http://127.0.0.1:37070/v1` 按逻辑模型 ID 或别名调用，按需自动冷启动，彻底替代手写胶水脚本；
3. **不泄密路径**：权重由 `kiwy` 独占管理，对外 API 与下游应用一律不暴露宿主机权重文件路径；
4. **好升级与删除**：支持一键拉取/升级版本或切换量化，支持安全删除与孤儿权重垃圾回收（GC）；
5. **管得住磁盘**：精确核算每个模型权重、隔离虚拟环境、参考音色与作业产物的真实字节数；
6. **记全使用情况**：完整审计每一次转写与合成的调用方、时长、解码耗时、RTFx 与冷热活跃度，辅助清理长期闲置的大体量权重。

全系统严格执行以下五项架构不变量：

| 编号 | 核心原则 | 架构硬约束 |
| :--- | :--- | :--- |
| **P1** | **权重主权与路径隐匿**<br>*(Weight Sovereignty & Zero Path Leakage)* | `kiwy` 独占 `~/.kiwy/weights/` 单一权威权重仓。外部 `/v1/*` 接口、下游消费方（`speedo`、`magpie`、`roso`、`his.fm`）及公开响应体严格按逻辑 `model` ID / 别名与 `voice_id` 寻址，**绝不暴露或要求调用方传入宿主机绝对权重路径**。 |
| **P2** | **零 Python 控制面 + 隔离 Worker 池**<br>*(Zero-Python Control Plane & Isolated Workers)* | 控制面、网关、SQLite 台账、资产管理与 Web UI 保持 100% 纯 TypeScript（Bun）。每个本地推理后端作为独立子进程 Worker 运行，各自维护隔离的 `uv` `.venv`（`~/.kiwy/runtimes/<id>/`）或原生二进制，彻底隔离 `mlx-audio` 等版本冲突，且重建环境不重下权重。 |
| **P3** | **多模态共存与能力诚实**<br>*(Multi-Kind Coexistence & Capability Honesty)* | 同一平台统一管理任意类别、任意体量的本地语音模型（STT、TTS 为首期核心双轨，架构可扩展至 Diarization、Audio Decision 等，轻量常驻与重型按需无缝共存）。所有模型必须如实声明 `capabilities`，**严禁为 Batch 模型伪造 Streaming**；调用方传入模型不支持的参数时须显式返回告警头或拒绝。 |
| **P4** | **生命周期优先，克制调度**<br>*(Lifecycle-First, Simple Deterministic Gate)* | 重点投入权重全生命周期（Install / Migrate / Verify / Upgrade / Delete / GC）、磁盘核算与用量统计；推理调度保持简单确定（每 Worker 串行门控 + 重型模型独占门控 + 空闲 TTL 自动卸载 + 启动前内存水位检查），不做投机性的分布式/复杂并发抽象。 |
| **P5** | **纯回环免鉴权与彻底隔离测试**<br>*(Loopback-Only & Hermetic Tests)* | Daemon 与 Worker 仅监听 `127.0.0.1`，Web UI 经本机 Caddy `https://kiwy.dev.hexly.ai`（`localOnly: true`）反代，不设账号认证并静默兼容 OpenAI SDK 传入的 `Authorization: Bearer` 头。所有自动化测试强制通过 `KIWY_HOME=mkdtempSync(...)`、端口 `0` / `27070` 与确定性 Mock Worker 隔离运行，绝不触碰 `~/.kiwy/` 与日常端口。 |

---

## 2. 技术栈与 Monorepo 拓扑

### 2.1 技术栈（与 `speedo` 对齐）

- **控制面与包管理**：**Bun**（Bun Workspaces、`bun:sqlite` WAL 模式、`Bun.serve` HTTP / SSE / WebSocket / Range 音频流）。
- **静态质量与类型**：**TypeScript (Strict Mode)** + **Biome**（全仓统一 Format & Lint，`0 error / 0 warning`）+ Python Worker 侧 **Ruff**（`0 error / 0 warning`）。
- **Web Dashboard**：**React 19 + Vite + Tailwind CSS v4 + `@nocoo/basalt` (`>= 3.6.3`)** + **Recharts**（挂接 `@nocoo/basalt/components/chart` 引擎无关壳层），严格遵循 MVVM 分层（零 DOM `*.state.ts` ViewModels + 薄 Hooks + 无裸控件无直调 `fetch` 的纯展示 Views）。
- **标准化本地 Worker 模板**：位于仓内 `workers/` 目录，每个 Worker 为极薄的标准化入口（统一 `/health`、`/v1/models`、`/internal/unload` 与数据面契约），运行期由 Kiwy 在 `~/.kiwy/runtimes/<id>/.venv` 下经 `uv` 自动构建与托管。

### 2.2 系统拓扑

```mermaid
flowchart LR
    subgraph Callers["本机消费方 (127.0.0.1)"]
        Speedo["Speedo (双轨 ASR 评测)"]
        Magpie["Magpie (Local Audio Provider)"]
        Roso["Roso / his.fm / Agent CLI / curl"]
        Browser["Browser (https://kiwy.dev.hexly.ai)"]
    end

    subgraph KiwyCore["Kiwy Daemon (127.0.0.1:37070 · Bun)"]
        Gateway["OpenAI 兼容网关 /v1/*\n(Models · Transcriptions · Speech)"]
        Control["管理与生产面 /api/*\n(Weights · Runtimes · Voices · Jobs · Usage · Live)"]
        WeightMgr["Weight Asset Manager\n(Install · Migrate · Verify · Upgrade · Delete · GC)"]
        RuntimeMgr["Runtime Process Manager\n(Spawn · Health · Idle TTL · Memory Guard · GPU Gate)"]
        UsageDB["kiwy.sqlite (WAL, 0600)"]
    end

    subgraph KiwyHome["权威本地数据仓 (~/.kiwy/)"]
        Weights["weights/ (models + shared hf blobs + staging)"]
        Runtimes["runtimes/ (per-engine isolated uv .venv)"]
        Voices["voices/ (verified WAV + transcript + SHA-256)"]
        Jobs["jobs/ (plans + codec checkpoints + masters)"]
    end

    subgraph Workers["托管隔离 Worker 进程 (127.0.0.1:18180+)"]
        W1["mlx-whisper (STT)"]
        W2["mlx-audio-stt (Qwen3-ASR / Cohere 2 & Nano)"]
        W3["fish-drama (重型克隆 TTS + 长播客)"]
        W4["mlx-audio-tts (轻量 TTS 共存扩展)"]
    end

    Speedo & Magpie & Roso --> Gateway
    Browser -->|"Vite :7070 / Prebuilt Dist"| Control
    Gateway & Control --> RuntimeMgr & WeightMgr & UsageDB
    WeightMgr <--> Weights & Voices & Jobs
    RuntimeMgr <--> Runtimes
    RuntimeMgr <-->|"Loopback HTTP"| Workers
    Workers -->|"只读挂载逻辑权重"| Weights
```

### 2.3 Monorepo 目录结构

```text
kiwy/
├── .gitignore
├── .env.example
├── LICENSE
├── AGENTS.md                         # system1 v3 Profile A 紧凑契约（英文）
├── README.md                         # 中文项目总览（英文版位于 docs/README.en.md）
├── Retrospective.md                  # 事故复盘记录
├── biome.json                        # Biome 0-warning 规则
├── bunfig.toml                       # Bun test 与 90/85 覆盖率门槛
├── osv-scanner.toml                  # G2 依赖漏洞扫描配置
├── playwright.config.ts              # L4 单一 Desktop Chromium E2E 配置
├── package.json                      # 唯一权威 X.Y.Z 版本与根脚本
├── tsconfig.json
├── .githooks/
│   ├── pre-commit                    # Staged index 快照：S1/S2/S3/G1/L1
│   └── pre-push                      # Detached worktree：G1/G2/B1/L3/P1/L4
├── .github/workflows/
│   ├── pipeline.yml                  # 统一入口（纯本地应用，无远端 CD）
│   └── quality-slots.yml             # system1-quality 12 槽位编排（base-ci v2026.26）
├── docs/
│   ├── README.en.md                  # 英文对等 README
│   ├── 01-architecture.md
│   ├── 02-protocols-drivers-and-weight-lifecycle.md
│   └── 03-quality-ci-versioning-and-roadmap.md
├── scripts/
│   ├── dev.ts                        # 并行拉起 Daemon (:37070) + Vite Web (:7070)
│   ├── e2e-server.ts                 # 预构建 dist + KIWY_MOCK_WORKERS=1 隔离测试服
│   ├── verify-package.ts             # P1 产物、CLI 与 serve 启动冒烟校验
│   ├── release.ts                    # 单源 X.Y.Z 发版自动化脚本
│   └── link-workspace-deps.sh        # pre-commit/pre-push 离线快照依赖链接
├── workers/                          # 标准化隔离本地 Worker 模板（替代散落胶水代码）
│   ├── mlx-whisper/                  # pyproject.toml + worker.py
│   ├── mlx-audio-stt/                # 统一驱动 Qwen3-ASR / Cohere 2 & Nano 等
│   ├── fish-drama/                   # 驱动 Fish Audio Drama 3 同步 + 长播客分段
│   └── mlx-audio-tts/                # 通用轻量 MLX TTS（Kokoro / Qwen3-TTS 等）
└── packages/
    ├── shared/                       # @kiwy/shared：TS 类型、能力契约、错误码、常量
    ├── core/                         # @kiwy/core：SQLite、权重仓、Runtime 托管、Gateway、CLI
    └── web/                          # @kiwy/web：React 19 + @nocoo/basalt MVVM Dashboard
```

---

## 3. 权威本地存储布局（`~/.kiwy/`）

所有运行时数据、模型权重、隔离虚拟环境与用户资产统一收口在 `KIWY_HOME`（默认 `~/.kiwy/`），严禁落入 Git 仓库：

```text
~/.kiwy/
├── kiwy.sqlite                       # 权威元数据、权重台账、音色表、作业与用量库 (WAL, 0600)
├── weights/                          # Kiwy 独占权重仓（对外永不暴露路径）
│   ├── hf/                           # 受管 HF 缓存（由 Kiwy 统一维护 hub/blobs 与引用计数）
│   ├── snapshots/                    # 按逻辑资产 ID 组织的不可变版本目录
│   │   └── <asset_id>/<revision>/    # 权重实体或硬链接/符号链接视图 + manifest.json
│   └── staging/                      # 原子下载与升级暂存区（失败可安全 GC）
├── runtimes/                         # 每个 Runtime 独立的 uv .venv（不含权重，可随时重建）
│   ├── mlx-whisper/.venv
│   ├── mlx-audio-qwen3/.venv
│   ├── mlx-audio-cohere/.venv
│   └── fish-drama/.venv
├── voices/                           # 参考音色资产（<voice_id>.wav + 元数据在 SQLite）
├── jobs/                             # 长文本异步任务产物（plan.json / NNN.codes.npz / master.wav）
└── logs/                             # daemon.log 及各 <runtime_id>.log
```

### 磁盘占用核算口径（解决软链接重复统计失真）

由于 Hugging Face 缓存存在 `snapshots/ -> ../../blobs/` 软链接，普通 `du -shL` 会将权重体积翻倍虚报。`kiwy` 统一按 **inode / 真实目标文件去重**计算每个权重资产的精确字节数，并按五类资产分项统计：

1. **模型权重（Weights）**：逐模型真实磁盘字节数 + 共享缓存占用；
2. **推理环境（Runtimes `.venv`）**：逐引擎 Python 虚拟环境占用；
3. **音色素材（Voices）**：参考音色 WAV 总占用；
4. **任务产物（Jobs）**：历史播客/批量任务输出与 checkpoint 占用；
5. **可回收空间（Reclaimable）**：孤儿 `blobs/`、中断的 `staging/` 目录、已删除模型的残留缓存。

---

## 4. SQLite WAL Schema 设计（`~/.kiwy/kiwy.sqlite`）

开启 `PRAGMA journal_mode = WAL`、`PRAGMA foreign_keys = ON`、`PRAGMA busy_timeout = 5000`，文件权限强制 `0600`。核心 7 张表：

```sql
-- 1. 权重资产台账（核心：看得到、管版本、算体积、可升级、可安全删除）
CREATE TABLE weight_assets (
  id TEXT PRIMARY KEY,                -- 逻辑资产 ID，如 'mlx-whisper-large-v3-turbo'
  display_name TEXT NOT NULL,
  source_kind TEXT NOT NULL,          -- 'huggingface' | 'local_import'
  source_repo TEXT NOT NULL,          -- 如 'mlx-community/whisper-large-v3-turbo'
  active_revision TEXT NOT NULL,      -- 当前激活 commit/rev 或 'local'
  latest_remote_revision TEXT,        -- 最近一次检查更新发现的远端 rev
  quantization TEXT,                  -- 'bf16' | '8bit' | '4bit' | 'fp16' | 'gguf-q8'
  license TEXT NOT NULL,              -- 如 'MIT' | 'Apache-2.0' | 'Fish-Audio-Community'
  storage_rel_path TEXT NOT NULL,     -- 相对 ~/.kiwy/weights/ 的内部路径（绝不对外暴露）
  size_bytes INTEGER NOT NULL,        -- 去重后的真实磁盘字节数
  file_count INTEGER NOT NULL,
  manifest_sha256 TEXT,               -- 文件清单摘要（用于完整性校验）
  status TEXT NOT NULL,               -- 'installed' | 'downloading' | 'upgrading' | 'corrupted' | 'deleting'
  installed_at TEXT NOT NULL,
  verified_at TEXT,
  updated_at TEXT NOT NULL
);

-- 2. 隔离推理 Runtime 进程定义
CREATE TABLE runtimes (
  id TEXT PRIMARY KEY,                -- 如 'mlx-whisper' | 'mlx-cohere' | 'fish-drama'
  display_name TEXT NOT NULL,
  driver TEXT NOT NULL,               -- 'mlx-whisper' | 'mlx-audio-stt' | 'fish-drama' | 'mlx-audio-tts' | 'mock'
  kind TEXT NOT NULL,                 -- 'stt' | 'tts' | 'both'
  venv_rel_path TEXT NOT NULL,        -- 相对 ~/.kiwy/runtimes/ 的路径
  host TEXT NOT NULL DEFAULT '127.0.0.1',
  port INTEGER NOT NULL UNIQUE,
  residency TEXT NOT NULL,            -- 'pinned' | 'ondemand' | 'exclusive'
  idle_unload_sec INTEGER NOT NULL DEFAULT 600,
  est_resident_mb INTEGER NOT NULL DEFAULT 0,
  est_peak_mb INTEGER NOT NULL DEFAULT 0,
  config_json TEXT NOT NULL DEFAULT '{}',
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

-- 3. 对外暴露的模型目录与诚实能力声明
CREATE TABLE models (
  id TEXT PRIMARY KEY,                -- 对外逻辑模型 ID，如 'cohere-transcribe-2.0'
  display_name TEXT NOT NULL,
  task TEXT NOT NULL,                 -- 'stt' | 'tts'（可扩展）
  family TEXT NOT NULL,               -- 'Whisper' | 'Qwen3-ASR' | 'Cohere Transcribe' | 'Fish Drama'
  vendor TEXT NOT NULL,               -- 'openai' | 'qwen' | 'cohere' | 'fish'
  runtime_id TEXT NOT NULL REFERENCES runtimes(id) ON DELETE RESTRICT,
  weight_asset_id TEXT NOT NULL REFERENCES weight_assets(id) ON DELETE RESTRICT,
  upstream_model_ref TEXT NOT NULL,   -- 传给内部 Worker 的模型标识引用
  capabilities_json TEXT NOT NULL,    -- 强类型 SttCapabilities | TtsCapabilities
  defaults_json TEXT NOT NULL DEFAULT '{}',
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

-- 4. Magpie 风格逻辑别名（下游可指向 stt/default、tts/default 等稳定入口）
CREATE TABLE model_aliases (
  alias TEXT PRIMARY KEY,             -- 如 'stt/default' | 'stt/fast' | 'tts/default'
  target_model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
  description TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL
);

-- 5. TTS 参考音色资产库
CREATE TABLE voice_profiles (
  id TEXT PRIMARY KEY,                -- 如 'lizheng' | 'liufei' | 'shuangkuaisisi'
  display_name TEXT NOT NULL,
  language TEXT NOT NULL DEFAULT 'zh',
  gender TEXT NOT NULL DEFAULT 'unknown',
  audio_rel_path TEXT NOT NULL,       -- 相对 ~/.kiwy/voices/ 的路径（对外不暴露）
  audio_sha256 TEXT NOT NULL,
  sample_rate INTEGER NOT NULL,
  channels INTEGER NOT NULL DEFAULT 1,
  duration_ms INTEGER NOT NULL,
  size_bytes INTEGER NOT NULL,
  reference_text TEXT NOT NULL,
  transcript_verified INTEGER NOT NULL DEFAULT 0,
  consent_note TEXT NOT NULL DEFAULT '',
  compatible_families_json TEXT NOT NULL DEFAULT '["Fish Drama"]',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

-- 6. 全量调用审计与使用统计（支撑用量看板与冷模型清理决策）
CREATE TABLE usage_events (
  id TEXT PRIMARY KEY,                -- ULID / UUID
  request_id TEXT NOT NULL,
  task TEXT NOT NULL,                 -- 'stt' | 'tts' | 'job_tts'
  model_id TEXT NOT NULL,             -- 保留文本而非外键，删除模型后历史用量不丢失
  alias_used TEXT,
  runtime_id TEXT NOT NULL,
  caller TEXT NOT NULL DEFAULT 'unknown', -- 来自 X-Kiwy-Caller 或 User-Agent（如 speedo / magpie / playground）
  voice_id TEXT,
  status TEXT NOT NULL,               -- 'ok' | 'error' | 'cancelled'
  http_status INTEGER NOT NULL,
  audio_duration_ms INTEGER,          -- 输入（STT）或输出（TTS）音频物理时长
  input_chars INTEGER,                -- TTS 输入字符数
  output_chars INTEGER,               -- STT 输出字符数
  output_bytes INTEGER,               -- TTS 输出音频字节数
  queue_ms REAL NOT NULL DEFAULT 0,
  decode_ms REAL,                     -- 引擎纯解码耗时（X-Decode-Ms）
  total_ms REAL NOT NULL,
  rtfx REAL,                          -- audio_duration_ms / decode_ms
  warnings_json TEXT NOT NULL DEFAULT '[]',
  error_message TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX idx_usage_events_model_time ON usage_events(model_id, created_at DESC);
CREATE INDEX idx_usage_events_time ON usage_events(created_at DESC);

-- 7. 长文本异步作业（如 Fish Drama 3 30–60 分钟播客合成 + 本地 STT 质检）
CREATE TABLE jobs (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,                 -- 'tts_longform'
  status TEXT NOT NULL,               -- 'queued' | 'planning' | 'running' | 'postprocessing' | 'verifying' | 'completed' | 'failed' | 'cancelled'
  model_id TEXT NOT NULL,
  voice_id TEXT,
  verify_stt_model_id TEXT,           -- 完成后调用本机哪个 STT 模型做质检
  preset TEXT NOT NULL DEFAULT 'podcast-target-v2',
  source_sha256 TEXT NOT NULL,
  total_segments INTEGER NOT NULL DEFAULT 0,
  completed_segments INTEGER NOT NULL DEFAULT 0,
  output_duration_ms INTEGER,
  work_rel_dir TEXT NOT NULL,         -- 相对 ~/.kiwy/jobs/ 的内部目录
  summary_json TEXT NOT NULL DEFAULT '{}',
  error_message TEXT,
  created_at TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT,
  updated_at TEXT NOT NULL
);
```

---

## 5. Basalt MVVM Web Dashboard 设计

遵循 `system1-design-basalt`（`>= 3.6.3`）D0–D6 标准与严格 MVVM 分层：

- **壳层与导航（D2 / D3）**：`ThemeProvider` + `AccentProvider` + `TooltipProvider` + `<Toaster />`；唯一 `AppShell` → `Sidebar`（`SidebarBrand` 右侧展示 `vX.Y.Z` 单源等宽版本徽章）+ `AppMain`（`AppHeader` 含真实面包屑与 `ThemeToggle` + 唯一 `ContentIsland`）；表面严格遵循 `L0 → L1 → L2 → L3` 哑光递增层级，禁止裸 `button`/`input`/`select` 和硬编码色值。
- **MVVM 边界**：`packages/web/src/viewmodels/*.state.ts` 存放 100% 零 DOM 纯 TS 状态机与计算逻辑（进入 `L1 Unit` 90/85 覆盖率）；`packages/web/src/services/api-client.ts` 统一封装 Daemon HTTP/SSE；`packages/web/src/views/*.tsx` 与 `components/*.tsx` 仅做展示与事件绑定（由 `L4 E2E` 验证）。
- **5 个核心视图（高信息密度，无冗余装饰）**：

| 视图 | 路径 | 核心解决的问题 | 主要交互与数据呈现 |
| :--- | :--- | :--- | :--- |
| **Overview & Storage** | `/` | 看清全局状态与磁盘钱袋子 | 4 张 `StatCard`（模型总数 / 运行中 Runtime / 权重总占用 / 30 天调用与总音频时长）、宿主机统一内存水位条、磁盘五维构成图（`ChartFrame` + Recharts）、冷模型清理建议与一键孤儿 GC 按钮 |
| **Models & Weights** | `/models` | **核心主屏**：看得到、调得起、升级与删除 | STT / TTS 分类筛选与搜索；每行展示型号/量化/真实体积/License/能力标签/最近使用时间/运行态与 VRAM；行内操作：**启动 / 停止 / 卸载 / 冒烟测试 / 检查升级 / 删除权重（弹出影响范围与可释放 GB 确认框）**；顶部集成「安装 / 迁移权重」与「别名管理（`stt/default` 等）」抽屉 |
| **Playground** | `/playground` | 验证模型随时「调得起」 | **STT Tab**：拖拽音频或麦克风录音 → 单模型或双模型并排转写，展示词时间戳、`X-Decode-Ms` 与 RTFx；**TTS Tab**：选模型 + Voice Profile 输入文本即时合成并在线播放 |
| **Voices** | `/voices` | 统一管参考音色，消灭路径与文稿错配 | 音色卡片列表（采样率 / 时长 / SHA-256 校验状态 / 授权备注）、内嵌试听、新建/编辑音色时支持**一键调用 Kiwy 本地 STT 起草参考逐字稿**并人工确认锁定 |
| **Jobs & Usage** | `/activity` | 管长任务进度 + 像 Magpie 一样查用量 | 上半区为长文本异步 TTS 作业队列（分段进度条、续跑、查看本地 STT 质检差异、下载 WAV/MP3）；下半区为 `/v1/audio/*` 调用审计流水与按模型/调用方的用量统计表 |
