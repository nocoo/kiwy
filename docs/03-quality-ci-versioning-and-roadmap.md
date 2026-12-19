# 03 · 质量槽位、CI/版本控制与分阶段实施路线图

> 本文档定义 `kiwy` 接入 `system1-quality` + `nocoo/base-ci` 的 12 质量槽位映射、TDD 工程规范、本地 Git Hook 门禁、`system1-github-versioning` 单源版本控制、Caddy 端口登记计划，以及按原子化提交推进的 M0–M4 实施路线图。

---

## 1. TDD 与原子化提交规范

1. **文档先行，红绿重构**：每个里程碑先锁死契约与边界，优先针对纯业务逻辑、SQLite 仓储、权重状态机、HTTP 契约与 ViewModel 写失败测试（Red），实现最小代码通过测试（Green），再重构清理（Refactor）。
2. **零 GPU 确定性测试体系**：
   - CI（Ubuntu Linux Runner）无 Apple Silicon Metal GPU 且无 70 GiB 模型权重；
   - 所有 `L1 / L3 / L4 / P1` 测试基于合成内存 WAV（标准 RIFF PCM16 生成器）、临时权重夹具目录（`mkdtempSync`）与确定性 Mock Worker（`KIWY_MOCK_WORKERS=1`）全自动闭环运行；
   - 真实 Apple Silicon MLX 推理与 70 GiB 搬迁冒烟作为显式 `manual` 门禁在本机执行，绝不污染自动化测试或放进 CI。
3. **原子化提交**：每完成一个独立可验证切片即按 Conventional Commits（全小写 ≤50 字符，显式 `git add <files>`）提交，绝不绕过 `.githooks/`。

---

## 2. `system1-quality` 12 槽位与 `base-ci` 编排设计

`kiwy` 为纯本地自托管应用，遵循 `system1-quality` **无远端 CD 边界**：仅配置 `.github/workflows/pipeline.yml`（入口，含 PR 并发自取消）与 `.github/workflows/quality-slots.yml`（复用 `nocoo/base-ci` v2026.28 薄组合动作），`quality / Z1: Gate` 作为 `main` 分支唯一必需检查。

### 2.1 12 槽位映射表

| 槽位 | 状态 | CI 作业名 | 执行内容与核心约束 |
| :--- | :---: | :--- | :--- |
| **S1 Types** | `enforced` | `S1: Types` | `bun check --no-script`（`bun-check` 薄动作，不夹带生产构建） |
| **S2 Lint** | `enforced` | `S2: Lint` + `S2: Lint (Python)` | TS/JS/CSS/HTML/JSON：`bun fmt --check --no-script` 与 `bun lint --no-script --max-warnings=0`（`bun-lint-fmt`，免装依赖）；仓内 `workers/` Python 脚本：`py_compile` |
| **S3 Workflow** | `enforced` | `S3: Workflow` | `nocoo/base-ci/.github/actions/lint-workflows`（`actionlint` + 40 位 SHA 校验） |
| **G1 Secrets** | `enforced` | `G1: Secrets` | `nocoo/base-ci/.github/actions/scan-secrets`（`fetch-depth: 1`，`gitleaks --redact`） |
| **G2 Dependencies** | `enforced` | `G2: Dependencies` | `nocoo/base-ci/.github/actions/scan-dependencies`（`osv-scanner.toml`，扫描 `bun.lock` 及 `workers/*/uv.lock`） |
| **B1 Build** | `enforced` | `B1: Build` | 单次构建 `packages/web/dist` 并通过 `actions/upload-artifact` 输出 `kiwy-web-dist`，下游 `L4`/`P1` 直接下载复用，禁止重复构建 |
| **L1 Unit** | `enforced` | `L1: Unit` + `L1: Unit (Workers)` | Bun LCOV 总量覆盖率门禁（`bun-test` `lcov_gate.ts`，**90% lines / 90% functions** + `source-globs` 防未导入漏检，覆盖 `packages/core/src`、`packages/shared/src` 与 `packages/web/src/viewmodels`，排除 `.tsx`、`types`、barrel、CLI 入口与 `mock.ts`）；Python Worker 纯 mock 单元测试（零 GPU/零权重） |
| **L2 Runtime** | `N/A` | `L2: Runtime` (`skipped`) | 纯 Bun 本地服务，无 Cloudflare `workerd`/`miniflare` 运行时绑定；`bun:sqlite` 与 HTTP 契约归入 `L1`/`L3` |
| **L3 Integration** | `enforced` | `L3: Integration` | 真实启动 `Kiwy` Daemon（port `0` + `KIWY_HOME=mkdtempSync` + Fake/Mock Worker 子进程），端到端验证 `/v1/*` 协议、权重安装/升级/删除/GC 真实文件系统变更、路径隐匿红线、Voice 哈希校验与 `usage_events` 落库 |
| **L4 E2E** | `enforced` | `L4: E2E` | 单一 Desktop Chromium（`setup-playwright` `install-deps: auto`），消费 `B1` 的 `kiwy-web-dist`，3–6 个核心冒烟 spec（启动、导航、Models/Weights 安装与删除流程、Playground 转写与合成、Voices 管理、Jobs/Usage 视图），端口 `17070`（`pre-push` 用 `27070`） |
| **P1 Package** | `enforced` | `P1: Package` | 消费 `B1` 的 `kiwy-web-dist`，运行 `scripts/verify-package.ts` 校验预构建静态资源、`/api/live` 版本号一致性、`kiwy --version` / CLI 子命令与 `kiwy serve` 启动冒烟 |
| **Z1 Gate** | `enforced` | `Z1: Gate` | 无 `actions/checkout`，调用 `nocoo/base-ci/.github/actions/z1-gate` 汇总全部必需槽位与子作业并校验统一 `tested-sha` |

*(注：真实 Apple Silicon MLX 模型冒烟与存量 70 GiB 权重搬迁验证记为 `manual` 槽外本机验收，不进入 CI。)*

### 2.2 本地 Git Hooks（`.githooks/`）

每克隆执行一次 `bun run hooks:install`（写入 `core.hooksPath=.githooks`）：

- **`pre-commit`（目标 ≤30s，上限 1min）**：先执行 `git diff --cached --check`、`bun fmt --staged --no-script`、`bun lint --staged --no-script --max-warnings=0`，再导出 Git staged index 到独立临时快照并链接 workspace 依赖，执行 `S2 Lint (Python)` → `S1 Types`（`bun check --no-script`）→ `S3 Workflow` → `L1 Unit` → `L1 Unit (Workers)` → `G1 Secrets (staged)`。绝不读取未暂存的修复。
- **`pre-push`（目标 ≤2.5min，上限 5min）**：按 pre-push stdin 每个待推 OID 建临时 `git worktree --detach`，依次执行 `G1 Secrets (commit range)` → `G2 Dependencies (osv-scanner)` → `B1 Build` → `L3 Integration` → `P1 Package` → `L4 E2E`（隔离端口 `27070`）。

---

## 3. 版本控制与发布规范（`system1-github-versioning`）

1. **单一权威版本号**：根 `package.json` 的 `version` 字段（初始 `0.1.0`）是全仓唯一事实源，存储 `X.Y.Z`。
2. **三处同步派发面**（严禁手工独立维护版本号）：
   - Web UI Sidebar 顶部站点名右侧等宽徽章：展示 `vX.Y.Z`；
   - `GET /api/live` 响应体 `version` 字段：返回 `X.Y.Z`；
   - CLI `kiwy --version` 输出：`vX.Y.Z`。
3. **语义化递增规则**：
   - `X`（major）：破坏性公开 `/v1/*` 或 `/api/*` 契约、SQLite 不兼容 schema 变更；
   - `Y`（minor）：新增核心 Driver、页面/模块、主要 API 能力；
   - `Z`（patch）：修复、重构、依赖维护、文档或配置改动。
4. **自动化发版脚本**：内置 `scripts/release.ts`（`bun run release -- [--dry-run|patch|minor|major|X.Y.Z]`），自动推进版本、同步锁文件、从提交历史生成根 `CHANGELOG.md`，在全部本地门禁与 CI `Z1: Gate` 通过且获得明确授权后推送 `vX.Y.Z` tag 并创建 GitHub Release。

---

## 4. 本机 Caddy 登记与资源隔离规划

按照 `system0-machine-caddy` 端口分配规范，为 `kiwy` 预留个人 7000 系列下一个空闲主端口 **`7070`**（在 M1/M2 代码就绪准备启动本机开发服务时，经 `caddyctl.py` 正式写入 `system` 仓 `registry.json` 并 `apply`）：

| 通道 | 端口 / 域名 / 状态路径 | 隔离边界 |
| :--- | :--- | :--- |
| **Dev Web UI** | `https://kiwy.dev.hexly.ai` → `127.0.0.1:7070` | 本机回环专用（`localOnly: true`） |
| **Dev Daemon API** | `127.0.0.1:37070`（状态 `~/.kiwy/`） | 日常权重仓、SQLite 与受管 Worker（`18180–18299`）；测试绝不触碰 |
| **L4 E2E** | `127.0.0.1:17070`（预构建 `dist` + `KIWY_MOCK_WORKERS=1`） | 临时 `KIWY_HOME`，合成音频与 Mock Worker |
| **Pre-push E2E** | `127.0.0.1:27070` | 独立于日常与常规 E2E 的推送前验证端口 |
| **L1 / L3 Tests** | 端口 `0` + `mkdtempSync` | 完全无状态内存/临时目录隔离 |

---

## 5. 分阶段实施路线图（M0 → M4）

### M0 · 仓库治理与文档基线（本阶段）
- 初始化 Git 仓（`main`）、`LICENSE`、`.gitignore`、`.env.example`、`Retrospective.md`；
- 交付完整编号设计文档 `docs/01–03`、`AGENTS.md`（通过 `audit_agents.py --strict`）与双语 `README.md` / `docs/README.en.md`。

### M1 · Monorepo 脚手架、CI 槽位与核心控制面（TDD）
- 搭建 Bun Workspaces（`@kiwy/shared`、`@kiwy/core`、`@kiwy/web`）、`biome.json`、`bunfig.toml`、`osv-scanner.toml`、`.githooks/`、`.github/workflows/{pipeline,quality-slots}.yml`、`scripts/release.ts`；
- TDD 实现 `kiwy.sqlite` Schema & 迁移、Weight Asset Manager（install / verify / upgrade / delete / GC / inode 去重磁盘核算）、Runtime Process Manager（spawn / health / idle TTL / memory guard）、Usage Tracker、Voice Profile Store；
- TDD 实现北向 OpenAI `/v1/models`、`/v1/audio/transcriptions`、`/v1/audio/speech`（含 `X-Decode-Ms` / `X-Kiwy-Warnings` / 路径零泄露校验）及全部 `/api/*` 与 `kiwy` CLI；
- 通过全套 `S1/S2/S3/G1/G2/L1(90/85)/L3` 测试。

### M2 · 标准化本地 Workers、Basalt Dashboard 与 Caddy 上线
- 实现 4 个标准化仓内 Worker（`workers/{mlx-whisper,mlx-audio-stt,fish-drama,mlx-audio-tts}`）+ Python `ruff` 与纯 mock 单测；
- 按 `system1-design-basalt` D0–D6 实现 5 视图 MVVM Dashboard（Overview & Storage / Models & Weights / Playground / Voices / Jobs & Usage）；
- 落地 `B1 Build`、`L4 E2E`（Desktop Chromium 核心冒烟）与 `P1 Package` 验证；
- 按 `system0-machine-caddy` 流程登记 `7070` (`https://kiwy.dev.hexly.ai`) 并 `apply`。

### M3 · 存量 ~70 GiB 权重统一搬迁与本机生态切换
- 实现并执行 `kiwy migrate-legacy --dry-run` 与正式搬迁，收编现有 5 个本地 STT 模型、`fish-drama-3` 与全部参考音色到 `~/.kiwy/`；
- 全量实机 `smoke` 验收；
- 切换 `speedo`、`magpie` 等下游指向 `http://127.0.0.1:37070/v1`，经确认后停用并清理旧 `asr-study` 胶水脚本与冗余权重目录。

### M4 · 长播客异步生产流水线与多类型共存扩展
- 将 `fish-drama-podcast` 工程化长播客管线（token 预算分段、`.codes.npz` codec 续跑、`target-v2` FFmpeg 标准化、字节级校验 + 调用 Kiwy 本机 Whisper/Cohere 自动质检）完整收编进 Kiwy Async Jobs；
- 按需一键安装共存的轻量秒级本地 TTS（如 `Kokoro` / `Qwen3-TTS`）或真流式 STT Driver（如 `Sherpa-ONNX` / `Parakeet`），验证“多类型轻重共存 + 一键安装/升级/删除”端到端闭环。
