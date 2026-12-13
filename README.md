<p align="center">
  <img src="assets/brand/icon-rounded.png" alt="Kiwy" width="128" height="128" />
</p>
<h1 align="center">Kiwy</h1>
<p align="center">面向本机的自托管 STT / TTS 语音模型管理平台与统一回环网关。</p>
<p align="center"><a href="docs/README.en.md">English</a></p>

## 这是什么

Kiwy 是一个纯本机、免鉴权（仅绑定 `127.0.0.1`）的语音模型自托管控制面与 OpenAI 兼容网关，定位为「语音领域的 Magpie」。它统一接管本机多种异构本地推理后端（如 `mlx-whisper`、`mlx-audio` 驱动的 Qwen3-ASR / Cohere Transcribe 2、Fish Audio Drama 3 及后续轻量 TTS / 流式 STT 引擎），集中治理权重文件、磁盘占用、参考音色与调用审计，彻底替代分散在各项目中的胶水脚本。

## 功能

- **统一权重仓与路径隐匿**：将权重集中托管在 `~/.kiwy/weights/`，支持从 Hugging Face 或本机存量目录原子安装、核验、升级版本、切换量化、安全删除与孤儿 blob 垃圾回收；对外仅暴露逻辑模型 ID 与别名（如 `stt/default`、`tts/default`），绝不泄露宿主机文件路径。
- **多类型模型共存与隔离调度**：同一平台同时管理轻量常驻模型与重型独占模型；控制面保持纯 TypeScript，各推理引擎作为独立隔离 `uv` Worker 子进程运行，规避依赖冲突，并提供空闲 TTL 卸载与启动前内存水位检查。
- **OpenAI 兼容数据面与诚实能力声明**：提供 `GET /v1/models`、`POST /v1/audio/transcriptions`、`POST /v1/audio/speech` 等统一本地入口，附带 `X-Decode-Ms` 遥测头与能力矩阵，拒绝为离线 Batch 模型伪造流式推理，方便 `speedo`、`magpie`、`roso` 与本机 Agent 一键接入。
- **参考音色资产库与长文本异步作业**：统一管理零样本语音克隆参考音频与已核验逐字稿（支持调用本机 STT 一键起草逐字稿并锁定 SHA-256），并为长播客合成提供分段断点续跑、后处理与本地 ASR 质检闭环。
- **磁盘核算与用量审计工作台**：基于 `@nocoo/basalt` MVVM 构建仪表盘，精确核算去重后的权重/环境/音色/产物磁盘占用，完整记录每次调用的时长、耗时、RTFx 与冷模型活跃度。

## 快速开始

```bash
bun install
bun run hooks:install
bun run dev
```

启动后访问本地工作台 `https://kiwy.dev.hexly.ai`（`127.0.0.1:7070`），OpenAI 兼容回环网关位于 `http://127.0.0.1:37070/v1`。

常用 CLI 与校验命令：

```bash
bun run kiwy -- status
bun run kiwy -- migrate-legacy --dry-run
bun run check && bun run test:unit && bun run test:workers && bun run test:integration
bun run build && bun run test:package && bun run test:e2e
```

## 技术栈

- **控制面与网关**：Bun + TypeScript + `bun:sqlite`（WAL）
- **Web 工作台**：React 19 + Vite + Tailwind CSS v4 + `@nocoo/basalt`（严格 MVVM）+ Recharts
- **本地推理 Worker**：标准化隔离 Python（`uv`、`mlx-whisper`、`mlx-audio`）与可扩展原生二进制 Driver
- **本地 HTTPS 反代**：Caddy（`https://kiwy.dev.hexly.ai` → `127.0.0.1:7070`，Daemon `127.0.0.1:37070`）

## 文档

- [总体架构、统一权重仓与工作台设计](docs/01-architecture.md)
- [对外接口规范、异构 Driver 抽象与权重生命周期](docs/02-protocols-drivers-and-weight-lifecycle.md)
- [质量槽位、CI/版本控制与分阶段路线图](docs/03-quality-ci-versioning-and-roadmap.md)
- [本机存量迁移实录与下游消费方迁移指南](docs/04-consumer-migration-guide.md)
- [项目工程契约（AGENTS.md）](AGENTS.md)
- [事故复盘（Retrospective.md）](Retrospective.md)

## 许可证

本项目基于 [MIT License](LICENSE) 开源。被 Kiwy 纳管的第三方模型权重各自遵循其原始许可证（例如 Apache-2.0、MIT、Fish Audio Community License 等），界面台账会显式标注。
