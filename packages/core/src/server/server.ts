import { execFileSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { existsSync, readFileSync, statSync } from 'node:fs'
import { extname, join, resolve } from 'node:path'

import type {
	AlignmentCapabilities,
	AlignmentResponse,
	AudioDecisionCapabilities,
	AudioDecisionResponse,
	DiarizationCapabilities,
	DiarizationResponse,
	LiveHealthResponse,
	OpenAiModelEntry,
	OpenAiTranscriptionResponse,
	PublicModel,
	SttCapabilities,
	SystemResources,
	TtsCapabilities,
	TurnDetectionCapabilities,
	TurnDetectionResponse,
} from '@kiwy/shared'
import { isValidLogicalId } from '@kiwy/shared'

import { createSyntheticWav, parseWavBuffer, transcodePcm16 } from '../audio/wav.ts'
import { seedMockCatalog } from '../catalog.ts'
import { KiwyDatabase, type ModelRow, toPublicWeightAsset } from '../db/database.ts'
import { DriverRegistry } from '../drivers/registry.ts'
import {
	estimateTokenCount,
	formatSrt,
	formatVtt,
	hasSpeakableText,
	type NormalizedAlignmentResult,
	type NormalizedAudioChatResult,
	type NormalizedAudioDecisionResult,
	type NormalizedDiarizationResult,
	type NormalizedSttResult,
	type NormalizedTtsResult,
	type NormalizedTurnDetectionResult,
	parseAlignmentUnits,
	parseAudioDecisionQueries,
	parseChatMessages,
	WorkerHttpError,
} from '../drivers/types.ts'
import { ensureKiwyHome, getForbiddenHostRoots, type KiwyHomePaths } from '../home.ts'
import { JobManager } from '../jobs/job-manager.ts'
import { ResourceMonitor } from '../runtime/resource-monitor.ts'
import { MemoryBudgetError, RuntimeManager, type StreamLease } from '../runtime/runtime-manager.ts'
import { type HostMemorySnapshot, readHostMemorySnapshot } from '../runtime/system-memory.ts'
import { findRepoRoot, getKiwyVersion } from '../version.ts'
import { VoiceManager } from '../voices/voice-manager.ts'
import { runLegacyMigration } from '../weights/legacy-migrator.ts'
import { computeDiskBreakdown, WeightManager } from '../weights/weight-manager.ts'

export interface KiwyAppOptions {
	homeDir?: string
	repoRoot?: string
	mockWorkers?: boolean
	seedMock?: boolean
	staticDir?: string
	getMemorySnapshot?: () => HostMemorySnapshot
	checkRemoteRevision?: (sourceRepo: string) => Promise<string | null>
	transcodeAudio?: (
		wavBytes: Uint8Array,
		format: 'wav' | 'mp3' | 'pcm',
		sampleRate: number,
	) => Uint8Array
}

export class KiwyApp {
	readonly paths: KiwyHomePaths
	readonly db: KiwyDatabase
	readonly weights: WeightManager
	readonly voices: VoiceManager
	readonly drivers: DriverRegistry
	readonly runtimes: RuntimeManager
	readonly monitor: ResourceMonitor
	readonly jobs: JobManager
	readonly version: string
	readonly mockWorkers: boolean
	readonly staticDir: string | null
	readonly startedAtMs: number
	private readonly forbiddenRoots: string[]
	private readonly getMemorySnapshot: () => HostMemorySnapshot
	private readonly transcodeAudio: NonNullable<KiwyAppOptions['transcodeAudio']>

	constructor(options: KiwyAppOptions = {}) {
		this.paths = ensureKiwyHome(options.homeDir)
		this.db = new KiwyDatabase(this.paths.dbFile)
		this.mockWorkers = options.mockWorkers ?? process.env.KIWY_MOCK_WORKERS === '1'
		this.version = getKiwyVersion()
		this.startedAtMs = Date.now()
		this.staticDir = options.staticDir ? resolve(options.staticDir) : null
		this.forbiddenRoots = getForbiddenHostRoots(this.paths)
		this.getMemorySnapshot = options.getMemorySnapshot ?? readHostMemorySnapshot
		this.transcodeAudio = options.transcodeAudio ?? defaultTranscodeAudio

		this.weights = new WeightManager(this.paths, this.db, {
			checkRemoteRevision: options.checkRemoteRevision,
		})
		this.voices = new VoiceManager(this.paths, this.db)
		this.drivers = new DriverRegistry({ forceMock: this.mockWorkers })
		this.runtimes = new RuntimeManager(this.paths, this.db, this.weights, this.drivers, {
			repoRoot: options.repoRoot ?? findRepoRoot(),
			getMemorySnapshot: this.getMemorySnapshot,
		})
		this.monitor = new ResourceMonitor(this.runtimes, {
			getMemorySnapshot: this.getMemorySnapshot,
		})

		if (options.seedMock ?? (this.mockWorkers && this.db.listModels().length === 0)) {
			seedMockCatalog(this.paths, this.db)
		}

		this.jobs = new JobManager(this.paths, this.db, {
			synthesizeSegment: async (params) => {
				const resolved = this.db.resolveModelOrAlias(params.modelId)
				if (!resolved || resolved.model.task !== 'tts') {
					throw new Error(`TTS model not found: ${params.modelId}`)
				}
				const voiceData = params.voiceId ? this.voices.getVerifiedAudio(params.voiceId) : null
				const { result } = await this.runtimes.executeOnModel(
					resolved.model,
					async (ctx, driver) => {
						if (!driver.synthesize) {
							throw new Error(`Driver ${driver.kind} does not support TTS`)
						}
						return driver.synthesize(
							{
								input: params.text,
								voice: params.voiceId ?? undefined,
								referenceAudioAbsPath: voiceData?.absPath,
								referenceText: voiceData?.profile.referenceText,
								speed: params.speed,
								instructions: params.instructions,
								seed: params.seed,
							},
							ctx,
						)
					},
				)
				return result
			},
			verifyAudioWithStt: async ({ sttModelId, audioBytes }) => {
				const resolved = this.db.resolveModelOrAlias(sttModelId)
				if (!resolved || resolved.model.task !== 'stt') {
					throw new Error(`STT model not found: ${sttModelId}`)
				}
				const { result } = await this.runtimes.executeOnModel(
					resolved.model,
					async (ctx, driver) => {
						if (!driver.transcribe) {
							throw new Error(`Driver ${driver.kind} does not support STT`)
						}
						return driver.transcribe(
							{
								audioBytes,
								filename: 'verify.wav',
								mimeType: 'audio/wav',
								wordTimestamps: false,
							},
							ctx,
						)
					},
				)
				return { text: result.text, decodeMs: result.decodeMs }
			},
		})
	}

	async close(): Promise<void> {
		await this.runtimes.stopAll()
		this.db.close()
	}

	sanitizeOutgoing(message: string): string {
		return this.sanitizeMessage(message)
	}

	private sanitizeMessage(message: string): string {
		let sanitized = message
		for (const root of this.forbiddenRoots) {
			if (root) {
				sanitized = sanitized.replaceAll(root, '<kiwy-managed>')
			}
		}
		return sanitized
	}

	private jsonResponse(
		body: unknown,
		status = 200,
		extraHeaders?: Record<string, string>,
	): Response {
		return new Response(JSON.stringify(body), {
			status,
			headers: {
				'Content-Type': 'application/json; charset=utf-8',
				...extraHeaders,
			},
		})
	}

	private errorResponse(
		status: number,
		code: string,
		message: string,
		extra?: Record<string, unknown>,
	): Response {
		return this.jsonResponse(
			{
				error: {
					code,
					message: this.sanitizeMessage(message),
					...extra,
				},
			},
			status,
		)
	}

	private toPublicModel(model: ModelRow): PublicModel {
		const weight = this.db.getWeightAsset(model.weightAssetId)
		return {
			id: model.id,
			displayName: model.displayName,
			task: model.task,
			family: model.family,
			vendor: model.vendor,
			runtimeId: model.runtimeId,
			weightAssetId: model.weightAssetId,
			upstreamModelRef: model.upstreamModelRef,
			sourceRepo: weight?.sourceRepo ?? model.upstreamModelRef,
			capabilities: model.capabilities,
			defaults: model.defaults,
			enabled: model.enabled,
			aliases: this.db.listAliasesForModel(model.id),
			runtimeStatus: this.runtimes.getRuntimeStatus(model.runtimeId),
			sizeBytes: weight?.sizeBytes ?? 0,
			license: weight?.license ?? 'Unknown',
			quantization: weight?.quantization ?? null,
			activeRevision: weight?.activeRevision ?? 'local',
			latestRemoteRevision: weight?.latestRemoteRevision ?? null,
			usage: this.db.getUsageRollupForModel(model.id),
		}
	}

	private toOpenAiModelEntry(model: ModelRow, idOverride?: string): OpenAiModelEntry {
		const pub = this.toPublicModel(model)
		return {
			id: idOverride ?? pub.id,
			object: 'model',
			owned_by: pub.vendor,
			kiwy: {
				task: pub.task,
				family: pub.family,
				runtimeId: pub.runtimeId,
				runtimeStatus: pub.runtimeStatus,
				aliases: pub.aliases,
				quantization: pub.quantization,
				sizeBytes: pub.sizeBytes,
				license: pub.license,
				capabilities: pub.capabilities,
			},
		}
	}

	async runSmokeForModel(modelIdOrAlias: string): Promise<{
		modelId: string
		task: string
		ok: boolean
		decodeMs: number
		detail: string
	}> {
		const resolved = this.db.resolveModelOrAlias(modelIdOrAlias)
		if (!resolved) {
			throw new Error(`Model not found: ${modelIdOrAlias}`)
		}
		const { model } = resolved
		if (model.task === 'stt') {
			const wav = createSyntheticWav({ durationMs: 500, sampleRate: 16000 })
			const { result } = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.transcribe) throw new Error('Driver does not support STT')
				return driver.transcribe(
					{
						audioBytes: wav,
						filename: 'smoke.wav',
						mimeType: 'audio/wav',
						language: 'auto',
						wordTimestamps: false,
					},
					ctx,
				)
			})
			return {
				modelId: model.id,
				task: model.task,
				ok: true,
				decodeMs: result.decodeMs,
				detail: result.text.slice(0, 80) || '(empty transcript)',
			}
		}

		if (model.task === 'alignment') {
			const wav = createSyntheticWav({ durationMs: 600, sampleRate: 16000 })
			const { result } = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.align) throw new Error('Driver does not support alignment')
				return driver.align(
					{
						audioBytes: wav,
						filename: 'smoke.wav',
						mimeType: 'audio/wav',
						units: ['kiwy', 'smoke'],
					},
					ctx,
				)
			})
			return {
				modelId: model.id,
				task: model.task,
				ok: result.words.length === 2,
				decodeMs: result.decodeMs,
				detail: `${result.words.length} units, health=${result.diagnostics.healthScore}`,
			}
		}

		if (model.task === 'audio_decision') {
			const wav = createSyntheticWav({ durationMs: 600, sampleRate: 16000 })
			const { result } = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.decide) throw new Error('Driver does not support audio decision')
				return driver.decide(
					{
						audioBytes: wav,
						filename: 'smoke.wav',
						mimeType: 'audio/wav',
						queries: [
							{
								id: 'smoke',
								task: 'noul',
								question: 'Does this clip contain speech or tension?',
							},
						],
					},
					ctx,
				)
			})
			return {
				modelId: model.id,
				task: model.task,
				ok: result.results.length === 1,
				decodeMs: result.decodeMs,
				detail: `${result.results.length} decision`,
			}
		}

		if (model.task === 'diarization') {
			const wav = createSyntheticWav({ durationMs: 1000, sampleRate: 16000 })
			const { result } = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.diarize) throw new Error('Driver does not support diarization')
				return driver.diarize(
					{
						audioBytes: wav,
						filename: 'smoke.wav',
						mimeType: 'audio/wav',
						prefix: 'speaker',
					},
					ctx,
				)
			})
			return {
				modelId: model.id,
				task: model.task,
				ok: Array.isArray(result.activity),
				decodeMs: result.decodeMs,
				detail: `${result.speakers.length} speakers, ${result.activity.length} activity intervals`,
			}
		}

		if (model.task === 'audio_chat') {
			const wav = createSyntheticWav({ durationMs: 600, sampleRate: 16000 })
			const audioB64 = Buffer.from(wav).toString('base64')
			const { result } = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.chat) throw new Error('Driver does not support audio chat')
				return driver.chat(
					{
						messages: [
							{ role: 'system', content: 'You are a concise voice assistant.' },
							{
								role: 'user',
								content: [
									{ type: 'input_audio', input_audio: { data: audioB64, format: 'wav' } },
									{ type: 'text', text: 'Reply with OK.' },
								],
							},
						],
						temperature: 0,
						maxTokens: 16,
						enableThinking: false,
						stream: false,
					},
					ctx,
				)
			})
			const content = result.response.choices[0]?.message.content ?? ''
			return {
				modelId: model.id,
				task: model.task,
				ok: content.trim().length > 0,
				decodeMs: result.decodeMs,
				detail: content.trim().slice(0, 80) || '(empty reply)',
			}
		}

		if (model.task === 'turn_detection') {
			const wav = createSyntheticWav({ durationMs: 1280, sampleRate: 16000 })
			const { result } = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.detectTurns) throw new Error('Driver does not support turn detection')
				return driver.detectTurns(
					{
						audioBytes: wav,
						filename: 'smoke.wav',
						mimeType: 'audio/wav',
						prerollChunks: 4,
						playing: false,
					},
					ctx,
				)
			})
			return {
				modelId: model.id,
				task: model.task,
				ok: result.chunks.length > 0,
				decodeMs: result.decodeMs,
				detail: `${result.chunks.length} chunks, median=${result.medianStepMs}ms`,
			}
		}

		const voices = this.voices.listVoices()
		const firstVoice = voices[0]
		const voiceData = firstVoice ? this.voices.getVerifiedAudio(firstVoice.id) : null
		const { result } = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
			if (!driver.synthesize) throw new Error('Driver does not support TTS')
			return driver.synthesize(
				{
					input: 'Kiwy smoke test.',
					voice: firstVoice?.id,
					referenceAudioAbsPath: voiceData?.absPath,
					referenceText: voiceData?.profile.referenceText,
					speed: 1.0,
				},
				ctx,
			)
		})
		return {
			modelId: model.id,
			task: model.task,
			ok: result.audioBytes.byteLength > 44,
			decodeMs: result.decodeMs,
			detail: `${result.sampleRate} Hz, ${result.durationMs} ms`,
		}
	}

	async handleRequest(req: Request): Promise<Response> {
		const url = new URL(req.url)
		const pathname = url.pathname
		const method = req.method.toUpperCase()

		try {
			// --- Control Plane: Health & System ---
			if (method === 'GET' && pathname === '/api/live') {
				const payload: LiveHealthResponse = {
					ok: true,
					version: this.version,
					uptimeSec: Math.floor((Date.now() - this.startedAtMs) / 1000),
					homeInitialized: true,
					mockWorkers: this.mockWorkers,
				}
				return this.jsonResponse(payload)
			}

			if (method === 'GET' && pathname === '/api/system/resources') {
				const mem = this.getMemorySnapshot()
				const payload: SystemResources = {
					totalMemBytes: mem.totalMemBytes,
					availableMemBytes: mem.availableMemBytes,
					swapUsedBytes: mem.swapUsedBytes,
					workersVramBytes: this.monitor.measureActiveWorkersMemoryBytes(),
					disk: computeDiskBreakdown(this.paths),
				}
				return this.jsonResponse(payload)
			}

			if (method === 'GET' && pathname === '/api/system/telemetry') {
				return this.jsonResponse(this.monitor.sample())
			}

			// --- OpenAI Compatible Data Plane (/v1/*) ---
			if (method === 'GET' && pathname === '/v1/models') {
				const models = this.db.listModels().filter((m) => m.enabled)
				const data: OpenAiModelEntry[] = models.map((m) => this.toOpenAiModelEntry(m))
				for (const alias of this.db.listAliases()) {
					const target = models.find((m) => m.id === alias.targetModelId)
					if (target) {
						data.push(this.toOpenAiModelEntry(target, alias.alias))
					}
				}
				return this.jsonResponse({ object: 'list', data })
			}

			if (method === 'GET' && pathname.startsWith('/v1/models/')) {
				const rawId = decodeURIComponent(pathname.slice('/v1/models/'.length))
				const resolved = this.db.resolveModelOrAlias(rawId)
				if (!resolved || !resolved.model.enabled) {
					return this.errorResponse(404, 'model_not_found', `Model not found: ${rawId}`)
				}
				return this.jsonResponse(
					this.toOpenAiModelEntry(resolved.model, resolved.aliasUsed ?? resolved.model.id),
				)
			}

			if (method === 'POST' && pathname === '/v1/audio/transcriptions') {
				return await this.handleSttTranscription(req)
			}

			if (method === 'POST' && pathname === '/v1/audio/speech') {
				return await this.handleTtsSpeech(req)
			}

			if (method === 'POST' && pathname === '/v1/audio/alignments') {
				return await this.handleAudioAlignment(req)
			}

			if (method === 'POST' && pathname === '/v1/audio/decisions') {
				return await this.handleAudioDecision(req)
			}

			if (method === 'POST' && pathname === '/v1/audio/diarization') {
				return await this.handleAudioDiarization(req)
			}

			if (method === 'POST' && pathname === '/v1/audio/turn-detection') {
				return await this.handleTurnDetection(req)
			}

			if (pathname === '/v1/audio/turn-detection/realtime') {
				const validation = this.validateTurnDetectionStreamRequest(url)
				if (!validation.ok) {
					return validation.response
				}
				return this.errorResponse(
					426,
					'upgrade_required',
					'WebSocket upgrade is required for /v1/audio/turn-detection/realtime.',
				)
			}

			if (method === 'POST' && pathname === '/v1/chat/completions') {
				return await this.handleChatCompletions(req)
			}

			if (pathname === '/v1/audio/diarization/realtime') {
				const validation = this.validateDiarizationStreamRequest(url)
				if (!validation.ok) {
					return validation.response
				}
				return this.errorResponse(
					426,
					'upgrade_required',
					'WebSocket upgrade is required for /v1/audio/diarization/realtime.',
				)
			}

			if (pathname === '/v1/audio/transcriptions/realtime') {
				const modelParam = url.searchParams.get('model') ?? 'stt/default'
				const resolved = this.db.resolveModelOrAlias(modelParam)
				if (!resolved) {
					return this.errorResponse(404, 'model_not_found', `Model not found: ${modelParam}`)
				}
				const caps = resolved.model.capabilities as SttCapabilities
				if (!caps.streaming) {
					return this.errorResponse(
						400,
						'streaming_not_supported',
						`Model '${resolved.model.id}' is batch-only (capabilities.streaming = false) and does not support realtime WebSocket transcription.`,
					)
				}
				return this.errorResponse(501, 'streaming_not_implemented', 'Streaming backend unavailable')
			}

			// --- Control Plane: Weights ---
			if (method === 'GET' && pathname === '/api/weights') {
				return this.jsonResponse({
					weights: this.db.listWeightAssets().map(toPublicWeightAsset),
					disk: computeDiskBreakdown(this.paths),
				})
			}

			if (method === 'POST' && pathname === '/api/weights/install') {
				const body = (await req.json()) as {
					id?: string
					displayName?: string
					sourceKind?: 'huggingface' | 'local_import'
					sourceRepo?: string
					sourceDir?: string
					revision?: string
					quantization?: string | null
					license?: string
				}
				if (!body.id || !body.displayName || !body.sourceRepo || !body.sourceDir || !body.license) {
					return this.errorResponse(
						400,
						'invalid_request',
						'id, displayName, sourceRepo, sourceDir, and license are required',
					)
				}
				const asset = this.weights.installFromLocalDirectory({
					id: body.id,
					displayName: body.displayName,
					sourceKind: body.sourceKind,
					sourceRepo: body.sourceRepo,
					sourceDir: body.sourceDir,
					revision: body.revision,
					quantization: body.quantization ?? null,
					license: body.license,
				})
				return this.jsonResponse({ weight: toPublicWeightAsset(asset) }, 201)
			}

			if (method === 'POST' && pathname === '/api/weights/migrate') {
				const body = (await req.json().catch(() => ({}))) as {
					dryRun?: boolean
					mode?: 'copy' | 'move'
				}
				const report = runLegacyMigration(this.db, this.weights, this.voices, {
					dryRun: body.dryRun !== false,
					mode: body.mode === 'move' ? 'move' : 'copy',
				})
				return this.jsonResponse(report)
			}

			if (method === 'POST' && pathname === '/api/weights/gc') {
				const gc = this.weights.runGc()
				return this.jsonResponse({ ...gc, disk: computeDiskBreakdown(this.paths) })
			}

			const weightMatch =
				/^\/api\/weights\/([^/]+)(?:\/(verify|check-update|upgrade|delete-preview))?$/.exec(
					pathname,
				)
			if (weightMatch) {
				const assetId = decodeURIComponent(weightMatch[1] ?? '')
				const action = weightMatch[2]
				if (method === 'GET' && action === 'delete-preview') {
					return this.jsonResponse(this.weights.getDeletePreview(assetId))
				}
				if (method === 'POST' && action === 'verify') {
					return this.jsonResponse(this.weights.verifyWeight(assetId))
				}
				if (method === 'POST' && action === 'check-update') {
					return this.jsonResponse(await this.weights.checkUpdate(assetId))
				}
				if (method === 'POST' && action === 'upgrade') {
					const body = (await req.json()) as {
						newRevision?: string
						sourceDir?: string
						quantization?: string | null
					}
					if (!body.newRevision || !body.sourceDir) {
						return this.errorResponse(
							400,
							'invalid_request',
							'newRevision and sourceDir are required',
						)
					}
					const updated = await this.weights.upgradeWeight(assetId, {
						newRevision: body.newRevision,
						sourceDir: body.sourceDir,
						quantization: body.quantization,
					})
					return this.jsonResponse({ weight: toPublicWeightAsset(updated) })
				}
				if (method === 'DELETE' && !action) {
					const result = await this.weights.deleteWeight(assetId, {
						onStopRuntime: async (rtId) => {
							await this.runtimes.stopRuntime(rtId)
						},
					})
					return this.jsonResponse(result)
				}
			}

			// --- Control Plane: Runtimes ---
			if (method === 'GET' && pathname === '/api/runtimes') {
				return this.jsonResponse({ runtimes: this.runtimes.listPublicRuntimes() })
			}

			const runtimeMatch =
				/^\/api\/runtimes\/([^/]+)\/(start|stop|restart|unload|smoke|logs)$/.exec(pathname)
			if (runtimeMatch) {
				const rtId = decodeURIComponent(runtimeMatch[1] ?? '')
				const action = runtimeMatch[2]
				if (method === 'POST' && action === 'start') {
					return this.jsonResponse({ runtime: await this.runtimes.startRuntime(rtId) })
				}
				if (method === 'POST' && action === 'stop') {
					return this.jsonResponse({ runtime: await this.runtimes.stopRuntime(rtId) })
				}
				if (method === 'POST' && action === 'restart') {
					return this.jsonResponse({ runtime: await this.runtimes.restartRuntime(rtId) })
				}
				if (method === 'POST' && action === 'unload') {
					return this.jsonResponse({ runtime: await this.runtimes.unloadRuntime(rtId) })
				}
				if (method === 'POST' && action === 'smoke') {
					const rtModels = this.db.listModelsByRuntime(rtId)
					const first = rtModels[0]
					if (!first) {
						return this.errorResponse(404, 'no_models', `Runtime ${rtId} has no models`)
					}
					return this.jsonResponse(await this.runSmokeForModel(first.id))
				}
				if (method === 'GET' && action === 'logs') {
					if (url.searchParams.get('follow') === '1') {
						return this.streamRuntimeLogs(rtId)
					}
					const tail = Number(url.searchParams.get('tail') ?? 100)
					return this.jsonResponse({ logs: this.runtimes.getLogs(rtId, tail) })
				}
			}

			// --- Control Plane: Models & Aliases ---
			if (method === 'GET' && pathname === '/api/models') {
				return this.jsonResponse({
					models: this.db.listModels().map((m) => this.toPublicModel(m)),
					aliases: this.db.listAliases(),
				})
			}

			if (method === 'POST' && pathname === '/api/models') {
				const body = (await req.json()) as Partial<ModelRow>
				if (
					!body.id ||
					!isValidLogicalId(body.id) ||
					!body.displayName ||
					!body.task ||
					!body.family ||
					!body.vendor ||
					!body.runtimeId ||
					!body.weightAssetId ||
					!body.upstreamModelRef ||
					!body.capabilities
				) {
					return this.errorResponse(
						400,
						'invalid_request',
						'Missing required model registration fields',
					)
				}
				const now = new Date().toISOString()
				const row: ModelRow = {
					id: body.id,
					displayName: body.displayName,
					task: body.task,
					family: body.family,
					vendor: body.vendor,
					runtimeId: body.runtimeId,
					weightAssetId: body.weightAssetId,
					upstreamModelRef: body.upstreamModelRef,
					capabilities: body.capabilities,
					defaults: body.defaults ?? {},
					enabled: body.enabled ?? true,
					createdAt: now,
					updatedAt: now,
				}
				this.db.upsertModel(row)
				return this.jsonResponse({ model: this.toPublicModel(row) }, 201)
			}

			if (pathname.startsWith('/api/models/')) {
				const modelId = decodeURIComponent(pathname.slice('/api/models/'.length))
				if (method === 'PATCH') {
					const existing = this.db.getModel(modelId)
					if (!existing) {
						return this.errorResponse(404, 'model_not_found', `Model not found: ${modelId}`)
					}
					const patch = (await req.json()) as {
						displayName?: string
						enabled?: boolean
						defaults?: Record<string, unknown>
					}
					const updated: ModelRow = {
						...existing,
						displayName: patch.displayName ?? existing.displayName,
						enabled: patch.enabled ?? existing.enabled,
						defaults: patch.defaults ?? existing.defaults,
						updatedAt: new Date().toISOString(),
					}
					this.db.upsertModel(updated)
					return this.jsonResponse({ model: this.toPublicModel(updated) })
				}
				if (method === 'DELETE') {
					const deleted = this.db.deleteModel(modelId)
					if (!deleted) {
						return this.errorResponse(404, 'model_not_found', `Model not found: ${modelId}`)
					}
					return this.jsonResponse({ deleted: true, modelId })
				}
			}

			if (method === 'GET' && pathname === '/api/aliases') {
				return this.jsonResponse({ aliases: this.db.listAliases() })
			}

			if (pathname.startsWith('/api/aliases/')) {
				const aliasName = decodeURIComponent(pathname.slice('/api/aliases/'.length))
				if (method === 'PUT') {
					if (!isValidLogicalId(aliasName)) {
						return this.errorResponse(400, 'invalid_alias', `Invalid alias: ${aliasName}`)
					}
					const body = (await req.json()) as { targetModelId?: string; description?: string }
					if (!body.targetModelId || !this.db.getModel(body.targetModelId)) {
						return this.errorResponse(
							404,
							'model_not_found',
							`Target model not found: ${body.targetModelId ?? ''}`,
						)
					}
					const saved = this.db.setAlias(aliasName, body.targetModelId, body.description ?? '')
					return this.jsonResponse({ alias: saved })
				}
				if (method === 'DELETE') {
					const removed = this.db.deleteAlias(aliasName)
					if (!removed) {
						return this.errorResponse(404, 'alias_not_found', `Alias not found: ${aliasName}`)
					}
					return this.jsonResponse({ deleted: true, alias: aliasName })
				}
			}

			// --- Control Plane: Voices ---
			if (method === 'GET' && pathname === '/api/voices') {
				return this.jsonResponse({ voices: this.voices.listVoices() })
			}

			if (method === 'POST' && pathname === '/api/voices') {
				const form = await req.formData()
				const id = String(form.get('id') ?? '').trim()
				const displayName = String(form.get('displayName') ?? id).trim()
				const language = String(form.get('language') ?? 'zh').trim()
				const genderRaw = String(form.get('gender') ?? 'unknown')
				const gender =
					genderRaw === 'male' || genderRaw === 'female' || genderRaw === 'neutral'
						? genderRaw
						: 'unknown'
				const referenceText = String(form.get('referenceText') ?? '')
				const consentNote = String(form.get('consentNote') ?? '')
				const file = form.get('file')
				if (!(file instanceof File)) {
					return this.errorResponse(400, 'missing_audio', 'WAV file field is required')
				}
				const audioBytes = new Uint8Array(await file.arrayBuffer())
				const voice = this.voices.createVoice({
					id,
					displayName,
					language,
					gender,
					audioBytes,
					referenceText,
					transcriptVerified: referenceText.trim().length > 0,
					consentNote,
				})
				return this.jsonResponse({ voice }, 201)
			}

			const voiceMatch = /^\/api\/voices\/([^/]+)(?:\/(audio|transcribe))?$/.exec(pathname)
			if (voiceMatch) {
				const voiceId = decodeURIComponent(voiceMatch[1] ?? '')
				const sub = voiceMatch[2]
				if (method === 'GET' && sub === 'audio') {
					const { audioBytes } = this.voices.getVerifiedAudio(voiceId)
					return serveRangeBytes(req, audioBytes, 'audio/wav')
				}
				if (method === 'POST' && sub === 'transcribe') {
					const body = (await req.json().catch(() => ({}))) as { model?: string }
					const sttRef = body.model?.trim() || 'stt/default'
					const resolved = this.db.resolveModelOrAlias(sttRef)
					if (!resolved || resolved.model.task !== 'stt') {
						return this.errorResponse(404, 'stt_model_not_found', `STT model not found: ${sttRef}`)
					}
					const { audioBytes } = this.voices.getVerifiedAudio(voiceId)
					const { result } = await this.runtimes.executeOnModel(
						resolved.model,
						async (ctx, driver) => {
							if (!driver.transcribe) throw new Error('Driver does not support STT')
							return driver.transcribe(
								{
									audioBytes,
									filename: `${voiceId}.wav`,
									mimeType: 'audio/wav',
									language: 'auto',
									wordTimestamps: false,
								},
								ctx,
							)
						},
					)
					const updated = this.voices.updateVoice(voiceId, {
						referenceText: result.text,
						transcriptVerified: false,
					})
					return this.jsonResponse({ voice: updated, sttModelId: resolved.model.id })
				}
				if (method === 'PATCH' && !sub) {
					const patch = (await req.json()) as Parameters<VoiceManager['updateVoice']>[1]
					const updated = this.voices.updateVoice(voiceId, patch)
					return this.jsonResponse({ voice: updated })
				}
				if (method === 'DELETE' && !sub) {
					const deleted = this.voices.deleteVoice(voiceId)
					if (!deleted) {
						return this.errorResponse(404, 'voice_not_found', `Voice not found: ${voiceId}`)
					}
					return this.jsonResponse({ deleted: true, voiceId })
				}
			}

			// --- Control Plane: Async Longform TTS Jobs ---
			if (method === 'POST' && pathname === '/api/jobs/tts') {
				const body = (await req.json()) as {
					model?: string
					voice?: string | null
					verifySttModel?: string | null
					preset?: 'raw' | 'podcast-target-v2'
					input?: string
					maxChunkChars?: number
					speed?: number
					instructions?: string
					seed?: number
				}
				if (!body.input?.trim()) {
					return this.errorResponse(400, 'invalid_request', 'input text is required')
				}
				const resolved = this.db.resolveModelOrAlias(body.model?.trim() || 'tts/default')
				if (!resolved || resolved.model.task !== 'tts') {
					return this.errorResponse(
						404,
						'model_not_found',
						`TTS model not found: ${body.model ?? 'tts/default'}`,
					)
				}
				const job = this.jobs.submitLongformTts({
					modelId: resolved.model.id,
					voiceId: body.voice ?? null,
					verifySttModelId: body.verifySttModel ?? null,
					preset: body.preset,
					text: body.input,
					maxChunkChars: body.maxChunkChars,
					speed: body.speed,
					instructions: body.instructions,
					seed: body.seed,
				})
				return this.jsonResponse({ job }, 202)
			}

			if (method === 'GET' && pathname === '/api/jobs') {
				return this.jsonResponse({ jobs: this.jobs.listJobs() })
			}

			const jobArtifactMatch = /^\/api\/jobs\/([^/]+)\/artifacts\/([^/]+)$/.exec(pathname)
			if (method === 'GET' && jobArtifactMatch) {
				const jobId = decodeURIComponent(jobArtifactMatch[1] ?? '')
				const fileName = decodeURIComponent(jobArtifactMatch[2] ?? '')
				const { bytes, contentType } = this.jobs.getArtifactBytes(jobId, fileName)
				return serveRangeBytes(req, bytes, contentType)
			}

			const jobMatch = /^\/api\/jobs\/([^/]+)(?:\/(events|cancel|resume))?$/.exec(pathname)
			if (jobMatch) {
				const jobId = decodeURIComponent(jobMatch[1] ?? '')
				const action = jobMatch[2]
				if (method === 'GET' && !action) {
					const job = this.jobs.getJob(jobId)
					if (!job) return this.errorResponse(404, 'job_not_found', `Job not found: ${jobId}`)
					return this.jsonResponse({ job })
				}
				if (method === 'GET' && action === 'events') {
					return this.streamJobEvents(jobId)
				}
				if (method === 'POST' && action === 'cancel') {
					return this.jsonResponse({ job: this.jobs.cancelJob(jobId) })
				}
				if (method === 'POST' && action === 'resume') {
					return this.jsonResponse({ job: this.jobs.resumeJob(jobId) })
				}
			}

			// --- Control Plane: Usage & Audit ---
			if (method === 'GET' && pathname === '/api/usage/events') {
				const limit = Number(url.searchParams.get('limit') ?? 100)
				const modelId = url.searchParams.get('modelId') ?? undefined
				const caller = url.searchParams.get('caller') ?? undefined
				return this.jsonResponse({
					events: this.db.listUsageEvents({ limit, modelId, caller }),
				})
			}

			if (method === 'GET' && pathname === '/api/usage/summary') {
				return this.jsonResponse(this.db.getUsageSummary())
			}

			// --- Static Web Dashboard (when serving prebuilt packages/web/dist) ---
			if (this.staticDir && (method === 'GET' || method === 'HEAD')) {
				const served = this.serveStaticAsset(pathname)
				if (served) return served
			}

			return this.errorResponse(404, 'not_found', `Route not found: ${method} ${pathname}`)
		} catch (error) {
			if (error instanceof MemoryBudgetError) {
				return this.errorResponse(503, 'memory_budget_exceeded', error.message, {
					requiredMb: error.requiredMb,
					availableMb: Math.round(error.availableMb),
					activeRuntimes: error.activeRuntimes,
				})
			}
			if (error instanceof WorkerHttpError) {
				return this.errorResponse(error.httpStatus, error.code, error.message, error.extra)
			}
			const msg = error instanceof Error ? error.message : String(error)
			const isMissingExecutable =
				(error as NodeJS.ErrnoException | null)?.code === 'ENOENT' ||
				msg.includes('Executable not found')
			const status =
				!isMissingExecutable && msg.includes('not found')
					? 404
					: msg.includes('Invalid') || msg.includes('cannot') || msg.includes('already')
						? 400
						: 500
			return this.errorResponse(status, 'request_failed', msg)
		}
	}

	private async handleSttTranscription(req: Request): Promise<Response> {
		const requestId = `req-${randomUUID().slice(0, 12)}`
		const startedAt = performance.now()
		const caller = resolveCaller(req)
		const form = await req.formData()
		const file = form.get('file')
		const rawModel = String(form.get('model') ?? '').trim()
		if (!(file instanceof File) || !rawModel) {
			return this.errorResponse(400, 'invalid_request', 'file and model fields are required')
		}

		const resolved = this.db.resolveModelOrAlias(rawModel)
		if (!resolved || !resolved.model.enabled || resolved.model.task !== 'stt') {
			return this.errorResponse(404, 'model_not_found', `STT model not found: ${rawModel}`)
		}
		const { model, aliasUsed } = resolved
		const language = form.get('language') ? String(form.get('language')) : undefined
		const prompt = form.get('prompt') ? String(form.get('prompt')) : undefined
		const responseFormat = String(form.get('response_format') ?? 'json').toLowerCase()
		const granularities = form.getAll('timestamp_granularities[]').map(String)
		const wordTimestamps = granularities.includes('word') || responseFormat === 'verbose_json'

		const audioBytes = new Uint8Array(await file.arrayBuffer())

		let sttResult: NormalizedSttResult
		let queueMs = 0
		try {
			const exec = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.transcribe) {
					throw new Error(`Driver ${driver.kind} does not support STT`)
				}
				return driver.transcribe(
					{
						audioBytes,
						filename: file.name || 'audio.wav',
						mimeType: file.type || 'audio/wav',
						language,
						prompt,
						wordTimestamps,
					},
					ctx,
				)
			})
			sttResult = exec.result
			queueMs = exec.queueMs
		} catch (error) {
			const totalMs = performance.now() - startedAt
			const msg = error instanceof Error ? error.message : String(error)
			this.db.recordUsageEvent({
				id: randomUUID(),
				requestId,
				task: 'stt',
				modelId: model.id,
				aliasUsed,
				runtimeId: model.runtimeId,
				caller,
				voiceId: null,
				status: 'error',
				httpStatus: error instanceof MemoryBudgetError ? 503 : 500,
				audioDurationMs: null,
				inputChars: null,
				outputChars: null,
				outputBytes: null,
				queueMs,
				decodeMs: null,
				totalMs,
				rtfx: null,
				warnings: [],
				errorMessage: this.sanitizeMessage(msg),
				createdAt: new Date().toISOString(),
			})
			throw error
		}

		const totalMs = performance.now() - startedAt
		const audioDurationMs = Math.round(sttResult.durationSec * 1000)
		const rtfx =
			sttResult.decodeMs > 0 && audioDurationMs > 0
				? Number((audioDurationMs / sttResult.decodeMs).toFixed(2))
				: null

		this.db.recordUsageEvent({
			id: randomUUID(),
			requestId,
			task: 'stt',
			modelId: model.id,
			aliasUsed,
			runtimeId: model.runtimeId,
			caller,
			voiceId: null,
			status: 'ok',
			httpStatus: 200,
			audioDurationMs,
			inputChars: null,
			outputChars: sttResult.text.length,
			outputBytes: null,
			queueMs: Number(queueMs.toFixed(2)),
			decodeMs: Number(sttResult.decodeMs.toFixed(2)),
			totalMs: Number(totalMs.toFixed(2)),
			rtfx,
			warnings: sttResult.warnings,
			errorMessage: null,
			createdAt: new Date().toISOString(),
		})

		const headers: Record<string, string> = {
			'X-Decode-Ms': sttResult.decodeMs.toFixed(2),
			'X-Kiwy-Queue-Ms': queueMs.toFixed(2),
			'X-Kiwy-Model': model.id,
			'X-Kiwy-Runtime': model.runtimeId,
			'X-Kiwy-Request-Id': requestId,
		}
		if (sttResult.warnings.length > 0) {
			headers['X-Kiwy-Warnings'] = sttResult.warnings.join(',')
		}

		if (responseFormat === 'text') {
			return new Response(sttResult.text, {
				status: 200,
				headers: { ...headers, 'Content-Type': 'text/plain; charset=utf-8' },
			})
		}
		if (responseFormat === 'srt') {
			return new Response(formatSrt(sttResult), {
				status: 200,
				headers: { ...headers, 'Content-Type': 'application/x-subrip; charset=utf-8' },
			})
		}
		if (responseFormat === 'vtt') {
			return new Response(formatVtt(sttResult), {
				status: 200,
				headers: { ...headers, 'Content-Type': 'text/vtt; charset=utf-8' },
			})
		}
		if (responseFormat === 'verbose_json') {
			const payload: OpenAiTranscriptionResponse = {
				task: 'transcribe',
				language: sttResult.language,
				duration: sttResult.durationSec,
				text: sttResult.text,
				words: sttResult.words,
			}
			return this.jsonResponse(payload, 200, headers)
		}
		return this.jsonResponse({ text: sttResult.text }, 200, headers)
	}

	private async handleTtsSpeech(req: Request): Promise<Response> {
		const requestId = `req-${randomUUID().slice(0, 12)}`
		const startedAt = performance.now()
		const caller = resolveCaller(req)
		const body = (await req.json()) as {
			model?: string
			input?: unknown
			chunks?: unknown
			voice?: string
			response_format?: 'wav' | 'mp3' | 'pcm'
			speed?: number
			instructions?: string
			sample_rate?: number | null
			seed?: unknown
			max_tokens?: unknown
		}

		if (!body.model?.trim()) {
			return this.errorResponse(400, 'invalid_request', 'model is required')
		}

		const hasInput = body.input !== undefined && body.input !== null
		const hasChunks = body.chunks !== undefined && body.chunks !== null
		if (hasInput && hasChunks) {
			return this.errorResponse(400, 'invalid_request', 'Provide either input or chunks, not both')
		}
		if (!hasInput && !hasChunks) {
			return this.errorResponse(400, 'invalid_request', 'Either input or chunks is required')
		}

		let normalizedInput = ''
		let normalizedChunks: string[] | undefined
		if (hasChunks) {
			if (
				!Array.isArray(body.chunks) ||
				body.chunks.length === 0 ||
				!body.chunks.every((item): item is string => typeof item === 'string')
			) {
				return this.errorResponse(
					400,
					'invalid_request',
					'chunks must be a non-empty array of strings',
				)
			}
			const trimmedChunks: string[] = []
			for (let i = 0; i < body.chunks.length; i += 1) {
				const chunk = body.chunks[i]?.trim() ?? ''
				if (!hasSpeakableText(chunk)) {
					return this.errorResponse(
						400,
						'invalid_request',
						`Chunk at index ${i} must contain at least one speakable character (letter or number)`,
					)
				}
				trimmedChunks.push(chunk)
			}
			normalizedChunks = trimmedChunks
			normalizedInput = trimmedChunks.join('\n')
		} else {
			if (typeof body.input !== 'string' || !body.input.trim()) {
				return this.errorResponse(400, 'invalid_request', 'input must be a non-empty string')
			}
			normalizedInput = body.input.trim()
			if (!hasSpeakableText(normalizedInput)) {
				return this.errorResponse(
					400,
					'invalid_request',
					'input must contain at least one speakable character (letter or number)',
				)
			}
		}

		let seed: number | undefined
		if (body.seed !== undefined && body.seed !== null) {
			if (typeof body.seed !== 'number' || !Number.isInteger(body.seed)) {
				return this.errorResponse(400, 'invalid_request', 'seed must be an integer')
			}
			seed = body.seed
		}

		let maxTokens: number | undefined
		if (body.max_tokens !== undefined && body.max_tokens !== null) {
			if (
				typeof body.max_tokens !== 'number' ||
				!Number.isInteger(body.max_tokens) ||
				body.max_tokens <= 0
			) {
				return this.errorResponse(400, 'invalid_request', 'max_tokens must be a positive integer')
			}
			maxTokens = body.max_tokens
		}

		const resolved = this.db.resolveModelOrAlias(body.model.trim())
		if (!resolved || !resolved.model.enabled || resolved.model.task !== 'tts') {
			return this.errorResponse(404, 'model_not_found', `TTS model not found: ${body.model}`)
		}
		const { model, aliasUsed } = resolved
		const caps = model.capabilities as TtsCapabilities
		if (caps.maxSyncTokens) {
			const segmentsToCheck = normalizedChunks ?? [normalizedInput]
			for (let i = 0; i < segmentsToCheck.length; i += 1) {
				const seg = segmentsToCheck[i] ?? ''
				const estTokens = estimateTokenCount(seg)
				if (estTokens > caps.maxSyncTokens) {
					return this.errorResponse(
						400,
						'input_too_long_for_sync',
						normalizedChunks
							? `Chunk ${i} (~${estTokens} tokens) exceeds sync limit (${caps.maxSyncTokens}) for ${model.id}.`
							: `Input (~${estTokens} tokens) exceeds sync limit (${caps.maxSyncTokens}) for ${model.id}; use POST /api/jobs/tts instead.`,
						{ estimatedTokens: estTokens, maxSyncTokens: caps.maxSyncTokens },
					)
				}
			}
		}

		const responseFormat = body.response_format ?? 'wav'
		if (!caps.supportedFormats.includes(responseFormat)) {
			return this.errorResponse(
				400,
				'unsupported_format',
				`Format '${responseFormat}' is not supported by ${model.id}`,
			)
		}

		let voiceAbsPath: string | undefined
		let voiceRefText: string | undefined
		let voiceIdUsed: string | null = null
		if (body.voice?.trim()) {
			const profile = this.db.getVoiceProfile(body.voice.trim())
			if (profile) {
				const verified = this.voices.getVerifiedAudio(profile.id)
				voiceAbsPath = verified.absPath
				voiceRefText = verified.profile.referenceText
				voiceIdUsed = profile.id
			} else if (!caps.presetVoices) {
				return this.errorResponse(
					404,
					'voice_not_found',
					`Voice profile '${body.voice}' not found in Kiwy voice library`,
				)
			} else {
				voiceIdUsed = body.voice.trim()
			}
		}

		const { result, queueMs } = await this.runtimes.executeOnModel(
			model,
			async (ctx, driver): Promise<NormalizedTtsResult> => {
				if (!driver.synthesize) {
					throw new Error(`Driver ${driver.kind} does not support TTS`)
				}
				return driver.synthesize(
					{
						input: normalizedInput,
						chunks: normalizedChunks,
						voice: voiceIdUsed ?? undefined,
						referenceAudioAbsPath: voiceAbsPath,
						referenceText: voiceRefText,
						speed: body.speed ?? 1.0,
						instructions: body.instructions,
						seed,
						maxTokens,
						sampleRate: body.sample_rate ?? null,
					},
					ctx,
				)
			},
		)

		let outputBytes = result.audioBytes
		let outputSampleRate = result.sampleRate
		let outputDurationMs = result.durationMs
		const requestedSampleRate =
			typeof body.sample_rate === 'number' && body.sample_rate > 0 ? body.sample_rate : null

		if (
			responseFormat !== 'wav' ||
			(requestedSampleRate && requestedSampleRate !== result.sampleRate)
		) {
			const targetRate = requestedSampleRate ?? result.sampleRate
			outputBytes = this.transcodeAudio(result.audioBytes, responseFormat, targetRate)
			outputSampleRate = targetRate
			if (responseFormat === 'wav') {
				outputDurationMs = parseWavBuffer(outputBytes).durationMs
			}
		}

		const totalMs = performance.now() - startedAt
		const rtfx =
			result.decodeMs > 0 && outputDurationMs > 0
				? Number((outputDurationMs / result.decodeMs).toFixed(2))
				: null

		this.db.recordUsageEvent({
			id: randomUUID(),
			requestId,
			task: 'tts',
			modelId: model.id,
			aliasUsed,
			runtimeId: model.runtimeId,
			caller,
			voiceId: voiceIdUsed,
			status: 'ok',
			httpStatus: 200,
			audioDurationMs: outputDurationMs,
			inputChars: normalizedInput.length,
			outputChars: null,
			outputBytes: outputBytes.byteLength,
			queueMs: Number(queueMs.toFixed(2)),
			decodeMs: Number(result.decodeMs.toFixed(2)),
			totalMs: Number(totalMs.toFixed(2)),
			rtfx,
			warnings: result.warnings,
			errorMessage: null,
			createdAt: new Date().toISOString(),
		})

		const contentType =
			responseFormat === 'mp3' ? 'audio/mpeg' : responseFormat === 'pcm' ? 'audio/pcm' : 'audio/wav'

		const bodyPayload = new Uint8Array(outputBytes.byteLength)
		bodyPayload.set(outputBytes)

		const responseHeaders: Record<string, string> = {
			'Content-Type': contentType,
			'Content-Length': String(outputBytes.byteLength),
			'X-Audio-Sample-Rate': String(outputSampleRate),
			'X-Audio-Duration-Ms': String(outputDurationMs),
			'X-Decode-Ms': result.decodeMs.toFixed(2),
			'X-Kiwy-Queue-Ms': queueMs.toFixed(2),
			'X-Kiwy-Model': model.id,
			'X-Kiwy-Runtime': model.runtimeId,
			'X-Kiwy-Request-Id': requestId,
		}
		if (result.hitMaxTokens !== undefined) {
			responseHeaders['X-Kiwy-Hit-Max-Tokens'] = result.hitMaxTokens ? 'true' : 'false'
		}
		if (result.generatedFrames !== undefined) {
			responseHeaders['X-Kiwy-Generated-Frames'] = String(result.generatedFrames)
		}
		if (result.warnings.length > 0) {
			responseHeaders['X-Kiwy-Warnings'] = result.warnings.join(',')
		}

		return new Response(bodyPayload, {
			status: 200,
			headers: responseHeaders,
		})
	}

	private async handleAudioAlignment(req: Request): Promise<Response> {
		const requestId = `req-${randomUUID().slice(0, 12)}`
		const startedAt = performance.now()
		const caller = resolveCaller(req)
		const form = await req.formData()
		const file = form.get('file')
		if (!(file instanceof File)) {
			return this.errorResponse(400, 'invalid_request', 'file field is required')
		}

		const rawModel = String(form.get('model') ?? '').trim() || 'alignment/default'
		const resolved = this.db.resolveModelOrAlias(rawModel)
		if (!resolved || !resolved.model.enabled) {
			return this.errorResponse(404, 'model_not_found', `Alignment model not found: ${rawModel}`)
		}
		if (resolved.model.task !== 'alignment') {
			return this.errorResponse(
				400,
				'invalid_model_task',
				`Model '${resolved.model.id}' is a '${resolved.model.task}' model and cannot be used for /v1/audio/alignments.`,
			)
		}

		const { model, aliasUsed } = resolved
		const caps = model.capabilities as AlignmentCapabilities
		const unitsField = form.get('units')
		const textField = form.get('text')
		const languageField = form.get('language')
		const unitsRaw = typeof unitsField === 'string' ? unitsField.trim() : ''
		const textRaw = typeof textField === 'string' ? textField.trim() : ''
		const language =
			typeof languageField === 'string' ? languageField.trim() || undefined : undefined

		const warnings: string[] = []
		let parsedUnits: string[] | undefined
		if (unitsRaw) {
			parsedUnits = parseAlignmentUnits(unitsRaw)
			if (textRaw) {
				warnings.push('text_ignored')
			}
		} else if (!textRaw) {
			return this.errorResponse(400, 'invalid_request', 'Either units or text field is required')
		}

		const inputChars = parsedUnits ? parsedUnits.join('').length : textRaw.length
		const audioBytes = new Uint8Array(await file.arrayBuffer())

		let wavDurationSec: number | null = null
		try {
			wavDurationSec = parseWavBuffer(audioBytes).durationMs / 1000
		} catch {
			// Non-WAV audio (MP3/FLAC) is validated for duration after worker decode.
		}
		if (wavDurationSec !== null && wavDurationSec > caps.maxDurationSec) {
			const errMsg = `Audio duration (${wavDurationSec.toFixed(2)}s) exceeds maximum allowed ${caps.maxDurationSec}s; split audio into chunks <= ${caps.maxDurationSec}s.`
			this.db.recordUsageEvent({
				id: randomUUID(),
				requestId,
				task: 'alignment',
				modelId: model.id,
				aliasUsed,
				runtimeId: model.runtimeId,
				caller,
				voiceId: null,
				status: 'error',
				httpStatus: 400,
				audioDurationMs: Math.round(wavDurationSec * 1000),
				inputChars,
				outputChars: null,
				outputBytes: null,
				queueMs: 0,
				decodeMs: null,
				totalMs: Number((performance.now() - startedAt).toFixed(2)),
				rtfx: null,
				warnings,
				errorMessage: errMsg,
				createdAt: new Date().toISOString(),
			})
			return this.errorResponse(400, 'audio_too_long', errMsg, {
				maxDurationSec: caps.maxDurationSec,
				durationSec: Number(wavDurationSec.toFixed(3)),
			})
		}

		let alignResult: NormalizedAlignmentResult
		let queueMs = 0
		try {
			const exec = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.align) {
					throw new Error(`Driver ${driver.kind} does not support alignment`)
				}
				return driver.align(
					{
						audioBytes,
						filename: file.name || 'audio.wav',
						mimeType: file.type || 'audio/wav',
						units: parsedUnits,
						text: parsedUnits ? undefined : textRaw,
						language,
					},
					ctx,
				)
			})
			alignResult = exec.result
			queueMs = exec.queueMs
		} catch (error) {
			const totalMs = performance.now() - startedAt
			const msg = error instanceof Error ? error.message : String(error)
			const httpStatus =
				error instanceof WorkerHttpError
					? error.httpStatus
					: error instanceof MemoryBudgetError
						? 503
						: 500
			this.db.recordUsageEvent({
				id: randomUUID(),
				requestId,
				task: 'alignment',
				modelId: model.id,
				aliasUsed,
				runtimeId: model.runtimeId,
				caller,
				voiceId: null,
				status: 'error',
				httpStatus,
				audioDurationMs: wavDurationSec !== null ? Math.round(wavDurationSec * 1000) : null,
				inputChars,
				outputChars: null,
				outputBytes: null,
				queueMs: Number(queueMs.toFixed(2)),
				decodeMs: null,
				totalMs: Number(totalMs.toFixed(2)),
				rtfx: null,
				warnings,
				errorMessage: this.sanitizeMessage(msg),
				createdAt: new Date().toISOString(),
			})
			throw error
		}

		const allWarnings = [...warnings, ...alignResult.warnings]
		const totalMs = performance.now() - startedAt
		const audioDurationMs = Math.round(alignResult.durationSec * 1000)
		const rtfx =
			alignResult.decodeMs > 0 && audioDurationMs > 0
				? Number((audioDurationMs / alignResult.decodeMs).toFixed(2))
				: null

		this.db.recordUsageEvent({
			id: randomUUID(),
			requestId,
			task: 'alignment',
			modelId: model.id,
			aliasUsed,
			runtimeId: model.runtimeId,
			caller,
			voiceId: null,
			status: 'ok',
			httpStatus: 200,
			audioDurationMs,
			inputChars,
			outputChars: null,
			outputBytes: null,
			queueMs: Number(queueMs.toFixed(2)),
			decodeMs: Number(alignResult.decodeMs.toFixed(2)),
			totalMs: Number(totalMs.toFixed(2)),
			rtfx,
			warnings: allWarnings,
			errorMessage: null,
			createdAt: new Date().toISOString(),
		})

		const headers: Record<string, string> = {
			'X-Decode-Ms': alignResult.decodeMs.toFixed(2),
			'X-Kiwy-Queue-Ms': queueMs.toFixed(2),
			'X-Kiwy-Model': model.id,
			'X-Kiwy-Runtime': model.runtimeId,
			'X-Kiwy-Request-Id': requestId,
		}
		if (allWarnings.length > 0) {
			headers['X-Kiwy-Warnings'] = allWarnings.join(',')
		}

		const payload: AlignmentResponse = {
			task: 'align',
			model: model.id,
			duration: alignResult.durationSec,
			resolutionMs: alignResult.resolutionMs,
			speechOnsetMs: alignResult.speechOnsetMs,
			speechOffsetMs: alignResult.speechOffsetMs,
			words: alignResult.words,
			diagnostics: alignResult.diagnostics,
		}
		return this.jsonResponse(payload, 200, headers)
	}

	private async handleAudioDecision(req: Request): Promise<Response> {
		const requestId = `req-${randomUUID().slice(0, 12)}`
		const startedAt = performance.now()
		const caller = resolveCaller(req)
		const form = await req.formData()
		const file = form.get('file')
		if (!(file instanceof File)) {
			return this.errorResponse(400, 'invalid_request', 'file field is required')
		}

		const rawModel = String(form.get('model') ?? '').trim() || 'audio-decision/default'
		const resolved = this.db.resolveModelOrAlias(rawModel)
		if (!resolved || !resolved.model.enabled) {
			return this.errorResponse(
				404,
				'model_not_found',
				`Audio decision model not found: ${rawModel}`,
			)
		}
		if (resolved.model.task !== 'audio_decision') {
			return this.errorResponse(
				400,
				'invalid_model_task',
				`Model '${resolved.model.id}' is a '${resolved.model.task}' model and cannot be used for /v1/audio/decisions.`,
			)
		}

		const queriesField = form.get('queries')
		const queriesRaw = typeof queriesField === 'string' ? queriesField.trim() : ''
		if (!queriesRaw) {
			return this.errorResponse(400, 'invalid_queries', 'queries field is required')
		}
		const queries = parseAudioDecisionQueries(queriesRaw)
		const { model, aliasUsed } = resolved
		const caps = model.capabilities as AudioDecisionCapabilities
		const audioBytes = new Uint8Array(await file.arrayBuffer())

		let wavDurationSec: number | null = null
		try {
			wavDurationSec = parseWavBuffer(audioBytes).durationMs / 1000
		} catch {
			// Non-WAV audio duration is validated after worker decode.
		}
		if (wavDurationSec !== null && wavDurationSec > caps.maxDurationSec) {
			const errMsg = `Audio duration (${wavDurationSec.toFixed(2)}s) exceeds maximum allowed ${caps.maxDurationSec}s.`
			this.db.recordUsageEvent({
				id: randomUUID(),
				requestId,
				task: 'audio_decision',
				modelId: model.id,
				aliasUsed,
				runtimeId: model.runtimeId,
				caller,
				voiceId: null,
				status: 'error',
				httpStatus: 400,
				audioDurationMs: Math.round(wavDurationSec * 1000),
				inputChars: queriesRaw.length,
				outputChars: null,
				outputBytes: null,
				queueMs: 0,
				decodeMs: null,
				totalMs: Number((performance.now() - startedAt).toFixed(2)),
				rtfx: null,
				warnings: [],
				errorMessage: errMsg,
				createdAt: new Date().toISOString(),
			})
			return this.errorResponse(400, 'audio_too_long', errMsg, {
				maxDurationSec: caps.maxDurationSec,
				durationSec: Number(wavDurationSec.toFixed(3)),
			})
		}

		let decisionResult: NormalizedAudioDecisionResult
		let queueMs = 0
		try {
			const exec = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.decide) {
					throw new Error(`Driver ${driver.kind} does not support audio decision`)
				}
				return driver.decide(
					{
						audioBytes,
						filename: file.name || 'audio.wav',
						mimeType: file.type || 'audio/wav',
						queries,
					},
					ctx,
				)
			})
			decisionResult = exec.result
			queueMs = exec.queueMs
		} catch (error) {
			const totalMs = performance.now() - startedAt
			const msg = error instanceof Error ? error.message : String(error)
			const httpStatus =
				error instanceof WorkerHttpError
					? error.httpStatus
					: error instanceof MemoryBudgetError
						? 503
						: 500
			this.db.recordUsageEvent({
				id: randomUUID(),
				requestId,
				task: 'audio_decision',
				modelId: model.id,
				aliasUsed,
				runtimeId: model.runtimeId,
				caller,
				voiceId: null,
				status: 'error',
				httpStatus,
				audioDurationMs: wavDurationSec !== null ? Math.round(wavDurationSec * 1000) : null,
				inputChars: queriesRaw.length,
				outputChars: null,
				outputBytes: null,
				queueMs: Number(queueMs.toFixed(2)),
				decodeMs: null,
				totalMs: Number(totalMs.toFixed(2)),
				rtfx: null,
				warnings: [],
				errorMessage: this.sanitizeMessage(msg),
				createdAt: new Date().toISOString(),
			})
			throw error
		}

		const totalMs = performance.now() - startedAt
		const audioDurationMs = Math.round(decisionResult.durationSec * 1000)
		const rtfx =
			decisionResult.decodeMs > 0 && audioDurationMs > 0
				? Number((audioDurationMs / decisionResult.decodeMs).toFixed(2))
				: null

		this.db.recordUsageEvent({
			id: randomUUID(),
			requestId,
			task: 'audio_decision',
			modelId: model.id,
			aliasUsed,
			runtimeId: model.runtimeId,
			caller,
			voiceId: null,
			status: 'ok',
			httpStatus: 200,
			audioDurationMs,
			inputChars: queriesRaw.length,
			outputChars: null,
			outputBytes: null,
			queueMs: Number(queueMs.toFixed(2)),
			decodeMs: Number(decisionResult.decodeMs.toFixed(2)),
			totalMs: Number(totalMs.toFixed(2)),
			rtfx,
			warnings: decisionResult.warnings,
			errorMessage: null,
			createdAt: new Date().toISOString(),
		})

		const headers: Record<string, string> = {
			'X-Decode-Ms': decisionResult.decodeMs.toFixed(2),
			'X-Kiwy-Queue-Ms': queueMs.toFixed(2),
			'X-Kiwy-Model': model.id,
			'X-Kiwy-Runtime': model.runtimeId,
			'X-Kiwy-Request-Id': requestId,
		}
		if (decisionResult.warnings.length > 0) {
			headers['X-Kiwy-Warnings'] = decisionResult.warnings.join(',')
		}

		const payload: AudioDecisionResponse = {
			task: 'audio_decision',
			model: model.id,
			duration: decisionResult.durationSec,
			results: decisionResult.results,
		}
		return this.jsonResponse(payload, 200, headers)
	}

	private async handleAudioDiarization(req: Request): Promise<Response> {
		const requestId = `req-${randomUUID().slice(0, 12)}`
		const startedAt = performance.now()
		const caller = resolveCaller(req)
		const form = await req.formData()
		const file = form.get('file')
		if (!(file instanceof File)) {
			return this.errorResponse(400, 'invalid_request', 'file field is required')
		}

		const rawModel = String(form.get('model') ?? '').trim() || 'diarization/default'
		const resolved = this.db.resolveModelOrAlias(rawModel)
		if (!resolved || !resolved.model.enabled) {
			return this.errorResponse(404, 'model_not_found', `Diarization model not found: ${rawModel}`)
		}
		if (resolved.model.task !== 'diarization') {
			return this.errorResponse(
				400,
				'invalid_model_task',
				`Model '${resolved.model.id}' is a '${resolved.model.task}' model and cannot be used for /v1/audio/diarization.`,
			)
		}

		const { model, aliasUsed } = resolved
		const prefixField = form.get('prefix')
		const prefix =
			typeof prefixField === 'string' && prefixField.trim() ? prefixField.trim() : 'speaker'
		const audioBytes = new Uint8Array(await file.arrayBuffer())

		let diarResult: NormalizedDiarizationResult
		let queueMs = 0
		try {
			const exec = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.diarize) {
					throw new Error(`Driver ${driver.kind} does not support diarization`)
				}
				return driver.diarize(
					{
						audioBytes,
						filename: file.name || 'audio.wav',
						mimeType: file.type || 'audio/wav',
						prefix,
					},
					ctx,
				)
			})
			diarResult = exec.result
			queueMs = exec.queueMs
		} catch (error) {
			const totalMs = performance.now() - startedAt
			const msg = error instanceof Error ? error.message : String(error)
			const httpStatus =
				error instanceof WorkerHttpError
					? error.httpStatus
					: error instanceof MemoryBudgetError
						? 503
						: 500
			this.db.recordUsageEvent({
				id: randomUUID(),
				requestId,
				task: 'diarization',
				modelId: model.id,
				aliasUsed,
				runtimeId: model.runtimeId,
				caller,
				voiceId: null,
				status: 'error',
				httpStatus,
				audioDurationMs: null,
				inputChars: null,
				outputChars: null,
				outputBytes: null,
				queueMs: Number(queueMs.toFixed(2)),
				decodeMs: null,
				totalMs: Number(totalMs.toFixed(2)),
				rtfx: null,
				warnings: [],
				errorMessage: this.sanitizeMessage(msg),
				createdAt: new Date().toISOString(),
			})
			throw error
		}

		const totalMs = performance.now() - startedAt
		const audioDurationMs = Math.round(diarResult.durationSec * 1000)
		const rtfx =
			diarResult.decodeMs > 0 && audioDurationMs > 0
				? Number((audioDurationMs / diarResult.decodeMs).toFixed(2))
				: null

		this.db.recordUsageEvent({
			id: randomUUID(),
			requestId,
			task: 'diarization',
			modelId: model.id,
			aliasUsed,
			runtimeId: model.runtimeId,
			caller,
			voiceId: null,
			status: 'ok',
			httpStatus: 200,
			audioDurationMs,
			inputChars: null,
			outputChars: null,
			outputBytes: null,
			queueMs: Number(queueMs.toFixed(2)),
			decodeMs: Number(diarResult.decodeMs.toFixed(2)),
			totalMs: Number(totalMs.toFixed(2)),
			rtfx,
			warnings: diarResult.warnings,
			errorMessage: null,
			createdAt: new Date().toISOString(),
		})

		const headers: Record<string, string> = {
			'X-Decode-Ms': diarResult.decodeMs.toFixed(2),
			'X-Kiwy-Queue-Ms': queueMs.toFixed(2),
			'X-Kiwy-Model': model.id,
			'X-Kiwy-Runtime': model.runtimeId,
			'X-Kiwy-Request-Id': requestId,
		}
		if (diarResult.warnings.length > 0) {
			headers['X-Kiwy-Warnings'] = diarResult.warnings.join(',')
		}

		const payload: DiarizationResponse = {
			task: 'diarization',
			model: model.id,
			duration: diarResult.durationSec,
			sampleRate: diarResult.sampleRate,
			samples: diarResult.samples,
			speakers: diarResult.speakers,
			activity: diarResult.activity,
			assignments: diarResult.assignments,
		}
		return this.jsonResponse(payload, 200, headers)
	}

	private async handleChatCompletions(req: Request): Promise<Response> {
		const requestId = `req-${randomUUID().slice(0, 12)}`
		const startedAt = performance.now()
		const caller = resolveCaller(req)

		let body: Record<string, unknown>
		try {
			const parsed = await req.json()
			if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
				return this.errorResponse(400, 'invalid_request', 'Request body must be a JSON object')
			}
			body = parsed as Record<string, unknown>
		} catch {
			return this.errorResponse(400, 'invalid_json', 'Request body must be valid JSON')
		}

		const rawModel =
			typeof body.model === 'string' && body.model.trim() ? body.model.trim() : 'audio-chat/default'
		const resolved = this.db.resolveModelOrAlias(rawModel)
		if (!resolved || !resolved.model.enabled) {
			return this.errorResponse(404, 'model_not_found', `Audio chat model not found: ${rawModel}`)
		}
		if (resolved.model.task !== 'audio_chat') {
			return this.errorResponse(
				400,
				'invalid_model_task',
				`Model '${resolved.model.id}' is a '${resolved.model.task}' model and cannot be used for /v1/chat/completions.`,
			)
		}

		const messages = parseChatMessages(body.messages)
		const stream = Boolean(body.stream)
		const chatKwargs =
			body.chat_template_kwargs && typeof body.chat_template_kwargs === 'object'
				? (body.chat_template_kwargs as Record<string, unknown>)
				: undefined
		const enableThinking =
			typeof chatKwargs?.enable_thinking === 'boolean'
				? chatKwargs.enable_thinking
				: typeof body.enable_thinking === 'boolean'
					? body.enable_thinking
					: undefined

		const chatReq = {
			messages,
			tools: Array.isArray(body.tools) ? body.tools : undefined,
			temperature: typeof body.temperature === 'number' ? body.temperature : undefined,
			topP: typeof body.top_p === 'number' ? body.top_p : undefined,
			topK: typeof body.top_k === 'number' ? body.top_k : undefined,
			maxTokens: typeof body.max_tokens === 'number' ? body.max_tokens : undefined,
			enableThinking,
			stream,
		}

		const { model, aliasUsed } = resolved
		if (stream) {
			let upstream: Response
			let queueMs = 0
			try {
				const exec = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
					if (!driver.chatStream) {
						throw new Error(`Driver ${driver.kind} does not support streaming audio chat`)
					}
					return driver.chatStream(chatReq, ctx)
				})
				upstream = exec.result
				queueMs = exec.queueMs
			} catch (error) {
				const totalMs = performance.now() - startedAt
				const msg = error instanceof Error ? error.message : String(error)
				const httpStatus =
					error instanceof WorkerHttpError
						? error.httpStatus
						: error instanceof MemoryBudgetError
							? 503
							: 500
				this.db.recordUsageEvent({
					id: randomUUID(),
					requestId,
					task: 'audio_chat',
					modelId: model.id,
					aliasUsed,
					runtimeId: model.runtimeId,
					caller,
					voiceId: null,
					status: 'error',
					httpStatus,
					audioDurationMs: null,
					inputChars: null,
					outputChars: null,
					outputBytes: null,
					queueMs: Number(queueMs.toFixed(2)),
					decodeMs: null,
					totalMs: Number(totalMs.toFixed(2)),
					rtfx: null,
					warnings: [],
					errorMessage: this.sanitizeMessage(msg),
					createdAt: new Date().toISOString(),
				})
				throw error
			}

			const totalMs = performance.now() - startedAt
			this.db.recordUsageEvent({
				id: randomUUID(),
				requestId,
				task: 'audio_chat',
				modelId: model.id,
				aliasUsed,
				runtimeId: model.runtimeId,
				caller,
				voiceId: null,
				status: 'ok',
				httpStatus: 200,
				audioDurationMs: null,
				inputChars: null,
				outputChars: null,
				outputBytes: null,
				queueMs: Number(queueMs.toFixed(2)),
				decodeMs: null,
				totalMs: Number(totalMs.toFixed(2)),
				rtfx: null,
				warnings: [],
				errorMessage: null,
				createdAt: new Date().toISOString(),
			})

			return new Response(upstream.body, {
				status: 200,
				headers: {
					'Content-Type': 'text/event-stream; charset=utf-8',
					'Cache-Control': 'no-cache',
					'X-Kiwy-Queue-Ms': queueMs.toFixed(2),
					'X-Kiwy-Model': model.id,
					'X-Kiwy-Runtime': model.runtimeId,
					'X-Kiwy-Request-Id': requestId,
				},
			})
		}

		let chatResult: NormalizedAudioChatResult
		let queueMs = 0
		try {
			const exec = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.chat) {
					throw new Error(`Driver ${driver.kind} does not support audio chat`)
				}
				return driver.chat(chatReq, ctx)
			})
			chatResult = exec.result
			queueMs = exec.queueMs
		} catch (error) {
			const totalMs = performance.now() - startedAt
			const msg = error instanceof Error ? error.message : String(error)
			const httpStatus =
				error instanceof WorkerHttpError
					? error.httpStatus
					: error instanceof MemoryBudgetError
						? 503
						: 500
			this.db.recordUsageEvent({
				id: randomUUID(),
				requestId,
				task: 'audio_chat',
				modelId: model.id,
				aliasUsed,
				runtimeId: model.runtimeId,
				caller,
				voiceId: null,
				status: 'error',
				httpStatus,
				audioDurationMs: null,
				inputChars: null,
				outputChars: null,
				outputBytes: null,
				queueMs: Number(queueMs.toFixed(2)),
				decodeMs: null,
				totalMs: Number(totalMs.toFixed(2)),
				rtfx: null,
				warnings: [],
				errorMessage: this.sanitizeMessage(msg),
				createdAt: new Date().toISOString(),
			})
			throw error
		}

		const totalMs = performance.now() - startedAt
		const audioDurationMs =
			chatResult.audioDurationSec > 0 ? Math.round(chatResult.audioDurationSec * 1000) : null
		const outputContent = chatResult.response.choices[0]?.message.content ?? ''
		this.db.recordUsageEvent({
			id: randomUUID(),
			requestId,
			task: 'audio_chat',
			modelId: model.id,
			aliasUsed,
			runtimeId: model.runtimeId,
			caller,
			voiceId: null,
			status: 'ok',
			httpStatus: 200,
			audioDurationMs,
			inputChars: null,
			outputChars: outputContent.length,
			outputBytes: null,
			queueMs: Number(queueMs.toFixed(2)),
			decodeMs: Number(chatResult.decodeMs.toFixed(2)),
			totalMs: Number(totalMs.toFixed(2)),
			rtfx: null,
			warnings: chatResult.warnings,
			errorMessage: null,
			createdAt: new Date().toISOString(),
		})

		const headers: Record<string, string> = {
			'X-Decode-Ms': chatResult.decodeMs.toFixed(2),
			'X-Kiwy-Queue-Ms': queueMs.toFixed(2),
			'X-Kiwy-Model': model.id,
			'X-Kiwy-Runtime': model.runtimeId,
			'X-Kiwy-Request-Id': requestId,
		}
		if (chatResult.warnings.length > 0) {
			headers['X-Kiwy-Warnings'] = chatResult.warnings.join(',')
		}
		return this.jsonResponse(chatResult.response, 200, headers)
	}

	private async handleTurnDetection(req: Request): Promise<Response> {
		const requestId = `req-${randomUUID().slice(0, 12)}`
		const startedAt = performance.now()
		const caller = resolveCaller(req)
		const form = await req.formData()
		const file = form.get('file')
		if (!(file instanceof File)) {
			return this.errorResponse(400, 'invalid_request', 'file field is required')
		}

		const rawModel = String(form.get('model') ?? '').trim() || 'turn-detection/default'
		const resolved = this.db.resolveModelOrAlias(rawModel)
		if (!resolved || !resolved.model.enabled) {
			return this.errorResponse(
				404,
				'model_not_found',
				`Turn detection model not found: ${rawModel}`,
			)
		}
		if (resolved.model.task !== 'turn_detection') {
			return this.errorResponse(
				400,
				'invalid_model_task',
				`Model '${resolved.model.id}' is a '${resolved.model.task}' model and cannot be used for /v1/audio/turn-detection.`,
			)
		}

		const { model, aliasUsed } = resolved
		const rawPreroll = form.get('preroll_chunks')
		const parsedPreroll =
			typeof rawPreroll === 'string' && rawPreroll.trim() ? Number(rawPreroll.trim()) : 4
		const prerollChunks =
			Number.isFinite(parsedPreroll) && parsedPreroll >= 0 ? Math.round(parsedPreroll) : 4
		const rawPlaying = String(form.get('playing') ?? '')
			.trim()
			.toLowerCase()
		const playing = rawPlaying === 'true' || rawPlaying === '1'
		const audioBytes = new Uint8Array(await file.arrayBuffer())

		let tdResult: NormalizedTurnDetectionResult
		let queueMs = 0
		try {
			const exec = await this.runtimes.executeOnModel(model, async (ctx, driver) => {
				if (!driver.detectTurns) {
					throw new Error(`Driver ${driver.kind} does not support turn detection`)
				}
				return driver.detectTurns(
					{
						audioBytes,
						filename: file.name || 'audio.wav',
						mimeType: file.type || 'audio/wav',
						prerollChunks,
						playing,
					},
					ctx,
				)
			})
			tdResult = exec.result
			queueMs = exec.queueMs
		} catch (error) {
			const totalMs = performance.now() - startedAt
			const msg = error instanceof Error ? error.message : String(error)
			const httpStatus =
				error instanceof WorkerHttpError
					? error.httpStatus
					: error instanceof MemoryBudgetError
						? 503
						: 500
			this.db.recordUsageEvent({
				id: randomUUID(),
				requestId,
				task: 'turn_detection',
				modelId: model.id,
				aliasUsed,
				runtimeId: model.runtimeId,
				caller,
				voiceId: null,
				status: 'error',
				httpStatus,
				audioDurationMs: null,
				inputChars: null,
				outputChars: null,
				outputBytes: null,
				queueMs: Number(queueMs.toFixed(2)),
				decodeMs: null,
				totalMs: Number(totalMs.toFixed(2)),
				rtfx: null,
				warnings: [],
				errorMessage: this.sanitizeMessage(msg),
				createdAt: new Date().toISOString(),
			})
			throw error
		}

		const totalMs = performance.now() - startedAt
		const audioDurationMs = Math.round(tdResult.durationSec * 1000)
		const rtfx =
			tdResult.decodeMs > 0 && audioDurationMs > 0
				? Number((audioDurationMs / tdResult.decodeMs).toFixed(2))
				: null

		this.db.recordUsageEvent({
			id: randomUUID(),
			requestId,
			task: 'turn_detection',
			modelId: model.id,
			aliasUsed,
			runtimeId: model.runtimeId,
			caller,
			voiceId: null,
			status: 'ok',
			httpStatus: 200,
			audioDurationMs,
			inputChars: null,
			outputChars: null,
			outputBytes: null,
			queueMs: Number(queueMs.toFixed(2)),
			decodeMs: Number(tdResult.decodeMs.toFixed(2)),
			totalMs: Number(totalMs.toFixed(2)),
			rtfx,
			warnings: tdResult.warnings,
			errorMessage: null,
			createdAt: new Date().toISOString(),
		})

		const headers: Record<string, string> = {
			'X-Decode-Ms': tdResult.decodeMs.toFixed(2),
			'X-Kiwy-Queue-Ms': queueMs.toFixed(2),
			'X-Kiwy-Model': model.id,
			'X-Kiwy-Runtime': model.runtimeId,
			'X-Kiwy-Request-Id': requestId,
		}
		if (tdResult.warnings.length > 0) {
			headers['X-Kiwy-Warnings'] = tdResult.warnings.join(',')
		}

		const payload: TurnDetectionResponse = {
			task: 'turn_detection',
			model: model.id,
			duration: tdResult.durationSec,
			chunkMs: tdResult.chunkMs,
			prerollChunks: tdResult.prerollChunks,
			medianStepMs: tdResult.medianStepMs,
			chunks: tdResult.chunks,
			events: tdResult.events,
		}
		return this.jsonResponse(payload, 200, headers)
	}

	private validateTurnDetectionStreamRequest(
		url: URL,
	): { ok: true; model: ModelRow; aliasUsed: string | null } | { ok: false; response: Response } {
		const rawModel = url.searchParams.get('model')?.trim() || 'turn-detection/default'
		const resolved = this.db.resolveModelOrAlias(rawModel)
		if (!resolved || !resolved.model.enabled) {
			return {
				ok: false,
				response: this.errorResponse(
					404,
					'model_not_found',
					`Turn detection model not found: ${rawModel}`,
				),
			}
		}
		if (resolved.model.task !== 'turn_detection') {
			return {
				ok: false,
				response: this.errorResponse(
					400,
					'invalid_model_task',
					`Model '${resolved.model.id}' is a '${resolved.model.task}' model and cannot be used for /v1/audio/turn-detection/realtime.`,
				),
			}
		}
		const caps = resolved.model.capabilities as TurnDetectionCapabilities
		if (!caps.streaming) {
			return {
				ok: false,
				response: this.errorResponse(
					400,
					'streaming_not_supported',
					`Model '${resolved.model.id}' does not support realtime turn detection streaming.`,
				),
			}
		}
		const rawSr = Number(url.searchParams.get('sr') ?? url.searchParams.get('sampleRate') ?? 16000)
		if (rawSr !== 16000) {
			return {
				ok: false,
				response: this.errorResponse(
					400,
					'unsupported_rate',
					`Realtime turn detection requires 16000 Hz PCM16 audio (got ${rawSr}).`,
				),
			}
		}
		return { ok: true, model: resolved.model, aliasUsed: resolved.aliasUsed }
	}

	async prepareTurnDetectionStream(
		req: Request,
	): Promise<{ ok: true; ctx: DiarizationStreamContext } | { ok: false; response: Response }> {
		const url = new URL(req.url)
		const validation = this.validateTurnDetectionStreamRequest(url)
		if (!validation.ok) return validation

		const rawPreroll = Number(url.searchParams.get('preroll_chunks') ?? 4)
		const prerollChunks =
			Number.isFinite(rawPreroll) && rawPreroll >= 0 ? Math.round(rawPreroll) : 4
		const sessionId =
			url.searchParams.get('session_id')?.trim() || `atd-${randomUUID().slice(0, 8)}`

		try {
			const lease = await this.runtimes.acquireStream(validation.model)
			return {
				ok: true,
				ctx: {
					kind: 'turn_detection',
					lease,
					aliasUsed: validation.aliasUsed,
					caller: resolveCaller(req),
					requestId: `req-${randomUUID().slice(0, 12)}`,
					sessionId,
					sampleRate: 16000,
					prefix: 'atd',
					prerollChunks,
					startedAt: performance.now(),
					pcmBytesReceived: 0,
					upstream: null,
					pendingFrames: [],
					mockChunkIndex: 0,
					mockExpectedNextSample: null,
					closed: false,
				},
			}
		} catch (error) {
			if (error instanceof MemoryBudgetError) {
				return {
					ok: false,
					response: this.errorResponse(503, 'memory_budget_exceeded', error.message, {
						requiredMb: error.requiredMb,
						availableMb: Math.round(error.availableMb),
						activeRuntimes: error.activeRuntimes,
					}),
				}
			}
			const msg = error instanceof Error ? error.message : String(error)
			return { ok: false, response: this.errorResponse(500, 'stream_init_failed', msg) }
		}
	}

	private validateDiarizationStreamRequest(
		url: URL,
	): { ok: true; model: ModelRow; aliasUsed: string | null } | { ok: false; response: Response } {
		const rawModel = url.searchParams.get('model')?.trim() || 'diarization/default'
		const resolved = this.db.resolveModelOrAlias(rawModel)
		if (!resolved || !resolved.model.enabled) {
			return {
				ok: false,
				response: this.errorResponse(
					404,
					'model_not_found',
					`Diarization model not found: ${rawModel}`,
				),
			}
		}
		if (resolved.model.task !== 'diarization') {
			return {
				ok: false,
				response: this.errorResponse(
					400,
					'invalid_model_task',
					`Model '${resolved.model.id}' is a '${resolved.model.task}' model and cannot be used for /v1/audio/diarization/realtime.`,
				),
			}
		}
		const caps = resolved.model.capabilities as DiarizationCapabilities
		if (!caps.streaming) {
			return {
				ok: false,
				response: this.errorResponse(
					400,
					'streaming_not_supported',
					`Model '${resolved.model.id}' does not support realtime diarization streaming.`,
				),
			}
		}
		return { ok: true, model: resolved.model, aliasUsed: resolved.aliasUsed }
	}

	async prepareDiarizationStream(
		req: Request,
	): Promise<{ ok: true; ctx: DiarizationStreamContext } | { ok: false; response: Response }> {
		const url = new URL(req.url)
		const validation = this.validateDiarizationStreamRequest(url)
		if (!validation.ok) return validation

		const rawSr = Number(url.searchParams.get('sampleRate') ?? 16000)
		const sampleRate = Number.isFinite(rawSr) && rawSr >= 8000 ? Math.round(rawSr) : 16000
		const sessionId =
			url.searchParams.get('session_id')?.trim() ||
			url.searchParams.get('meeting_id')?.trim() ||
			`sess-${randomUUID().slice(0, 8)}`
		const prefix = url.searchParams.get('prefix')?.trim() || 'speaker'

		try {
			const lease = await this.runtimes.acquireStream(validation.model)
			return {
				ok: true,
				ctx: {
					kind: 'diarization',
					lease,
					aliasUsed: validation.aliasUsed,
					caller: resolveCaller(req),
					requestId: `req-${randomUUID().slice(0, 12)}`,
					sessionId,
					sampleRate,
					prefix,
					prerollChunks: 0,
					startedAt: performance.now(),
					pcmBytesReceived: 0,
					upstream: null,
					pendingFrames: [],
					mockChunkIndex: 0,
					mockExpectedNextSample: null,
					closed: false,
				},
			}
		} catch (error) {
			if (error instanceof MemoryBudgetError) {
				return {
					ok: false,
					response: this.errorResponse(503, 'memory_budget_exceeded', error.message, {
						requiredMb: error.requiredMb,
						availableMb: Math.round(error.availableMb),
						activeRuntimes: error.activeRuntimes,
					}),
				}
			}
			const msg = error instanceof Error ? error.message : String(error)
			return { ok: false, response: this.errorResponse(500, 'stream_init_failed', msg) }
		}
	}

	finalizeDiarizationStream(ctx: DiarizationStreamContext, errorMessage?: string | null): void {
		if (ctx.closed) return
		ctx.closed = true
		if (ctx.upstream) {
			try {
				if (
					ctx.upstream.readyState === WebSocket.OPEN ||
					ctx.upstream.readyState === WebSocket.CONNECTING
				) {
					ctx.upstream.close(1000, 'client closed')
				}
			} catch {
				// Upstream already closed.
			}
			ctx.upstream = null
		}
		ctx.lease.release()
		const totalMs = Number((performance.now() - ctx.startedAt).toFixed(2))
		const audioDurationMs = Math.round((ctx.pcmBytesReceived / (ctx.sampleRate * 2)) * 1000)
		this.db.recordUsageEvent({
			id: randomUUID(),
			requestId: ctx.requestId,
			task: ctx.kind,
			modelId: ctx.lease.model.id,
			aliasUsed: ctx.aliasUsed,
			runtimeId: ctx.lease.runtime.id,
			caller: ctx.caller,
			voiceId: null,
			status: errorMessage ? 'error' : 'ok',
			httpStatus: errorMessage ? 500 : 101,
			audioDurationMs,
			inputChars: null,
			outputChars: null,
			outputBytes: null,
			queueMs: 0,
			decodeMs: null,
			totalMs,
			rtfx: null,
			warnings: [],
			errorMessage: errorMessage ? this.sanitizeMessage(errorMessage) : null,
			createdAt: new Date().toISOString(),
		})
	}

	private streamRuntimeLogs(runtimeId: string): Response {
		const encoder = new TextEncoder()
		let unsubscribe: (() => void) | null = null
		const stream = new ReadableStream<Uint8Array>({
			start: (controller) => {
				for (const entry of this.runtimes.getLogs(runtimeId, 50)) {
					controller.enqueue(encoder.encode(`data: ${JSON.stringify(entry)}\n\n`))
				}
				unsubscribe = this.runtimes.subscribeLogs(runtimeId, (entry) => {
					controller.enqueue(encoder.encode(`data: ${JSON.stringify(entry)}\n\n`))
				})
			},
			cancel: () => {
				unsubscribe?.()
			},
		})
		return new Response(stream, {
			headers: {
				'Content-Type': 'text/event-stream',
				'Cache-Control': 'no-cache',
			},
		})
	}

	private streamJobEvents(jobId: string): Response {
		const current = this.jobs.getJob(jobId)
		if (!current) {
			return this.errorResponse(404, 'job_not_found', `Job not found: ${jobId}`)
		}
		const encoder = new TextEncoder()
		let unsubscribe: (() => void) | null = null
		const stream = new ReadableStream<Uint8Array>({
			start: (controller) => {
				controller.enqueue(encoder.encode(`data: ${JSON.stringify(current)}\n\n`))
				if (
					current.status === 'completed' ||
					current.status === 'failed' ||
					current.status === 'cancelled'
				) {
					controller.close()
					return
				}
				unsubscribe = this.jobs.subscribe(jobId, (record) => {
					controller.enqueue(encoder.encode(`data: ${JSON.stringify(record)}\n\n`))
					if (
						record.status === 'completed' ||
						record.status === 'failed' ||
						record.status === 'cancelled'
					) {
						unsubscribe?.()
						controller.close()
					}
				})
			},
			cancel: () => {
				unsubscribe?.()
			},
		})
		return new Response(stream, {
			headers: {
				'Content-Type': 'text/event-stream',
				'Cache-Control': 'no-cache',
			},
		})
	}

	private serveStaticAsset(pathname: string): Response | null {
		if (!this.staticDir || !existsSync(this.staticDir)) return null
		if (pathname.startsWith('/api/') || pathname.startsWith('/v1/')) return null
		const rel = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '')
		let target = resolve(this.staticDir, rel)
		if (!target.startsWith(this.staticDir)) return null
		if (!existsSync(target) || statSync(target).isDirectory()) {
			target = join(this.staticDir, 'index.html')
			if (!existsSync(target)) return null
		}
		const data = new Uint8Array(readFileSync(target))
		return new Response(data, {
			headers: { 'Content-Type': contentTypeForExt(extname(target)) },
		})
	}
}

export interface DiarizationStreamContext {
	kind: 'diarization' | 'turn_detection'
	lease: StreamLease
	aliasUsed: string | null
	caller: string
	requestId: string
	sessionId: string
	sampleRate: number
	prefix: string
	prerollChunks: number
	startedAt: number
	pcmBytesReceived: number
	upstream: WebSocket | null
	pendingFrames: Array<string | Uint8Array<ArrayBuffer>>
	mockChunkIndex: number
	mockExpectedNextSample: number | null
	closed: boolean
}

export interface RunningKiwyServer {
	app: KiwyApp
	server: Bun.Server<DiarizationStreamContext>
	baseUrl: string
	port: number
	stop: () => Promise<void>
}

export const DEFAULT_IDLE_CHECK_INTERVAL_MS = 5 * 60 * 1000

export function startKiwyServer(
	options: KiwyAppOptions & { host?: string; port?: number; idleCheckIntervalMs?: number } = {},
): RunningKiwyServer {
	const host = options.host ?? '127.0.0.1'
	if (host !== '127.0.0.1' && host !== 'localhost' && host !== '::1') {
		throw new Error(`Kiwy is loopback-only and refuses non-loopback host: ${host}`)
	}
	const app = new KiwyApp(options)
	const server = Bun.serve<DiarizationStreamContext>({
		hostname: host,
		port: options.port ?? 37070,
		fetch: async (req, srv) => {
			const url = new URL(req.url)
			if (
				(url.pathname === '/v1/audio/diarization/realtime' ||
					url.pathname === '/v1/audio/turn-detection/realtime') &&
				req.headers.get('upgrade')?.toLowerCase() === 'websocket'
			) {
				const prepared =
					url.pathname === '/v1/audio/turn-detection/realtime'
						? await app.prepareTurnDetectionStream(req)
						: await app.prepareDiarizationStream(req)
				if (!prepared.ok) {
					return prepared.response
				}
				const upgraded = srv.upgrade(req, { data: prepared.ctx })
				if (!upgraded) {
					app.finalizeDiarizationStream(prepared.ctx, 'WebSocket upgrade failed')
					return new Response(
						JSON.stringify({
							error: { code: 'upgrade_failed', message: 'WebSocket upgrade failed' },
						}),
						{ status: 426, headers: { 'Content-Type': 'application/json; charset=utf-8' } },
					)
				}
				return undefined
			}
			return app.handleRequest(req)
		},
		websocket: {
			open(ws) {
				const ctx = ws.data
				if (ctx.lease.inProcess) return
				const upstreamPath =
					ctx.kind === 'turn_detection'
						? '/v1/audio/turn-detection/realtime'
						: '/v1/audio/diarization/realtime'
				const upstreamUrl = new URL(upstreamPath, ctx.lease.baseUrl.replace(/^http/, 'ws'))
				if (ctx.kind === 'turn_detection') {
					upstreamUrl.searchParams.set('sr', String(ctx.sampleRate))
					upstreamUrl.searchParams.set('preroll_chunks', String(ctx.prerollChunks))
					upstreamUrl.searchParams.set('model', ctx.lease.model.id)
					upstreamUrl.searchParams.set('weight_dir', ctx.lease.weightAbsDir)
				} else {
					upstreamUrl.searchParams.set('session_id', ctx.sessionId)
					upstreamUrl.searchParams.set('sampleRate', String(ctx.sampleRate))
					upstreamUrl.searchParams.set('prefix', ctx.prefix)
					upstreamUrl.searchParams.set('weight_dir', ctx.lease.weightAbsDir)
				}

				const upstream = new WebSocket(upstreamUrl.toString())
				ctx.upstream = upstream
				upstream.addEventListener('open', () => {
					for (const frame of ctx.pendingFrames.splice(0)) {
						upstream.send(frame)
					}
				})
				upstream.addEventListener('message', (event) => {
					if (ctx.closed) return
					if (typeof event.data === 'string') {
						ws.send(app.sanitizeOutgoing(event.data))
					} else if (event.data instanceof ArrayBuffer) {
						ws.send(new Uint8Array(event.data))
					}
				})
				upstream.addEventListener('error', () => {
					if (ctx.closed) return
					ws.send(
						JSON.stringify({
							type: 'error',
							message: 'Upstream diarization worker connection error',
						}),
					)
					app.finalizeDiarizationStream(ctx, 'Upstream diarization worker connection error')
					ws.close(1011, 'upstream error')
				})
				upstream.addEventListener('close', (event) => {
					if (ctx.closed) return
					app.finalizeDiarizationStream(ctx)
					const closeCode = event.code === 1005 ? 1000 : event.code
					ws.close(closeCode, app.sanitizeOutgoing(event.reason || ''))
				})
			},
			message(ws, message) {
				const ctx = ws.data
				if (typeof message !== 'string') {
					const view =
						message instanceof Uint8Array ? message : new Uint8Array(message as ArrayBufferLike)
					const bytes = new Uint8Array(view.byteLength)
					bytes.set(view)
					if (ctx.kind === 'turn_detection') {
						ctx.pcmBytesReceived += bytes.byteLength
					} else if (bytes.byteLength > 8) {
						ctx.pcmBytesReceived += bytes.byteLength - 8
					}
					if (ctx.lease.inProcess) {
						if (ctx.kind === 'turn_detection') {
							handleMockTurnDetectionBinaryFrame(ws, ctx, bytes)
						} else {
							handleMockDiarizationBinaryFrame(ws, ctx, bytes)
						}
						return
					}
					if (ctx.upstream && ctx.upstream.readyState === WebSocket.OPEN) {
						ctx.upstream.send(bytes)
					} else {
						ctx.pendingFrames.push(bytes)
					}
					return
				}

				if (ctx.lease.inProcess) {
					if (ctx.kind === 'turn_detection') {
						handleMockTurnDetectionControlMessage(ws, ctx, message)
					} else {
						handleMockDiarizationControlMessage(ws, ctx, message)
					}
					return
				}
				if (ctx.upstream && ctx.upstream.readyState === WebSocket.OPEN) {
					ctx.upstream.send(message)
				} else {
					ctx.pendingFrames.push(message)
				}
			},
			close(ws) {
				app.finalizeDiarizationStream(ws.data)
			},
		},
	})
	const actualPort = server.port ?? options.port ?? 37070
	const baseUrl = `http://${host}:${actualPort}`
	const idleCheckIntervalMs = options.idleCheckIntervalMs ?? DEFAULT_IDLE_CHECK_INTERVAL_MS
	let reapingIdle = false
	const idleTimer =
		idleCheckIntervalMs > 0
			? setInterval(() => {
					if (reapingIdle) return
					reapingIdle = true
					void app.runtimes
						.reapIdleRuntimes()
						.catch((err) => {
							console.error('[kiwy] idle runtime sweep failed:', err)
						})
						.finally(() => {
							reapingIdle = false
						})
				}, idleCheckIntervalMs)
			: null
	idleTimer?.unref()

	return {
		app,
		server,
		baseUrl,
		port: actualPort,
		stop: async () => {
			if (idleTimer) {
				clearInterval(idleTimer)
			}
			server.stop(true)
			await app.close()
		},
	}
}

function handleMockDiarizationBinaryFrame(
	ws: Bun.ServerWebSocket<DiarizationStreamContext>,
	ctx: DiarizationStreamContext,
	bytes: Uint8Array,
): void {
	if (bytes.byteLength < 10) return
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	let startSample = Number(view.getBigUint64(0, true))
	let sampleCount = Math.floor((bytes.byteLength - 8) / 2)
	if (sampleCount <= 0) return
	if (ctx.mockExpectedNextSample !== null && startSample < ctx.mockExpectedNextSample) {
		const overlap = ctx.mockExpectedNextSample - startSample
		if (overlap >= sampleCount) return
		startSample = ctx.mockExpectedNextSample
		sampleCount -= overlap
	}
	const endSample = startSample + sampleCount
	ctx.mockExpectedNextSample = endSample
	const localSpeaker = ctx.mockChunkIndex % 2
	const run = `e0:s${localSpeaker}`
	const voice = `${ctx.prefix}-${localSpeaker + 1}`
	ctx.mockChunkIndex += 1

	ws.send(
		JSON.stringify({
			type: 'batch',
			seq: ctx.mockChunkIndex,
			lo: startSample,
			hi: endSample,
			activity: [[startSample, endSample, run]],
			assignments: [[run, voice]],
		}),
	)
}

function handleMockDiarizationControlMessage(
	ws: Bun.ServerWebSocket<DiarizationStreamContext>,
	ctx: DiarizationStreamContext,
	raw: string,
): void {
	try {
		const msg = JSON.parse(raw) as { type?: string }
		if (msg.type === 'flush') {
			ws.send(JSON.stringify({ type: 'flushed' }))
		} else if (msg.type === 'reset') {
			ctx.mockChunkIndex = 0
			ctx.mockExpectedNextSample = null
			ws.send(JSON.stringify({ type: 'reset_ok' }))
		}
	} catch {
		// Ignore malformed control frames.
	}
}

function handleMockTurnDetectionBinaryFrame(
	ws: Bun.ServerWebSocket<DiarizationStreamContext>,
	ctx: DiarizationStreamContext,
	bytes: Uint8Array,
): void {
	const samples = Math.floor(bytes.byteLength / 2)
	const nTicks = Math.max(1, Math.floor(samples / 5120))
	for (let i = 0; i < nTicks; i += 1) {
		const k = ctx.mockChunkIndex
		ctx.mockChunkIndex += 1
		const isStart = k === 0
		const token = isStart ? 'taken' : 'speak'
		ws.send(
			JSON.stringify({
				type: 'tick',
				k,
				end_ms: (k + 1) * 320,
				raw: token,
				token,
				rule: null,
				p_eot: 0.01,
				p_speak: 0.97,
				ms: 12.0,
				events: isStart ? [{ type: 'turn_start', start_ms: 0, how: 'taken' }] : [],
			}),
		)
	}
}

function handleMockTurnDetectionControlMessage(
	ws: Bun.ServerWebSocket<DiarizationStreamContext>,
	ctx: DiarizationStreamContext,
	raw: string,
): void {
	try {
		const msg = JSON.parse(raw) as { type?: string }
		if (msg.type === 'reset') {
			ctx.mockChunkIndex = 0
			ws.send(JSON.stringify({ type: 'reset_ok' }))
		} else if (msg.type === 'ping') {
			ws.send(JSON.stringify({ type: 'pong' }))
		}
	} catch {
		// Ignore malformed control frames.
	}
}

function resolveCaller(req: Request): string {
	const explicit = req.headers.get('X-Kiwy-Caller')?.trim()
	if (explicit) return explicit.slice(0, 64)
	const ua = req.headers.get('User-Agent')?.trim()
	if (ua) return ua.split('/')[0]?.slice(0, 64) || 'unknown'
	return 'unknown'
}

function serveRangeBytes(req: Request, bytes: Uint8Array, contentType: string): Response {
	const rangeHeader = req.headers.get('Range')
	const total = bytes.byteLength
	if (rangeHeader) {
		const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim())
		if (match) {
			const start = match[1] ? Number(match[1]) : 0
			const end = match[2] ? Math.min(total - 1, Number(match[2])) : total - 1
			if (
				Number.isFinite(start) &&
				Number.isFinite(end) &&
				start >= 0 &&
				start <= end &&
				start < total
			) {
				const slice = bytes.subarray(start, end + 1)
				const copy = new Uint8Array(slice.byteLength)
				copy.set(slice)
				return new Response(copy, {
					status: 206,
					headers: {
						'Content-Type': contentType,
						'Accept-Ranges': 'bytes',
						'Content-Range': `bytes ${start}-${end}/${total}`,
						'Content-Length': String(copy.byteLength),
					},
				})
			}
		}
	}
	const copy = new Uint8Array(total)
	copy.set(bytes)
	return new Response(copy, {
		status: 200,
		headers: {
			'Content-Type': contentType,
			'Accept-Ranges': 'bytes',
			'Content-Length': String(total),
		},
	})
}

export function defaultTranscodeAudio(
	wavBytes: Uint8Array,
	format: 'wav' | 'mp3' | 'pcm',
	sampleRate: number,
	execFn: typeof execFileSync = execFileSync,
): Uint8Array {
	const args = [
		'-hide_banner',
		'-loglevel',
		'error',
		'-i',
		'pipe:0',
		'-ar',
		String(sampleRate),
		'-ac',
		'1',
	]
	if (format === 'mp3') {
		args.push('-f', 'mp3', 'pipe:1')
	} else if (format === 'pcm') {
		args.push('-f', 's16le', 'pipe:1')
	} else {
		args.push('-f', 'wav', 'pipe:1')
	}
	try {
		const out = execFn('ffmpeg', args, {
			input: Buffer.from(wavBytes),
			maxBuffer: 64 * 1024 * 1024,
		})
		return new Uint8Array(out)
	} catch (error) {
		const msg = error instanceof Error ? error.message : String(error)
		const code = (error as NodeJS.ErrnoException | null)?.code
		if (code === 'ENOENT' || msg.includes('Executable not found')) {
			if (format === 'pcm' || format === 'wav') {
				return transcodePcm16(wavBytes, format, sampleRate)
			}
			throw new Error('Audio transcoding to mp3 requires ffmpeg in PATH', { cause: error })
		}
		throw error
	}
}

function contentTypeForExt(ext: string): string {
	switch (ext.toLowerCase()) {
		case '.html':
			return 'text/html; charset=utf-8'
		case '.js':
			return 'application/javascript; charset=utf-8'
		case '.css':
			return 'text/css; charset=utf-8'
		case '.svg':
			return 'image/svg+xml'
		case '.png':
			return 'image/png'
		case '.ico':
			return 'image/x-icon'
		case '.json':
			return 'application/json; charset=utf-8'
		case '.woff2':
			return 'font/woff2'
		default:
			return 'application/octet-stream'
	}
}
