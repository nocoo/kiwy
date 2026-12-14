import { createHash } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import type { ModelCapabilities, RuntimeKind, RuntimeResidency } from '@kiwy/shared'
import { createSyntheticWav, parseWavBuffer } from './audio/wav.ts'
import type { KiwyDatabase, ModelRow, RuntimeRow, WeightAssetRow } from './db/database.ts'
import type { KiwyHomePaths } from './home.ts'

export interface CatalogModelSpec {
	assetId: string
	modelId: string
	displayName: string
	task: 'stt' | 'tts' | 'alignment' | 'diarization' | 'audio_decision'
	family: string
	vendor: string
	sourceRepo: string
	quantization: string
	license: string
	upstreamModelRef: string
	runtime: {
		id: string
		displayName: string
		driver:
			| 'mlx-whisper'
			| 'mlx-audio-stt'
			| 'mlx-audio-aligner'
			| 'mlx-audio-jev'
			| 'mlx-audio-diarizer'
			| 'fish-drama'
			| 'mlx-audio-tts'
		kind: RuntimeKind
		port: number
		residency: RuntimeResidency
		idleUnloadSec: number
		estResidentMb: number
		estPeakMb: number
		config: Record<string, unknown>
	}
	capabilities: ModelCapabilities
	defaults: Record<string, unknown>
	defaultAliases: string[]
}

export const BUILTIN_CATALOG: readonly CatalogModelSpec[] = [
	{
		assetId: 'mlx-whisper-large-v3-turbo',
		modelId: 'whisper-large-v3-turbo',
		displayName: 'Whisper Large v3 Turbo (MLX)',
		task: 'stt',
		family: 'Whisper',
		vendor: 'openai',
		sourceRepo: 'mlx-community/whisper-large-v3-turbo',
		quantization: 'fp16',
		license: 'MIT',
		upstreamModelRef: 'whisper-large-v3-turbo',
		runtime: {
			id: 'mlx-whisper',
			displayName: 'MLX Whisper Worker',
			driver: 'mlx-whisper',
			kind: 'stt',
			port: 18180,
			residency: 'pinned',
			idleUnloadSec: 0,
			estResidentMb: 1800,
			estPeakMb: 2400,
			config: {},
		},
		capabilities: {
			task: 'stt',
			batch: true,
			streaming: false,
			partials: false,
			wordTimestamps: true,
			diarization: false,
			hotwords: { supported: true, mechanism: 'initial_prompt', maxTokens: 224 },
			autoLanguage: true,
			languages: ['auto', 'zh', 'en', 'ja', 'ko', 'fr', 'de', 'es'],
		},
		defaults: { language: 'auto', responseFormat: 'verbose_json' },
		defaultAliases: ['stt/default'],
	},
	{
		assetId: 'mlx-whisper-small',
		modelId: 'whisper-small-mlx',
		displayName: 'Whisper Small (MLX)',
		task: 'stt',
		family: 'Whisper',
		vendor: 'openai',
		sourceRepo: 'mlx-community/whisper-small-mlx',
		quantization: 'fp16',
		license: 'MIT',
		upstreamModelRef: 'whisper-small-mlx',
		runtime: {
			id: 'mlx-whisper',
			displayName: 'MLX Whisper Worker',
			driver: 'mlx-whisper',
			kind: 'stt',
			port: 18180,
			residency: 'pinned',
			idleUnloadSec: 0,
			estResidentMb: 1800,
			estPeakMb: 2400,
			config: {},
		},
		capabilities: {
			task: 'stt',
			batch: true,
			streaming: false,
			partials: false,
			wordTimestamps: true,
			diarization: false,
			hotwords: { supported: true, mechanism: 'initial_prompt', maxTokens: 224 },
			autoLanguage: true,
			languages: ['auto', 'zh', 'en', 'ja'],
		},
		defaults: { language: 'auto', responseFormat: 'verbose_json' },
		defaultAliases: [],
	},
	{
		assetId: 'mlx-qwen3-asr-1.7b-bf16',
		modelId: 'qwen3-asr-1.7b',
		displayName: 'Qwen3-ASR 1.7B (bf16 MLX)',
		task: 'stt',
		family: 'Qwen3-ASR',
		vendor: 'qwen',
		sourceRepo: 'mlx-community/Qwen3-ASR-1.7B-bf16',
		quantization: 'bf16',
		license: 'Apache-2.0',
		upstreamModelRef: 'qwen3-asr-1.7b',
		runtime: {
			id: 'mlx-audio-qwen3',
			displayName: 'MLX-Audio Qwen3-ASR Worker',
			driver: 'mlx-audio-stt',
			kind: 'stt',
			port: 18181,
			residency: 'ondemand',
			idleUnloadSec: 600,
			estResidentMb: 4200,
			estPeakMb: 5200,
			config: { sttFamily: 'qwen3-asr' },
		},
		capabilities: {
			task: 'stt',
			batch: true,
			streaming: false,
			partials: false,
			wordTimestamps: false,
			diarization: false,
			hotwords: { supported: true, mechanism: 'system_prompt' },
			autoLanguage: true,
			languages: ['auto', 'zh', 'en', 'ja', 'ko'],
		},
		defaults: { language: 'auto', responseFormat: 'verbose_json' },
		defaultAliases: [],
	},
	{
		assetId: 'mlx-cohere-transcribe-2.0-bf16',
		modelId: 'cohere-transcribe-2.0',
		displayName: 'Cohere Transcribe 2.0 (bf16 MLX)',
		task: 'stt',
		family: 'Cohere Transcribe',
		vendor: 'cohere',
		sourceRepo: 'mlx-community/cohere-transcribe-2.0-bf16',
		quantization: 'bf16',
		license: 'Apache-2.0',
		upstreamModelRef: 'cohere-transcribe-2.0',
		runtime: {
			id: 'mlx-audio-cohere',
			displayName: 'MLX-Audio Cohere Transcribe Worker',
			driver: 'mlx-audio-stt',
			kind: 'stt',
			port: 18182,
			residency: 'ondemand',
			idleUnloadSec: 600,
			estResidentMb: 4600,
			estPeakMb: 5600,
			config: { sttFamily: 'cohere-transcribe' },
		},
		capabilities: {
			task: 'stt',
			batch: true,
			streaming: false,
			partials: false,
			wordTimestamps: true,
			diarization: false,
			hotwords: { supported: false },
			autoLanguage: true,
			languages: ['auto', 'zh', 'en', 'ja', 'ko', 'fr', 'de', 'es'],
		},
		defaults: { language: 'auto', responseFormat: 'verbose_json' },
		defaultAliases: [],
	},
	{
		assetId: 'mlx-cohere-transcribe-2.0-nano-bf16',
		modelId: 'cohere-transcribe-2.0-nano',
		displayName: 'Cohere Transcribe 2.0 Nano (bf16 MLX)',
		task: 'stt',
		family: 'Cohere Transcribe',
		vendor: 'cohere',
		sourceRepo: 'mlx-community/cohere-transcribe-2.0-nano-bf16',
		quantization: 'bf16',
		license: 'Apache-2.0',
		upstreamModelRef: 'cohere-transcribe-2.0-nano',
		runtime: {
			id: 'mlx-audio-cohere',
			displayName: 'MLX-Audio Cohere Transcribe Worker',
			driver: 'mlx-audio-stt',
			kind: 'stt',
			port: 18182,
			residency: 'ondemand',
			idleUnloadSec: 600,
			estResidentMb: 4600,
			estPeakMb: 5600,
			config: { sttFamily: 'cohere-transcribe' },
		},
		capabilities: {
			task: 'stt',
			batch: true,
			streaming: false,
			partials: false,
			wordTimestamps: true,
			diarization: false,
			hotwords: { supported: false },
			autoLanguage: true,
			languages: ['auto', 'zh', 'en', 'ja', 'ko'],
		},
		defaults: { language: 'auto', responseFormat: 'verbose_json' },
		defaultAliases: ['stt/fast'],
	},
	{
		assetId: 'mlx-fish-drama-3-8bit',
		modelId: 'fish-drama-3',
		displayName: 'Fish Audio Drama 3 (8-bit MLX)',
		task: 'tts',
		family: 'Fish Drama',
		vendor: 'fish',
		sourceRepo: 'mlx-community/fish-audio-drama-3-8bit',
		quantization: '8bit',
		license: 'Fish-Audio-Community',
		upstreamModelRef: 'fish-drama-3',
		runtime: {
			id: 'fish-drama',
			displayName: 'Fish Drama 3 Worker (Exclusive)',
			driver: 'fish-drama',
			kind: 'tts',
			port: 18183,
			residency: 'exclusive',
			idleUnloadSec: 300,
			estResidentMb: 40000,
			estPeakMb: 45000,
			config: { hfHubOffline: true },
		},
		capabilities: {
			task: 'tts',
			sync: true,
			streaming: false,
			asyncJob: true,
			voiceCloning: true,
			presetVoices: false,
			multiSpeaker: true,
			instruct: true,
			nativeSampleRate: 44100,
			maxSyncTokens: 160,
			supportedFormats: ['wav', 'mp3', 'pcm'],
		},
		defaults: { responseFormat: 'wav', speed: 1.0 },
		defaultAliases: ['tts/default'],
	},
	{
		assetId: 'mlx-qwen3-forced-aligner-0.6b-bf16',
		modelId: 'qwen3-forced-aligner-0.6b',
		displayName: 'Qwen3-ForcedAligner 0.6B (bf16 MLX)',
		task: 'alignment',
		family: 'Qwen3-ForcedAligner',
		vendor: 'qwen',
		sourceRepo: 'mlx-community/Qwen3-ForcedAligner-0.6B-bf16',
		quantization: 'bf16',
		license: 'Apache-2.0',
		upstreamModelRef: 'qwen3-forced-aligner-0.6b',
		runtime: {
			id: 'mlx-audio-aligner',
			displayName: 'MLX-Audio Forced Aligner Worker',
			driver: 'mlx-audio-aligner',
			kind: 'alignment',
			port: 18184,
			residency: 'ondemand',
			idleUnloadSec: 600,
			estResidentMb: 1500,
			estPeakMb: 2400,
			config: { alignerFamily: 'qwen3-forced-aligner' },
		},
		capabilities: {
			task: 'alignment',
			resolutionMs: 80,
			maxDurationSec: 300,
			supportsPretokenizedUnits: true,
			languages: ['zh', 'en', 'yue', 'ja', 'ko', 'fr', 'de', 'es', 'pt', 'ru', 'it'],
		},
		defaults: {},
		defaultAliases: ['alignment/default'],
	},
	{
		assetId: 'mlx-qwen-audio-3.1-jev-4bit',
		modelId: 'qwen-audio-3.1-jev-4bit',
		displayName: 'Qwen-Audio-3.1-Jev (4-bit MLX)',
		task: 'audio_decision',
		family: 'Qwen-Audio-Jev',
		vendor: 'qwen',
		sourceRepo: 'vanch007/Qwen-Audio-3.1-Jev-MLX-4bit',
		quantization: '4bit',
		license: 'Apache-2.0',
		upstreamModelRef: 'qwen-audio-3.1-jev-4bit',
		runtime: {
			id: 'mlx-audio-jev',
			displayName: 'MLX-Audio Jev Worker (On Demand)',
			driver: 'mlx-audio-jev',
			kind: 'audio_decision',
			port: 18185,
			residency: 'ondemand',
			idleUnloadSec: 600,
			estResidentMb: 20500,
			estPeakMb: 23000,
			config: {},
		},
		capabilities: {
			task: 'audio_decision',
			tasks: ['choice', 'noul', 'score'],
			maxDurationSec: 30,
			supportsBatchQueries: true,
			languages: ['en', 'zh', 'yue', 'ja', 'es'],
		},
		defaults: {},
		defaultAliases: ['audio-decision/default'],
	},
	{
		assetId: 'mlx-nemotron-3-diarization-8bit',
		modelId: 'nemotron-3-diarization-8bit',
		displayName: 'Nemotron-3 Diarization (8-bit MLX)',
		task: 'diarization',
		family: 'Nemotron Diarization',
		vendor: 'nvidia',
		sourceRepo: 'mlx-community/Nemotron-3-Diarization-8bit',
		quantization: '8bit',
		license: 'NVIDIA-Open-Model',
		upstreamModelRef: 'nemotron-3-diarization-8bit',
		runtime: {
			id: 'mlx-audio-diarizer',
			displayName: 'MLX-Audio Nemotron Diarization Worker',
			driver: 'mlx-audio-diarizer',
			kind: 'diarization',
			port: 18186,
			residency: 'ondemand',
			idleUnloadSec: 600,
			estResidentMb: 150,
			estPeakMb: 320,
			config: { preset: 'very_low' },
		},
		capabilities: {
			task: 'diarization',
			batch: true,
			streaming: true,
			maxSpeakers: 8,
			supportsOverlap: true,
			supportsEmbeddings: true,
			frameStepMs: 480,
		},
		defaults: {},
		defaultAliases: ['diarization/default'],
	},
]

export function findCatalogSpecByAssetId(assetId: string): CatalogModelSpec | undefined {
	return BUILTIN_CATALOG.find((item) => item.assetId === assetId)
}

export function seedMockCatalog(paths: KiwyHomePaths, db: KiwyDatabase): void {
	const now = new Date().toISOString()

	const assets: Array<{
		id: string
		displayName: string
		sourceRepo: string
		quantization: string
		license: string
		payload: string
	}> = [
		{
			id: 'mock-whisper-turbo',
			displayName: 'Whisper Large v3 Turbo (Mock)',
			sourceRepo: 'mlx-community/whisper-large-v3-turbo',
			quantization: 'fp16',
			license: 'MIT',
			payload: 'mock-weight-whisper-v1',
		},
		{
			id: 'mock-cohere-transcribe',
			displayName: 'Cohere Transcribe 2.0 (Mock)',
			sourceRepo: 'mlx-community/cohere-transcribe-2.0-bf16',
			quantization: 'bf16',
			license: 'Apache-2.0',
			payload: 'mock-weight-cohere-v1',
		},
		{
			id: 'mock-fish-drama-3',
			displayName: 'Fish Audio Drama 3 (Mock)',
			sourceRepo: 'mlx-community/fish-audio-drama-3-8bit',
			quantization: '8bit',
			license: 'Fish-Audio-Community',
			payload: 'mock-weight-fish-drama-v1-padded-payload'.repeat(64),
		},
		{
			id: 'mock-qwen3-forced-aligner',
			displayName: 'Qwen3-ForcedAligner 0.6B (Mock)',
			sourceRepo: 'mlx-community/Qwen3-ForcedAligner-0.6B-bf16',
			quantization: 'bf16',
			license: 'Apache-2.0',
			payload: 'mock-weight-qwen3-forced-aligner-v1'.repeat(16),
		},
		{
			id: 'mock-qwen-audio-jev',
			displayName: 'Qwen-Audio-3.1-Jev (Mock)',
			sourceRepo: 'vanch007/Qwen-Audio-3.1-Jev-MLX-4bit',
			quantization: '4bit',
			license: 'Apache-2.0',
			payload: 'mock-weight-qwen-audio-jev-v1'.repeat(32),
		},
		{
			id: 'mock-nemotron-diarization',
			displayName: 'Nemotron-3 Diarization (Mock)',
			sourceRepo: 'mlx-community/Nemotron-3-Diarization-8bit',
			quantization: '8bit',
			license: 'NVIDIA-Open-Model',
			payload: 'mock-weight-nemotron-diar-v1'.repeat(8),
		},
	]

	for (const item of assets) {
		const rel = join('snapshots', item.id, 'v1')
		const dir = join(paths.weightsDir, rel)
		mkdirSync(dir, { recursive: true })
		const weightFile = join(dir, 'model.safetensors')
		writeFileSync(weightFile, item.payload)
		const fileBytes = Buffer.byteLength(item.payload)
		const sha = createHash('sha256')
			.update(
				`model.safetensors:${fileBytes}:${createHash('sha256').update(item.payload).digest('hex')}\n`,
			)
			.digest('hex')

		const assetRow: WeightAssetRow = {
			id: item.id,
			displayName: item.displayName,
			sourceKind: 'huggingface',
			sourceRepo: item.sourceRepo,
			activeRevision: 'v1',
			latestRemoteRevision: null,
			quantization: item.quantization,
			license: item.license,
			storageRelPath: rel,
			sizeBytes: fileBytes,
			fileCount: 1,
			manifestSha256: sha,
			status: 'installed',
			installedAt: now,
			verifiedAt: now,
			updatedAt: now,
		}
		db.upsertWeightAsset(assetRow)
	}

	const runtimes: RuntimeRow[] = [
		{
			id: 'mock-stt-rt',
			displayName: 'Mock MLX STT Runtime',
			driver: 'mock',
			kind: 'stt',
			venvRelPath: 'mock-stt-rt',
			host: '127.0.0.1',
			port: 18190,
			residency: 'pinned',
			idleUnloadSec: 0,
			estResidentMb: 512,
			estPeakMb: 1024,
			config: {},
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
		{
			id: 'mock-tts-rt',
			displayName: 'Mock Fish Drama TTS Runtime',
			driver: 'mock',
			kind: 'tts',
			venvRelPath: 'mock-tts-rt',
			host: '127.0.0.1',
			port: 18191,
			residency: 'exclusive',
			idleUnloadSec: 300,
			estResidentMb: 2048,
			estPeakMb: 4096,
			config: {},
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
		{
			id: 'mock-align-rt',
			displayName: 'Mock MLX Forced Aligner Runtime',
			driver: 'mock',
			kind: 'alignment',
			venvRelPath: 'mock-align-rt',
			host: '127.0.0.1',
			port: 18192,
			residency: 'ondemand',
			idleUnloadSec: 600,
			estResidentMb: 512,
			estPeakMb: 1024,
			config: {},
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
		{
			id: 'mock-jev-rt',
			displayName: 'Mock MLX Audio-Jev Runtime',
			driver: 'mock',
			kind: 'audio_decision',
			venvRelPath: 'mock-jev-rt',
			host: '127.0.0.1',
			port: 18193,
			residency: 'ondemand',
			idleUnloadSec: 600,
			estResidentMb: 1024,
			estPeakMb: 2048,
			config: {},
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
		{
			id: 'mock-diar-rt',
			displayName: 'Mock MLX Diarization Runtime',
			driver: 'mock',
			kind: 'diarization',
			venvRelPath: 'mock-diar-rt',
			host: '127.0.0.1',
			port: 18194,
			residency: 'ondemand',
			idleUnloadSec: 600,
			estResidentMb: 150,
			estPeakMb: 320,
			config: {},
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
	]
	for (const rt of runtimes) {
		db.upsertRuntime(rt)
	}

	const models: ModelRow[] = [
		{
			id: 'whisper-large-v3-turbo',
			displayName: 'Whisper Large v3 Turbo',
			task: 'stt',
			family: 'Whisper',
			vendor: 'openai',
			runtimeId: 'mock-stt-rt',
			weightAssetId: 'mock-whisper-turbo',
			upstreamModelRef: 'whisper-large-v3-turbo',
			capabilities: {
				task: 'stt',
				batch: true,
				streaming: false,
				partials: false,
				wordTimestamps: true,
				diarization: false,
				hotwords: { supported: true, mechanism: 'initial_prompt', maxTokens: 224 },
				autoLanguage: true,
				languages: ['auto', 'zh', 'en', 'ja'],
			},
			defaults: { language: 'auto', responseFormat: 'verbose_json' },
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
		{
			id: 'cohere-transcribe-2.0',
			displayName: 'Cohere Transcribe 2.0',
			task: 'stt',
			family: 'Cohere Transcribe',
			vendor: 'cohere',
			runtimeId: 'mock-stt-rt',
			weightAssetId: 'mock-cohere-transcribe',
			upstreamModelRef: 'cohere-transcribe-2.0',
			capabilities: {
				task: 'stt',
				batch: true,
				streaming: false,
				partials: false,
				wordTimestamps: true,
				diarization: false,
				hotwords: { supported: false },
				autoLanguage: true,
				languages: ['auto', 'zh', 'en'],
			},
			defaults: { language: 'auto', responseFormat: 'verbose_json' },
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
		{
			id: 'fish-drama-3',
			displayName: 'Fish Audio Drama 3',
			task: 'tts',
			family: 'Fish Drama',
			vendor: 'fish',
			runtimeId: 'mock-tts-rt',
			weightAssetId: 'mock-fish-drama-3',
			upstreamModelRef: 'fish-drama-3',
			capabilities: {
				task: 'tts',
				sync: true,
				streaming: false,
				asyncJob: true,
				voiceCloning: true,
				presetVoices: false,
				multiSpeaker: true,
				instruct: true,
				nativeSampleRate: 44100,
				maxSyncTokens: 160,
				supportedFormats: ['wav', 'mp3', 'pcm'],
			},
			defaults: { responseFormat: 'wav', speed: 1.0 },
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
		{
			id: 'qwen3-forced-aligner-0.6b',
			displayName: 'Qwen3-ForcedAligner 0.6B (bf16 MLX)',
			task: 'alignment',
			family: 'Qwen3-ForcedAligner',
			vendor: 'qwen',
			runtimeId: 'mock-align-rt',
			weightAssetId: 'mock-qwen3-forced-aligner',
			upstreamModelRef: 'qwen3-forced-aligner-0.6b',
			capabilities: {
				task: 'alignment',
				resolutionMs: 80,
				maxDurationSec: 300,
				supportsPretokenizedUnits: true,
				languages: ['zh', 'en', 'yue', 'ja', 'ko', 'fr', 'de', 'es', 'pt', 'ru', 'it'],
			},
			defaults: {},
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
		{
			id: 'qwen-audio-3.1-jev-4bit',
			displayName: 'Qwen-Audio-3.1-Jev (4-bit MLX)',
			task: 'audio_decision',
			family: 'Qwen-Audio-Jev',
			vendor: 'qwen',
			runtimeId: 'mock-jev-rt',
			weightAssetId: 'mock-qwen-audio-jev',
			upstreamModelRef: 'qwen-audio-3.1-jev-4bit',
			capabilities: {
				task: 'audio_decision',
				tasks: ['choice', 'noul', 'score'],
				maxDurationSec: 30,
				supportsBatchQueries: true,
				languages: ['en', 'zh', 'yue', 'ja', 'es'],
			},
			defaults: {},
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
		{
			id: 'nemotron-3-diarization-8bit',
			displayName: 'Nemotron-3 Diarization (8-bit MLX)',
			task: 'diarization',
			family: 'Nemotron Diarization',
			vendor: 'nvidia',
			runtimeId: 'mock-diar-rt',
			weightAssetId: 'mock-nemotron-diarization',
			upstreamModelRef: 'nemotron-3-diarization-8bit',
			capabilities: {
				task: 'diarization',
				batch: true,
				streaming: true,
				maxSpeakers: 8,
				supportsOverlap: true,
				supportsEmbeddings: true,
				frameStepMs: 480,
			},
			defaults: {},
			enabled: true,
			createdAt: now,
			updatedAt: now,
		},
	]
	for (const model of models) {
		db.upsertModel(model)
	}

	db.setAlias('stt/default', 'whisper-large-v3-turbo', 'Default local STT model')
	db.setAlias('stt/fast', 'cohere-transcribe-2.0', 'Fast local multilingual STT')
	db.setAlias('tts/default', 'fish-drama-3', 'Default local expressive TTS')
	db.setAlias('alignment/default', 'qwen3-forced-aligner-0.6b', 'Default local forced aligner')
	db.setAlias(
		'audio-decision/default',
		'qwen-audio-3.1-jev-4bit',
		'Default local audio decision model',
	)
	db.setAlias(
		'diarization/default',
		'nemotron-3-diarization-8bit',
		'Default local streaming & batch speaker diarizer',
	)

	const wavBytes = createSyntheticWav({
		durationMs: 1200,
		sampleRate: 24000,
		channels: 1,
		freqHz: 261,
	})
	const wavInfo = parseWavBuffer(wavBytes)
	const voiceRelPath = 'lizheng.wav'
	writeFileSync(join(paths.voicesDir, voiceRelPath), wavBytes)
	const audioSha256 = createHash('sha256').update(wavBytes).digest('hex')
	db.upsertVoiceProfile({
		id: 'lizheng',
		displayName: 'Lizheng (Podcast Host)',
		language: 'zh',
		gender: 'male',
		audioRelPath: voiceRelPath,
		audioSha256,
		sampleRate: wavInfo.sampleRate,
		channels: wavInfo.channels,
		durationMs: wavInfo.durationMs,
		sizeBytes: wavBytes.byteLength,
		referenceText: '欢迎收听本期本地语音合成测试节目。',
		transcriptVerified: true,
		consentNote: 'Local owner reference voice',
		compatibleFamilies: ['Fish Drama'],
		createdAt: now,
		updatedAt: now,
	})
}
