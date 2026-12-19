import { describe, expect, test } from 'bun:test'

import type {
	PublicJobRecord,
	PublicModel,
	PublicRuntime,
	SystemResources,
	UsageEvent,
} from '@kiwy/shared'

import {
	buildUsageTimeSeries,
	computeJobProgressPercent,
	filterUsageEvents,
	jobStatusTone,
} from '../../src/viewmodels/activity.state.ts'
import {
	buildUpgradeAgentPrompt,
	defaultSortDirection,
	filterAndSortModels,
	hasWeightUpdate,
	runtimeStatusTone,
	summarizeCapabilities,
	toggleModelSort,
	weightStatusTone,
} from '../../src/viewmodels/models.state.ts'
import {
	getRouteMeta,
	KIWY_ROUTES,
	parseRoute,
	routeToPath,
} from '../../src/viewmodels/navigation.state.ts'
import { buildOverviewViewModel } from '../../src/viewmodels/overview.state.ts'
import {
	createBrowserTestWav,
	estimateClientTokenCount,
	evaluateSyncTtsGuard,
} from '../../src/viewmodels/playground.state.ts'

const sampleStt: PublicModel = {
	id: 'whisper-large-v3-turbo',
	displayName: 'Whisper Large v3 Turbo',
	task: 'stt',
	family: 'Whisper',
	vendor: 'openai',
	runtimeId: 'mlx-whisper',
	weightAssetId: 'w-whisper',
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
		languages: ['auto', 'zh', 'en'],
	},
	defaults: {},
	enabled: true,
	aliases: ['stt/default'],
	runtimeStatus: 'ready',
	sizeBytes: 1_500_000_000,
	license: 'MIT',
	quantization: 'fp16',
	activeRevision: 'rev1',
	latestRemoteRevision: null,
	usage: {
		modelId: 'whisper-large-v3-turbo',
		totalCalls: 25,
		okCalls: 25,
		errorCalls: 0,
		totalAudioDurationMs: 60000,
		avgDecodeMs: 120,
		avgRtfx: 18.5,
		lastUsedAt: '2026-12-12T10:00:00.000Z',
		callsLast30Days: 20,
	},
}

const sampleTts: PublicModel = {
	id: 'fish-drama-3',
	displayName: 'Fish Audio Drama 3',
	task: 'tts',
	family: 'Fish Drama',
	vendor: 'fish',
	runtimeId: 'fish-drama',
	weightAssetId: 'w-fish',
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
	defaults: {},
	enabled: true,
	aliases: ['tts/default'],
	runtimeStatus: 'stopped',
	sizeBytes: 42_000_000_000,
	license: 'Fish-Audio-Community',
	quantization: '8bit',
	activeRevision: 'fedc7cc9',
	latestRemoteRevision: null,
	usage: {
		modelId: 'fish-drama-3',
		totalCalls: 0,
		okCalls: 0,
		errorCalls: 0,
		totalAudioDurationMs: 0,
		avgDecodeMs: null,
		avgRtfx: null,
		lastUsedAt: null,
		callsLast30Days: 0,
	},
}

const sampleAlignment: PublicModel = {
	id: 'qwen3-forced-aligner-0.6b',
	displayName: 'Qwen3-ForcedAligner 0.6B (bf16 MLX)',
	task: 'alignment',
	family: 'Qwen3-ForcedAligner',
	vendor: 'qwen',
	runtimeId: 'mlx-audio-aligner',
	weightAssetId: 'w-aligner',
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
	aliases: ['alignment/default'],
	runtimeStatus: 'stopped',
	sizeBytes: 1_200_000_000,
	license: 'Apache-2.0',
	quantization: 'bf16',
	activeRevision: 'rev1',
	latestRemoteRevision: null,
	usage: {
		modelId: 'qwen3-forced-aligner-0.6b',
		totalCalls: 0,
		okCalls: 0,
		errorCalls: 0,
		totalAudioDurationMs: 0,
		avgDecodeMs: null,
		avgRtfx: null,
		lastUsedAt: null,
		callsLast30Days: 0,
	},
}

describe('Web MVVM zero-DOM ViewModels', () => {
	test('resolves routes and metadata cleanly', () => {
		expect(KIWY_ROUTES.length).toBe(7)
		expect(parseRoute('/')).toBe('overview')
		expect(parseRoute('/models/')).toBe('models')
		expect(parseRoute('/jobs')).toBe('jobs')
		expect(parseRoute('/usage')).toBe('usage')
		expect(parseRoute('/resources')).toBe('resources')
		expect(parseRoute('/unknown')).toBe('overview')
		expect(routeToPath('voices')).toBe('/voices')
		expect(routeToPath('jobs')).toBe('/jobs')
		expect(routeToPath('usage')).toBe('/usage')
		expect(routeToPath('resources')).toBe('/resources')
		expect(getRouteMeta('playground').title).toContain('Playground')
	})

	test('builds overview storage, memory, and cold-model KPIs', () => {
		const resources: SystemResources = {
			totalMemBytes: 128 * 1024 ** 3,
			availableMemBytes: 80 * 1024 ** 3,
			swapUsedBytes: 1024 ** 3,
			workersVramBytes: 2 * 1024 ** 3,
			disk: {
				weightsBytes: 50 * 1024 ** 3,
				runtimesBytes: 4 * 1024 ** 3,
				voicesBytes: 7 * 1024 ** 2,
				jobsBytes: 512 * 1024 ** 2,
				reclaimableBytes: 2 * 1024 ** 3,
				totalBytes: 56.5 * 1024 ** 3,
				orphanBlobsCount: 3,
				stagingCount: 1,
			},
		}
		const runtimes: PublicRuntime[] = [
			{
				id: 'mlx-whisper',
				displayName: 'Whisper',
				driver: 'mlx-whisper',
				kind: 'stt',
				host: '127.0.0.1',
				port: 18180,
				residency: 'pinned',
				idleUnloadSec: 0,
				estResidentMb: 1800,
				estPeakMb: 2400,
				enabled: true,
				status: 'ready',
				pid: 100,
				vramMb: 1800,
				lastUsedAt: null,
				loadedModels: ['whisper-large-v3-turbo'],
				lastError: null,
			},
		]
		const secondCold: PublicModel = {
			...sampleTts,
			id: 'cohere-nano',
			displayName: 'Cohere Nano',
			sizeBytes: 900_000_000,
		}
		const vm = buildOverviewViewModel(
			resources,
			[sampleStt, secondCold, sampleTts],
			runtimes,
			{
				totalCalls: 25,
				callsLast30Days: 20,
				totalAudioDurationMs: 60000,
				byModel: [sampleStt.usage],
				byCaller: [{ caller: 'speedo', calls: 25, lastUsedAt: '2026-12-12T10:00:00.000Z' }],
			},
			Date.parse('2026-12-13T12:00:00.000Z'),
		)
		expect(vm.installedModelsCount).toBe(3)
		expect(vm.activeRuntimesCount).toBe(1)
		expect(vm.swapWarning).toBe(true)
		expect(vm.diskSlices.length).toBe(5)
		expect(vm.coldModels.map((m) => m.id)).toEqual(['fish-drama-3', 'cohere-nano'])

		const emptyVm = buildOverviewViewModel(null, [], [], null)
		expect(emptyVm.memoryUsedPercent).toBe(0)
	})

	test('filters/sorts models, summarizes capabilities, and maps tones', () => {
		const nowMs = Date.parse('2026-12-13T12:00:00.000Z')
		const smallStt: PublicModel = {
			...sampleStt,
			id: 'whisper-small-mlx',
			displayName: 'Whisper Small',
			sizeBytes: 459_000_000,
		}
		expect(
			filterAndSortModels(
				[sampleTts, smallStt, sampleStt],
				{ task: 'all', query: '', coldOnly: false, sortBy: 'type', sortDir: 'asc' },
				nowMs,
			).map((m) => m.id),
		).toEqual(['whisper-large-v3-turbo', 'whisper-small-mlx', 'fish-drama-3'])

		expect(
			filterAndSortModels(
				[sampleStt, sampleTts],
				{ task: 'all', query: '', coldOnly: false, sortBy: 'type', sortDir: 'desc' },
				nowMs,
			).map((m) => m.id),
		).toEqual(['fish-drama-3', 'whisper-large-v3-turbo'])

		expect(defaultSortDirection('type')).toBe('asc')
		expect(defaultSortDirection('size')).toBe('desc')
		expect(toggleModelSort({ sortBy: 'type', sortDir: 'asc' }, 'type')).toEqual({
			sortBy: 'type',
			sortDir: 'desc',
		})
		expect(toggleModelSort({ sortBy: 'type', sortDir: 'desc' }, 'type')).toEqual({
			sortBy: 'type',
			sortDir: 'asc',
		})
		expect(toggleModelSort({ sortBy: 'type', sortDir: 'asc' }, 'size')).toEqual({
			sortBy: 'size',
			sortDir: 'desc',
		})

		expect(
			filterAndSortModels(
				[sampleStt, sampleTts],
				{ task: 'all', query: '', coldOnly: false, sortBy: 'size', sortDir: 'desc' },
				nowMs,
			).map((m) => m.id),
		).toEqual(['fish-drama-3', 'whisper-large-v3-turbo'])

		expect(
			filterAndSortModels(
				[sampleStt, sampleTts],
				{ task: 'all', query: '', coldOnly: false, sortBy: 'calls', sortDir: 'desc' },
				nowMs,
			).map((m) => m.id),
		).toEqual(['whisper-large-v3-turbo', 'fish-drama-3'])

		expect(
			filterAndSortModels(
				[sampleStt, sampleTts],
				{ task: 'tts', query: 'drama', coldOnly: true, sortBy: 'name', sortDir: 'asc' },
				nowMs,
			).map((m) => m.id),
		).toEqual(['fish-drama-3'])

		expect(
			filterAndSortModels(
				[sampleStt, sampleTts, sampleAlignment],
				{ task: 'alignment', query: 'aligner', coldOnly: false, sortBy: 'name', sortDir: 'asc' },
				nowMs,
			).map((m) => m.id),
		).toEqual(['qwen3-forced-aligner-0.6b'])

		expect(summarizeCapabilities(sampleAlignment)).toEqual([
			{ label: '80 ms Grid', tone: 'neutral' },
			{ label: 'Max 300s', tone: 'neutral' },
			{ label: 'Pretokenized Units', tone: 'success' },
			{ label: '11 Languages', tone: 'info' },
		])
		expect(
			summarizeCapabilities({
				...sampleAlignment,
				capabilities: {
					task: 'alignment',
					resolutionMs: 80,
					maxDurationSec: 300,
					supportsPretokenizedUnits: false,
					languages: ['en'],
				},
			}),
		).toContainEqual({ label: 'Text Only', tone: 'neutral' })

		expect(summarizeCapabilities(sampleStt)).toEqual([
			{ label: 'Batch Only', tone: 'neutral' },
			{ label: 'Word Timestamps', tone: 'success' },
			{ label: 'Hotwords', tone: 'success' },
		])
		expect(
			summarizeCapabilities({
				...sampleStt,
				capabilities: {
					task: 'stt',
					batch: true,
					streaming: true,
					partials: true,
					wordTimestamps: true,
					diarization: false,
					hotwords: { supported: false },
					autoLanguage: true,
					languages: ['auto'],
				},
			}),
		).toEqual([
			{ label: 'Streaming', tone: 'success' },
			{ label: 'Word Timestamps', tone: 'success' },
			{ label: 'No Hotwords', tone: 'danger' },
		])
		expect(summarizeCapabilities(sampleTts)).toContainEqual({
			label: '44.1 kHz Native',
			tone: 'neutral',
		})
		expect(summarizeCapabilities(sampleTts)).toContainEqual({
			label: 'Sync ≤ 160 Tok',
			tone: 'warning',
		})
		expect(
			summarizeCapabilities({
				...sampleAlignment,
				id: 'qwen-audio-3.1-jev-4bit',
				task: 'audio_decision',
				capabilities: {
					task: 'audio_decision',
					tasks: ['choice', 'noul', 'score'],
					maxDurationSec: 30,
					supportsBatchQueries: true,
					languages: ['zh', 'en'],
				},
			}),
		).toEqual([
			{ label: 'choice/noul/score', tone: 'info' },
			{ label: 'Max 30s', tone: 'neutral' },
			{ label: 'Batch Queries', tone: 'success' },
		])
		expect(
			summarizeCapabilities({
				...sampleAlignment,
				id: 'realtime1-mini-thinker-4bit',
				task: 'audio_chat',
				capabilities: {
					task: 'audio_chat',
					streaming: true,
					thinking: true,
					toolCalling: true,
					multiTurnAudio: true,
					maxAudioDurationSec: 180,
					languages: ['en', 'zh'],
				},
			}),
		).toEqual([
			{ label: 'Streaming', tone: 'success' },
			{ label: 'Thinking', tone: 'info' },
			{ label: 'Tool Calling', tone: 'success' },
			{ label: 'Max 180s', tone: 'neutral' },
		])
		expect(
			summarizeCapabilities({
				...sampleAlignment,
				id: 'realtime1-mini-thinker-sync',
				task: 'audio_chat',
				capabilities: {
					task: 'audio_chat',
					streaming: false,
					thinking: false,
					toolCalling: false,
					multiTurnAudio: false,
					maxAudioDurationSec: 60,
					languages: ['en'],
				},
			}),
		).toEqual([
			{ label: 'Sync Only', tone: 'neutral' },
			{ label: 'Max 60s', tone: 'neutral' },
		])
		expect(
			summarizeCapabilities({
				...sampleAlignment,
				id: 'realtime1-mini-atd-8bit',
				task: 'turn_detection',
				capabilities: {
					task: 'turn_detection',
					batch: true,
					streaming: true,
					chunkMs: 320,
					maxContextChunks: 2000,
					prerollChunks: 4,
					languages: ['en', 'zh'],
				},
			}),
		).toEqual([
			{ label: 'Streaming', tone: 'success' },
			{ label: '320 ms Tick', tone: 'info' },
			{ label: 'Preroll 4', tone: 'neutral' },
		])
		expect(
			summarizeCapabilities({
				...sampleAlignment,
				id: 'realtime1-mini-atd-batch',
				task: 'turn_detection',
				capabilities: {
					task: 'turn_detection',
					batch: true,
					streaming: false,
					chunkMs: 320,
					maxContextChunks: 2000,
					prerollChunks: 0,
					languages: ['en'],
				},
			}),
		).toEqual([
			{ label: 'Batch Only', tone: 'neutral' },
			{ label: '320 ms Tick', tone: 'info' },
			{ label: 'Preroll 0', tone: 'neutral' },
		])
		expect(
			summarizeCapabilities({
				...sampleAlignment,
				id: 'nemotron-3-diarization-8bit',
				task: 'diarization',
				capabilities: {
					task: 'diarization',
					batch: true,
					streaming: true,
					maxSpeakers: 8,
					supportsOverlap: true,
					supportsEmbeddings: true,
					frameStepMs: 80,
				},
			}),
		).toEqual([
			{ label: 'Streaming', tone: 'success' },
			{ label: 'Up to 8 Speakers', tone: 'info' },
			{ label: 'Overlap', tone: 'neutral' },
		])
		expect(
			summarizeCapabilities({
				...sampleAlignment,
				id: 'batch-diarizer',
				task: 'diarization',
				capabilities: {
					task: 'diarization',
					batch: true,
					streaming: false,
					maxSpeakers: 4,
					supportsOverlap: false,
					supportsEmbeddings: false,
					frameStepMs: 80,
				},
			}),
		).toContainEqual({ label: 'Batch Only', tone: 'neutral' })
		expect(runtimeStatusTone('ready')).toBe('success')
		expect(runtimeStatusTone('busy')).toBe('warning')
		expect(runtimeStatusTone('starting')).toBe('warning')
		expect(runtimeStatusTone('error')).toBe('danger')
		expect(runtimeStatusTone('stopped')).toBe('danger')
		expect(weightStatusTone('installed')).toBe('success')
		expect(weightStatusTone('upgrading')).toBe('warning')
		expect(weightStatusTone('corrupted')).toBe('danger')

		expect(hasWeightUpdate(sampleStt)).toBe(false)
		expect(hasWeightUpdate({ ...sampleStt, latestRemoteRevision: 'rev1' })).toBe(false)
		expect(
			hasWeightUpdate({
				...sampleStt,
				activeRevision: 'e1f6c266',
				latestRemoteRevision: 'e1f6c26699887766554433221100',
			}),
		).toBe(false)
		const updatable: PublicModel = {
			...sampleStt,
			sourceRepo: 'mlx-community/whisper-large-v3-turbo',
			latestRemoteRevision: 'abc12345def67890',
		}
		expect(hasWeightUpdate(updatable)).toBe(true)
		const prompt = buildUpgradeAgentPrompt(updatable)
		expect(prompt).toContain('mlx-community/whisper-large-v3-turbo')
		expect(prompt).toContain('abc12345def67890')
		expect(prompt).toContain('/api/weights/w-whisper/upgrade')
		expect(prompt).toContain('bun run kiwy -- smoke whisper-large-v3-turbo')
	})

	test('filters usage events, computes job progress, and validates playground helpers', () => {
		const events: UsageEvent[] = [
			{
				id: '1',
				requestId: 'r1',
				task: 'stt',
				modelId: 'whisper-large-v3-turbo',
				aliasUsed: 'stt/default',
				runtimeId: 'mlx-whisper',
				caller: 'speedo',
				voiceId: null,
				status: 'ok',
				httpStatus: 200,
				audioDurationMs: 2000,
				inputChars: null,
				outputChars: 20,
				outputBytes: null,
				queueMs: 2,
				decodeMs: 50,
				totalMs: 60,
				rtfx: 40,
				warnings: [],
				errorMessage: null,
				createdAt: '2026-12-13T10:00:00Z',
			},
			{
				id: '2',
				requestId: 'r2',
				task: 'tts',
				modelId: 'fish-drama-3',
				aliasUsed: null,
				runtimeId: 'fish-drama',
				caller: 'playground',
				voiceId: 'lizheng',
				status: 'error',
				httpStatus: 500,
				audioDurationMs: null,
				inputChars: 10,
				outputChars: null,
				outputBytes: null,
				queueMs: 0,
				decodeMs: null,
				totalMs: 10,
				rtfx: null,
				warnings: [],
				errorMessage: 'err',
				createdAt: '2026-12-13T10:05:00Z',
			},
		]

		expect(
			filterUsageEvents(events, { modelId: 'all', caller: 'speed', status: 'ok' }).length,
		).toBe(1)
		expect(
			filterUsageEvents(events, { modelId: 'fish-drama-3', caller: '', status: 'all' }).length,
		).toBe(1)

		const baseJob: PublicJobRecord = {
			id: 'j1',
			kind: 'tts_longform',
			status: 'running',
			modelId: 'fish-drama-3',
			voiceId: 'lizheng',
			verifySttModelId: 'stt/default',
			preset: 'podcast-target-v2',
			sourceSha256: 'abc',
			totalSegments: 4,
			completedSegments: 2,
			outputDurationMs: null,
			summary: {},
			errorMessage: null,
			artifacts: [],
			createdAt: '',
			startedAt: null,
			finishedAt: null,
			updatedAt: '',
		}
		expect(computeJobProgressPercent(baseJob)).toBe(45)
		expect(computeJobProgressPercent({ ...baseJob, status: 'postprocessing' })).toBe(92)
		expect(computeJobProgressPercent({ ...baseJob, status: 'verifying' })).toBe(96)
		expect(computeJobProgressPercent({ ...baseJob, status: 'completed' })).toBe(100)
		expect(computeJobProgressPercent({ ...baseJob, totalSegments: 0 })).toBe(0)
		expect(jobStatusTone('completed')).toBe('success')
		expect(jobStatusTone('running')).toBe('warning')
		expect(jobStatusTone('queued')).toBe('warning')
		expect(jobStatusTone('failed')).toBe('danger')
		expect(jobStatusTone('cancelled')).toBe('neutral')

		expect(buildUsageTimeSeries([])).toEqual({ modelIds: [], points: [] })
		const minuteSeries = buildUsageTimeSeries(events)
		expect(minuteSeries.modelIds).toEqual(['fish-drama-3', 'whisper-large-v3-turbo'])
		expect(minuteSeries.points.length).toBe(2)
		const [ev0, ev1] = events
		if (ev0 && ev1) {
			const daySeries = buildUsageTimeSeries([
				{ ...ev0, createdAt: '2026-12-01T10:00:00Z' },
				{ ...ev1, createdAt: '2026-12-05T14:00:00Z' },
			])
			expect(daySeries.points.map((p) => p.time)).toEqual(['12-01', '12-05'])
			const hourSeries = buildUsageTimeSeries([
				{ ...ev0, createdAt: '2026-12-13T08:00:00Z' },
				{ ...ev1, createdAt: '2026-12-13T12:00:00Z' },
				{ ...ev0, createdAt: 'invalid-date' },
			])
			expect(hourSeries.points.length).toBe(2)
		}

		const wav = createBrowserTestWav(500, 16000)
		expect(wav.byteLength).toBe(44 + 16000)
		expect(estimateClientTokenCount('')).toBe(0)
		expect(estimateClientTokenCount('本地测试 hello world')).toBeGreaterThan(5)
		expect(evaluateSyncTtsGuard('测试'.repeat(100), 160).exceedsSyncLimit).toBe(true)
	})
})
