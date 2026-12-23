import { describe, expect, test } from 'bun:test'

import { createSyntheticWav } from '../../src/audio/wav.ts'
import { BUILTIN_CATALOG, findCatalogSpecByAssetId } from '../../src/catalog.ts'
import type { ModelRow, RuntimeRow } from '../../src/db/database.ts'
import {
	FishDramaDriver,
	MlxAudioAlignerDriver,
	MlxAudioDiarizerDriver,
	MlxAudioJevDriver,
	MlxAudioSttDriver,
	MlxAudioTtsDriver,
	MlxFishAtdDriver,
	MlxFishThinkerDriver,
	MlxWhisperDriver,
} from '../../src/drivers/http-drivers.ts'
import { DriverRegistry } from '../../src/drivers/registry.ts'
import {
	estimateTokenCount,
	evaluateSttWarnings,
	formatSrt,
	formatVtt,
	normalizeSttLanguage,
	parseAlignmentUnits,
	parseAudioDecisionQueries,
	parseChatMessages,
	WorkerHttpError,
} from '../../src/drivers/types.ts'
import { resolveKiwyHome } from '../../src/home.ts'
import {
	parseFootprintOutput,
	parseSysctlSwapUsedBytes,
	parseVmStatOutput,
	readHostMemorySnapshot,
} from '../../src/runtime/system-memory.ts'
import { findRepoRoot, getKiwyVersion } from '../../src/version.ts'

const sampleRuntime: RuntimeRow = {
	id: 'mlx-audio-cohere',
	displayName: 'Cohere',
	driver: 'mlx-audio-stt',
	kind: 'stt',
	venvRelPath: 'mlx-audio-cohere',
	host: '127.0.0.1',
	port: 18182,
	residency: 'ondemand',
	idleUnloadSec: 600,
	estResidentMb: 4600,
	estPeakMb: 5600,
	config: { sttFamily: 'cohere-transcribe' },
	enabled: true,
	createdAt: '2026-01-01T00:00:00Z',
	updatedAt: '2026-01-01T00:00:00Z',
}

const sampleSttModel: ModelRow = {
	id: 'cohere-transcribe-2.0',
	displayName: 'Cohere 2',
	task: 'stt',
	family: 'Cohere Transcribe',
	vendor: 'cohere',
	runtimeId: 'mlx-audio-cohere',
	weightAssetId: 'w1',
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
	defaults: {},
	enabled: true,
	createdAt: '2026-01-01T00:00:00Z',
	updatedAt: '2026-01-01T00:00:00Z',
}

describe('Drivers, capability helpers, and host memory parsers', () => {
	test('normalizes STT languages, warnings, tokens, and subtitle formats', () => {
		expect(normalizeSttLanguage(undefined)).toBeUndefined()
		expect(normalizeSttLanguage('auto')).toBeUndefined()
		expect(normalizeSttLanguage('zh-en')).toBeUndefined()
		expect(normalizeSttLanguage('zh-CN', true)).toBe('zh')
		expect(normalizeSttLanguage('en-US', false)).toBe('en-us')

		const warnings = evaluateSttWarnings(
			{
				task: 'stt',
				batch: true,
				streaming: false,
				partials: false,
				wordTimestamps: false,
				diarization: false,
				hotwords: { supported: false },
				autoLanguage: true,
				languages: ['zh'],
			},
			{ prompt: 'kiwy', wordTimestamps: true },
		)
		expect(warnings).toEqual(['prompt_ignored', 'word_timestamps_unsupported'])

		expect(estimateTokenCount('')).toBe(0)
		expect(estimateTokenCount('你好世界 hello world')).toBeGreaterThan(5)

		const srt = formatSrt({
			text: 'Hello Kiwy',
			language: 'en',
			durationSec: 1.5,
			words: [
				{ word: 'Hello', start: 0.1, end: 0.5 },
				{ word: 'Kiwy', start: 0.6, end: 1.2 },
			],
			decodeMs: 20,
			warnings: [],
		})
		expect(srt).toContain('00:00:00,100 --> 00:00:01,200')

		const vtt = formatVtt({
			text: 'Hello Kiwy',
			language: 'en',
			durationSec: 1.5,
			words: [],
			decodeMs: 20,
			warnings: [],
		})
		expect(vtt).toContain('WEBVTT')
		expect(vtt).toContain('00:00:00.000 --> 00:00:01.500')
	})

	test('builds isolated uv launch specs and executes HTTP driver calls', async () => {
		const paths = resolveKiwyHome('/tmp/kiwy-spec-test')
		const repoRoot = findRepoRoot()
		expect(getKiwyVersion()).toMatch(/^\d+\.\d+\.\d+/)

		const whisper = new MlxWhisperDriver(async (url, init) => {
			if (String(url).endsWith('/internal/unload')) {
				return new Response(null, { status: 204 })
			}
			expect(init?.method).toBe('POST')
			return new Response(
				JSON.stringify({ text: 'hello', language: 'en', duration: 0.5, words: [] }),
				{ status: 200, headers: { 'X-Decode-Ms': '12.5' } },
			)
		})
		const wSpec = whisper.buildLaunchSpec({
			paths,
			repoRoot,
			runtime: {
				...sampleRuntime,
				id: 'mlx-whisper',
				driver: 'mlx-whisper',
				venvRelPath: 'mlx-whisper',
			},
			primaryModel: sampleSttModel,
			weightAbsDir: '/tmp/kiwy-spec-test/weights/snapshots/w1/v1',
		})
		expect(wSpec.command).toContain('uv')
		expect(wSpec.env.HF_HUB_OFFLINE).toBe('1')
		expect(wSpec.env.UV_PROJECT_ENVIRONMENT).toContain('runtimes/mlx-whisper/.venv')

		const wav = createSyntheticWav({ durationMs: 200, sampleRate: 16000 })
		const sttRes = await whisper.transcribe(
			{
				audioBytes: wav,
				filename: 'a.wav',
				mimeType: 'audio/wav',
				language: 'zh-CN',
				prompt: 'ignore me',
				wordTimestamps: true,
			},
			{
				runtime: sampleRuntime,
				model: sampleSttModel,
				weightAbsDir: '/tmp/w',
				baseUrl: 'http://127.0.0.1:18180',
			},
		)
		expect(sttRes.decodeMs).toBe(12.5)
		expect(sttRes.warnings).toEqual(['prompt_ignored'])
		await whisper.unload({
			runtime: sampleRuntime,
			model: sampleSttModel,
			weightAbsDir: '/tmp/w',
			baseUrl: 'http://127.0.0.1:18180',
		})

		const mlxAudioStt = new MlxAudioSttDriver(async () => new Response('boom', { status: 500 }))
		const cohereSpec = mlxAudioStt.buildLaunchSpec({
			paths,
			repoRoot,
			runtime: sampleRuntime,
			primaryModel: sampleSttModel,
			weightAbsDir: '/tmp/w',
		})
		expect(cohereSpec.command).toContain('--family')
		expect(cohereSpec.command).toContain('cohere-transcribe')
		await expect(
			mlxAudioStt.transcribe(
				{
					audioBytes: wav,
					filename: 'a.wav',
					mimeType: 'audio/wav',
					wordTimestamps: false,
				},
				{
					runtime: sampleRuntime,
					model: sampleSttModel,
					weightAbsDir: '/tmp/w',
					baseUrl: 'http://127.0.0.1:18182',
				},
			),
		).rejects.toThrow('Worker STT failed (500)')
		await mlxAudioStt.unload({
			runtime: sampleRuntime,
			model: sampleSttModel,
			weightAbsDir: '/tmp/w',
			baseUrl: 'http://127.0.0.1:18182',
		})

		const ttsWav = createSyntheticWav({ durationMs: 300, sampleRate: 44100 })
		const seenFishBodies: Array<Record<string, unknown>> = []
		const fish = new FishDramaDriver(async (url, init) => {
			if (String(url).endsWith('/internal/unload')) return new Response(null, { status: 204 })
			seenFishBodies.push(JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>)
			return new Response(new Uint8Array(ttsWav), {
				status: 200,
				headers: {
					'X-Decode-Ms': '42.0',
					'X-Hit-Max-Tokens': 'true',
					'X-Generated-Frames': '512',
				},
			})
		})
		const fishSpec = fish.buildLaunchSpec({
			paths,
			repoRoot,
			runtime: { ...sampleRuntime, id: 'fish-drama', driver: 'fish-drama' },
			primaryModel: sampleSttModel,
			weightAbsDir: '/tmp/fish',
		})
		expect(fishSpec.env.HF_HUB_OFFLINE).toBe('1')
		const ttsRes = await fish.synthesize(
			{
				input: 'hello\nworld',
				chunks: ['hello', 'world'],
				speed: 1.0,
				seed: 123,
				maxTokens: 512,
			},
			{
				runtime: sampleRuntime,
				model: sampleSttModel,
				weightAbsDir: '/tmp/fish',
				baseUrl: 'http://127.0.0.1:18183',
			},
		)
		expect(ttsRes.sampleRate).toBe(44100)
		expect(ttsRes.decodeMs).toBe(42)
		expect(ttsRes.hitMaxTokens).toBe(true)
		expect(ttsRes.generatedFrames).toBe(512)
		expect(ttsRes.warnings).toContain('hit_max_tokens')
		expect(seenFishBodies[0]?.chunks).toEqual(['hello', 'world'])
		expect(seenFishBodies[0]?.seed).toBe(123)
		expect(seenFishBodies[0]?.max_tokens).toBe(512)
		await fish.unload({
			runtime: sampleRuntime,
			model: sampleSttModel,
			weightAbsDir: '/tmp/fish',
			baseUrl: 'http://127.0.0.1:18183',
		})

		const mlxTts = new MlxAudioTtsDriver(async () => new Response('err', { status: 502 }))
		expect(
			mlxTts.buildLaunchSpec({
				paths,
				repoRoot,
				runtime: { ...sampleRuntime, id: 'mlx-tts', driver: 'mlx-audio-tts' },
				primaryModel: sampleSttModel,
				weightAbsDir: '/tmp/tts',
			}).command,
		).toContain('uv')
		await expect(
			mlxTts.synthesize(
				{ input: 'hi', speed: 1 },
				{
					runtime: sampleRuntime,
					model: sampleSttModel,
					weightAbsDir: '/tmp/tts',
					baseUrl: 'http://127.0.0.1:18184',
				},
			),
		).rejects.toThrow('Worker TTS failed (502)')
		await mlxTts.unload({
			runtime: sampleRuntime,
			model: sampleSttModel,
			weightAbsDir: '/tmp/tts',
			baseUrl: 'http://127.0.0.1:18184',
		})

		const realReg = new DriverRegistry({ forceMock: false })
		expect(realReg.resolve('mlx-whisper').kind).toBe('mlx-whisper')
		expect(realReg.resolve('mlx-audio-aligner').kind).toBe('mlx-audio-aligner')
		expect(realReg.resolve('mlx-audio-jev').kind).toBe('mlx-audio-jev')
		expect(realReg.resolve('mlx-audio-diarizer').kind).toBe('mlx-audio-diarizer')
		const mockReg = new DriverRegistry({ forceMock: true })
		expect(mockReg.resolve('mlx-whisper').kind).toBe('mock')
		expect(mockReg.resolve('mlx-audio-aligner').kind).toBe('mock')
		expect(mockReg.resolve('mlx-audio-jev').kind).toBe('mock')
		expect(mockReg.resolve('mlx-audio-diarizer').kind).toBe('mock')

		// Alignment units parsing, MlxAudioAlignerDriver HTTP contract & catalog invariants
		expect(parseAlignmentUnits('["hello","世","界"]')).toEqual(['hello', '世', '界'])
		expect(() => parseAlignmentUnits('{bad')).toThrow(WorkerHttpError)
		expect(() => parseAlignmentUnits('[]')).toThrow(WorkerHttpError)
		expect(() => parseAlignmentUnits('["  "]')).toThrow(WorkerHttpError)
		expect(() => parseAlignmentUnits('["ok","<timestamp>"]')).toThrow(WorkerHttpError)

		const alignSpec = findCatalogSpecByAssetId('mlx-qwen3-forced-aligner-0.6b-bf16')
		expect(alignSpec?.modelId).toBe('qwen3-forced-aligner-0.6b')
		expect(alignSpec?.runtime.id).toBe('mlx-audio-aligner')
		expect(alignSpec?.runtime.port).toBe(18184)
		expect(alignSpec?.defaultAliases).toEqual(['alignment/default'])
		const qwenAsrSpec = BUILTIN_CATALOG.find((m) => m.modelId === 'qwen3-asr-1.7b')
		expect(qwenAsrSpec?.capabilities.task).toBe('stt')
		if (qwenAsrSpec?.capabilities.task === 'stt') {
			expect(qwenAsrSpec.capabilities.wordTimestamps).toBe(false)
		}

		const sampleAlignRuntime: RuntimeRow = {
			...sampleRuntime,
			id: 'mlx-audio-aligner',
			driver: 'mlx-audio-aligner',
			kind: 'alignment',
			venvRelPath: 'mlx-audio-aligner',
			port: 18184,
		}
		const sampleAlignModel: ModelRow = {
			...sampleSttModel,
			id: 'qwen3-forced-aligner-0.6b',
			task: 'alignment',
			family: 'Qwen3-ForcedAligner',
			vendor: 'qwen',
			runtimeId: 'mlx-audio-aligner',
			upstreamModelRef: 'qwen3-forced-aligner-0.6b',
			capabilities: {
				task: 'alignment',
				resolutionMs: 80,
				maxDurationSec: 300,
				supportsPretokenizedUnits: true,
				languages: ['zh', 'en', 'yue', 'ja', 'ko', 'fr', 'de', 'es', 'pt', 'ru', 'it'],
			},
		}

		const alignDriver = new MlxAudioAlignerDriver(async (url, init) => {
			if (String(url).endsWith('/internal/unload')) {
				return new Response(null, { status: 204 })
			}
			expect(String(url)).toContain('/v1/audio/alignments')
			expect(init?.method).toBe('POST')
			return new Response(
				JSON.stringify({
					task: 'align',
					model: 'qwen3-forced-aligner-0.6b',
					duration: 1.2,
					resolutionMs: 80,
					speechOnsetMs: 80,
					speechOffsetMs: 960,
					words: [{ unit: 'hello', startMs: 80, endMs: 960 }],
					diagnostics: {
						unitCount: 1,
						zeroDurationCount: 0,
						clampedCount: 0,
						monotonicRepaired: false,
						healthScore: 1,
					},
				}),
				{ status: 200, headers: { 'X-Decode-Ms': '21.5' } },
			)
		})
		const alignLaunch = alignDriver.buildLaunchSpec({
			paths,
			repoRoot,
			runtime: sampleAlignRuntime,
			primaryModel: sampleAlignModel,
			weightAbsDir: '/tmp/aligner',
		})
		expect(alignLaunch.command).toContain('uv')
		expect(alignLaunch.env.UV_PROJECT_ENVIRONMENT).toContain('runtimes/mlx-audio-aligner/.venv')

		const alignRes = await alignDriver.align(
			{
				audioBytes: wav,
				filename: 'a.wav',
				mimeType: 'audio/wav',
				units: ['hello'],
				language: 'en',
			},
			{
				runtime: sampleAlignRuntime,
				model: sampleAlignModel,
				weightAbsDir: '/tmp/aligner',
				baseUrl: 'http://127.0.0.1:18184',
			},
		)
		expect(alignRes.decodeMs).toBe(21.5)
		expect(alignRes.words).toEqual([{ unit: 'hello', startMs: 80, endMs: 960 }])
		expect(alignRes.diagnostics.healthScore).toBe(1)

		const alignTextRes = await alignDriver.align(
			{
				audioBytes: wav,
				filename: 'a.wav',
				mimeType: 'audio/wav',
				text: 'hello',
			},
			{
				runtime: sampleAlignRuntime,
				model: sampleAlignModel,
				weightAbsDir: '/tmp/aligner',
				baseUrl: 'http://127.0.0.1:18184',
			},
		)
		expect(alignTextRes.speechOnsetMs).toBe(80)
		await alignDriver.unload({
			runtime: sampleAlignRuntime,
			model: sampleAlignModel,
			weightAbsDir: '/tmp/aligner',
			baseUrl: 'http://127.0.0.1:18184',
		})

		const alignStructErrDriver = new MlxAudioAlignerDriver(
			async () =>
				new Response(
					JSON.stringify({
						error: { code: 'audio_too_long', message: 'too long', maxDurationSec: 300 },
					}),
					{ status: 400 },
				),
		)
		try {
			await alignStructErrDriver.align(
				{ audioBytes: wav, filename: 'a.wav', mimeType: 'audio/wav', units: ['hello'] },
				{
					runtime: sampleAlignRuntime,
					model: sampleAlignModel,
					weightAbsDir: '/tmp/aligner',
					baseUrl: 'http://127.0.0.1:18184',
				},
			)
			throw new Error('expected error')
		} catch (err) {
			expect(err).toBeInstanceOf(WorkerHttpError)
			expect((err as WorkerHttpError).httpStatus).toBe(400)
			expect((err as WorkerHttpError).code).toBe('audio_too_long')
			expect((err as WorkerHttpError).extra).toEqual({ maxDurationSec: 300 })
		}

		const alignPlainErrDriver = new MlxAudioAlignerDriver(
			async () => new Response('worker crashed', { status: 500 }),
		)
		await expect(
			alignPlainErrDriver.align(
				{ audioBytes: wav, filename: 'a.wav', mimeType: 'audio/wav', units: ['hello'] },
				{
					runtime: sampleAlignRuntime,
					model: sampleAlignModel,
					weightAbsDir: '/tmp/aligner',
					baseUrl: 'http://127.0.0.1:18184',
				},
			),
		).rejects.toThrow('Worker alignment failed (500)')

		// Audio decision queries parser, MlxAudioJevDriver & MlxAudioDiarizerDriver contracts
		const parsedQueries = parseAudioDecisionQueries(
			JSON.stringify([
				{ id: 'emo', task: 'choice', question: 'Emotion?', criteria: ['Neutral', 'Happy'] },
				{
					id: 'intent',
					task: 'choice',
					question: 'Intent?',
					criteria: { ask: 'Asking a question', inform: null },
				},
				{ task: 'noul', question: 'Conflict?' },
				{
					id: 'urgency',
					task: 'noul',
					question: 'Urgent?',
					criteria: { true: 'Speaker sounds urgent', false: 'Speaker sounds relaxed' },
				},
				{ id: 'noul_num', task: 'noul', question: 'Loud?', criteria: [0, 1] },
				{
					id: 'eng',
					task: 'score',
					question: 'Energy?',
					criteria: ['Low', 'Medium', 'High'],
					scoreValues: [1, 2, 3],
				},
			]),
		)
		expect(parsedQueries).toHaveLength(6)
		expect(parsedQueries[1]?.criteria).toEqual({ ask: 'Asking a question', inform: null })
		expect(parsedQueries[2]?.id).toBe('q3')
		expect(parsedQueries[2]?.criteria).toBeUndefined()
		expect(parsedQueries[3]?.criteria).toEqual({
			true: 'Speaker sounds urgent',
			false: 'Speaker sounds relaxed',
		})
		expect(parsedQueries[4]?.criteria).toEqual([0, 1])
		expect(parsedQueries[5]?.criteria).toEqual(['Low', 'Medium', 'High'])
		expect(parsedQueries[5]?.scoreValues).toEqual([1, 2, 3])

		const invalidDecisionCases = [
			'{bad',
			'[]',
			'[null]',
			JSON.stringify([{ task: 'unknown', question: 'q' }]),
			JSON.stringify([{ task: 'noul', question: '  ' }]),
			JSON.stringify([{ task: 'choice', question: 'q', criteria: ['only-one'] }]),
			JSON.stringify([
				{
					task: 'choice',
					question: 'q',
					criteria: ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11'],
				},
			]),
			JSON.stringify([{ task: 'choice', question: 'q', criteria: ['Dup', ' Dup '] }]),
			JSON.stringify([{ task: 'choice', question: 'q', criteria: { a: '', b: null } }]),
			JSON.stringify([{ task: 'choice', question: 'q', criteria: { a: 'x', ' a ': 'y' } }]),
			JSON.stringify([{ task: 'choice', question: 'q', criteria: { onlyOne: 'x' } }]),
			JSON.stringify([
				{ task: 'choice', question: 'q', criteria: ['A', 'B'], scoreValues: [1, 2] },
			]),
			JSON.stringify([{ task: 'noul', question: 'q', criteria: null }]),
			JSON.stringify([{ task: 'noul', question: 'q', criteria: [0, 2] }]),
			JSON.stringify([{ task: 'noul', question: 'q', criteria: { true: 'Yes' } }]),
			JSON.stringify([{ task: 'noul', question: 'q', criteria: { true: 'Yes', false: ' ' } }]),
			JSON.stringify([{ task: 'noul', question: 'q', scoreValues: [0, 1] }]),
			JSON.stringify([{ task: 'score', question: 'q' }]),
			JSON.stringify([{ task: 'score', question: 'q', criteria: ['only-one'] }]),
			JSON.stringify([
				{
					task: 'score',
					question: 'q',
					criteria: ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11'],
				},
			]),
			JSON.stringify([{ task: 'score', question: 'q', criteria: ['Low', 'Low'] }]),
			JSON.stringify([{ task: 'score', question: 'q', criteria: ['Low', ' '] }]),
			JSON.stringify([
				{ task: 'score', question: 'q', criteria: ['Low', 'High'], scoreValues: [1, 2, 3] },
			]),
			JSON.stringify([
				{ task: 'score', question: 'q', criteria: ['Low', 'High'], scoreValues: [2, 2] },
			]),
			JSON.stringify([
				{ task: 'score', question: 'q', criteria: ['Low', 'High'], scoreValues: [5, 1] },
			]),
		]
		for (const rawCase of invalidDecisionCases) {
			let caught: unknown
			try {
				parseAudioDecisionQueries(rawCase)
			} catch (err) {
				caught = err
			}
			expect(caught).toBeInstanceOf(WorkerHttpError)
			expect((caught as WorkerHttpError).httpStatus).toBe(400)
			expect((caught as WorkerHttpError).code).toBe('invalid_queries')
		}

		const jevSpec = findCatalogSpecByAssetId('mlx-qwen-audio-3.1-jev-4bit')
		expect(jevSpec?.runtime.id).toBe('mlx-audio-jev')
		expect(jevSpec?.runtime.port).toBe(18185)
		expect(jevSpec?.defaultAliases).toEqual(['audio-decision/default'])

		const diarSpec = findCatalogSpecByAssetId('mlx-nemotron-3-diarization-8bit')
		expect(diarSpec?.runtime.id).toBe('mlx-audio-diarizer')
		expect(diarSpec?.runtime.port).toBe(18186)
		expect(diarSpec?.defaultAliases).toEqual(['diarization/default'])

		const sampleJevRuntime: RuntimeRow = {
			...sampleRuntime,
			id: 'mlx-audio-jev',
			driver: 'mlx-audio-jev',
			kind: 'audio_decision',
			venvRelPath: 'mlx-audio-jev',
			port: 18185,
		}
		const sampleJevModel: ModelRow = {
			...sampleSttModel,
			id: 'qwen-audio-3.1-jev-4bit',
			task: 'audio_decision',
			family: 'Qwen-Audio-Jev',
			vendor: 'vanch007',
			runtimeId: 'mlx-audio-jev',
			upstreamModelRef: 'qwen-audio-3.1-jev-4bit',
			capabilities: {
				task: 'audio_decision',
				tasks: ['choice', 'noul', 'score'],
				maxDurationSec: 30,
				supportsBatchQueries: true,
				languages: ['zh', 'en'],
			},
		}
		const jevDriver = new MlxAudioJevDriver(async (url, init) => {
			if (String(url).endsWith('/internal/unload')) return new Response(null, { status: 204 })
			expect(String(url)).toContain('/v1/audio/decisions')
			expect(init?.method).toBe('POST')
			const sentForm = init?.body as FormData
			const sentQueries = JSON.parse(String(sentForm.get('queries'))) as Array<
				Record<string, unknown>
			>
			expect(sentQueries[5]?.criteria).toEqual(['Low', 'Medium', 'High'])
			expect(sentQueries[5]?.scoreValues).toEqual([1, 2, 3])
			expect(sentQueries[3]?.criteria).toEqual({
				true: 'Speaker sounds urgent',
				false: 'Speaker sounds relaxed',
			})
			return new Response(
				JSON.stringify({
					task: 'audio_decision',
					model: 'qwen-audio-3.1-jev-4bit',
					duration: 2.0,
					results: [
						{ id: 'emo', task: 'choice', choice: 'Neutral', probabilities: { Neutral: 0.9 } },
					],
				}),
				{ status: 200, headers: { 'X-Decode-Ms': '42.5' } },
			)
		})
		expect(
			jevDriver.buildLaunchSpec({
				paths,
				repoRoot,
				runtime: sampleJevRuntime,
				primaryModel: sampleJevModel,
				weightAbsDir: '/tmp/jev',
			}).env.UV_PROJECT_ENVIRONMENT,
		).toContain('runtimes/mlx-audio-jev/.venv')
		const jevRes = await jevDriver.decide(
			{ audioBytes: wav, filename: 'j.wav', mimeType: 'audio/wav', queries: parsedQueries },
			{
				runtime: sampleJevRuntime,
				model: sampleJevModel,
				weightAbsDir: '/tmp/jev',
				baseUrl: 'http://127.0.0.1:18185',
			},
		)
		expect(jevRes.decodeMs).toBe(42.5)
		expect(jevRes.results[0]?.choice).toBe('Neutral')
		await jevDriver.unload({
			runtime: sampleJevRuntime,
			model: sampleJevModel,
			weightAbsDir: '/tmp/jev',
			baseUrl: 'http://127.0.0.1:18185',
		})
		const jevErrDriver = new MlxAudioJevDriver(async () => new Response('boom', { status: 500 }))
		await expect(
			jevErrDriver.decide(
				{ audioBytes: wav, filename: 'j.wav', mimeType: 'audio/wav', queries: parsedQueries },
				{
					runtime: sampleJevRuntime,
					model: sampleJevModel,
					weightAbsDir: '/tmp/jev',
					baseUrl: 'http://127.0.0.1:18185',
				},
			),
		).rejects.toThrow('Worker audio decision failed (500)')

		const sampleDiarRuntime: RuntimeRow = {
			...sampleRuntime,
			id: 'mlx-audio-diarizer',
			driver: 'mlx-audio-diarizer',
			kind: 'diarization',
			venvRelPath: 'mlx-audio-diarizer',
			port: 18186,
		}
		const sampleDiarModel: ModelRow = {
			...sampleSttModel,
			id: 'nemotron-3-diarization-8bit',
			task: 'diarization',
			family: 'Nemotron-Sortformer',
			vendor: 'nvidia',
			runtimeId: 'mlx-audio-diarizer',
			upstreamModelRef: 'nemotron-3-diarization-8bit',
			capabilities: {
				task: 'diarization',
				batch: true,
				streaming: true,
				maxSpeakers: 8,
				supportsOverlap: true,
				supportsEmbeddings: true,
				frameStepMs: 80,
			},
		}
		const diarDriver = new MlxAudioDiarizerDriver(async (url, init) => {
			if (String(url).endsWith('/internal/unload')) return new Response(null, { status: 204 })
			expect(String(url)).toContain('/v1/audio/diarization')
			expect(init?.method).toBe('POST')
			return new Response(
				JSON.stringify({
					task: 'diarization',
					model: 'nemotron-3-diarization-8bit',
					duration: 1.5,
					sampleRate: 16000,
					samples: 24000,
					speakers: ['speaker-1'],
					activity: [[0, 24000, 'e0:s0']],
					assignments: [['e0:s0', 'speaker-1']],
				}),
				{ status: 200, headers: { 'X-Decode-Ms': '15.0' } },
			)
		})
		expect(
			diarDriver.buildLaunchSpec({
				paths,
				repoRoot,
				runtime: sampleDiarRuntime,
				primaryModel: sampleDiarModel,
				weightAbsDir: '/tmp/diar',
			}).env.UV_PROJECT_ENVIRONMENT,
		).toContain('runtimes/mlx-audio-diarizer/.venv')
		const diarRes = await diarDriver.diarize(
			{ audioBytes: wav, filename: 'd.wav', mimeType: 'audio/wav', prefix: 'speaker' },
			{
				runtime: sampleDiarRuntime,
				model: sampleDiarModel,
				weightAbsDir: '/tmp/diar',
				baseUrl: 'http://127.0.0.1:18186',
			},
		)
		expect(diarRes.decodeMs).toBe(15.0)
		expect(diarRes.speakers).toEqual(['speaker-1'])
		await diarDriver.unload({
			runtime: sampleDiarRuntime,
			model: sampleDiarModel,
			weightAbsDir: '/tmp/diar',
			baseUrl: 'http://127.0.0.1:18186',
		})
		const diarErrDriver = new MlxAudioDiarizerDriver(
			async () => new Response('diar fail', { status: 500 }),
		)
		await expect(
			diarErrDriver.diarize(
				{ audioBytes: wav, filename: 'd.wav', mimeType: 'audio/wav' },
				{
					runtime: sampleDiarRuntime,
					model: sampleDiarModel,
					weightAbsDir: '/tmp/diar',
					baseUrl: 'http://127.0.0.1:18186',
				},
			),
		).rejects.toThrow('Worker diarization failed (500)')

		// Thinker audio_chat driver & message validator
		expect(parseChatMessages([{ role: 'user', content: 'hi' }]).length).toBe(1)
		expect(parseChatMessages([{ role: 'assistant', content: null }]).length).toBe(1)
		expect(() => parseChatMessages([])).toThrow('messages must be a non-empty array')
		expect(() => parseChatMessages(['bad'])).toThrow('messages[0] must be an object')
		expect(() => parseChatMessages([{}])).toThrow('messages[0].role is required')
		expect(() => parseChatMessages([{ role: 'user', content: 123 }])).toThrow(
			'messages[0].content must be a string, array, or null',
		)

		const sampleThinkerRuntime: RuntimeRow = {
			...sampleRuntime,
			id: 'mlx-fish-thinker',
			driver: 'mlx-fish-thinker',
			kind: 'audio_chat',
			venvRelPath: 'mlx-fish-thinker',
			port: 18188,
		}
		const sampleThinkerModel: ModelRow = {
			...sampleSttModel,
			id: 'realtime1-mini-thinker-4bit',
			task: 'audio_chat',
			family: 'Fish Realtime',
			vendor: 'fish',
			runtimeId: 'mlx-fish-thinker',
			upstreamModelRef: 'realtime1-mini-thinker-4bit',
			capabilities: {
				task: 'audio_chat',
				streaming: true,
				thinking: true,
				toolCalling: true,
				multiTurnAudio: true,
				maxAudioDurationSec: 180,
				languages: ['en', 'zh'],
			},
		}
		const thinkerDriver = new MlxFishThinkerDriver(async (url, init) => {
			if (String(url).endsWith('/internal/unload')) return new Response(null, { status: 204 })
			const body = JSON.parse(String(init?.body ?? '{}')) as { stream?: boolean }
			if (body.stream) {
				return new Response('data: [DONE]\n\n', {
					status: 200,
					headers: { 'Content-Type': 'text/event-stream' },
				})
			}
			return new Response(
				JSON.stringify({
					id: 'chatcmpl-1',
					object: 'chat.completion',
					created: 1,
					model: 'upstream',
					choices: [
						{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' },
					],
					kiwy: { audioDurationSec: 1.2, ttftMs: 10, decodeMs: 22 },
				}),
				{ status: 200, headers: { 'X-Decode-Ms': '22.0' } },
			)
		})
		expect(
			thinkerDriver.buildLaunchSpec({
				paths,
				repoRoot,
				runtime: sampleThinkerRuntime,
				primaryModel: sampleThinkerModel,
				weightAbsDir: '/tmp/thinker',
			}).env.HF_HUB_OFFLINE,
		).toBe('1')
		const chatRes = await thinkerDriver.chat(
			{
				messages: [{ role: 'user', content: 'hello' }],
				tools: [{ type: 'function', function: { name: 'ping' } }],
				temperature: 0.5,
				topP: 0.9,
				topK: 20,
				maxTokens: 64,
				enableThinking: false,
				stream: false,
			},
			{
				runtime: sampleThinkerRuntime,
				model: sampleThinkerModel,
				weightAbsDir: '/tmp/thinker',
				baseUrl: 'http://127.0.0.1:18188',
			},
		)
		expect(chatRes.response.model).toBe('realtime1-mini-thinker-4bit')
		expect(chatRes.decodeMs).toBe(22.0)
		expect(chatRes.audioDurationSec).toBe(1.2)
		const streamRes = await thinkerDriver.chatStream(
			{
				messages: [{ role: 'user', content: 'hello' }],
				stream: true,
			},
			{
				runtime: sampleThinkerRuntime,
				model: sampleThinkerModel,
				weightAbsDir: '/tmp/thinker',
				baseUrl: 'http://127.0.0.1:18188',
			},
		)
		expect(await streamRes.text()).toContain('[DONE]')
		await thinkerDriver.unload({
			runtime: sampleThinkerRuntime,
			model: sampleThinkerModel,
			weightAbsDir: '/tmp/thinker',
			baseUrl: 'http://127.0.0.1:18188',
		})
		const thinkerErrDriver = new MlxFishThinkerDriver(
			async () =>
				new Response(JSON.stringify({ error: { code: 'audio_too_long', message: 'too long' } }), {
					status: 400,
				}),
		)
		await expect(
			thinkerErrDriver.chat(
				{ messages: [{ role: 'user', content: 'hi' }], stream: false },
				{
					runtime: sampleThinkerRuntime,
					model: sampleThinkerModel,
					weightAbsDir: '/tmp/thinker',
					baseUrl: 'http://127.0.0.1:18188',
				},
			),
		).rejects.toThrow(WorkerHttpError)
		await expect(
			thinkerErrDriver.chatStream(
				{ messages: [{ role: 'user', content: 'hi' }], stream: true },
				{
					runtime: sampleThinkerRuntime,
					model: sampleThinkerModel,
					weightAbsDir: '/tmp/thinker',
					baseUrl: 'http://127.0.0.1:18188',
				},
			),
		).rejects.toThrow(WorkerHttpError)
		expect(new DriverRegistry().resolve('mlx-fish-thinker').kind).toBe('mlx-fish-thinker')
		expect(findCatalogSpecByAssetId('mlx-fish-audio-s2-pro-8bit')?.modelId).toBe('fish-s2-pro')
		expect(findCatalogSpecByAssetId('mlx-realtime1-mini-thinker-4bit')?.modelId).toBe(
			'realtime1-mini-thinker-4bit',
		)

		// ATD turn_detection driver
		const sampleAtdRuntime: RuntimeRow = {
			...sampleRuntime,
			id: 'mlx-fish-atd',
			driver: 'mlx-fish-atd',
			kind: 'turn_detection',
			venvRelPath: 'mlx-fish-atd',
			port: 18189,
		}
		const sampleAtdModel: ModelRow = {
			...sampleSttModel,
			id: 'realtime1-mini-atd-8bit',
			task: 'turn_detection',
			family: 'Fish Realtime ATD',
			vendor: 'fish',
			runtimeId: 'mlx-fish-atd',
			upstreamModelRef: 'realtime1-mini-atd-8bit',
			capabilities: {
				task: 'turn_detection',
				batch: true,
				streaming: true,
				chunkMs: 320,
				maxContextChunks: 2000,
				prerollChunks: 4,
				languages: ['en', 'zh'],
			},
		}
		const atdDriver = new MlxFishAtdDriver(async (url) => {
			if (String(url).endsWith('/internal/unload')) return new Response(null, { status: 204 })
			return new Response(
				JSON.stringify({
					task: 'turn_detection',
					model: 'realtime1-mini-atd-8bit',
					duration: 1.28,
					chunkMs: 320,
					prerollChunks: 4,
					medianStepMs: 35.4,
					chunks: [
						{
							chunk: 0,
							endMs: 320,
							raw: 'taken',
							token: 'taken',
							rule: null,
							pEot: 0.01,
							pSpeak: 0.99,
							stepMs: 35.4,
							events: [],
						},
					],
					events: [],
				}),
				{ status: 200, headers: { 'X-Decode-Ms': '35.4' } },
			)
		})
		expect(
			atdDriver.buildLaunchSpec({
				paths,
				repoRoot,
				runtime: sampleAtdRuntime,
				primaryModel: sampleAtdModel,
				weightAbsDir: '/tmp/atd',
			}).env.HF_HUB_OFFLINE,
		).toBe('1')
		const atdRes = await atdDriver.detectTurns(
			{
				audioBytes: wav,
				filename: 'a.wav',
				mimeType: 'audio/wav',
				prerollChunks: 4,
				playing: true,
			},
			{
				runtime: sampleAtdRuntime,
				model: sampleAtdModel,
				weightAbsDir: '/tmp/atd',
				baseUrl: 'http://127.0.0.1:18189',
			},
		)
		expect(atdRes.decodeMs).toBe(35.4)
		expect(atdRes.chunks.length).toBe(1)
		await atdDriver.unload({
			runtime: sampleAtdRuntime,
			model: sampleAtdModel,
			weightAbsDir: '/tmp/atd',
			baseUrl: 'http://127.0.0.1:18189',
		})
		const atdErrDriver = new MlxFishAtdDriver(async () => new Response('atd fail', { status: 500 }))
		await expect(
			atdErrDriver.detectTurns(
				{ audioBytes: wav, filename: 'a.wav', mimeType: 'audio/wav' },
				{
					runtime: sampleAtdRuntime,
					model: sampleAtdModel,
					weightAbsDir: '/tmp/atd',
					baseUrl: 'http://127.0.0.1:18189',
				},
			),
		).rejects.toThrow('Worker turn detection failed (500)')
		expect(new DriverRegistry().resolve('mlx-fish-atd').kind).toBe('mlx-fish-atd')
		expect(findCatalogSpecByAssetId('mlx-realtime1-mini-atd-8bit')?.modelId).toBe(
			'realtime1-mini-atd-8bit',
		)
	})

	test('parses macOS vm_stat, footprint, and sysctl swap usage cleanly', () => {
		const sampleVmStat = [
			'Mach Virtual Memory Statistics: (page size of 16384 bytes)',
			'Pages free:                               100000.',
			'Pages active:                             200000.',
			'Pages inactive:                            50000.',
			'Pages speculative:                         10000.',
			'Pages wired down:                          50000.',
			'Pages purgeable:                            5000.',
			'Pages occupied by compressor:              25000.',
		].join('\n')
		const parsed = parseVmStatOutput(sampleVmStat, 128 * 1024 ** 3)
		expect(parsed.availableMemBytes).toBe(128 * 1024 ** 3 - 275000 * 16384)

		const sampleFootprint = [
			'======================================================================',
			'python [16665]: 64-bit    Footprint: 22143312152 B (16384 bytes per page)',
			'Auxiliary data:',
			'    phys_footprint: 22143312152 B',
			'    phys_footprint_peak: 22281871640 B',
			'bun [72405]: 64-bit    Footprint: 19219464 B (16384 bytes per page)',
			'Auxiliary data:',
			'    phys_footprint: 28410888 B',
			'    phys_footprint_peak: 73696216 B',
		].join('\n')
		const fp = parseFootprintOutput(sampleFootprint)
		expect(fp.get(16665)).toBe(22143312152)
		expect(fp.get(72405)).toBe(28410888)
		expect(fp.size).toBe(2)

		expect(
			parseSysctlSwapUsedBytes('vm.swapusage: total = 2048.00M  used = 512.00M  free = 1536.00M'),
		).toBe(512 * 1024 ** 2)
		expect(
			parseSysctlSwapUsedBytes('vm.swapusage: total = 1.00G  used = 0.50G  free = 0.50G'),
		).toBe(Math.round(0.5 * 1024 ** 3))
		expect(parseSysctlSwapUsedBytes('invalid')).toBe(0)

		const live = readHostMemorySnapshot()
		expect(live.totalMemBytes).toBeGreaterThan(0)
		expect(live.availableMemBytes).toBeGreaterThan(0)
		expect(readHostMemorySnapshot('linux').totalMemBytes).toBeGreaterThan(0)
		expect(readHostMemorySnapshot('darwin').availableMemBytes).toBeGreaterThan(0)
		expect(
			readHostMemorySnapshot('darwin', () => {
				throw new Error('vm_stat missing')
			}).availableMemBytes,
		).toBeGreaterThan(0)
		expect(
			readHostMemorySnapshot('darwin', (cmd) => {
				if (cmd === 'sysctl') throw new Error('sysctl failed')
				return sampleVmStat
			}).swapUsedBytes,
		).toBe(0)
		expect(getKiwyVersion('/tmp')).toBe('0.0.0')
	})
})
