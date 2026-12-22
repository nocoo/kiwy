import { afterEach, beforeEach, describe, expect, spyOn, test } from 'bun:test'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { createSyntheticWav } from '../../src/audio/wav.ts'
import type { ModelRow } from '../../src/db/database.ts'
import {
	type DriverCallContext,
	type NormalizedAlignmentResult,
	type NormalizedAudioChatResult,
	type NormalizedAudioDecisionResult,
	type NormalizedDiarizationResult,
	type NormalizedSttResult,
	type NormalizedTtsResult,
	type NormalizedTurnDetectionResult,
	type RuntimeDriver,
	WorkerHttpError,
} from '../../src/drivers/types.ts'
import { MemoryBudgetError } from '../../src/runtime/runtime-manager.ts'
import { KiwyApp } from '../../src/server/server.ts'

const stubDriver: RuntimeDriver = {
	kind: 'mock',
	inProcess: true,
	buildLaunchSpec: () => {
		throw new Error('not used')
	},
}

const stubCallCtx: DriverCallContext = {
	baseUrl: 'http://127.0.0.1:0',
	weightAbsDir: '',
	model: {} as ModelRow,
	runtime: {
		id: 'stub-rt',
		displayName: 'Stub',
		driver: 'mock',
		kind: 'stt',
		host: '127.0.0.1',
		port: 0,
		venvRelPath: 'stub',
		residency: 'ondemand',
		idleUnloadSec: 0,
		estResidentMb: 1,
		estPeakMb: 1,
		config: {},
		enabled: true,
		createdAt: '',
		updatedAt: '',
	},
}

function makeBudgetError(): MemoryBudgetError {
	return new MemoryBudgetError(4096, 512, [
		{ id: 'mock-stt-rt', estResidentMb: 1800, residency: 'pinned' },
	])
}

function makeWavFile(durationMs = 400, sampleRate = 16000): File {
	const wav = createSyntheticWav({ durationMs, sampleRate })
	const copy = new Uint8Array(wav.byteLength)
	copy.set(wav)
	return new File([copy], 'clip.wav', { type: 'audio/wav' })
}

function makeJsonRequest(path: string, body: unknown, method = 'POST'): Request {
	return new Request(`http://127.0.0.1${path}`, {
		method,
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(body),
	})
}

function makeFormRequest(path: string, entries: Array<[string, string | Blob]>): Request {
	const form = new FormData()
	for (const [key, value] of entries) {
		form.append(key, value)
	}
	return new Request(`http://127.0.0.1${path}`, { method: 'POST', body: form })
}

describe('KiwyApp HTTP validation and error branches (unit)', () => {
	let tempDir: string
	let homeDir: string
	let app: KiwyApp

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), 'kiwy-srv-http-'))
		homeDir = join(tempDir, 'home')
		app = new KiwyApp({
			homeDir,
			mockWorkers: true,
			transcodeAudio: (wav, format, sampleRate) =>
				format === 'wav' ? createSyntheticWav({ durationMs: 300, sampleRate }) : wav,
		})
	})

	afterEach(async () => {
		await app.close()
		rmSync(tempDir, { recursive: true, force: true })
	})

	test('covers JobManager callback guards and runSmokeForModel missing model', async () => {
		await expect(app.runSmokeForModel('does-not-exist')).rejects.toThrow('Model not found')

		const missingTts = app.jobs.submitLongformTts({
			modelId: 'missing-tts',
			text: 'Hello world from missing model.',
		})
		const failedMissingTts = await app.jobs.waitForJob(missingTts.id)
		expect(failedMissingTts?.status).toBe('failed')
		expect(failedMissingTts?.errorMessage).toContain('TTS model not found')

		const missingStt = app.jobs.submitLongformTts({
			modelId: 'fish-drama-3',
			verifySttModelId: 'missing-stt',
			text: 'Hello world verify missing.',
		})
		const failedMissingStt = await app.jobs.waitForJob(missingStt.id)
		expect(failedMissingStt?.status).toBe('failed')
		expect(failedMissingStt?.errorMessage).toContain('STT model not found')

		const execSpy = spyOn(app.runtimes, 'executeOnModel')
		execSpy.mockImplementationOnce(async (_model, task) => ({
			result: await task(stubCallCtx, stubDriver),
			queueMs: 0,
		}))
		const noSynthJob = app.jobs.submitLongformTts({
			modelId: 'fish-drama-3',
			text: 'Hello world no synth driver.',
		})
		const failedNoSynth = await app.jobs.waitForJob(noSynthJob.id)
		expect(failedNoSynth?.status).toBe('failed')
		expect(failedNoSynth?.errorMessage).toContain('does not support TTS')

		execSpy.mockImplementationOnce(async () => ({
			result: {
				audioBytes: createSyntheticWav({ durationMs: 300, sampleRate: 24000 }),
				sampleRate: 24000,
				durationMs: 300,
				decodeMs: 5,
				warnings: [],
			} satisfies NormalizedTtsResult as never,
			queueMs: 0,
		}))
		execSpy.mockImplementationOnce(async (_model, task) => ({
			result: await task(stubCallCtx, stubDriver),
			queueMs: 0,
		}))
		const noSttJob = app.jobs.submitLongformTts({
			modelId: 'fish-drama-3',
			verifySttModelId: 'whisper-large-v3-turbo',
			text: 'Hello world no stt verify driver.',
		})
		const failedNoStt = await app.jobs.waitForJob(noSttJob.id)
		expect(failedNoStt?.status).toBe('failed')
		expect(failedNoStt?.errorMessage).toContain('does not support STT')
		execSpy.mockRestore()
	})

	test('covers control-plane telemetry, realtime guards, weights/models/aliases/voices/jobs validation', async () => {
		const telemetryRes = await app.handleRequest(
			new Request('http://127.0.0.1/api/system/telemetry'),
		)
		expect(telemetryRes.status).toBe(200)
		expect(await telemetryRes.json()).toBeDefined()

		const rtMissing = await app.handleRequest(
			new Request('http://127.0.0.1/v1/audio/transcriptions/realtime?model=missing-stt'),
		)
		expect(rtMissing.status).toBe(404)

		const baseStt = app.db.getModel('whisper-large-v3-turbo')
		if (!baseStt || baseStt.capabilities.task !== 'stt') {
			throw new Error('expected mock stt model')
		}
		app.db.upsertModel({
			...baseStt,
			id: 'streaming-stt-test',
			displayName: 'Streaming STT Test',
			capabilities: { ...baseStt.capabilities, streaming: true },
		})
		const rtUnimpl = await app.handleRequest(
			new Request('http://127.0.0.1/v1/audio/transcriptions/realtime?model=streaming-stt-test'),
		)
		expect(rtUnimpl.status).toBe(501)

		const baseAtd = app.db.getModel('realtime1-mini-atd-8bit')
		if (!baseAtd || baseAtd.capabilities.task !== 'turn_detection') {
			throw new Error('expected mock atd model')
		}
		app.db.upsertModel({
			...baseAtd,
			id: 'batch-atd-test',
			displayName: 'Batch ATD Test',
			capabilities: { ...baseAtd.capabilities, streaming: false },
		})
		const atdNoStream = await app.handleRequest(
			new Request('http://127.0.0.1/v1/audio/turn-detection/realtime?model=batch-atd-test'),
		)
		expect(atdNoStream.status).toBe(400)
		expect(((await atdNoStream.json()) as { error: { code: string } }).error.code).toBe(
			'streaming_not_supported',
		)

		expect((await app.handleRequest(makeJsonRequest('/api/weights/install', {}))).status).toBe(400)
		expect(
			(await app.handleRequest(makeJsonRequest('/api/weights/mock-whisper-turbo/upgrade', {})))
				.status,
		).toBe(400)

		const startRt = await app.handleRequest(
			new Request('http://127.0.0.1/api/runtimes/mock-stt-rt/start', { method: 'POST' }),
		)
		expect(startRt.status).toBe(200)
		const delWeight = await app.handleRequest(
			new Request('http://127.0.0.1/api/weights/mock-cohere-transcribe', { method: 'DELETE' }),
		)
		expect(delWeight.status).toBe(200)
		expect(((await delWeight.json()) as { stoppedRuntimes: string[] }).stoppedRuntimes).toContain(
			'mock-stt-rt',
		)

		expect(
			(await app.handleRequest(makeJsonRequest('/api/models', { id: 'bad id!' }))).status,
		).toBe(400)
		expect(
			(
				await app.handleRequest(
					makeJsonRequest(
						'/api/aliases/bad%20alias',
						{ targetModelId: 'whisper-large-v3-turbo' },
						'PUT',
					),
				)
			).status,
		).toBe(400)
		expect(
			(
				await app.handleRequest(
					makeJsonRequest('/api/aliases/stt/missing', { targetModelId: 'nope' }, 'PUT'),
				)
			).status,
		).toBe(404)

		const voiceMissingFile = await app.handleRequest(
			makeFormRequest('/api/voices', [['id', 'no-audio']]),
		)
		expect(voiceMissingFile.status).toBe(400)

		const voiceFemale = await app.handleRequest(
			makeFormRequest('/api/voices', [
				['id', 'female-voice'],
				['gender', 'female'],
				['file', makeWavFile(500, 24000)],
			]),
		)
		expect(voiceFemale.status).toBe(201)

		const transcribeWrongTask = await app.handleRequest(
			makeJsonRequest('/api/voices/lizheng/transcribe', { model: 'fish-drama-3' }),
		)
		expect(transcribeWrongTask.status).toBe(404)

		expect(
			(await app.handleRequest(makeJsonRequest('/api/jobs/tts', { input: '   ' }))).status,
		).toBe(400)
		expect(
			(
				await app.handleRequest(
					makeJsonRequest('/api/jobs/tts', { input: 'hello', model: 'whisper-large-v3-turbo' }),
				)
			).status,
		).toBe(404)
	})

	test('covers top-level error mapping (400/500/503) and STT error usage logging + warnings', async () => {
		const spy = spyOn(app.runtimes, 'executeOnModel')

		spy.mockRejectedValueOnce(new Error('Invalid runtime payload'))
		const badReq = await app.handleRequest(
			makeFormRequest('/v1/audio/transcriptions', [
				['file', makeWavFile()],
				['model', 'stt/default'],
			]),
		)
		expect(badReq.status).toBe(400)

		spy.mockRejectedValueOnce(makeBudgetError())
		const budgetRes = await app.handleRequest(
			makeFormRequest('/v1/audio/transcriptions', [
				['file', makeWavFile()],
				['model', 'stt/default'],
			]),
		)
		expect(budgetRes.status).toBe(503)
		const budgetJson = (await budgetRes.json()) as {
			error: { code: string; requiredMb: number; availableMb: number }
		}
		expect(budgetJson.error.code).toBe('memory_budget_exceeded')
		expect(budgetJson.error.requiredMb).toBe(4096)

		spy.mockImplementationOnce(async (_model, task) => ({
			result: await task(stubCallCtx, stubDriver),
			queueMs: 0,
		}))
		const noDriverRes = await app.handleRequest(
			makeFormRequest('/v1/audio/transcriptions', [
				['file', makeWavFile()],
				['model', 'stt/default'],
			]),
		)
		expect(noDriverRes.status).toBe(500)

		spy.mockResolvedValueOnce({
			result: {
				text: 'warned transcript',
				language: 'en',
				durationSec: 1,
				words: [],
				decodeMs: 0,
				warnings: ['prompt_ignored'],
			} satisfies NormalizedSttResult,
			queueMs: 1,
		})
		const warnRes = await app.handleRequest(
			makeFormRequest('/v1/audio/transcriptions', [
				['file', makeWavFile()],
				['model', 'stt/default'],
			]),
		)
		expect(warnRes.status).toBe(200)
		expect(warnRes.headers.get('X-Kiwy-Warnings')).toBe('prompt_ignored')

		spy.mockRestore()
		const events = app.db.listUsageEvents({ limit: 10 })
		expect(events.some((e) => e.status === 'error' && e.httpStatus === 503)).toBe(true)
		expect(events.some((e) => e.status === 'error' && e.httpStatus === 500)).toBe(true)
		expect(events.some((e) => e.status === 'ok' && e.rtfx === null)).toBe(true)
	})

	test('covers TTS validation, chunks, seed, max_tokens, presetVoices, resampling, warnings, and driver guard', async () => {
		const invalidCases: Array<Record<string, unknown>> = [
			{},
			{ model: 'tts/default', input: 'hi', chunks: ['hi'] },
			{ model: 'tts/default' },
			{ model: 'tts/default', chunks: [] },
			{ model: 'tts/default', chunks: [123] },
			{ model: 'tts/default', chunks: ['...'] },
			{ model: 'tts/default', input: '!!!' },
			{ model: 'tts/default', input: 'hi', seed: 1.5 },
			{ model: 'tts/default', input: 'hi', max_tokens: 0 },
			{ model: 'tts/default', chunks: ['word '.repeat(250)] },
		]
		for (const payload of invalidCases) {
			const res = await app.handleRequest(makeJsonRequest('/v1/audio/speech', payload))
			expect(res.status).toBe(400)
		}

		const chunkOk = await app.handleRequest(
			makeJsonRequest('/v1/audio/speech', {
				model: 'tts/default',
				chunks: ['Hello', 'World'],
				seed: 42,
				max_tokens: 64,
				response_format: 'wav',
				sample_rate: 16000,
			}),
		)
		expect(chunkOk.status).toBe(200)
		expect(chunkOk.headers.get('X-Audio-Sample-Rate')).toBe('16000')

		const baseTts = app.db.getModel('fish-drama-3')
		if (!baseTts || baseTts.capabilities.task !== 'tts') {
			throw new Error('expected mock tts model')
		}
		app.db.upsertModel({
			...baseTts,
			id: 'preset-voice-tts',
			displayName: 'Preset Voice TTS',
			capabilities: { ...baseTts.capabilities, presetVoices: true },
		})
		const presetRes = await app.handleRequest(
			makeJsonRequest('/v1/audio/speech', {
				model: 'preset-voice-tts',
				input: 'Hello preset voice',
				voice: 'alloy',
			}),
		)
		expect(presetRes.status).toBe(200)

		const spy = spyOn(app.runtimes, 'executeOnModel')
		spy.mockImplementationOnce(async (_model, task) => ({
			result: await task(stubCallCtx, stubDriver),
			queueMs: 0,
		}))
		const noSynth = await app.handleRequest(
			makeJsonRequest('/v1/audio/speech', { model: 'tts/default', input: 'Hello' }),
		)
		expect(noSynth.status).toBe(500)

		spy.mockResolvedValueOnce({
			result: {
				audioBytes: createSyntheticWav({ durationMs: 250, sampleRate: 24000 }),
				sampleRate: 24000,
				durationMs: 250,
				decodeMs: 0,
				warnings: ['tts_warn'],
			} satisfies NormalizedTtsResult,
			queueMs: 0,
		})
		const warnTts = await app.handleRequest(
			makeJsonRequest('/v1/audio/speech', { model: 'tts/default', input: 'Hello warn' }),
		)
		expect(warnTts.status).toBe(200)
		expect(warnTts.headers.get('X-Kiwy-Warnings')).toBe('tts_warn')
		spy.mockRestore()
	})

	test('covers alignment, audio decision, diarization, chat completions, and turn detection error/warning paths', async () => {
		const nonWav = new File([new Uint8Array([1, 2, 3, 4])], 'clip.bin', {
			type: 'application/octet-stream',
		})
		const spy = spyOn(app.runtimes, 'executeOnModel')

		// Alignment: non-WAV parse fallback + decodeMs 0 + driver/budget/worker errors
		spy.mockResolvedValueOnce({
			result: {
				model: 'qwen3-forced-aligner-0.6b',
				durationSec: 0.4,
				resolutionMs: 20,
				speechOnsetMs: 0,
				speechOffsetMs: 400,
				words: [],
				diagnostics: {
					unitCount: 0,
					zeroDurationCount: 0,
					clampedCount: 0,
					monotonicRepaired: false,
					healthScore: 1,
				},
				decodeMs: 0,
				warnings: [],
			} satisfies NormalizedAlignmentResult,
			queueMs: 0,
		})
		expect(
			(
				await app.handleRequest(
					makeFormRequest('/v1/audio/alignments', [
						['file', nonWav],
						['text', 'hello'],
					]),
				)
			).status,
		).toBe(200)

		spy.mockImplementationOnce(async (_m, task) => ({
			result: await task(stubCallCtx, stubDriver),
			queueMs: 0,
		}))
		expect(
			(
				await app.handleRequest(
					makeFormRequest('/v1/audio/alignments', [
						['file', makeWavFile()],
						['text', 'hello'],
					]),
				)
			).status,
		).toBe(500)

		spy.mockRejectedValueOnce(makeBudgetError())
		expect(
			(
				await app.handleRequest(
					makeFormRequest('/v1/audio/alignments', [
						['file', makeWavFile()],
						['text', 'hello'],
					]),
				)
			).status,
		).toBe(503)

		// Audio decision: non-WAV + decodeMs 0 + warnings + driver/budget/worker errors
		const queriesJson = JSON.stringify([{ id: 'q1', task: 'noul', question: 'Speech?' }])
		spy.mockResolvedValueOnce({
			result: {
				model: 'qwen-audio-3.1-jev-4bit',
				durationSec: 0.4,
				results: [{ id: 'q1', task: 'noul', noul: 0.9 }],
				decodeMs: 0,
				warnings: ['dec_warn'],
			} satisfies NormalizedAudioDecisionResult,
			queueMs: 0,
		})
		const decOk = await app.handleRequest(
			makeFormRequest('/v1/audio/decisions', [
				['file', nonWav],
				['queries', queriesJson],
			]),
		)
		expect(decOk.status).toBe(200)
		expect(decOk.headers.get('X-Kiwy-Warnings')).toBe('dec_warn')

		for (const [mockFn, expectedStatus] of [
			[
				() =>
					spy.mockImplementationOnce(async (_m, task) => ({
						result: await task(stubCallCtx, stubDriver),
						queueMs: 0,
					})),
				500,
			],
			[() => spy.mockRejectedValueOnce(makeBudgetError()), 503],
			[() => spy.mockRejectedValueOnce(new WorkerHttpError(422, 'bad_audio', 'bad audio')), 422],
		] as const) {
			mockFn()
			expect(
				(
					await app.handleRequest(
						makeFormRequest('/v1/audio/decisions', [
							['file', makeWavFile()],
							['queries', queriesJson],
						]),
					)
				).status,
			).toBe(expectedStatus)
		}

		// Diarization: decodeMs 0 + warnings + driver/budget/worker errors
		spy.mockResolvedValueOnce({
			result: {
				model: 'nemotron-3-diarization-8bit',
				durationSec: 0.5,
				sampleRate: 16000,
				samples: 8000,
				speakers: ['speaker-1'],
				activity: [],
				assignments: [],
				decodeMs: 0,
				warnings: ['diar_warn'],
			} satisfies NormalizedDiarizationResult,
			queueMs: 0,
		})
		const diarOk = await app.handleRequest(
			makeFormRequest('/v1/audio/diarization', [['file', makeWavFile()]]),
		)
		expect(diarOk.status).toBe(200)
		expect(diarOk.headers.get('X-Kiwy-Warnings')).toBe('diar_warn')

		for (const [mockFn, expectedStatus] of [
			[
				() =>
					spy.mockImplementationOnce(async (_m, task) => ({
						result: await task(stubCallCtx, stubDriver),
						queueMs: 0,
					})),
				500,
			],
			[() => spy.mockRejectedValueOnce(makeBudgetError()), 503],
			[() => spy.mockRejectedValueOnce(new WorkerHttpError(422, 'bad_audio', 'bad audio')), 422],
		] as const) {
			mockFn()
			expect(
				(
					await app.handleRequest(
						makeFormRequest('/v1/audio/diarization', [['file', makeWavFile()]]),
					)
				).status,
			).toBe(expectedStatus)
		}

		// Chat completions: stream & non-stream errors + warnings
		for (const stream of [true, false]) {
			spy.mockImplementationOnce(async (_m, task) => ({
				result: await task(stubCallCtx, stubDriver),
				queueMs: 0,
			}))
			expect(
				(
					await app.handleRequest(
						makeJsonRequest('/v1/chat/completions', {
							messages: [{ role: 'user', content: 'hi' }],
							stream,
						}),
					)
				).status,
			).toBe(500)

			spy.mockRejectedValueOnce(makeBudgetError())
			expect(
				(
					await app.handleRequest(
						makeJsonRequest('/v1/chat/completions', {
							messages: [{ role: 'user', content: 'hi' }],
							stream,
						}),
					)
				).status,
			).toBe(503)

			spy.mockRejectedValueOnce(new WorkerHttpError(422, 'bad_chat', 'bad chat'))
			expect(
				(
					await app.handleRequest(
						makeJsonRequest('/v1/chat/completions', {
							messages: [{ role: 'user', content: 'hi' }],
							stream,
						}),
					)
				).status,
			).toBe(422)
		}

		spy.mockResolvedValueOnce({
			result: {
				response: {
					id: 'chat-1',
					object: 'chat.completion',
					created: 1,
					model: 'realtime1-mini-thinker-4bit',
					choices: [
						{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' },
					],
				},
				audioDurationSec: 0,
				decodeMs: 5,
				warnings: ['chat_warn'],
			} satisfies NormalizedAudioChatResult,
			queueMs: 0,
		})
		const chatWarn = await app.handleRequest(
			makeJsonRequest('/v1/chat/completions', {
				messages: [{ role: 'user', content: 'hi' }],
			}),
		)
		expect(chatWarn.status).toBe(200)
		expect(chatWarn.headers.get('X-Kiwy-Warnings')).toBe('chat_warn')

		// Turn detection: decodeMs 0 + warnings + driver/budget/worker errors
		spy.mockResolvedValueOnce({
			result: {
				model: 'realtime1-mini-atd-8bit',
				durationSec: 0.5,
				chunkMs: 320,
				prerollChunks: 4,
				medianStepMs: 0,
				chunks: [],
				events: [],
				decodeMs: 0,
				warnings: ['td_warn'],
			} satisfies NormalizedTurnDetectionResult,
			queueMs: 0,
		})
		const tdOk = await app.handleRequest(
			makeFormRequest('/v1/audio/turn-detection', [['file', makeWavFile()]]),
		)
		expect(tdOk.status).toBe(200)
		expect(tdOk.headers.get('X-Kiwy-Warnings')).toBe('td_warn')

		for (const [mockFn, expectedStatus] of [
			[
				() =>
					spy.mockImplementationOnce(async (_m, task) => ({
						result: await task(stubCallCtx, stubDriver),
						queueMs: 0,
					})),
				500,
			],
			[() => spy.mockRejectedValueOnce(makeBudgetError()), 503],
			[() => spy.mockRejectedValueOnce(new WorkerHttpError(422, 'bad_audio', 'bad audio')), 422],
		] as const) {
			mockFn()
			expect(
				(
					await app.handleRequest(
						makeFormRequest('/v1/audio/turn-detection', [['file', makeWavFile()]]),
					)
				).status,
			).toBe(expectedStatus)
		}

		spy.mockRestore()
	})
})
