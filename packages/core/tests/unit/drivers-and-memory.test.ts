import { describe, expect, test } from 'bun:test'
import { createSyntheticWav } from '../../src/audio/wav.ts'
import { BUILTIN_CATALOG, findCatalogSpecByAssetId } from '../../src/catalog.ts'
import type { ModelRow, RuntimeRow } from '../../src/db/database.ts'
import {
	FishDramaDriver,
	MlxAudioAlignerDriver,
	MlxAudioSttDriver,
	MlxAudioTtsDriver,
	MlxWhisperDriver,
} from '../../src/drivers/http-drivers.ts'
import { DriverRegistry } from '../../src/drivers/registry.ts'
import {
	WorkerHttpError,
	estimateTokenCount,
	evaluateSttWarnings,
	formatSrt,
	formatVtt,
	normalizeSttLanguage,
	parseAlignmentUnits,
} from '../../src/drivers/types.ts'
import { resolveKiwyHome } from '../../src/home.ts'
import {
	parseMemoryPressureFreeBytes,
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
		const fish = new FishDramaDriver(async (url) => {
			if (String(url).endsWith('/internal/unload')) return new Response(null, { status: 204 })
			return new Response(new Uint8Array(ttsWav), {
				status: 200,
				headers: { 'X-Decode-Ms': '42.0' },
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
			{ input: 'hello', speed: 1.0 },
			{
				runtime: sampleRuntime,
				model: sampleSttModel,
				weightAbsDir: '/tmp/fish',
				baseUrl: 'http://127.0.0.1:18183',
			},
		)
		expect(ttsRes.sampleRate).toBe(44100)
		expect(ttsRes.decodeMs).toBe(42)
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
		const mockReg = new DriverRegistry({ forceMock: true })
		expect(mockReg.resolve('mlx-whisper').kind).toBe('mock')
		expect(mockReg.resolve('mlx-audio-aligner').kind).toBe('mock')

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
	})

	test('parses macOS vm_stat and sysctl swap usage cleanly', () => {
		const sampleVmStat = [
			'Mach Virtual Memory Statistics: (page size of 16384 bytes)',
			'Pages free:                               100000.',
			'Pages active:                             200000.',
			'Pages inactive:                            50000.',
			'Pages speculative:                         10000.',
			'Pages purgeable:                            5000.',
		].join('\n')
		const parsed = parseVmStatOutput(sampleVmStat, 128 * 1024 ** 3)
		expect(parsed.availableMemBytes).toBe(165000 * 16384)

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
				if (cmd === 'memory_pressure') return 'System-wide memory free percentage: 45%'
				return sampleVmStat
			}).swapUsedBytes,
		).toBe(0)
		expect(
			parseMemoryPressureFreeBytes('System-wide memory free percentage: 50%', 100 * 1024 ** 3),
		).toBe(50 * 1024 ** 3)
		expect(parseMemoryPressureFreeBytes('no match', 1024)).toBe(0)
		expect(getKiwyVersion('/tmp')).toBe('0.0.0')
	})
})
