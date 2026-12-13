import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { containsHostPathLeak } from '@kiwy/shared'
import { createSyntheticWav, parseWavBuffer } from '../../src/audio/wav.ts'
import { getForbiddenHostRoots } from '../../src/home.ts'
import { type RunningKiwyServer, startKiwyServer } from '../../src/server/server.ts'
import { getKiwyVersion } from '../../src/version.ts'

describe('L3 Integration: live Bun loopback server, OpenAI /v1/*, and zero path leakage', () => {
	let tempDir: string
	let running: RunningKiwyServer

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), 'kiwy-l3-int-'))
		running = startKiwyServer({
			homeDir: join(tempDir, 'home'),
			host: '127.0.0.1',
			port: 0,
			mockWorkers: true,
		})
	})

	afterEach(async () => {
		await running.stop()
		rmSync(tempDir, { recursive: true, force: true })
	})

	test('exposes /api/live with exact package.json version and /v1/models without host path leaks', async () => {
		const forbidden = getForbiddenHostRoots(running.app.paths)

		const liveRes = await fetch(`${running.baseUrl}/api/live`)
		expect(liveRes.status).toBe(200)
		const live = (await liveRes.json()) as { ok: boolean; version: string; mockWorkers: boolean }
		expect(live.ok).toBe(true)
		expect(live.version).toBe(getKiwyVersion())
		expect(live.mockWorkers).toBe(true)

		// OpenAI SDK Bearer header must be silently accepted
		const modelsRes = await fetch(`${running.baseUrl}/v1/models`, {
			headers: { Authorization: 'Bearer sk-local-ignored' },
		})
		expect(modelsRes.status).toBe(200)
		const modelsJson = (await modelsRes.json()) as {
			object: string
			data: Array<{ id: string; kiwy: { task: string } }>
		}
		expect(modelsJson.object).toBe('list')
		expect(modelsJson.data.some((m) => m.id === 'whisper-large-v3-turbo')).toBe(true)
		expect(modelsJson.data.some((m) => m.id === 'stt/default')).toBe(true)
		expect(containsHostPathLeak(modelsJson, forbidden)).toBe(false)

		const aliasRes = await fetch(`${running.baseUrl}/v1/models/stt/default`)
		expect(aliasRes.status).toBe(200)
		expect(containsHostPathLeak(await aliasRes.json(), forbidden)).toBe(false)
	})

	test('serves /v1/audio/transcriptions with honest warnings and records usage telemetry', async () => {
		const wav = createSyntheticWav({ durationMs: 600, sampleRate: 16000 })
		const form = new FormData()
		form.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'sample.wav')
		form.append('model', 'cohere-transcribe-2.0')
		form.append('prompt', 'Kiwy hotword')
		form.append('response_format', 'verbose_json')

		const res = await fetch(`${running.baseUrl}/v1/audio/transcriptions`, {
			method: 'POST',
			headers: {
				Authorization: 'Bearer sk-ignored',
				'X-Kiwy-Caller': 'speedo-eval',
			},
			body: form,
		})
		expect(res.status).toBe(200)
		expect(res.headers.get('X-Kiwy-Model')).toBe('cohere-transcribe-2.0')
		expect(res.headers.get('X-Kiwy-Warnings')).toContain('prompt_ignored')
		expect(Number(res.headers.get('X-Decode-Ms'))).toBeGreaterThan(0)

		const body = (await res.json()) as { text: string; words: unknown[] }
		expect(body.text.length).toBeGreaterThan(0)
		expect(Array.isArray(body.words)).toBe(true)

		// Batch model must honestly reject realtime streaming
		const streamRes = await fetch(
			`${running.baseUrl}/v1/audio/transcriptions/realtime?model=cohere-transcribe-2.0`,
		)
		expect(streamRes.status).toBe(400)
		const streamErr = (await streamRes.json()) as { error: { code: string } }
		expect(streamErr.error.code).toBe('streaming_not_supported')

		const usageRes = await fetch(`${running.baseUrl}/api/usage/events?caller=speedo-eval`)
		const usage = (await usageRes.json()) as {
			events: Array<{ modelId: string; warnings: string[] }>
		}
		expect(usage.events.length).toBe(1)
		expect(usage.events[0]?.warnings).toContain('prompt_ignored')
	})

	test('serves /v1/audio/speech preserving native 44100 Hz sample rate and guarding long inputs', async () => {
		const res = await fetch(`${running.baseUrl}/v1/audio/speech`, {
			method: 'POST',
			headers: {
				'Content-Type': 'application/json',
				'X-Kiwy-Caller': 'his.fm',
			},
			body: JSON.stringify({
				model: 'tts/default',
				input: '欢迎收听本地高保真语音合成测试。',
				voice: 'lizheng',
				response_format: 'wav',
			}),
		})
		expect(res.status).toBe(200)
		expect(res.headers.get('Content-Type')).toBe('audio/wav')
		expect(res.headers.get('X-Audio-Sample-Rate')).toBe('44100')
		expect(res.headers.get('X-Kiwy-Model')).toBe('fish-drama-3')

		const bytes = new Uint8Array(await res.arrayBuffer())
		const parsed = parseWavBuffer(bytes)
		expect(parsed.sampleRate).toBe(44100)
		expect(parsed.durationMs).toBeGreaterThan(200)

		// Exceeding maxSyncTokens (160) must return 400 input_too_long_for_sync
		const tooLong = await fetch(`${running.baseUrl}/v1/audio/speech`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({
				model: 'fish-drama-3',
				input: '长文本测试'.repeat(60),
				voice: 'lizheng',
			}),
		})
		expect(tooLong.status).toBe(400)
		const errBody = (await tooLong.json()) as { error: { code: string } }
		expect(errBody.error.code).toBe('input_too_long_for_sync')
	})

	test('runs async longform TTS job end-to-end with local STT verification and Range download', async () => {
		const submit = await fetch(`${running.baseUrl}/api/jobs/tts`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({
				model: 'fish-drama-3',
				voice: 'lizheng',
				verifySttModel: 'stt/default',
				preset: 'podcast-target-v2',
				input: '第一段节目开场白。第二段介绍统一本地权重管理。第三段感谢收听。',
				maxChunkChars: 18,
			}),
		})
		expect(submit.status).toBe(202)
		const { job } = (await submit.json()) as { job: { id: string } }

		const finished = await running.app.jobs.waitForJob(job.id)
		expect(finished?.status).toBe('completed')
		expect(finished?.artifacts).toContain('master.wav')
		expect(finished?.artifacts).toContain('verify.json')

		const rangeRes = await fetch(`${running.baseUrl}/api/jobs/${job.id}/artifacts/master.wav`, {
			headers: { Range: 'bytes=0-43' },
		})
		expect(rangeRes.status).toBe(206)
		expect((await rangeRes.arrayBuffer()).byteLength).toBe(44)
	})
})
