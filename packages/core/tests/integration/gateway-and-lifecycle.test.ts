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
		expect(modelsJson.data.some((m) => m.id === 'qwen3-forced-aligner-0.6b')).toBe(true)
		expect(modelsJson.data.some((m) => m.id === 'alignment/default')).toBe(true)
		expect(containsHostPathLeak(modelsJson, forbidden)).toBe(false)

		const aliasRes = await fetch(`${running.baseUrl}/v1/models/stt/default`)
		expect(aliasRes.status).toBe(200)
		expect(containsHostPathLeak(await aliasRes.json(), forbidden)).toBe(false)

		const alignAliasRes = await fetch(`${running.baseUrl}/v1/models/alignment/default`)
		expect(alignAliasRes.status).toBe(200)
		const alignAliasJson = (await alignAliasRes.json()) as {
			id: string
			kiwy: {
				task: string
				capabilities: { task: string; resolutionMs: number; maxDurationSec: number }
			}
		}
		expect(alignAliasJson.kiwy.task).toBe('alignment')
		expect(alignAliasJson.kiwy.capabilities.resolutionMs).toBe(80)
		expect(alignAliasJson.kiwy.capabilities.maxDurationSec).toBe(300)
		expect(containsHostPathLeak(alignAliasJson, forbidden)).toBe(false)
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
				seed: 42,
				max_tokens: 1024,
			}),
		})
		expect(res.status).toBe(200)
		expect(res.headers.get('Content-Type')).toBe('audio/wav')
		expect(res.headers.get('X-Audio-Sample-Rate')).toBe('44100')
		expect(res.headers.get('X-Kiwy-Model')).toBe('fish-drama-3')
		expect(res.headers.get('X-Kiwy-Hit-Max-Tokens')).toBe('false')
		expect(Number(res.headers.get('X-Kiwy-Generated-Frames'))).toBeGreaterThan(0)

		const bytes = new Uint8Array(await res.arrayBuffer())
		const parsed = parseWavBuffer(bytes)
		expect(parsed.sampleRate).toBe(44100)
		expect(parsed.durationMs).toBeGreaterThan(200)

		// Explicit pre-chunked array + hit_max_tokens observation
		const chunkRes = await fetch(`${running.baseUrl}/v1/audio/speech`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json', 'X-Kiwy-Caller': 'fish-drama-podcast' },
			body: JSON.stringify({
				model: 'tts/default',
				chunks: ['第一句显式预切分测试。', '第二句保持跨块音色连贯。'],
				voice: 'lizheng',
				seed: 99,
				max_tokens: 1,
			}),
		})
		expect(chunkRes.status).toBe(200)
		expect(chunkRes.headers.get('X-Kiwy-Hit-Max-Tokens')).toBe('true')
		expect(chunkRes.headers.get('X-Kiwy-Warnings')).toContain('hit_max_tokens')

		// Protocol-level guards: punctuation-only input/chunk, mutual exclusion, invalid seed/max_tokens
		for (const badBody of [
			{ model: 'tts/default', input: '。！？…' },
			{ model: 'tts/default', chunks: ['正常句子', '。'] },
			{ model: 'tts/default', input: 'a', chunks: ['a'] },
			{ model: 'tts/default', input: '正常句子', seed: 1.5 },
			{ model: 'tts/default', input: '正常句子', max_tokens: 0 },
		]) {
			const badRes = await fetch(`${running.baseUrl}/v1/audio/speech`, {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(badBody),
			})
			expect(badRes.status).toBe(400)
		}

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

	test('serves /v1/audio/alignments with units & text modes, task guard, >300s guard, and usage telemetry', async () => {
		const forbidden = getForbiddenHostRoots(running.app.paths)
		const wav = createSyntheticWav({ durationMs: 1200, sampleRate: 16000 })

		const unitsForm = new FormData()
		unitsForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'sample.wav')
		unitsForm.append('units', JSON.stringify(['hello', 'speedo', '世', '界']))
		const unitsRes = await fetch(`${running.baseUrl}/v1/audio/alignments`, {
			method: 'POST',
			headers: {
				Authorization: 'Bearer sk-ignored',
				'X-Kiwy-Caller': 'speedo-align',
			},
			body: unitsForm,
		})
		expect(unitsRes.status).toBe(200)
		expect(unitsRes.headers.get('X-Kiwy-Model')).toBe('qwen3-forced-aligner-0.6b')
		expect(Number(unitsRes.headers.get('X-Decode-Ms'))).toBeGreaterThan(0)
		const alignJson = (await unitsRes.json()) as {
			task: string
			model: string
			duration: number
			resolutionMs: number
			speechOnsetMs: number | null
			speechOffsetMs: number | null
			words: Array<{ unit: string; startMs: number; endMs: number }>
			diagnostics: {
				unitCount: number
				zeroDurationCount: number
				clampedCount: number
				monotonicRepaired: boolean
				healthScore: number
			}
		}
		expect(alignJson.task).toBe('align')
		expect(alignJson.model).toBe('qwen3-forced-aligner-0.6b')
		expect(alignJson.resolutionMs).toBe(80)
		expect(alignJson.words.map((w) => w.unit)).toEqual(['hello', 'speedo', '世', '界'])
		expect(alignJson.diagnostics.unitCount).toBe(4)
		expect(alignJson.diagnostics.monotonicRepaired).toBe(false)
		expect(alignJson.speechOnsetMs).toBeGreaterThanOrEqual(0)
		expect(alignJson.speechOffsetMs).toBeGreaterThan(0)
		expect(containsHostPathLeak(alignJson, forbidden)).toBe(false)

		// Non-alignment model must return 400
		const wrongModelForm = new FormData()
		wrongModelForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 's.wav')
		wrongModelForm.append('model', 'whisper-large-v3-turbo')
		wrongModelForm.append('text', 'hello world')
		const wrongModelRes = await fetch(`${running.baseUrl}/v1/audio/alignments`, {
			method: 'POST',
			body: wrongModelForm,
		})
		expect(wrongModelRes.status).toBe(400)
		expect(((await wrongModelRes.json()) as { error: { code: string } }).error.code).toBe(
			'invalid_model_task',
		)

		// >300s audio guard must return 400 audio_too_long
		const longWav = createSyntheticWav({ durationMs: 301_000, sampleRate: 8000 })
		const longForm = new FormData()
		longForm.append('file', new Blob([new Uint8Array(longWav)], { type: 'audio/wav' }), 'long.wav')
		longForm.append('units', JSON.stringify(['hello']))
		const longRes = await fetch(`${running.baseUrl}/v1/audio/alignments`, {
			method: 'POST',
			body: longForm,
		})
		expect(longRes.status).toBe(400)
		const longErr = (await longRes.json()) as { error: { code: string; maxDurationSec: number } }
		expect(longErr.error.code).toBe('audio_too_long')
		expect(longErr.error.maxDurationSec).toBe(300)

		const usageRes = await fetch(`${running.baseUrl}/api/usage/events?caller=speedo-align`)
		const usage = (await usageRes.json()) as {
			events: Array<{ task: string; modelId: string; aliasUsed: string | null; status: string }>
		}
		expect(usage.events.length).toBe(1)
		expect(usage.events[0]?.task).toBe('alignment')
		expect(usage.events[0]?.modelId).toBe('qwen3-forced-aligner-0.6b')
		expect(usage.events[0]?.aliasUsed).toBe('alignment/default')
		expect(usage.events[0]?.status).toBe('ok')
	})

	test('serves /v1/audio/decisions, /v1/audio/diarization, and WS /v1/audio/diarization/realtime', async () => {
		const forbidden = getForbiddenHostRoots(running.app.paths)
		const wav = createSyntheticWav({ durationMs: 1200, sampleRate: 16000 })

		// Audio Decision batch queries (choice array & map, noul default & map, score with criteria & scoreValues)
		const decForm = new FormData()
		decForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'turn.wav')
		decForm.append(
			'queries',
			JSON.stringify([
				{ id: 'emotion', task: 'choice', question: 'Emotion?', criteria: ['Neutral', 'Happy'] },
				{
					id: 'intent',
					task: 'choice',
					question: 'Intent?',
					criteria: { ask: 'Asking a question', inform: null },
				},
				{ id: 'conflict', task: 'noul', question: 'Any conflict?' },
				{
					id: 'urgency',
					task: 'noul',
					question: 'Is it urgent?',
					criteria: { true: 'Speaker sounds urgent', false: 'Speaker sounds calm' },
				},
				{
					id: 'clarity',
					task: 'score',
					question: 'Clarity?',
					criteria: ['Low', 'Medium', 'High'],
					scoreValues: [1, 2, 3],
				},
			]),
		)
		const decRes = await fetch(`${running.baseUrl}/v1/audio/decisions`, {
			method: 'POST',
			headers: { 'X-Kiwy-Caller': 'roso' },
			body: decForm,
		})
		expect(decRes.status).toBe(200)
		expect(decRes.headers.get('X-Kiwy-Model')).toBe('qwen-audio-3.1-jev-4bit')
		const decJson = (await decRes.json()) as {
			task: string
			model: string
			results: Array<{ id: string; task: string; choice?: string; noul?: number; score?: number }>
		}
		expect(decJson.task).toBe('audio_decision')
		expect(decJson.results.length).toBe(5)
		expect(decJson.results[0]?.choice).toBe('Neutral')
		expect(decJson.results[1]?.choice).toBe('ask')
		expect(typeof decJson.results[2]?.noul).toBe('number')
		expect(typeof decJson.results[3]?.noul).toBe('number')
		expect(decJson.results[4]?.score).toBe(2)
		expect(containsHostPathLeak(decJson, forbidden)).toBe(false)

		const invalidScoreForm = new FormData()
		invalidScoreForm.append(
			'file',
			new Blob([new Uint8Array(wav)], { type: 'audio/wav' }),
			'turn.wav',
		)
		invalidScoreForm.append(
			'queries',
			JSON.stringify([{ id: 'clarity', task: 'score', question: 'Clarity?' }]),
		)
		const invalidScoreRes = await fetch(`${running.baseUrl}/v1/audio/decisions`, {
			method: 'POST',
			body: invalidScoreForm,
		})
		expect(invalidScoreRes.status).toBe(400)
		const invalidScoreJson = (await invalidScoreRes.json()) as { error: { code: string } }
		expect(invalidScoreJson.error.code).toBe('invalid_queries')

		const mismatchScoreForm = new FormData()
		mismatchScoreForm.append(
			'file',
			new Blob([new Uint8Array(wav)], { type: 'audio/wav' }),
			'turn.wav',
		)
		mismatchScoreForm.append(
			'queries',
			JSON.stringify([
				{
					id: 'clarity',
					task: 'score',
					question: 'Clarity?',
					criteria: ['Low', 'High'],
					scoreValues: [1, 2, 3],
				},
			]),
		)
		const mismatchScoreRes = await fetch(`${running.baseUrl}/v1/audio/decisions`, {
			method: 'POST',
			body: mismatchScoreForm,
		})
		expect(mismatchScoreRes.status).toBe(400)
		const mismatchScoreJson = (await mismatchScoreRes.json()) as { error: { code: string } }
		expect(mismatchScoreJson.error.code).toBe('invalid_queries')

		// Batch Diarization
		const diarForm = new FormData()
		diarForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'meeting.wav')
		diarForm.append('prefix', 'speaker')
		const diarRes = await fetch(`${running.baseUrl}/v1/audio/diarization`, {
			method: 'POST',
			headers: { 'X-Kiwy-Caller': 'roso' },
			body: diarForm,
		})
		expect(diarRes.status).toBe(200)
		expect(diarRes.headers.get('X-Kiwy-Model')).toBe('nemotron-3-diarization-8bit')
		const diarJson = (await diarRes.json()) as {
			task: string
			sampleRate: number
			samples: number
			speakers: string[]
			activity: Array<[number, number, string]>
			assignments: Array<[string, string | null]>
		}
		expect(diarJson.task).toBe('diarization')
		expect(diarJson.sampleRate).toBe(16000)
		expect(diarJson.speakers).toEqual(['speaker-1', 'speaker-2'])
		expect(diarJson.activity.length).toBe(2)
		expect(diarJson.assignments.length).toBe(2)
		expect(containsHostPathLeak(diarJson, forbidden)).toBe(false)

		// Realtime WebSocket Diarization (mock in-process streaming + duplicate PCM trimming)
		const wsUrl = `${running.baseUrl.replace('http://', 'ws://')}/v1/audio/diarization/realtime?session_id=mtg-1&sampleRate=16000&prefix=speaker`
		const received: Array<Record<string, unknown>> = []
		await new Promise<void>((resolve, reject) => {
			const ws = new WebSocket(wsUrl)
			const chunk = new Uint8Array(8 + 16000) // 500ms PCM16 at 16kHz (8000 samples)
			new DataView(chunk.buffer).setBigUint64(0, 1000n, true)
			const dupChunk = new Uint8Array(8 + 16000)
			new DataView(dupChunk.buffer).setBigUint64(0, 1000n, true)
			const partialOverlapChunk = new Uint8Array(8 + 16000) // 5000..13000 -> trims to 9000..13000
			new DataView(partialOverlapChunk.buffer).setBigUint64(0, 5000n, true)
			ws.onopen = () => {
				ws.send(chunk)
				ws.send(dupChunk)
				ws.send(partialOverlapChunk)
				ws.send(JSON.stringify({ type: 'reset' }))
				ws.send(JSON.stringify({ type: 'flush' }))
			}
			ws.onmessage = (event) => {
				const ev = JSON.parse(String(event.data)) as Record<string, unknown>
				received.push(ev)
				if (ev.type === 'flushed') {
					ws.close(1000)
				}
			}
			ws.onclose = () => resolve()
			ws.onerror = () => reject(new Error('realtime diarization ws failed'))
		})

		const batches = received.filter((e) => e.type === 'batch') as Array<{
			type: string
			seq: number
			lo: number
			hi: number
			activity: Array<[number, number, string]>
			assignments: Array<[string, string | null]>
		}>
		expect(batches.length).toBe(2)
		expect(batches[0]?.seq).toBe(1)
		expect(batches[0]?.lo).toBe(1000)
		expect(batches[0]?.hi).toBe(9000)
		expect(batches[0]?.activity).toEqual([[1000, 9000, 'e0:s0']])
		expect(batches[0]?.assignments).toEqual([['e0:s0', 'speaker-1']])
		// Duplicate chunk dropped; partial overlap 5000..13000 trimmed cleanly to 9000..13000
		expect(batches[1]?.seq).toBe(2)
		expect(batches[1]?.lo).toBe(9000)
		expect(batches[1]?.hi).toBe(13000)
		expect(received.some((e) => e.type === 'reset_ok')).toBe(true)
		expect(received.some((e) => e.type === 'flushed')).toBe(true)
		expect(containsHostPathLeak(received, forbidden)).toBe(false)
	})

	test('supports Fish S2 Pro TTS (tts/fast) and Thinker /v1/chat/completions (sync + SSE)', async () => {
		const forbidden = getForbiddenHostRoots(running.app.paths)

		// 1. Fish S2 Pro via tts/fast alias
		const s2Res = await fetch(`${running.baseUrl}/v1/audio/speech`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json', 'X-Kiwy-Caller': 'kiwy-test' },
			body: JSON.stringify({
				model: 'tts/fast',
				voice: 'lizheng',
				input: 'Hello from Fish S2 Pro.',
				response_format: 'wav',
			}),
		})
		expect(s2Res.status).toBe(200)
		expect(s2Res.headers.get('X-Kiwy-Model')).toBe('fish-s2-pro')
		expect(s2Res.headers.get('X-Audio-Sample-Rate')).toBe('44100')

		// 2. Thinker non-streaming /v1/chat/completions with input_audio WAV
		const wav = createSyntheticWav({ durationMs: 800, sampleRate: 16000 })
		const audioB64 = Buffer.from(wav).toString('base64')
		const chatRes = await fetch(`${running.baseUrl}/v1/chat/completions`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json', 'X-Kiwy-Caller': 'roso' },
			body: JSON.stringify({
				model: 'audio-chat/default',
				messages: [
					{ role: 'system', content: 'Be brief.' },
					{
						role: 'user',
						content: [
							{ type: 'input_audio', input_audio: { data: audioB64, format: 'wav' } },
							{ type: 'text', text: 'Summarize the speaker intent.' },
						],
					},
				],
				chat_template_kwargs: { enable_thinking: true },
				temperature: 0.6,
				max_tokens: 128,
			}),
		})
		expect(chatRes.status).toBe(200)
		expect(chatRes.headers.get('X-Kiwy-Model')).toBe('realtime1-mini-thinker-4bit')
		const chatJson = (await chatRes.json()) as {
			object: string
			model: string
			choices: Array<{ message: { content: string } }>
		}
		expect(chatJson.object).toBe('chat.completion')
		expect(chatJson.model).toBe('realtime1-mini-thinker-4bit')
		expect(chatJson.choices[0]?.message.content).toContain('<think>')
		expect(containsHostPathLeak(chatJson, forbidden)).toBe(false)

		// 3. Thinker streaming SSE /v1/chat/completions
		const sseRes = await fetch(`${running.baseUrl}/v1/chat/completions`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json', 'X-Kiwy-Caller': 'roso' },
			body: JSON.stringify({
				model: 'audio-chat/default',
				messages: [{ role: 'user', content: 'Stream a quick reply.' }],
				stream: true,
				chat_template_kwargs: { enable_thinking: false },
			}),
		})
		expect(sseRes.status).toBe(200)
		expect(sseRes.headers.get('Content-Type')).toContain('text/event-stream')
		const sseText = await sseRes.text()
		expect(sseText).toContain('chat.completion.chunk')
		expect(sseText).toContain('data: [DONE]')

		// 4. Guards: wrong model task, bad JSON, and smoke checks
		const wrongTaskRes = await fetch(`${running.baseUrl}/v1/chat/completions`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({
				model: 'stt/default',
				messages: [{ role: 'user', content: 'hi' }],
			}),
		})
		expect(wrongTaskRes.status).toBe(400)

		const badJsonRes = await fetch(`${running.baseUrl}/v1/chat/completions`, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: '{invalid',
		})
		expect(badJsonRes.status).toBe(400)

		const smokeS2 = await running.app.runSmokeForModel('fish-s2-pro')
		expect(smokeS2.ok).toBe(true)
		const smokeThinker = await running.app.runSmokeForModel('realtime1-mini-thinker-4bit')
		expect(smokeThinker.ok).toBe(true)
		expect(smokeThinker.task).toBe('audio_chat')

		// 5. ATD Batch + Realtime WebSocket (/v1/audio/turn-detection & /realtime)
		const atdForm = new FormData()
		atdForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'call.wav')
		const atdRes = await fetch(`${running.baseUrl}/v1/audio/turn-detection`, {
			method: 'POST',
			headers: { 'X-Kiwy-Caller': 'roso' },
			body: atdForm,
		})
		expect(atdRes.status).toBe(200)
		expect(atdRes.headers.get('X-Kiwy-Model')).toBe('realtime1-mini-atd-8bit')
		const atdJson = (await atdRes.json()) as {
			task: string
			chunks: Array<{ token: string }>
			events: Array<{ type: string }>
		}
		expect(atdJson.task).toBe('turn_detection')
		expect(atdJson.chunks.length).toBeGreaterThan(0)
		expect(containsHostPathLeak(atdJson, forbidden)).toBe(false)

		const atdWsUrl = `${running.baseUrl.replace('http://', 'ws://')}/v1/audio/turn-detection/realtime?sr=16000&preroll_chunks=4`
		const atdMsgs: Array<Record<string, unknown>> = []
		await new Promise<void>((resolve, reject) => {
			const ws = new WebSocket(atdWsUrl)
			const pcmChunk = new Uint8Array(5360 * 2)
			ws.onopen = () => {
				ws.send(JSON.stringify({ type: 'playing', value: false }))
				ws.send(pcmChunk)
				ws.send(JSON.stringify({ type: 'reset' }))
				ws.send(JSON.stringify({ type: 'ping' }))
			}
			ws.onmessage = (event) => {
				const ev = JSON.parse(String(event.data)) as Record<string, unknown>
				atdMsgs.push(ev)
				if (ev.type === 'pong') {
					ws.close(1000)
				}
			}
			ws.onclose = () => resolve()
			ws.onerror = () => reject(new Error('realtime atd ws failed'))
		})
		expect(atdMsgs.some((m) => m.type === 'tick' && m.token === 'taken')).toBe(true)
		expect(atdMsgs.some((m) => m.type === 'reset_ok')).toBe(true)
		expect(atdMsgs.some((m) => m.type === 'pong')).toBe(true)
		expect(containsHostPathLeak(atdMsgs, forbidden)).toBe(false)

		const smokeAtd = await running.app.runSmokeForModel('realtime1-mini-atd-8bit')
		expect(smokeAtd.ok).toBe(true)
		expect(smokeAtd.task).toBe('turn_detection')
	})
})
