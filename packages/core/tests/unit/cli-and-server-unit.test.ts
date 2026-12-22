import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { createSyntheticWav } from '../../src/audio/wav.ts'
import { runCli } from '../../src/cli/runner.ts'
import {
	DEFAULT_IDLE_CHECK_INTERVAL_MS,
	defaultTranscodeAudio,
	KiwyApp,
	startKiwyServer,
} from '../../src/server/server.ts'
import { getKiwyVersion } from '../../src/version.ts'

describe('CLI runner and KiwyApp HTTP handlers (unit)', () => {
	let tempDir: string
	let homeDir: string

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), 'kiwy-cli-srv-'))
		homeDir = join(tempDir, 'home')
	})

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true })
	})

	test('runs CLI commands cleanly in isolated mock home', async () => {
		const help = await runCli(['--help'], { homeDir, mockWorkers: true })
		expect(help.exitCode).toBe(0)
		expect(help.stdout).toContain('kiwy serve')

		const ver = await runCli(['--version'], { homeDir, mockWorkers: true })
		expect(ver.exitCode).toBe(0)
		expect(ver.stdout).toBe(getKiwyVersion())

		const status = await runCli(['status'], { homeDir, mockWorkers: true })
		expect(status.exitCode).toBe(0)
		expect(status.stdout).toContain('Models:')

		const models = await runCli(['models'], { homeDir, mockWorkers: true })
		expect(models.stdout).toContain('whisper-large-v3-turbo')
		expect(models.stdout).toContain('qwen3-forced-aligner-0.6b')
		expect(models.stdout).toContain('alignment/default')

		const weightsList = await runCli(['weights', 'list'], { homeDir, mockWorkers: true })
		expect(weightsList.stdout).toContain('mock-whisper-turbo')

		const verify = await runCli(['weights', 'verify', 'mock-whisper-turbo'], {
			homeDir,
			mockWorkers: true,
		})
		expect(verify.exitCode).toBe(0)
		expect(verify.stdout).toContain('OK')

		const gc = await runCli(['weights', 'gc'], { homeDir, mockWorkers: true })
		expect(gc.exitCode).toBe(0)
		expect(gc.stdout).toContain('GC reclaimed')

		const voices = await runCli(['voices'], { homeDir, mockWorkers: true })
		expect(voices.stdout).toContain('lizheng')

		const smoke = await runCli(['smoke', 'whisper-large-v3-turbo'], { homeDir, mockWorkers: true })
		expect(smoke.exitCode).toBe(0)
		expect(smoke.stdout).toContain('[PASS]')

		const smokeAll = await runCli(['smoke', '--all'], { homeDir, mockWorkers: true })
		expect(smokeAll.exitCode).toBe(0)
		expect(smokeAll.stdout).toContain('fish-drama-3')
		expect(smokeAll.stdout).toContain('qwen3-forced-aligner-0.6b')

		const mig = await runCli(['migrate-legacy', '--dry-run'], {
			homeDir,
			userHomeDir: join(tempDir, 'empty-user'),
			mockWorkers: true,
		})
		expect(mig.exitCode).toBe(0)
		expect(mig.stdout).toContain('DRY RUN')

		const unknown = await runCli(['does-not-exist'], { homeDir, mockWorkers: true })
		expect(unknown.exitCode).toBe(1)

		const verifyMissing = await runCli(['weights', 'verify'], { homeDir, mockWorkers: true })
		expect(verifyMissing.exitCode).toBe(1)
		const delMissing = await runCli(['weights', 'delete'], { homeDir, mockWorkers: true })
		expect(delMissing.exitCode).toBe(1)
		const delOk = await runCli(['weights', 'delete', 'mock-cohere-transcribe'], {
			homeDir,
			mockWorkers: true,
		})
		expect(delOk.exitCode).toBe(0)

		const emptyHome = join(tempDir, 'empty-kiwy')
		expect((await runCli(['models'], { homeDir: emptyHome, mockWorkers: false })).stdout).toContain(
			'No models',
		)
		expect(
			(await runCli(['weights', 'list'], { homeDir: emptyHome, mockWorkers: false })).stdout,
		).toContain('No weight assets')
		expect((await runCli(['voices'], { homeDir: emptyHome, mockWorkers: false })).stdout).toContain(
			'No voice profiles',
		)

		let startedPort = 0
		const serve = await runCli(['serve', '--port', '0', '--mock'], {
			homeDir,
			mockWorkers: true,
			onServeStarted: ({ port, stop }) => {
				startedPort = port
				void stop()
			},
		})
		expect(serve.exitCode).toBe(0)
		expect(startedPort).toBeGreaterThan(0)

		const serveWait = await runCli(['serve', '--port', '0', '--mock'], {
			homeDir,
			mockWorkers: true,
			waitForShutdown: async (stop) => {
				await stop()
			},
		})
		expect(serveWait.exitCode).toBe(0)
	})

	test('refuses non-loopback bind host and covers HTTP control plane + static serving', async () => {
		expect(() => startKiwyServer({ homeDir, host: '0.0.0.0', port: 0, mockWorkers: true })).toThrow(
			'loopback-only',
		)

		const staticDir = join(tempDir, 'dist')
		mkdirSync(staticDir, { recursive: true })
		writeFileSync(join(staticDir, 'index.html'), '<!doctype html><html><body>Kiwy UI</body></html>')
		writeFileSync(join(staticDir, 'app.js'), 'console.log("ok")')

		const app = new KiwyApp({
			homeDir,
			mockWorkers: true,
			staticDir,
			checkRemoteRevision: async () => 'rev-remote-9',
			transcodeAudio: (wav, fmt) =>
				fmt === 'mp3' ? new Uint8Array([0x49, 0x44, 0x33, 0x03]) : wav,
		})

		try {
			// Static SPA serving & asset MIME types
			const htmlRes = await app.handleRequest(new Request('http://127.0.0.1/models'))
			expect(htmlRes.status).toBe(200)
			expect(await htmlRes.text()).toContain('Kiwy UI')
			const jsRes = await app.handleRequest(new Request('http://127.0.0.1/app.js'))
			expect(jsRes.headers.get('Content-Type')).toContain('javascript')
			for (const [asset, mime] of [
				['style.css', 'text/css'],
				['logo.svg', 'image/svg+xml'],
				['logo.png', 'image/png'],
				['favicon.ico', 'image/x-icon'],
				['meta.json', 'application/json'],
				['font.woff2', 'font/woff2'],
				['raw.bin', 'application/octet-stream'],
			] as const) {
				writeFileSync(join(staticDir, asset), 'x')
				const res = await app.handleRequest(new Request(`http://127.0.0.1/${asset}`))
				expect(res.status).toBe(200)
				expect(res.headers.get('Content-Type')).toContain(mime)
			}

			// Health & resources
			const liveRes = await app.handleRequest(new Request('http://127.0.0.1/api/live'))
			expect(liveRes.status).toBe(200)
			const sysRes = await app.handleRequest(new Request('http://127.0.0.1/api/system/resources'))
			expect(sysRes.status).toBe(200)

			// Models CRUD & Aliases CRUD
			const modelsRes = await app.handleRequest(new Request('http://127.0.0.1/api/models'))
			expect(modelsRes.status).toBe(200)
			const patchModelRes = await app.handleRequest(
				new Request('http://127.0.0.1/api/models/cohere-transcribe-2.0', {
					method: 'PATCH',
					body: JSON.stringify({ displayName: 'Cohere 2 Updated' }),
				}),
			)
			expect(patchModelRes.status).toBe(200)

			const putAlias = await app.handleRequest(
				new Request('http://127.0.0.1/api/aliases/stt/custom', {
					method: 'PUT',
					body: JSON.stringify({ targetModelId: 'whisper-large-v3-turbo', description: 'Custom' }),
				}),
			)
			expect(putAlias.status).toBe(200)
			const delAlias = await app.handleRequest(
				new Request('http://127.0.0.1/api/aliases/stt/custom', { method: 'DELETE' }),
			)
			expect(delAlias.status).toBe(200)

			// Runtimes actions + logs
			for (const action of ['start', 'smoke', 'unload', 'restart', 'stop'] as const) {
				const r = await app.handleRequest(
					new Request(`http://127.0.0.1/api/runtimes/mock-stt-rt/${action}`, { method: 'POST' }),
				)
				expect(r.status).toBe(200)
			}
			const logsRes = await app.handleRequest(
				new Request('http://127.0.0.1/api/runtimes/mock-stt-rt/logs'),
			)
			expect(logsRes.status).toBe(200)

			// Weights check-update, verify, gc, install, upgrade, delete-preview, delete
			const srcV1 = join(tempDir, 'w-v1')
			const srcV2 = join(tempDir, 'w-v2')
			mkdirSync(srcV1, { recursive: true })
			mkdirSync(srcV2, { recursive: true })
			writeFileSync(join(srcV1, 'w.bin'), 'v1')
			writeFileSync(join(srcV2, 'w.bin'), 'v2-new')

			const installRes = await app.handleRequest(
				new Request('http://127.0.0.1/api/weights/install', {
					method: 'POST',
					body: JSON.stringify({
						id: 'temp-weight',
						displayName: 'Temp',
						sourceRepo: 'local/temp',
						sourceDir: srcV1,
						revision: 'r1',
						license: 'MIT',
					}),
				}),
			)
			expect(installRes.status).toBe(201)

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/weights/temp-weight/verify', { method: 'POST' }),
					)
				).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/weights/temp-weight/check-update', {
							method: 'POST',
						}),
					)
				).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/weights/temp-weight/upgrade', {
							method: 'POST',
							body: JSON.stringify({ newRevision: 'r2', sourceDir: srcV2 }),
						}),
					)
				).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/weights/temp-weight/delete-preview'),
					)
				).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/weights/temp-weight', { method: 'DELETE' }),
					)
				).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/weights/gc', { method: 'POST' }),
					)
				).status,
			).toBe(200)

			// STT all formats + TTS mp3 transcode + realtime streaming guard + usage summary
			const wav = createSyntheticWav({ durationMs: 400, sampleRate: 16000 })
			for (const fmt of ['json', 'verbose_json', 'text', 'srt', 'vtt']) {
				const form = new FormData()
				form.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'clip.wav')
				form.append('model', 'stt/default')
				form.append('response_format', fmt)
				const sttRes = await app.handleRequest(
					new Request('http://127.0.0.1/v1/audio/transcriptions', { method: 'POST', body: form }),
				)
				expect(sttRes.status).toBe(200)
			}

			const rtBlocked = await app.handleRequest(
				new Request('http://127.0.0.1/v1/audio/transcriptions/realtime?model=stt/default'),
			)
			expect(rtBlocked.status).toBe(400)

			const mp3Res = await app.handleRequest(
				new Request('http://127.0.0.1/v1/audio/speech', {
					method: 'POST',
					body: JSON.stringify({
						model: 'tts/default',
						input: '你好',
						voice: 'lizheng',
						response_format: 'mp3',
					}),
				}),
			)
			expect(mp3Res.status).toBe(200)
			expect(mp3Res.headers.get('Content-Type')).toBe('audio/mpeg')

			// Forced alignment: units, text, warnings, non-alignment guard, >300s guard & runtime smoke
			const alignUnitsForm = new FormData()
			alignUnitsForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'u.wav')
			alignUnitsForm.append('units', JSON.stringify(['hello', '世', '界']))
			alignUnitsForm.append('text', 'ignored fallback')
			const alignUnitsRes = await app.handleRequest(
				new Request('http://127.0.0.1/v1/audio/alignments', {
					method: 'POST',
					headers: { 'X-Kiwy-Caller': 'speedo-align' },
					body: alignUnitsForm,
				}),
			)
			expect(alignUnitsRes.status).toBe(200)
			expect(alignUnitsRes.headers.get('X-Kiwy-Warnings')).toBe('text_ignored')
			expect(alignUnitsRes.headers.get('X-Kiwy-Model')).toBe('qwen3-forced-aligner-0.6b')
			const alignUnitsBody = (await alignUnitsRes.json()) as {
				task: string
				words: Array<{ unit: string }>
				diagnostics: { unitCount: number }
			}
			expect(alignUnitsBody.task).toBe('align')
			expect(alignUnitsBody.words.map((w) => w.unit)).toEqual(['hello', '世', '界'])
			expect(alignUnitsBody.diagnostics.unitCount).toBe(3)

			const alignTextForm = new FormData()
			alignTextForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 't.wav')
			alignTextForm.append('model', 'qwen3-forced-aligner-0.6b')
			alignTextForm.append('text', 'hello 世界')
			alignTextForm.append('language', 'zh')
			const alignTextRes = await app.handleRequest(
				new Request('http://127.0.0.1/v1/audio/alignments', {
					method: 'POST',
					body: alignTextForm,
				}),
			)
			expect(alignTextRes.status).toBe(200)

			// Validation errors: missing file, missing units/text, unknown model, non-alignment model, invalid units, >300s
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/alignments', {
							method: 'POST',
							body: new FormData(),
						}),
					)
				).status,
			).toBe(400)

			const missingTextForm = new FormData()
			missingTextForm.append(
				'file',
				new Blob([new Uint8Array(wav)], { type: 'audio/wav' }),
				'm.wav',
			)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/alignments', {
							method: 'POST',
							body: missingTextForm,
						}),
					)
				).status,
			).toBe(400)

			const badModelForm = new FormData()
			badModelForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'b.wav')
			badModelForm.append('model', 'does-not-exist')
			badModelForm.append('text', 'hi')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/alignments', {
							method: 'POST',
							body: badModelForm,
						}),
					)
				).status,
			).toBe(404)

			const wrongTaskForm = new FormData()
			wrongTaskForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'w.wav')
			wrongTaskForm.append('model', 'stt/default')
			wrongTaskForm.append('text', 'hi')
			const wrongTaskRes = await app.handleRequest(
				new Request('http://127.0.0.1/v1/audio/alignments', {
					method: 'POST',
					body: wrongTaskForm,
				}),
			)
			expect(wrongTaskRes.status).toBe(400)
			expect(((await wrongTaskRes.json()) as { error: { code: string } }).error.code).toBe(
				'invalid_model_task',
			)

			const badUnitsForm = new FormData()
			badUnitsForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'u.wav')
			badUnitsForm.append('units', 'not-json')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/alignments', {
							method: 'POST',
							body: badUnitsForm,
						}),
					)
				).status,
			).toBe(400)

			const emptyTextForm = new FormData()
			emptyTextForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'e.wav')
			emptyTextForm.append('text', '!!!')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/alignments', {
							method: 'POST',
							body: emptyTextForm,
						}),
					)
				).status,
			).toBe(400)

			const longWav = createSyntheticWav({ durationMs: 301_000, sampleRate: 8000 })
			const longForm = new FormData()
			longForm.append(
				'file',
				new Blob([new Uint8Array(longWav)], { type: 'audio/wav' }),
				'long.wav',
			)
			longForm.append('units', '["hello"]')
			const longRes = await app.handleRequest(
				new Request('http://127.0.0.1/v1/audio/alignments', { method: 'POST', body: longForm }),
			)
			expect(longRes.status).toBe(400)
			const longErr = (await longRes.json()) as {
				error: { code: string; maxDurationSec: number }
			}
			expect(longErr.error.code).toBe('audio_too_long')
			expect(longErr.error.maxDurationSec).toBe(300)

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/runtimes/mock-align-rt/smoke', { method: 'POST' }),
					)
				).status,
			).toBe(200)

			// Audio decision (/v1/audio/decisions) + guards + smoke
			const decForm = new FormData()
			decForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'd.wav')
			decForm.append(
				'queries',
				JSON.stringify([
					{ id: 'emo', task: 'choice', question: 'Emotion?', criteria: ['Neutral', 'Happy'] },
					{ id: 'conflict', task: 'noul', question: 'Conflict?' },
					{
						id: 'energy',
						task: 'score',
						question: 'Energy?',
						criteria: ['Low', 'Medium', 'High'],
						scoreValues: [1, 2, 3],
					},
				]),
			)
			const decRes = await app.handleRequest(
				new Request('http://127.0.0.1/v1/audio/decisions', {
					method: 'POST',
					headers: { 'X-Kiwy-Caller': 'roso-unit' },
					body: decForm,
				}),
			)
			expect(decRes.status).toBe(200)
			const decBody = (await decRes.json()) as {
				task: string
				results: Array<{ id: string; task: string }>
			}
			expect(decBody.task).toBe('audio_decision')
			expect(decBody.results.map((r) => r.id)).toEqual(['emo', 'conflict', 'energy'])

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/decisions', {
							method: 'POST',
							body: new FormData(),
						}),
					)
				).status,
			).toBe(400)

			const missingQForm = new FormData()
			missingQForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'm.wav')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/decisions', {
							method: 'POST',
							body: missingQForm,
						}),
					)
				).status,
			).toBe(400)

			const badScoreForm = new FormData()
			badScoreForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'm.wav')
			badScoreForm.append(
				'queries',
				JSON.stringify([
					{ id: 'energy', task: 'score', question: 'Energy?', scoreValues: [1, 2, 3] },
				]),
			)
			const badScoreRes = await app.handleRequest(
				new Request('http://127.0.0.1/v1/audio/decisions', {
					method: 'POST',
					body: badScoreForm,
				}),
			)
			expect(badScoreRes.status).toBe(400)
			const badScoreBody = (await badScoreRes.json()) as { error: { code: string } }
			expect(badScoreBody.error.code).toBe('invalid_queries')

			const badDecModelForm = new FormData()
			badDecModelForm.append(
				'file',
				new Blob([new Uint8Array(wav)], { type: 'audio/wav' }),
				'm.wav',
			)
			badDecModelForm.append('model', 'missing-model')
			badDecModelForm.append('queries', '[{"task":"noul","question":"q"}]')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/decisions', {
							method: 'POST',
							body: badDecModelForm,
						}),
					)
				).status,
			).toBe(404)

			const wrongDecTaskForm = new FormData()
			wrongDecTaskForm.append(
				'file',
				new Blob([new Uint8Array(wav)], { type: 'audio/wav' }),
				'm.wav',
			)
			wrongDecTaskForm.append('model', 'stt/default')
			wrongDecTaskForm.append('queries', '[{"task":"noul","question":"q"}]')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/decisions', {
							method: 'POST',
							body: wrongDecTaskForm,
						}),
					)
				).status,
			).toBe(400)

			const longJevWav = createSyntheticWav({ durationMs: 31_000, sampleRate: 8000 })
			const longJevForm = new FormData()
			longJevForm.append(
				'file',
				new Blob([new Uint8Array(longJevWav)], { type: 'audio/wav' }),
				'long.wav',
			)
			longJevForm.append('queries', '[{"task":"noul","question":"q"}]')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/decisions', {
							method: 'POST',
							body: longJevForm,
						}),
					)
				).status,
			).toBe(400)

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/runtimes/mock-jev-rt/smoke', { method: 'POST' }),
					)
				).status,
			).toBe(200)

			// Batch & realtime diarization (/v1/audio/diarization & /v1/audio/diarization/realtime) + smoke
			const diarForm = new FormData()
			diarForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'diar.wav')
			diarForm.append('prefix', 'spk')
			const diarRes = await app.handleRequest(
				new Request('http://127.0.0.1/v1/audio/diarization', {
					method: 'POST',
					headers: { 'X-Kiwy-Caller': 'roso-unit' },
					body: diarForm,
				}),
			)
			expect(diarRes.status).toBe(200)
			const diarBody = (await diarRes.json()) as {
				speakers: string[]
				activity: unknown[]
				assignments: unknown[]
			}
			expect(diarBody.speakers).toEqual(['spk-1', 'spk-2'])
			expect(diarBody.activity.length).toBe(2)
			expect(diarBody.assignments.length).toBe(2)

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/diarization', {
							method: 'POST',
							body: new FormData(),
						}),
					)
				).status,
			).toBe(400)

			const badDiarModelForm = new FormData()
			badDiarModelForm.append(
				'file',
				new Blob([new Uint8Array(wav)], { type: 'audio/wav' }),
				'd.wav',
			)
			badDiarModelForm.append('model', 'missing-diar')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/diarization', {
							method: 'POST',
							body: badDiarModelForm,
						}),
					)
				).status,
			).toBe(404)

			const wrongDiarTaskForm = new FormData()
			wrongDiarTaskForm.append(
				'file',
				new Blob([new Uint8Array(wav)], { type: 'audio/wav' }),
				'd.wav',
			)
			wrongDiarTaskForm.append('model', 'stt/default')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/diarization', {
							method: 'POST',
							body: wrongDiarTaskForm,
						}),
					)
				).status,
			).toBe(400)

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/runtimes/mock-diar-rt/smoke', { method: 'POST' }),
					)
				).status,
			).toBe(200)

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/diarization/realtime?model=missing-diar'),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/diarization/realtime?model=stt/default'),
					)
				).status,
			).toBe(400)
			expect(
				(await app.handleRequest(new Request('http://127.0.0.1/v1/audio/diarization/realtime')))
					.status,
			).toBe(426)

			// Audio Chat (/v1/chat/completions) — sync, SSE stream, and error guards
			const audioB64 = Buffer.from(wav).toString('base64')
			const chatSyncRes = await app.handleRequest(
				new Request('http://127.0.0.1/v1/chat/completions', {
					method: 'POST',
					headers: { 'Content-Type': 'application/json', 'X-Kiwy-Caller': 'roso-unit' },
					body: JSON.stringify({
						model: 'audio-chat/default',
						messages: [
							{
								role: 'user',
								content: [
									{ type: 'input_audio', input_audio: { data: audioB64, format: 'wav' } },
									{ type: 'text', text: 'Summarize' },
								],
							},
						],
						tools: [{ type: 'function', function: { name: 'noop' } }],
						temperature: 0.6,
						top_p: 0.9,
						top_k: 30,
						max_tokens: 64,
						chat_template_kwargs: { enable_thinking: true },
					}),
				}),
			)
			expect(chatSyncRes.status).toBe(200)
			const chatSyncBody = (await chatSyncRes.json()) as {
				choices: Array<{ message: { content: string } }>
			}
			expect(chatSyncBody.choices[0]?.message.content).toContain('<think>')

			const chatStreamRes = await app.handleRequest(
				new Request('http://127.0.0.1/v1/chat/completions', {
					method: 'POST',
					headers: { 'Content-Type': 'application/json', 'X-Kiwy-Caller': 'roso-unit' },
					body: JSON.stringify({
						messages: [{ role: 'user', content: 'hi' }],
						enable_thinking: false,
						stream: true,
					}),
				}),
			)
			expect(chatStreamRes.status).toBe(200)
			expect(await chatStreamRes.text()).toContain('data: [DONE]')

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/chat/completions', {
							method: 'POST',
							body: '{bad-json',
						}),
					)
				).status,
			).toBe(400)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/chat/completions', {
							method: 'POST',
							body: JSON.stringify([]),
						}),
					)
				).status,
			).toBe(400)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/chat/completions', {
							method: 'POST',
							body: JSON.stringify({
								model: 'missing-chat',
								messages: [{ role: 'user', content: 'hi' }],
							}),
						}),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/chat/completions', {
							method: 'POST',
							body: JSON.stringify({
								model: 'stt/default',
								messages: [{ role: 'user', content: 'hi' }],
							}),
						}),
					)
				).status,
			).toBe(400)

			// Trigger audio_too_long on sync and stream paths
			const tooLongAudio = Buffer.alloc(16000 * 2 * 200).toString('base64')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/chat/completions', {
							method: 'POST',
							body: JSON.stringify({
								model: 'audio-chat/default',
								messages: [
									{
										role: 'user',
										content: [{ type: 'input_audio', input_audio: { data: tooLongAudio } }],
									},
								],
							}),
						}),
					)
				).status,
			).toBe(400)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/chat/completions', {
							method: 'POST',
							body: JSON.stringify({
								model: 'audio-chat/default',
								stream: true,
								messages: [
									{
										role: 'user',
										content: [{ type: 'input_audio', input_audio: { data: tooLongAudio } }],
									},
								],
							}),
						}),
					)
				).status,
			).toBe(400)

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/runtimes/mock-thinker-rt/smoke', { method: 'POST' }),
					)
				).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/runtimes/mock-tts-fast-rt/smoke', { method: 'POST' }),
					)
				).status,
			).toBe(200)

			// Turn Detection (/v1/audio/turn-detection & /v1/audio/turn-detection/realtime)
			const atdForm = new FormData()
			atdForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'call.wav')
			atdForm.append('preroll_chunks', '4')
			atdForm.append('playing', 'false')
			const atdRes = await app.handleRequest(
				new Request('http://127.0.0.1/v1/audio/turn-detection', {
					method: 'POST',
					headers: { 'X-Kiwy-Caller': 'roso-unit' },
					body: atdForm,
				}),
			)
			expect(atdRes.status).toBe(200)
			const atdBody = (await atdRes.json()) as {
				task: string
				chunks: unknown[]
				events: unknown[]
			}
			expect(atdBody.task).toBe('turn_detection')
			expect(atdBody.chunks.length).toBeGreaterThan(0)

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/turn-detection', {
							method: 'POST',
							body: new FormData(),
						}),
					)
				).status,
			).toBe(400)

			const badAtdForm = new FormData()
			badAtdForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'a.wav')
			badAtdForm.append('model', 'missing-atd')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/turn-detection', {
							method: 'POST',
							body: badAtdForm,
						}),
					)
				).status,
			).toBe(404)

			const wrongAtdTaskForm = new FormData()
			wrongAtdTaskForm.append(
				'file',
				new Blob([new Uint8Array(wav)], { type: 'audio/wav' }),
				'a.wav',
			)
			wrongAtdTaskForm.append('model', 'stt/default')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/turn-detection', {
							method: 'POST',
							body: wrongAtdTaskForm,
						}),
					)
				).status,
			).toBe(400)

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/turn-detection/realtime?model=missing-atd'),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/turn-detection/realtime?model=stt/default'),
					)
				).status,
			).toBe(400)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/turn-detection/realtime?sr=8000'),
					)
				).status,
			).toBe(400)
			expect(
				(await app.handleRequest(new Request('http://127.0.0.1/v1/audio/turn-detection/realtime')))
					.status,
			).toBe(426)

			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/runtimes/mock-atd-rt/smoke', { method: 'POST' }),
					)
				).status,
			).toBe(200)

			// Voices upload + Range audio + auto-transcribe + patch + delete
			const vForm = new FormData()
			vForm.append('id', 'test-voice')
			vForm.append('displayName', 'Test Voice')
			vForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'v.wav')
			const vCreate = await app.handleRequest(
				new Request('http://127.0.0.1/api/voices', { method: 'POST', body: vForm }),
			)
			expect(vCreate.status).toBe(201)
			const vRange = await app.handleRequest(
				new Request('http://127.0.0.1/api/voices/test-voice/audio', {
					headers: { Range: 'bytes=0-63' },
				}),
			)
			expect(vRange.status).toBe(206)
			const vTrans = await app.handleRequest(
				new Request('http://127.0.0.1/api/voices/test-voice/transcribe', {
					method: 'POST',
					body: JSON.stringify({ model: 'stt/default' }),
				}),
			)
			expect(vTrans.status).toBe(200)
			const vDel = await app.handleRequest(
				new Request('http://127.0.0.1/api/voices/test-voice', { method: 'DELETE' }),
			)
			expect(vDel.status).toBe(200)

			// Jobs submit + get + wait + artifacts
			const jSubmit = await app.handleRequest(
				new Request('http://127.0.0.1/api/jobs/tts', {
					method: 'POST',
					body: JSON.stringify({
						model: 'tts/default',
						voice: 'lizheng',
						verifySttModel: 'stt/default',
						input: '第一句。第二句。',
					}),
				}),
			)
			expect(jSubmit.status).toBe(202)
			const jBody = (await jSubmit.json()) as { job: { id: string } }
			await app.jobs.waitForJob(jBody.job.id)
			const jEvents = await app.handleRequest(
				new Request(`http://127.0.0.1/api/jobs/${jBody.job.id}/events`),
			)
			expect(jEvents.status).toBe(200)
			const jArt = await app.handleRequest(
				new Request(`http://127.0.0.1/api/jobs/${jBody.job.id}/artifacts/master.wav`),
			)
			expect(jArt.status).toBe(200)

			const summaryRes = await app.handleRequest(new Request('http://127.0.0.1/api/usage/summary'))
			expect(summaryRes.status).toBe(200)
			const eventsRes = await app.handleRequest(new Request('http://127.0.0.1/api/usage/events'))
			expect(eventsRes.status).toBe(200)

			// Exercise remaining Control Plane endpoints (weights list/migrate, runtimes list/SSE, models POST/DELETE, aliases GET, jobs list/get/cancel/resume, 404)
			expect((await app.handleRequest(new Request('http://127.0.0.1/api/weights'))).status).toBe(
				200,
			)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/weights/migrate', {
							method: 'POST',
							body: JSON.stringify({ dryRun: true, mode: 'copy' }),
						}),
					)
				).status,
			).toBe(200)
			expect((await app.handleRequest(new Request('http://127.0.0.1/api/runtimes'))).status).toBe(
				200,
			)
			expect((await app.handleRequest(new Request('http://127.0.0.1/api/aliases'))).status).toBe(
				200,
			)
			expect((await app.handleRequest(new Request('http://127.0.0.1/api/voices'))).status).toBe(200)
			expect((await app.handleRequest(new Request('http://127.0.0.1/api/jobs'))).status).toBe(200)
			expect(
				(await app.handleRequest(new Request(`http://127.0.0.1/api/jobs/${jBody.job.id}`))).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request(`http://127.0.0.1/api/jobs/${jBody.job.id}/cancel`, { method: 'POST' }),
					)
				).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request(`http://127.0.0.1/api/jobs/${jBody.job.id}/resume`, { method: 'POST' }),
					)
				).status,
			).toBe(200)
			await app.jobs.waitForJob(jBody.job.id)

			const sseLogs = await app.handleRequest(
				new Request('http://127.0.0.1/api/runtimes/mock-stt-rt/logs?follow=1'),
			)
			expect(sseLogs.status).toBe(200)
			const reader = sseLogs.body?.getReader()
			if (reader) {
				app.runtimes.appendLog('mock-stt-rt', 'stdout', 'live-sse-line')
				await reader.read()
				await reader.cancel()
			}

			// Cover /v1/models, /v1/models/:id, TTS smoke, voice PATCH, and startKiwyServer lifecycle
			expect((await app.handleRequest(new Request('http://127.0.0.1/v1/models'))).status).toBe(200)
			expect(
				(await app.handleRequest(new Request('http://127.0.0.1/v1/models/stt/default'))).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/runtimes/mock-tts-rt/smoke', { method: 'POST' }),
					)
				).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/voices/lizheng', {
							method: 'PATCH',
							body: JSON.stringify({ consentNote: 'updated-note' }),
						}),
					)
				).status,
			).toBe(200)

			// Exercise real Bun.serve loopback server start + stop and default PCM transcode (ffmpeg or pure-TS fallback)
			const liveSrv = startKiwyServer({
				homeDir: join(tempDir, 'srv-home'),
				port: 0,
				mockWorkers: true,
			})
			try {
				const liveCheck = await fetch(`${liveSrv.baseUrl}/api/live`)
				expect(liveCheck.status).toBe(200)
				const pcmRes = await fetch(`${liveSrv.baseUrl}/v1/audio/speech`, {
					method: 'POST',
					headers: { 'Content-Type': 'application/json' },
					body: JSON.stringify({
						model: 'tts/default',
						input: 'hi',
						voice: 'lizheng',
						response_format: 'pcm',
						sample_rate: 16000,
					}),
				})
				expect(pcmRes.status).toBe(200)
				expect(pcmRes.headers.get('Content-Type')).toBe('audio/pcm')
				expect(pcmRes.headers.get('X-Audio-Sample-Rate')).toBe('16000')
				const pcmBytes = new Uint8Array(await pcmRes.arrayBuffer())
				expect(pcmBytes.byteLength).toBeGreaterThan(0)
				expect(pcmBytes.byteLength % 2).toBe(0)

				// Exercise in-process mock WS diarization on liveSrv
				const mockWsUrl = `${liveSrv.baseUrl.replace('http://', 'ws://')}/v1/audio/diarization/realtime?session_id=unit-mock&prefix=speaker`
				const mockWsEvents: Array<Record<string, unknown>> = []
				await new Promise<void>((resolve, reject) => {
					const ws = new WebSocket(mockWsUrl)
					const frame = new Uint8Array(8 + 640)
					new DataView(frame.buffer).setBigUint64(0, 500n, true)
					ws.onopen = () => {
						ws.send(frame)
						ws.send(JSON.stringify({ type: 'reset' }))
						ws.send(JSON.stringify({ type: 'flush' }))
					}
					ws.onmessage = (ev) => {
						const parsed = JSON.parse(String(ev.data)) as Record<string, unknown>
						mockWsEvents.push(parsed)
						if (parsed.type === 'flushed') ws.close(1000)
					}
					ws.onclose = () => resolve()
					ws.onerror = () => reject(new Error('mock ws error'))
				})
				expect(mockWsEvents.some((e) => e.type === 'batch' && e.seq === 1)).toBe(true)
				expect(mockWsEvents.some((e) => e.type === 'reset_ok')).toBe(true)
				expect(mockWsEvents.some((e) => e.type === 'flushed')).toBe(true)
			} finally {
				await liveSrv.stop()
			}

			// Exercise defaultTranscodeAudio ENOENT fallback for pcm/wav and mp3 error guard
			const enoentExec = (() => {
				const err = Object.assign(new Error('Executable not found in $PATH: "ffmpeg"'), {
					code: 'ENOENT',
				})
				throw err
			}) as unknown as Parameters<typeof defaultTranscodeAudio>[3]
			expect(defaultTranscodeAudio(wav, 'pcm', 16000, enoentExec).byteLength).toBeGreaterThan(0)
			expect(defaultTranscodeAudio(wav, 'wav', 24000, enoentExec).byteLength).toBeGreaterThan(44)
			expect(() => defaultTranscodeAudio(wav, 'mp3', 16000, enoentExec)).toThrow(
				'requires ffmpeg in PATH',
			)

			const regModel = await app.handleRequest(
				new Request('http://127.0.0.1/api/models', {
					method: 'POST',
					body: JSON.stringify({
						id: 'extra-stt',
						displayName: 'Extra STT',
						task: 'stt',
						family: 'Whisper',
						vendor: 'openai',
						runtimeId: 'mock-stt-rt',
						weightAssetId: 'mock-whisper-turbo',
						upstreamModelRef: 'extra-stt',
						capabilities: {
							task: 'stt',
							batch: true,
							streaming: false,
							partials: false,
							wordTimestamps: false,
							diarization: false,
							hotwords: { supported: false },
							autoLanguage: true,
							languages: ['en'],
						},
					}),
				}),
			)
			expect(regModel.status).toBe(201)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/models/extra-stt', { method: 'DELETE' }),
					)
				).status,
			).toBe(200)
			expect(
				(await app.handleRequest(new Request('http://127.0.0.1/api/does-not-exist'))).status,
			).toBe(404)
			expect(
				(await app.handleRequest(new Request('http://127.0.0.1/v1/models/missing'))).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/speech', {
							method: 'POST',
							body: JSON.stringify({ model: 'tts/default', input: '   ' }),
						}),
					)
				).status,
			).toBe(400)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/speech', {
							method: 'POST',
							body: JSON.stringify({ model: 'missing-tts', input: 'hello' }),
						}),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/speech', {
							method: 'POST',
							body: JSON.stringify({
								model: 'tts/default',
								input: 'hello',
								voice: 'missing-voice',
							}),
						}),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/speech', {
							method: 'POST',
							body: JSON.stringify({
								model: 'tts/default',
								input: 'word '.repeat(200),
							}),
						}),
					)
				).status,
			).toBe(400)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/speech', {
							method: 'POST',
							body: JSON.stringify({
								model: 'tts/default',
								input: 'hello',
								response_format: 'ogg',
							}),
						}),
					)
				).status,
			).toBe(400)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/jobs/missing-job', { method: 'GET' }),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/aliases/stt/missing', { method: 'DELETE' }),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/models/missing-model', { method: 'DELETE' }),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/voices/missing-voice', { method: 'DELETE' }),
					)
				).status,
			).toBe(404)
			const badSttForm = new FormData()
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/transcriptions', {
							method: 'POST',
							body: badSttForm,
						}),
					)
				).status,
			).toBe(400)
			const missingSttForm = new FormData()
			missingSttForm.append('file', new Blob([new Uint8Array(wav)], { type: 'audio/wav' }), 'a.wav')
			missingSttForm.append('model', 'missing-stt')
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/v1/audio/transcriptions', {
							method: 'POST',
							body: missingSttForm,
						}),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/models/missing-model', {
							method: 'PATCH',
							body: JSON.stringify({ displayName: 'x' }),
						}),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/runtimes/mock-tts-rt/smoke', { method: 'POST' }),
					)
				).status,
			).toBe(200)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/runtimes/missing-rt/smoke', { method: 'POST' }),
					)
				).status,
			).toBe(404)
			expect(
				(await app.handleRequest(new Request('http://127.0.0.1/api/voices/missing-voice/audio')))
					.status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/voices/missing-voice/transcribe', {
							method: 'POST',
							body: JSON.stringify({ model: 'stt/default' }),
						}),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/jobs/missing-job/artifacts/master.wav'),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/jobs/missing-job/cancel', { method: 'POST' }),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/jobs/missing-job/resume', { method: 'POST' }),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/weights/missing-weight/verify', { method: 'POST' }),
					)
				).status,
			).toBe(404)
			expect(
				(
					await app.handleRequest(
						new Request('http://127.0.0.1/api/weights/missing-weight/delete-preview'),
					)
				).status,
			).toBe(404)

			// Exercise real upstream WebSocket proxy path (non-inProcess runtime) + host path sanitization
			const proxyHomeDir = join(tempDir, 'proxy-home')
			const upstreamReceived: string[] = []
			const fakeUpstream = Bun.serve({
				hostname: '127.0.0.1',
				port: 0,
				fetch(req, srv) {
					const u = new URL(req.url)
					if (u.pathname === '/health') {
						return new Response(
							JSON.stringify({ status: 'ok', loadedModels: ['upstream-diar'], vramMb: 120 }),
							{ headers: { 'Content-Type': 'application/json' } },
						)
					}
					if (u.pathname === '/v1/audio/diarization/realtime') {
						if (srv.upgrade(req)) return undefined
					}
					return new Response('not found', { status: 404 })
				},
				websocket: {
					message(ws, msg) {
						if (typeof msg === 'string') {
							upstreamReceived.push(msg)
							ws.send(
								JSON.stringify({
									type: 'flushed',
									leak: `${join(proxyHomeDir, 'weights')}/secret`,
								}),
							)
						} else {
							upstreamReceived.push(`bin:${(msg as Uint8Array).byteLength}`)
							ws.send(
								JSON.stringify({
									type: 'batch',
									seq: 1,
									lo: 0,
									hi: 320,
									activity: [[0, 320, 'e0:s0']],
									assignments: [['e0:s0', 'speaker-1']],
								}),
							)
						}
					},
				},
			})

			const proxySrv = startKiwyServer({
				homeDir: proxyHomeDir,
				port: 0,
				mockWorkers: false,
				seedMock: false,
			})
			try {
				const nowIso = new Date().toISOString()
				const wAsset = proxySrv.app.db.getWeightAsset('proxy-w')
				if (!wAsset) {
					const snapDir = join(proxySrv.app.paths.weightsDir, 'snapshots', 'proxy-w', 'v1')
					mkdirSync(snapDir, { recursive: true })
					writeFileSync(join(snapDir, 'config.json'), '{}')
					proxySrv.app.db.upsertWeightAsset({
						id: 'proxy-w',
						displayName: 'Proxy W',
						sourceKind: 'local_import',
						sourceRepo: 'local/proxy-w',
						activeRevision: 'v1',
						latestRemoteRevision: null,
						quantization: '8bit',
						license: 'MIT',
						sizeBytes: 2,
						fileCount: 1,
						manifestSha256: null,
						storageRelPath: 'snapshots/proxy-w/v1',
						status: 'installed',
						installedAt: nowIso,
						verifiedAt: nowIso,
						updatedAt: nowIso,
					})
				}
				proxySrv.app.db.upsertRuntime({
					id: 'proxy-diar-rt',
					displayName: 'Proxy Diarizer',
					driver: 'mlx-audio-diarizer',
					kind: 'diarization',
					venvRelPath: 'mlx-audio-diarizer',
					host: '127.0.0.1',
					port: fakeUpstream.port ?? 18186,
					residency: 'ondemand',
					idleUnloadSec: 600,
					estResidentMb: 120,
					estPeakMb: 200,
					config: {},
					enabled: true,
					createdAt: nowIso,
					updatedAt: nowIso,
				})
				proxySrv.app.db.upsertModel({
					id: 'upstream-diar',
					displayName: 'Upstream Diar',
					task: 'diarization',
					family: 'Nemotron',
					vendor: 'nvidia',
					runtimeId: 'proxy-diar-rt',
					weightAssetId: 'proxy-w',
					upstreamModelRef: 'upstream-diar',
					capabilities: {
						task: 'diarization',
						batch: true,
						streaming: true,
						maxSpeakers: 8,
						supportsOverlap: true,
						supportsEmbeddings: true,
						frameStepMs: 80,
					},
					defaults: {},
					enabled: true,
					createdAt: nowIso,
					updatedAt: nowIso,
				})
				// Pre-initialize runtime state via listPublicRuntimes, then mark ready pointing at fakeUpstream
				proxySrv.app.runtimes.listPublicRuntimes()
				const rtState = (
					proxySrv.app.runtimes as unknown as {
						states: Map<string, { status: string; loadedModels: string[] }>
					}
				).states.get('proxy-diar-rt')
				if (rtState) {
					rtState.status = 'ready'
					rtState.loadedModels = ['upstream-diar']
				}

				const wsUrl = `${proxySrv.baseUrl.replace('http://', 'ws://')}/v1/audio/diarization/realtime?model=upstream-diar&session_id=proxy-1&prefix=speaker`
				const wsEvents: Array<Record<string, unknown>> = []
				await new Promise<void>((resolve, reject) => {
					const ws = new WebSocket(wsUrl)
					const frame = new Uint8Array(8 + 640)
					new DataView(frame.buffer).setBigUint64(0, 0n, true)
					ws.onopen = () => {
						ws.send(frame)
						ws.send(JSON.stringify({ type: 'flush' }))
					}
					ws.onmessage = (ev) => {
						const parsed = JSON.parse(String(ev.data)) as Record<string, unknown>
						wsEvents.push(parsed)
						if (parsed.type === 'flushed') {
							ws.close(1000)
						}
					}
					ws.onclose = () => resolve()
					ws.onerror = () => reject(new Error('proxy ws error'))
				})

				expect(upstreamReceived.some((x) => x.startsWith('bin:'))).toBe(true)
				expect(wsEvents.some((e) => e.type === 'batch' && e.seq === 1)).toBe(true)
				const flushedEv = wsEvents.find((e) => e.type === 'flushed')
				expect(String(flushedEv?.leak ?? '')).not.toContain(proxySrv.app.paths.weightsDir)
			} finally {
				await proxySrv.stop()
				fakeUpstream.stop(true)
			}
		} finally {
			await app.close()
		}
	})

	test('schedules periodic idle runtime sweep every 5 minutes by default and clears timer on stop', async () => {
		expect(DEFAULT_IDLE_CHECK_INTERVAL_MS).toBe(5 * 60 * 1000)

		const srv = startKiwyServer({
			homeDir: join(tempDir, 'reaper-home'),
			port: 0,
			mockWorkers: true,
			idleCheckIntervalMs: 30,
		})
		try {
			const diarRt = srv.app.db.getRuntime('mock-diar-rt')
			if (!diarRt) throw new Error('missing mock-diar-rt')
			srv.app.db.upsertRuntime({ ...diarRt, idleUnloadSec: 1 })
			await srv.app.runtimes.startRuntime('mock-diar-rt')
			expect(srv.app.runtimes.getRuntimeStatus('mock-diar-rt')).toBe('ready')

			const deadline = Date.now() + 2500
			while (
				Date.now() < deadline &&
				srv.app.runtimes.getRuntimeStatus('mock-diar-rt') !== 'stopped'
			) {
				await Bun.sleep(25)
			}
			expect(srv.app.runtimes.getRuntimeStatus('mock-diar-rt')).toBe('stopped')
		} finally {
			await srv.stop()
		}

		// Disabled interval (<= 0) skips timer setup cleanly
		const disabledSrv = startKiwyServer({
			homeDir: join(tempDir, 'reaper-disabled-home'),
			port: 0,
			mockWorkers: true,
			idleCheckIntervalMs: 0,
		})
		try {
			expect((await fetch(`${disabledSrv.baseUrl}/api/live`)).status).toBe(200)
		} finally {
			await disabledSrv.stop()
		}
	})
})
