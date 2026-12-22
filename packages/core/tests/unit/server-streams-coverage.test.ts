import { afterEach, beforeEach, describe, expect, spyOn, test } from 'bun:test'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createSyntheticWav } from '../../src/audio/wav.ts'
import type { JobRow } from '../../src/db/database.ts'
import { MemoryBudgetError } from '../../src/runtime/runtime-manager.ts'
import { KiwyApp, defaultTranscodeAudio, startKiwyServer } from '../../src/server/server.ts'

function waitForWsClose(ws: WebSocket, timeoutMs = 4000): Promise<CloseEvent> {
	return new Promise((resolve, reject) => {
		const timer = setTimeout(() => {
			try {
				ws.close(1000)
			} catch {
				// Already closed.
			}
			reject(new Error('Timed out waiting for WebSocket close'))
		}, timeoutMs)
		ws.addEventListener('close', (ev) => {
			clearTimeout(timer)
			resolve(ev)
		})
	})
}

async function waitFor(predicate: () => boolean, timeoutMs = 2500): Promise<void> {
	const deadline = Date.now() + timeoutMs
	while (Date.now() < deadline) {
		if (predicate()) return
		await Bun.sleep(15)
	}
	throw new Error('Timed out waiting for condition')
}

function makeQueuedJobRow(id: string, status: JobRow['status'] = 'queued'): JobRow {
	const now = new Date().toISOString()
	return {
		id,
		kind: 'tts_longform',
		status,
		modelId: 'fish-drama-3',
		voiceId: 'lizheng',
		verifySttModelId: null,
		preset: 'raw',
		sourceSha256: 'abc123',
		totalSegments: 2,
		completedSegments: status === 'completed' ? 2 : 0,
		outputDurationMs: status === 'completed' ? 1200 : null,
		workRelDir: id,
		summary: {},
		errorMessage: status === 'failed' ? 'boom' : null,
		createdAt: now,
		startedAt: now,
		finishedAt: status === 'queued' ? null : now,
		updatedAt: now,
	}
}

describe('server streaming, WebSocket proxy, SSE, and reaper coverage (unit)', () => {
	let tempDir: string
	let homeDir: string

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), 'kiwy-srv-streams-'))
		homeDir = join(tempDir, 'home')
	})

	afterEach(() => {
		rmSync(tempDir, { recursive: true, force: true })
	})

	test('prepareTurnDetectionStream validates model/capabilities and maps acquireStream errors', async () => {
		const app = new KiwyApp({ homeDir, mockWorkers: true })
		try {
			const missing = await app.prepareTurnDetectionStream(
				new Request('http://127.0.0.1/v1/audio/turn-detection/realtime?model=no-such-atd'),
			)
			expect(missing.ok).toBe(false)
			if (!missing.ok) expect(missing.response.status).toBe(404)

			const wrongTask = await app.prepareTurnDetectionStream(
				new Request('http://127.0.0.1/v1/audio/turn-detection/realtime?model=stt/default'),
			)
			expect(wrongTask.ok).toBe(false)
			if (!wrongTask.ok) expect(wrongTask.response.status).toBe(400)

			const baseAtd = app.db.resolveModelOrAlias('turn-detection/default')?.model
			if (!baseAtd || baseAtd.capabilities.task !== 'turn_detection') {
				throw new Error('missing default turn-detection model')
			}
			app.db.upsertModel({
				...baseAtd,
				id: 'atd-no-stream',
				capabilities: { ...baseAtd.capabilities, streaming: false },
			})
			const noStream = await app.prepareTurnDetectionStream(
				new Request('http://127.0.0.1/v1/audio/turn-detection/realtime?model=atd-no-stream'),
			)
			expect(noStream.ok).toBe(false)
			if (!noStream.ok) {
				expect(noStream.response.status).toBe(400)
				expect(((await noStream.response.json()) as { error: { code: string } }).error.code).toBe(
					'streaming_not_supported',
				)
			}

			const badRate = await app.prepareTurnDetectionStream(
				new Request('http://127.0.0.1/v1/audio/turn-detection/realtime?sr=8000'),
			)
			expect(badRate.ok).toBe(false)
			if (!badRate.ok) expect(badRate.response.status).toBe(400)

			const okCustom = await app.prepareTurnDetectionStream(
				new Request(
					'http://127.0.0.1/v1/audio/turn-detection/realtime?preroll_chunks=6&session_id=atd-sess-1',
				),
			)
			expect(okCustom.ok).toBe(true)
			if (okCustom.ok) {
				expect(okCustom.ctx.kind).toBe('turn_detection')
				expect(okCustom.ctx.prerollChunks).toBe(6)
				expect(okCustom.ctx.sessionId).toBe('atd-sess-1')
				app.finalizeDiarizationStream(okCustom.ctx)
			}

			const okFallback = await app.prepareTurnDetectionStream(
				new Request('http://127.0.0.1/v1/audio/turn-detection/realtime?preroll_chunks=-2'),
			)
			expect(okFallback.ok).toBe(true)
			if (okFallback.ok) {
				expect(okFallback.ctx.prerollChunks).toBe(4)
				expect(okFallback.ctx.sessionId.startsWith('atd-')).toBe(true)
				app.finalizeDiarizationStream(okFallback.ctx)
			}

			const origAcquire = app.runtimes.acquireStream.bind(app.runtimes)
			app.runtimes.acquireStream = async () => {
				throw new MemoryBudgetError(4096, 1024, [
					{ id: 'mock-stt-rt', estResidentMb: 512, residency: 'ondemand' },
				])
			}
			const oom = await app.prepareTurnDetectionStream(
				new Request('http://127.0.0.1/v1/audio/turn-detection/realtime'),
			)
			expect(oom.ok).toBe(false)
			if (!oom.ok) {
				expect(oom.response.status).toBe(503)
				expect(((await oom.response.json()) as { error: { code: string } }).error.code).toBe(
					'memory_budget_exceeded',
				)
			}

			app.runtimes.acquireStream = async () => {
				throw new Error('worker crashed')
			}
			const errObj = await app.prepareTurnDetectionStream(
				new Request('http://127.0.0.1/v1/audio/turn-detection/realtime'),
			)
			expect(errObj.ok).toBe(false)
			if (!errObj.ok) expect(errObj.response.status).toBe(500)

			app.runtimes.acquireStream = async () => {
				throw 'plain-failure'
			}
			const errStr = await app.prepareTurnDetectionStream(
				new Request('http://127.0.0.1/v1/audio/turn-detection/realtime'),
			)
			expect(errStr.ok).toBe(false)
			if (!errStr.ok) {
				expect(errStr.response.status).toBe(500)
				expect(await errStr.response.text()).toContain('plain-failure')
			}

			app.runtimes.acquireStream = origAcquire
		} finally {
			await app.close()
		}
	})

	test('prepareDiarizationStream and finalizeDiarizationStream cover guards, fallbacks, and upstream errors', async () => {
		const app = new KiwyApp({ homeDir, mockWorkers: true })
		try {
			const missing = await app.prepareDiarizationStream(
				new Request('http://127.0.0.1/v1/audio/diarization/realtime?model=missing-diar'),
			)
			expect(missing.ok).toBe(false)
			if (!missing.ok) expect(missing.response.status).toBe(404)

			const wrongTask = await app.prepareDiarizationStream(
				new Request('http://127.0.0.1/v1/audio/diarization/realtime?model=stt/default'),
			)
			expect(wrongTask.ok).toBe(false)
			if (!wrongTask.ok) expect(wrongTask.response.status).toBe(400)

			const baseDiar = app.db.resolveModelOrAlias('diarization/default')?.model
			if (!baseDiar || baseDiar.capabilities.task !== 'diarization') {
				throw new Error('missing default diarization model')
			}
			app.db.upsertModel({
				...baseDiar,
				id: 'diar-no-stream',
				capabilities: { ...baseDiar.capabilities, streaming: false },
			})
			const noStream = await app.prepareDiarizationStream(
				new Request('http://127.0.0.1/v1/audio/diarization/realtime?model=diar-no-stream'),
			)
			expect(noStream.ok).toBe(false)
			if (!noStream.ok) {
				expect(noStream.response.status).toBe(400)
				expect(((await noStream.response.json()) as { error: { code: string } }).error.code).toBe(
					'streaming_not_supported',
				)
			}

			const meetingFallback = await app.prepareDiarizationStream(
				new Request(
					'http://127.0.0.1/v1/audio/diarization/realtime?meeting_id=mtg-42&sampleRate=1000&minSwitchMs=-5',
				),
			)
			expect(meetingFallback.ok).toBe(true)
			if (meetingFallback.ok) {
				expect(meetingFallback.ctx.sessionId).toBe('mtg-42')
				expect(meetingFallback.ctx.sampleRate).toBe(16000)
				expect(meetingFallback.ctx.minSwitchMs).toBe(450)
				// Simulate CONNECTING upstream close on finalize
				let closeArgs: Array<unknown> = []
				meetingFallback.ctx.upstream = {
					readyState: WebSocket.CONNECTING,
					close: (code?: number, reason?: string) => {
						closeArgs = [code, reason]
					},
				} as unknown as WebSocket
				app.finalizeDiarizationStream(meetingFallback.ctx, 'upstream abort')
				expect(closeArgs).toEqual([1000, 'client closed'])
				// Second finalize is a no-op
				app.finalizeDiarizationStream(meetingFallback.ctx)
			}

			const autoSess = await app.prepareDiarizationStream(
				new Request('http://127.0.0.1/v1/audio/diarization/realtime'),
			)
			expect(autoSess.ok).toBe(true)
			if (autoSess.ok) {
				expect(autoSess.ctx.sessionId.startsWith('sess-')).toBe(true)
				// Simulate throwing upstream.close()
				autoSess.ctx.upstream = {
					readyState: WebSocket.OPEN,
					close: () => {
						throw new Error('already gone')
					},
				} as unknown as WebSocket
				expect(() => app.finalizeDiarizationStream(autoSess.ctx)).not.toThrow()
				expect(autoSess.ctx.upstream).toBeNull()
			}

			const origAcquire = app.runtimes.acquireStream.bind(app.runtimes)
			app.runtimes.acquireStream = async () => {
				throw new MemoryBudgetError(8192, 512, [])
			}
			const oom = await app.prepareDiarizationStream(
				new Request('http://127.0.0.1/v1/audio/diarization/realtime'),
			)
			expect(oom.ok).toBe(false)
			if (!oom.ok) expect(oom.response.status).toBe(503)

			app.runtimes.acquireStream = async () => {
				throw new Error('diar init failed')
			}
			const errObj = await app.prepareDiarizationStream(
				new Request('http://127.0.0.1/v1/audio/diarization/realtime'),
			)
			expect(errObj.ok).toBe(false)
			if (!errObj.ok) expect(errObj.response.status).toBe(500)

			app.runtimes.acquireStream = async () => {
				throw 'diar-string-error'
			}
			const errStr = await app.prepareDiarizationStream(
				new Request('http://127.0.0.1/v1/audio/diarization/realtime'),
			)
			expect(errStr.ok).toBe(false)
			if (!errStr.ok) {
				expect(errStr.response.status).toBe(500)
				expect(await errStr.response.text()).toContain('diar-string-error')
			}
			app.runtimes.acquireStream = origAcquire
		} finally {
			await app.close()
		}
	})

	test('GET /api/jobs/:id/events handles 404, terminal snapshot, live completion, and cancel cleanup', async () => {
		const app = new KiwyApp({ homeDir, mockWorkers: true })
		try {
			const missingRes = await app.handleRequest(
				new Request('http://127.0.0.1/api/jobs/no-such-job/events'),
			)
			expect(missingRes.status).toBe(404)

			app.db.upsertJob(makeQueuedJobRow('job-terminal', 'completed'))
			const terminalRes = await app.handleRequest(
				new Request('http://127.0.0.1/api/jobs/job-terminal/events'),
			)
			expect(terminalRes.status).toBe(200)
			expect(terminalRes.headers.get('Content-Type')).toBe('text/event-stream')
			const terminalText = await terminalRes.text()
			expect(terminalText).toContain('"status":"completed"')

			app.db.upsertJob(makeQueuedJobRow('job-live', 'queued'))
			const liveRes = await app.handleRequest(
				new Request('http://127.0.0.1/api/jobs/job-live/events'),
			)
			expect(liveRes.status).toBe(200)
			const liveReader = liveRes.body?.getReader()
			if (!liveReader) throw new Error('missing SSE body reader')
			const decoder = new TextDecoder()
			const firstChunk = await liveReader.read()
			expect(decoder.decode(firstChunk.value)).toContain('"status":"queued"')
			app.jobs.cancelJob('job-live')
			const secondChunk = await liveReader.read()
			expect(decoder.decode(secondChunk.value)).toContain('"status":"cancelled"')
			const doneChunk = await liveReader.read()
			expect(doneChunk.done).toBe(true)

			app.db.upsertJob(makeQueuedJobRow('job-abort', 'queued'))
			const abortRes = await app.handleRequest(
				new Request('http://127.0.0.1/api/jobs/job-abort/events'),
			)
			const abortReader = abortRes.body?.getReader()
			if (!abortReader) throw new Error('missing SSE abort reader')
			const abortFirst = await abortReader.read()
			expect(decoder.decode(abortFirst.value)).toContain('"id":"job-abort"')
			await abortReader.cancel()
		} finally {
			await app.close()
		}
	})

	test('startKiwyServer covers mock ATD/diarization WS frames, failed upgrades, and 426 response', async () => {
		const srv = startKiwyServer({
			homeDir,
			port: 0,
			mockWorkers: true,
			idleCheckIntervalMs: 0,
		})
		try {
			// Failed prepare responses over HTTP upgrade path (missing Sec-WebSocket-Key still enters prepare)
			const badAtd = await fetch(
				`${srv.baseUrl}/v1/audio/turn-detection/realtime?model=missing-atd`,
				{ headers: { Upgrade: 'websocket' } },
			)
			expect(badAtd.status).toBe(404)

			// Valid prepare but invalid WS handshake -> srv.upgrade returns false -> 426
			const upgradeFailed = await fetch(`${srv.baseUrl}/v1/audio/turn-detection/realtime`, {
				headers: { Upgrade: 'websocket' },
			})
			expect(upgradeFailed.status).toBe(426)

			// Mock ATD binary frames (multi-tick) + reset + ping + malformed JSON
			const atdUrl = `${srv.baseUrl.replace('http://', 'ws://')}/v1/audio/turn-detection/realtime?session_id=mock-atd&preroll_chunks=2`
			const atdEvents: Array<Record<string, unknown>> = []
			const atdWs = new WebSocket(atdUrl)
			try {
				const closed = waitForWsClose(atdWs)
				atdWs.onopen = () => {
					atdWs.send(new Uint8Array(5120 * 2 * 2))
					atdWs.send('{not-json')
					atdWs.send(JSON.stringify({ type: 'reset' }))
					atdWs.send(JSON.stringify({ type: 'ping' }))
				}
				atdWs.onmessage = (ev) => {
					const parsed = JSON.parse(String(ev.data)) as Record<string, unknown>
					atdEvents.push(parsed)
					if (parsed.type === 'pong') atdWs.close(1000)
				}
				await closed
			} finally {
				if (atdWs.readyState !== WebSocket.CLOSED) atdWs.close(1000)
			}
			const ticks = atdEvents.filter((e) => e.type === 'tick')
			expect(ticks.length).toBe(2)
			expect(ticks[0]?.token).toBe('taken')
			expect(ticks[1]?.token).toBe('speak')
			expect(atdEvents.some((e) => e.type === 'reset_ok')).toBe(true)
			expect(atdEvents.some((e) => e.type === 'pong')).toBe(true)

			// Mock diarization malformed JSON catch + short binary frame
			const diarUrl = `${srv.baseUrl.replace('http://', 'ws://')}/v1/audio/diarization/realtime?session_id=mock-diar`
			const diarEvents: Array<Record<string, unknown>> = []
			const diarWs = new WebSocket(diarUrl)
			try {
				const closed = waitForWsClose(diarWs)
				diarWs.onopen = () => {
					diarWs.send(new Uint8Array(4))
					diarWs.send('{malformed')
					diarWs.send(JSON.stringify({ type: 'flush' }))
				}
				diarWs.onmessage = (ev) => {
					const parsed = JSON.parse(String(ev.data)) as Record<string, unknown>
					diarEvents.push(parsed)
					if (parsed.type === 'flushed') diarWs.close(1000)
				}
				await closed
			} finally {
				if (diarWs.readyState !== WebSocket.CLOSED) diarWs.close(1000)
			}
			expect(diarEvents.some((e) => e.type === 'flushed')).toBe(true)
		} finally {
			await srv.stop()
		}
	})

	test('startKiwyServer proxies turn-detection upstream WS with pendingFrames, string/binary relay, close & error relay', async () => {
		const proxyHomeDir = join(tempDir, 'proxy-atd-home')
		const seenParams: Array<Record<string, string>> = []
		const seenUpstreamMsgs: string[] = []
		let mode: 'normal' | 'reject' = 'normal'

		const fakeUpstream = Bun.serve({
			hostname: '127.0.0.1',
			port: 0,
			fetch: async (req, srv) => {
				const u = new URL(req.url)
				if (u.pathname === '/health') {
					return new Response(JSON.stringify({ status: 'ok', loadedModels: [], vramMb: 64 }), {
						headers: { 'Content-Type': 'application/json' },
					})
				}
				if (u.pathname === '/v1/audio/turn-detection/realtime') {
					if (mode === 'reject') {
						return new Response('upstream failure', { status: 500 })
					}
					seenParams.push({
						sr: u.searchParams.get('sr') ?? '',
						preroll: u.searchParams.get('preroll_chunks') ?? '',
						model: u.searchParams.get('model') ?? '',
						weightDir: u.searchParams.get('weight_dir') ?? '',
					})
					// Delay upgrade briefly so client frames queue in pendingFrames before upstream opens
					await Bun.sleep(40)
					if (srv.upgrade(req)) return undefined
				}
				return new Response('not found', { status: 404 })
			},
			websocket: {
				message(ws, msg) {
					if (typeof msg === 'string') {
						seenUpstreamMsgs.push(msg)
						if (msg.includes('ping')) {
							ws.send(JSON.stringify({ type: 'pong' }))
							ws.send(new Uint8Array([9, 8, 7, 6]))
						}
						if (msg.includes('close_me')) {
							ws.close(1000, `done ${join(proxyHomeDir, 'weights')}/secret`)
						}
						if (msg.includes('close_bare')) {
							ws.close()
						}
					} else {
						seenUpstreamMsgs.push(`bin:${(msg as Uint8Array).byteLength}`)
					}
				},
			},
		})

		const proxySrv = startKiwyServer({
			homeDir: proxyHomeDir,
			port: 0,
			mockWorkers: false,
			seedMock: false,
			idleCheckIntervalMs: 0,
		})
		try {
			const nowIso = new Date().toISOString()
			const snapDir = join(proxySrv.app.paths.weightsDir, 'snapshots', 'proxy-atd-w', 'v1')
			mkdirSync(snapDir, { recursive: true })
			writeFileSync(join(snapDir, 'config.json'), '{}')
			proxySrv.app.db.upsertWeightAsset({
				id: 'proxy-atd-w',
				displayName: 'Proxy ATD W',
				sourceKind: 'local_import',
				sourceRepo: 'local/proxy-atd-w',
				activeRevision: 'v1',
				latestRemoteRevision: null,
				quantization: '4bit',
				license: 'MIT',
				sizeBytes: 2,
				fileCount: 1,
				manifestSha256: null,
				storageRelPath: 'snapshots/proxy-atd-w/v1',
				status: 'installed',
				installedAt: nowIso,
				verifiedAt: nowIso,
				updatedAt: nowIso,
			})
			proxySrv.app.db.upsertRuntime({
				id: 'proxy-atd-rt',
				displayName: 'Proxy ATD',
				driver: 'mlx-fish-atd',
				kind: 'turn_detection',
				venvRelPath: 'mlx-fish-atd',
				host: '127.0.0.1',
				port: fakeUpstream.port ?? 18190,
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
				id: 'upstream-atd',
				displayName: 'Upstream ATD',
				task: 'turn_detection',
				family: 'Fish',
				vendor: 'fishaudio',
				runtimeId: 'proxy-atd-rt',
				weightAssetId: 'proxy-atd-w',
				upstreamModelRef: 'upstream-atd',
				capabilities: {
					task: 'turn_detection',
					batch: true,
					streaming: true,
					chunkMs: 320,
					maxContextChunks: 150,
					prerollChunks: 4,
					languages: ['en'],
				},
				defaults: {},
				enabled: true,
				createdAt: nowIso,
				updatedAt: nowIso,
			})
			proxySrv.app.runtimes.listPublicRuntimes()
			const rtState = (
				proxySrv.app.runtimes as unknown as {
					states: Map<string, { status: string; loadedModels: string[] }>
				}
			).states.get('proxy-atd-rt')
			if (rtState) {
				rtState.status = 'ready'
				rtState.loadedModels = ['upstream-atd']
			}

			// Normal proxy flow: pendingFrames queued before upstream open, string relay, close relay
			const wsUrl = `${proxySrv.baseUrl.replace('http://', 'ws://')}/v1/audio/turn-detection/realtime?model=upstream-atd&preroll_chunks=3`
			const receivedTexts: string[] = []
			const ws = new WebSocket(wsUrl)
			let closeEv: CloseEvent
			try {
				const closed = waitForWsClose(ws)
				ws.onopen = () => {
					ws.send(new Uint8Array(640))
					ws.send(JSON.stringify({ type: 'ping' }))
				}
				ws.onmessage = (ev) => {
					if (typeof ev.data === 'string') {
						receivedTexts.push(ev.data)
						if (ev.data.includes('pong')) {
							// Upstream is open now: send open-state binary & text frames
							ws.send(new Uint8Array(320))
							ws.send(JSON.stringify({ type: 'close_me' }))
						}
					}
				}
				closeEv = await closed
			} finally {
				if (ws.readyState !== WebSocket.CLOSED) ws.close(1000)
			}

			expect(seenParams.length).toBe(1)
			expect(seenParams[0]?.sr).toBe('16000')
			expect(seenParams[0]?.preroll).toBe('3')
			expect(seenParams[0]?.model).toBe('upstream-atd')
			expect(seenParams[0]?.weightDir).toContain('proxy-atd-w')
			expect(seenUpstreamMsgs).toContain('bin:640')
			expect(seenUpstreamMsgs).toContain('bin:320')
			expect(receivedTexts.some((t) => t.includes('pong'))).toBe(true)
			expect(closeEv.code).toBe(1000)
			expect(closeEv.reason).not.toContain(proxySrv.app.paths.weightsDir)

			// Upstream bare close (1005 -> normalized to 1000)
			const bareWs = new WebSocket(wsUrl)
			let bareClose: CloseEvent
			try {
				const closed = waitForWsClose(bareWs)
				bareWs.onopen = () => {
					bareWs.send(JSON.stringify({ type: 'close_bare' }))
				}
				bareClose = await closed
			} finally {
				if (bareWs.readyState !== WebSocket.CLOSED) bareWs.close(1000)
			}
			expect(bareClose.code).toBe(1000)

			// Error relay flow: upstream rejects HTTP upgrade -> error event + 1011 close
			mode = 'reject'
			const errTexts: string[] = []
			const errWs = new WebSocket(wsUrl)
			let errClose: CloseEvent
			try {
				const closed = waitForWsClose(errWs)
				errWs.onmessage = (ev) => {
					errTexts.push(String(ev.data))
				}
				errClose = await closed
			} finally {
				if (errWs.readyState !== WebSocket.CLOSED) errWs.close(1000)
			}
			expect(errTexts.some((t) => t.includes('Upstream diarization worker connection error'))).toBe(
				true,
			)
			expect(errClose.code).toBe(1011)
		} finally {
			await proxySrv.stop()
			fakeUpstream.stop(true)
		}
	})

	test('idle reaper logs errors when reapIdleRuntimes rejects', async () => {
		const errSpy = spyOn(console, 'error').mockImplementation(() => {})
		const srv = startKiwyServer({
			homeDir,
			port: 0,
			mockWorkers: true,
			idleCheckIntervalMs: 25,
		})
		try {
			srv.app.runtimes.reapIdleRuntimes = async () => {
				throw new Error('simulated sweep error')
			}
			await waitFor(() =>
				errSpy.mock.calls.some((args) =>
					String(args[0] ?? '').includes('idle runtime sweep failed'),
				),
			)
			expect(errSpy).toHaveBeenCalled()
		} finally {
			await srv.stop()
			errSpy.mockRestore()
		}
	})

	test('defaultTranscodeAudio rethrows non-ENOENT errors', () => {
		const wav = createSyntheticWav({ durationMs: 100, sampleRate: 16000 })
		const boom = Object.assign(new Error('ffmpeg exited with code 1'), { code: 'EACCES' })
		const failingExec = (() => {
			throw boom
		}) as unknown as Parameters<typeof defaultTranscodeAudio>[3]
		expect(() => defaultTranscodeAudio(wav, 'wav', 16000, failingExec)).toThrow(
			'ffmpeg exited with code 1',
		)
	})
})
