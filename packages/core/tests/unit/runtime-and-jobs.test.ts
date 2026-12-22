import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { mkdtempSync, rmSync, unlinkSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { createSyntheticWav } from '../../src/audio/wav.ts'
import { seedMockCatalog } from '../../src/catalog.ts'
import { KiwyDatabase } from '../../src/db/database.ts'
import { DriverRegistry } from '../../src/drivers/registry.ts'
import { ensureKiwyHome, type KiwyHomePaths } from '../../src/home.ts'
import { JobManager, splitLongformText } from '../../src/jobs/job-manager.ts'
import {
	defaultProbeHealth,
	defaultSpawnProcess,
	type ManagedProcess,
	MemoryBudgetError,
	RuntimeManager,
} from '../../src/runtime/runtime-manager.ts'
import { WeightManager } from '../../src/weights/weight-manager.ts'

describe('RuntimeManager and JobManager', () => {
	let tempDir: string
	let paths: KiwyHomePaths
	let db: KiwyDatabase
	let weights: WeightManager

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), 'kiwy-rt-job-'))
		paths = ensureKiwyHome(join(tempDir, 'home'))
		db = new KiwyDatabase(paths.dbFile)
		seedMockCatalog(paths, db)
		weights = new WeightManager(paths, db)
	})

	afterEach(() => {
		db.close()
		rmSync(tempDir, { recursive: true, force: true })
	})

	test('manages runtime start, logs, exclusive eviction, LRU memory guard, and idle reaping', async () => {
		let nowMs = 1_700_000_000_000
		let availMb = 10_000

		// Register an ondemand runtime alongside the seeded mock-stt-rt (pinned) and mock-tts-rt (exclusive)
		const nowIso = new Date(nowMs).toISOString()
		db.upsertRuntime({
			id: 'ondemand-stt',
			displayName: 'Ondemand STT',
			driver: 'mock',
			kind: 'stt',
			venvRelPath: 'ondemand-stt',
			host: '127.0.0.1',
			port: 18195,
			residency: 'ondemand',
			idleUnloadSec: 60,
			estResidentMb: 3000,
			estPeakMb: 3500,
			config: {},
			enabled: true,
			createdAt: nowIso,
			updatedAt: nowIso,
		})
		db.upsertModel({
			id: 'ondemand-model',
			displayName: 'Ondemand Model',
			task: 'stt',
			family: 'Qwen3-ASR',
			vendor: 'qwen',
			runtimeId: 'ondemand-stt',
			weightAssetId: 'mock-whisper-turbo',
			upstreamModelRef: 'qwen3',
			capabilities: {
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
			defaults: {},
			enabled: true,
			createdAt: nowIso,
			updatedAt: nowIso,
		})

		const manager = new RuntimeManager(
			paths,
			db,
			weights,
			new DriverRegistry({ forceMock: true }),
			{
				repoRoot: tempDir,
				now: () => nowMs,
				getMemorySnapshot: () => ({
					totalMemBytes: 64 * 1024 ** 3,
					availableMemBytes: availMb * 1024 ** 2,
					swapUsedBytes: 0,
				}),
			},
		)

		const receivedLogs: string[] = []
		const unsub = manager.subscribeLogs('ondemand-stt', (entry) => receivedLogs.push(entry.line))

		const rt1 = await manager.startRuntime('ondemand-stt')
		expect(rt1.status).toBe('ready')
		expect(manager.getTotalWorkersVramBytes()).toBe(3000 * 1024 * 1024)
		expect(receivedLogs.length).toBeGreaterThan(0)
		expect(manager.getLogs('ondemand-stt').length).toBeGreaterThan(0)
		unsub()

		// Starting exclusive mock-tts-rt must proactively evict idle ondemand-stt
		const exclusiveRt = await manager.startRuntime('mock-tts-rt')
		expect(exclusiveRt.status).toBe('ready')
		expect(manager.getRuntimeStatus('ondemand-stt')).toBe('stopped')

		// Idle reaper should unload exclusive runtime after idleUnloadSec (300s)
		nowMs += 350_000
		const reaped = await manager.reapIdleRuntimes()
		expect(reaped).toEqual(['mock-tts-rt'])
		expect(manager.getRuntimeStatus('mock-tts-rt')).toBe('stopped')

		// Insufficient memory throws MemoryBudgetError
		availMb = 500
		await expect(manager.startRuntime('mock-tts-rt')).rejects.toThrow(MemoryBudgetError)

		// Active streaming lease must protect ondemand runtime from exclusive eviction and idle reaping
		availMb = 10_000
		const diarModel = db.getModel('nemotron-3-diarization-8bit')
		if (!diarModel) throw new Error('missing nemotron-3-diarization-8bit')
		const streamLease = await manager.acquireStream(diarModel)
		expect(manager.listPublicRuntimes().find((r) => r.id === 'mock-diar-rt')?.activeStreams).toBe(1)
		await manager.startRuntime('mock-tts-rt')
		expect(manager.getRuntimeStatus('mock-diar-rt')).toBe('ready')
		nowMs += 400_000
		const reapedWhileStreaming = await manager.reapIdleRuntimes()
		expect(reapedWhileStreaming).not.toContain('mock-diar-rt')
		streamLease.release()
		streamLease.release()
		expect(manager.listPublicRuntimes().find((r) => r.id === 'mock-diar-rt')?.activeStreams).toBe(0)
		nowMs += 700_000
		const reapedAfterRelease = await manager.reapIdleRuntimes()
		expect(reapedAfterRelease).toContain('mock-diar-rt')

		// Loose 5-minute periodic sweep: use right after a tick -> survive +5m -> unload on +10m
		const diarRtRow = db.getRuntime('mock-diar-rt')
		expect(diarRtRow?.idleUnloadSec).toBe(300)
		await manager.executeOnModel(diarModel, async () => 'use-1')
		nowMs += 299_000
		expect(await manager.reapIdleRuntimes()).not.toContain('mock-diar-rt')
		// Using again resets the idle window so the next +5m sweep still keeps it warm
		await manager.executeOnModel(diarModel, async () => 'use-2')
		nowMs += 299_000
		expect(await manager.reapIdleRuntimes()).not.toContain('mock-diar-rt')
		// Waiting past the threshold lets the following 5m sweep unload it (worst case ~10m)
		nowMs += 2_000
		expect(await manager.reapIdleRuntimes()).toContain('mock-diar-rt')

		// Restart & stopAll
		availMb = 10_000
		const restarted = await manager.restartRuntime('mock-stt-rt')
		expect(restarted.status).toBe('ready')
		expect(manager.listPublicRuntimes().length).toBe(9)
		await manager.stopAll()
		expect(manager.getRuntimeStatus('mock-stt-rt')).toBe('stopped')
	})

	test('spawns external worker process, waits for health, and handles crash/timeout', async () => {
		const nowIso = new Date().toISOString()
		db.upsertRuntime({
			id: 'ext-rt',
			displayName: 'External Whisper',
			driver: 'mlx-whisper',
			kind: 'stt',
			venvRelPath: 'ext-rt',
			host: '127.0.0.1',
			port: 18198,
			residency: 'ondemand',
			idleUnloadSec: 60,
			estResidentMb: 512,
			estPeakMb: 1024,
			config: {},
			enabled: true,
			createdAt: nowIso,
			updatedAt: nowIso,
		})
		db.upsertModel({
			id: 'ext-whisper',
			displayName: 'Ext Whisper',
			task: 'stt',
			family: 'Whisper',
			vendor: 'openai',
			runtimeId: 'ext-rt',
			weightAssetId: 'mock-whisper-turbo',
			upstreamModelRef: 'ext-whisper',
			capabilities: {
				task: 'stt',
				batch: true,
				streaming: false,
				partials: false,
				wordTimestamps: true,
				diarization: false,
				hotwords: { supported: true },
				autoLanguage: true,
				languages: ['en'],
			},
			defaults: {},
			enabled: true,
			createdAt: nowIso,
			updatedAt: nowIso,
		})

		let killed = false
		let healthCalls = 0
		let exitResolver!: (code: number | null) => void

		const manager = new RuntimeManager(
			paths,
			db,
			weights,
			new DriverRegistry({ forceMock: false }),
			{
				repoRoot: tempDir,
				healthPollMs: 5,
				healthTimeoutMs: 500,
				getMemorySnapshot: () => ({
					totalMemBytes: 64 * 1024 ** 3,
					availableMemBytes: 32 * 1024 ** 3,
					swapUsedBytes: 0,
				}),
				spawnProcess: (_spec, onLog): ManagedProcess => {
					onLog('stdout', 'worker booting')
					return {
						pid: 42424,
						kill: () => {
							killed = true
							exitResolver(0)
						},
						exited: new Promise<number | null>((resolve) => {
							exitResolver = resolve
						}),
					}
				},
				probeHealth: async () => {
					healthCalls += 1
					if (healthCalls === 1) return { ok: false }
					if (healthCalls === 2) return { ok: true, loadedModels: [], vramMb: 0 }
					return { ok: true, loadedModels: ['ext-whisper'], vramMb: 900 }
				},
			},
		)

		const started = await manager.startRuntime('ext-rt')
		expect(started.status).toBe('ready')
		expect(started.pid).toBe(42424)
		expect(started.vramMb).toBe(0)

		const extModel = db.getModel('ext-whisper')
		if (!extModel) throw new Error('missing ext-whisper')
		await manager.executeOnModel(extModel, async () => 'done')
		expect(manager.listPublicRuntimes().find((r) => r.id === 'ext-rt')?.vramMb).toBe(900)
		const extLease = await manager.acquireStream(extModel)
		expect(extLease.inProcess).toBe(false)
		extLease.release()
		await Bun.sleep(10)
		await manager.stopRuntime('ext-rt')
		expect(killed).toBe(true)

		// Exercise defaultSpawnProcess and defaultProbeHealth directly
		const logged: string[] = []
		const realProc = defaultSpawnProcess(
			{
				command: [process.execPath, '-e', 'console.log("hello-out"); console.error("hello-err")'],
				cwd: tempDir,
				env: {},
			},
			(stream, line) => logged.push(`${stream}:${line}`),
		)
		const exitCode = await realProc.exited
		expect(exitCode).toBe(0)
		realProc.kill()

		const healthServer = Bun.serve({
			hostname: '127.0.0.1',
			port: 0,
			fetch: (req) => {
				if (new URL(req.url).pathname === '/health') {
					return Response.json({ status: 'ok', loadedModels: ['m1'], vramMb: 123 })
				}
				return new Response('nope', { status: 404 })
			},
		})
		try {
			const probed = await defaultProbeHealth(`http://127.0.0.1:${healthServer.port}`)
			expect(probed.ok).toBe(true)
			expect(probed.vramMb).toBe(123)
		} finally {
			healthServer.stop(true)
		}
	})

	test('deduplicates concurrent startRuntime and acquireStream calls per runtimeId and retries cleanly after failure', async () => {
		const nowIso = new Date().toISOString()
		db.upsertRuntime({
			id: 'ext-atd-rt',
			displayName: 'External ATD',
			driver: 'mlx-fish-atd',
			kind: 'turn_detection',
			venvRelPath: 'ext-atd-rt',
			host: '127.0.0.1',
			port: 18298,
			residency: 'ondemand',
			idleUnloadSec: 60,
			estResidentMb: 512,
			estPeakMb: 1024,
			config: {},
			enabled: true,
			createdAt: nowIso,
			updatedAt: nowIso,
		})
		db.upsertModel({
			id: 'ext-atd-model',
			displayName: 'External ATD Model',
			task: 'turn_detection',
			family: 'Fish-ATD',
			vendor: 'fishaudio',
			runtimeId: 'ext-atd-rt',
			weightAssetId: 'mock-whisper-turbo',
			upstreamModelRef: 'ext-atd-model',
			capabilities: {
				task: 'turn_detection',
				batch: false,
				streaming: true,
				chunkMs: 80,
				maxContextChunks: 150,
				prerollChunks: 6,
				languages: ['en', 'zh'],
			},
			defaults: {},
			enabled: true,
			createdAt: nowIso,
			updatedAt: nowIso,
		})

		let availMb = 32_768
		let spawnCount = 0
		let probeCalls = 0
		let crashNextSpawn = false
		const exitResolvers: Array<(code: number | null) => void> = []

		const manager = new RuntimeManager(
			paths,
			db,
			weights,
			new DriverRegistry({ forceMock: false }),
			{
				repoRoot: tempDir,
				healthPollMs: 10,
				healthTimeoutMs: 500,
				getMemorySnapshot: () => ({
					totalMemBytes: 64 * 1024 ** 3,
					availableMemBytes: availMb * 1024 ** 2,
					swapUsedBytes: 0,
				}),
				spawnProcess: (): ManagedProcess => {
					spawnCount += 1
					const pid = 51000 + spawnCount
					const shouldCrash = crashNextSpawn
					let resolveExit!: (code: number | null) => void
					const exited = new Promise<number | null>((resolve) => {
						resolveExit = resolve
					})
					exitResolvers.push(resolveExit)
					if (shouldCrash) {
						queueMicrotask(() => resolveExit(3))
					}
					return {
						pid,
						kill: () => resolveExit(0),
						exited,
					}
				},
				probeHealth: async () => {
					probeCalls += 1
					await Bun.sleep(15)
					return probeCalls >= 2
						? { ok: true, loadedModels: ['ext-atd-model'], vramMb: 600 }
						: { ok: false }
				},
			},
		)

		const atdModel = db.getModel('ext-atd-model')
		if (!atdModel) throw new Error('missing ext-atd-model')

		// Two simultaneous acquireStream calls plus a staggered startRuntime 9ms later must share one spawn
		const p1 = manager.acquireStream(atdModel)
		const p2 = manager.acquireStream(atdModel)
		await Bun.sleep(9)
		const p3 = manager.startRuntime('ext-atd-rt')

		const [lease1, lease2, rtState] = await Promise.all([p1, p2, p3])
		expect(spawnCount).toBe(1)
		expect(rtState.status).toBe('ready')
		expect(rtState.pid).toBe(51001)
		expect(manager.listPublicRuntimes().find((r) => r.id === 'ext-atd-rt')?.activeStreams).toBe(2)
		const launchLogs = manager
			.getLogs('ext-atd-rt')
			.filter((entry) => entry.line.startsWith('Launching '))
		expect(launchLogs.length).toBe(1)

		lease1.release()
		lease2.release()
		await manager.stopRuntime('ext-atd-rt')

		// MemoryBudgetError during concurrent startup must reset status to stopped and release the lock
		availMb = 128
		const [memErr1, memErr2] = await Promise.allSettled([
			manager.startRuntime('ext-atd-rt'),
			manager.startRuntime('ext-atd-rt'),
		])
		expect(memErr1.status).toBe('rejected')
		expect(memErr2.status).toBe('rejected')
		expect(manager.getRuntimeStatus('ext-atd-rt')).toBe('stopped')
		expect(spawnCount).toBe(1)

		// Early worker crash during concurrent startup must reject both callers and allow a clean retry
		availMb = 32_768
		crashNextSpawn = true
		probeCalls = 0
		const [crash1, crash2] = await Promise.allSettled([
			manager.startRuntime('ext-atd-rt'),
			manager.startRuntime('ext-atd-rt'),
		])
		expect(crash1.status).toBe('rejected')
		expect(crash2.status).toBe('rejected')
		expect(spawnCount).toBe(2)
		expect(manager.getRuntimeStatus('ext-atd-rt')).toBe('error')

		// Subsequent retry succeeds cleanly with a fresh single spawn
		crashNextSpawn = false
		probeCalls = 0
		const recovered = await manager.startRuntime('ext-atd-rt')
		expect(recovered.status).toBe('ready')
		expect(recovered.pid).toBe(51003)
		expect(spawnCount).toBe(3)
		await manager.stopRuntime('ext-atd-rt')
	})

	test('splits longform text, synthesizes with checkpoints, verifies via STT, cancels, and resumes', async () => {
		const chunks = splitLongformText(
			'第一句欢迎来到本地语音平台。第二句我们来测试长文本自动切段！第三句结束后将进行本地转写质检。',
			22,
		)
		expect(chunks.length).toBeGreaterThanOrEqual(2)
		expect(splitLongformText('   ')).toEqual([])
		expect(splitLongformText('abcdefghijklmnopqrstuvwxyz', 20)).toEqual([
			'abcdefghijklmnopqrst',
			'uvwxyz',
		])

		let synthCount = 0
		const jobManager = new JobManager(paths, db, {
			synthesizeSegment: async () => {
				synthCount += 1
				return {
					audioBytes: createSyntheticWav({ durationMs: 200, sampleRate: 24000 }),
					sampleRate: 24000,
					durationMs: 200,
					decodeMs: 15,
				}
			},
			verifyAudioWithStt: async () => ({
				text: '本地语音平台质检通过',
				decodeMs: 10,
			}),
		})

		const events: string[] = []
		const submitted = jobManager.submitLongformTts({
			modelId: 'fish-drama-3',
			voiceId: 'lizheng',
			verifySttModelId: 'whisper-large-v3-turbo',
			text: '第一段节目开场测试文本内容。第二段继续介绍本地语音平台管理功能！',
			maxChunkChars: 20,
		})
		const unsub = jobManager.subscribe(submitted.id, (rec) => events.push(rec.status))

		const done = await jobManager.waitForJob(submitted.id)
		unsub()
		expect(done?.status).toBe('completed')
		expect(done?.totalSegments).toBeGreaterThanOrEqual(2)
		expect(done?.artifacts).toContain('master.wav')
		expect(done?.artifacts).toContain('verify.json')
		expect(events).toContain('completed')

		const wavArtifact = jobManager.getArtifactBytes(submitted.id, 'master.wav')
		expect(wavArtifact.contentType).toBe('audio/wav')
		expect(wavArtifact.bytes.byteLength).toBeGreaterThan(44)
		expect(jobManager.getArtifactBytes(submitted.id, 'verify.json').contentType).toBe(
			'application/json',
		)
		expect(jobManager.getArtifactBytes(submitted.id, 'source.txt').contentType).toBe(
			'text/plain; charset=utf-8',
		)
		expect(() => jobManager.getArtifactBytes('no-such-job', 'master.wav')).toThrow('Job not found')
		expect(() => jobManager.getArtifactBytes(submitted.id, 'missing.wav')).toThrow(
			'Artifact not found',
		)
		expect(() => jobManager.getArtifactBytes(submitted.id, '../secret')).toThrow('Invalid artifact')
		expect(() => jobManager.submitLongformTts({ modelId: 'fish-drama-3', text: '   ' })).toThrow(
			'cannot be empty',
		)
		expect(() => jobManager.cancelJob('no-such-job')).toThrow('Job not found')
		expect(() => jobManager.resumeJob('no-such-job')).toThrow('Job not found')

		// Resume should reuse existing segment WAV checkpoints without re-synthesizing
		const beforeResumeSynthCount = synthCount
		jobManager.resumeJob(submitted.id)
		const resumed = await jobManager.waitForJob(submitted.id)
		expect(resumed?.status).toBe('completed')
		expect(synthCount).toBe(beforeResumeSynthCount)

		// Cancel already-completed returns unchanged; cancelling an in-flight job marks cancelled
		const cancelled = jobManager.cancelJob(submitted.id)
		expect(cancelled.status).toBe('completed')

		const slowJob = jobManager.submitLongformTts({
			modelId: 'fish-drama-3',
			text: '第一段。第二段。',
			maxChunkChars: 4,
		})
		const cancelledInFlight = jobManager.cancelJob(slowJob.id)
		expect(cancelledInFlight.status).toBe('cancelled')
		await jobManager.waitForJob(slowJob.id)

		// Missing plan.json marks resumed job failed
		unlinkSync(join(paths.jobsDir, slowJob.id, 'plan.json'))
		jobManager.resumeJob(slowJob.id)
		const failedJob = await jobManager.waitForJob(slowJob.id)
		expect(failedJob?.status).toBe('failed')
		expect(jobManager.listJobs().length).toBe(2)
	})
})
