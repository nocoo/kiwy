import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { mkdtempSync, rmSync, statSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { seedMockCatalog } from '../../src/catalog.ts'
import {
	KiwyDatabase,
	toPublicJobRecord,
	toPublicVoiceProfile,
	toPublicWeightAsset,
} from '../../src/db/database.ts'
import { ensureKiwyHome, getForbiddenHostRoots, resolveInside } from '../../src/home.ts'

describe('KiwyDatabase and home path isolation', () => {
	let tempDir: string
	let db: KiwyDatabase

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), 'kiwy-db-unit-'))
		const paths = ensureKiwyHome(tempDir)
		db = new KiwyDatabase(paths.dbFile)
	})

	afterEach(() => {
		db.close()
		rmSync(tempDir, { recursive: true, force: true })
	})

	test('enforces 0600 permissions, safe path confinement, and mock catalog seeding', () => {
		const paths = ensureKiwyHome(tempDir)
		const mode = statSync(paths.dbFile).mode & 0o777
		expect(mode).toBe(0o600)

		expect(() => resolveInside(paths.weightsDir, '../escape')).toThrow('escapes allowed root')
		expect(resolveInside(paths.weightsDir, 'snapshots/a/v1')).toBe(
			join(paths.weightsDir, 'snapshots', 'a', 'v1'),
		)
		expect(getForbiddenHostRoots(paths)).toContain(paths.weightsDir)

		seedMockCatalog(paths, db)
		expect(db.listWeightAssets().length).toBe(9)
		expect(db.listRuntimes().length).toBe(8)
		expect(db.listModels().length).toBe(9)
		expect(db.listAliases().length).toBe(9)
		expect(db.listVoiceProfiles().length).toBe(1)

		const firstWeight = db.getWeightAsset('mock-whisper-turbo')
		expect(firstWeight).not.toBeNull()
		if (firstWeight) {
			const pub = toPublicWeightAsset(firstWeight)
			expect('storageRelPath' in pub).toBe(false)
			expect(pub.id).toBe('mock-whisper-turbo')
		}

		const voice = db.getVoiceProfile('lizheng')
		expect(voice).not.toBeNull()
		if (voice) {
			const pubVoice = toPublicVoiceProfile(voice)
			expect('audioRelPath' in pubVoice).toBe(false)
		}
	})

	test('resolves direct models and aliases and tracks usage rollups + jobs', () => {
		const paths = ensureKiwyHome(tempDir)
		seedMockCatalog(paths, db)

		const direct = db.resolveModelOrAlias('whisper-large-v3-turbo')
		expect(direct?.model.id).toBe('whisper-large-v3-turbo')
		expect(direct?.aliasUsed).toBeNull()

		const viaAlias = db.resolveModelOrAlias('stt/default')
		expect(viaAlias?.model.id).toBe('whisper-large-v3-turbo')
		expect(viaAlias?.aliasUsed).toBe('stt/default')

		expect(db.resolveModelOrAlias('nonexistent')).toBeNull()
		expect(db.deleteAlias('stt/fast')).toBe(true)
		expect(db.deleteAlias('stt/fast')).toBe(false)

		const nowMs = Date.parse('2026-12-13T12:00:00.000Z')
		const recentIso = new Date(nowMs - 2 * 24 * 60 * 60 * 1000).toISOString()
		const oldIso = new Date(nowMs - 45 * 24 * 60 * 60 * 1000).toISOString()

		db.recordUsageEvent({
			id: 'evt-1',
			requestId: 'req-1',
			task: 'stt',
			modelId: 'whisper-large-v3-turbo',
			aliasUsed: 'stt/default',
			runtimeId: 'mock-stt-rt',
			caller: 'speedo',
			voiceId: null,
			status: 'ok',
			httpStatus: 200,
			audioDurationMs: 4000,
			inputChars: null,
			outputChars: 42,
			outputBytes: null,
			queueMs: 5,
			decodeMs: 200,
			totalMs: 210,
			rtfx: 20,
			warnings: [],
			errorMessage: null,
			createdAt: recentIso,
		})

		db.recordUsageEvent({
			id: 'evt-2',
			requestId: 'req-2',
			task: 'stt',
			modelId: 'whisper-large-v3-turbo',
			aliasUsed: null,
			runtimeId: 'mock-stt-rt',
			caller: 'playground',
			voiceId: null,
			status: 'error',
			httpStatus: 500,
			audioDurationMs: 1000,
			inputChars: null,
			outputChars: null,
			outputBytes: null,
			queueMs: 1,
			decodeMs: null,
			totalMs: 12,
			rtfx: null,
			warnings: ['prompt_ignored'],
			errorMessage: 'boom',
			createdAt: oldIso,
		})

		const events = db.listUsageEvents({ modelId: 'whisper-large-v3-turbo', caller: 'speedo' })
		expect(events.length).toBe(1)
		expect(events[0]?.caller).toBe('speedo')

		const rollup = db.getUsageRollupForModel('whisper-large-v3-turbo', nowMs)
		expect(rollup.totalCalls).toBe(2)
		expect(rollup.okCalls).toBe(1)
		expect(rollup.errorCalls).toBe(1)
		expect(rollup.callsLast30Days).toBe(1)
		expect(rollup.totalAudioDurationMs).toBe(5000)
		expect(rollup.avgDecodeMs).toBe(200)
		expect(rollup.avgRtfx).toBe(20)

		const summary = db.getUsageSummary(nowMs)
		expect(summary.totalCalls).toBe(2)
		expect(summary.callsLast30Days).toBe(1)
		expect(summary.byCaller.length).toBe(2)

		db.upsertJob({
			id: 'job-1',
			kind: 'tts_longform',
			status: 'queued',
			modelId: 'fish-drama-3',
			voiceId: 'lizheng',
			verifySttModelId: 'whisper-large-v3-turbo',
			preset: 'podcast-target-v2',
			sourceSha256: 'abc123',
			totalSegments: 3,
			completedSegments: 0,
			outputDurationMs: null,
			workRelDir: 'job-1',
			summary: {},
			errorMessage: null,
			createdAt: recentIso,
			startedAt: null,
			finishedAt: null,
			updatedAt: recentIso,
		})
		const loadedJob = db.getJob('job-1')
		expect(loadedJob?.totalSegments).toBe(3)
		expect(db.listJobs().length).toBe(1)
		if (loadedJob) {
			const pubJob = toPublicJobRecord(loadedJob, ['master.wav'])
			expect('workRelDir' in pubJob).toBe(false)
			expect(pubJob.artifacts).toEqual(['master.wav'])
		}

		expect(db.listModelsByRuntime('mock-stt-rt').length).toBe(2)
		expect(db.deleteModel('cohere-transcribe-2.0')).toBe(true)
	})

	test('deletes unreferenced runtime cleanly and respects foreign key restriction', () => {
		const paths = ensureKiwyHome(tempDir)
		seedMockCatalog(paths, db)
		expect(() => db.deleteRuntime('mock-tts-rt')).toThrow()
		db.deleteModel('fish-drama-3')
		expect(db.deleteRuntime('mock-tts-rt')).toBe(true)
	})
})
