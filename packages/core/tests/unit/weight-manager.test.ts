import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { existsSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { KiwyDatabase } from '../../src/db/database.ts'
import { type KiwyHomePaths, ensureKiwyHome } from '../../src/home.ts'
import {
	WeightManager,
	computeDeduplicatedDirStats,
	computeDiskBreakdown,
} from '../../src/weights/weight-manager.ts'

describe('WeightManager lifecycle, deduplicated disk accounting, and GC', () => {
	let tempDir: string
	let paths: KiwyHomePaths
	let db: KiwyDatabase
	let manager: WeightManager

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), 'kiwy-weights-unit-'))
		paths = ensureKiwyHome(join(tempDir, 'home'))
		db = new KiwyDatabase(paths.dbFile)
		manager = new WeightManager(paths, db, {
			checkRemoteRevision: async (repo) => (repo === 'mlx-community/demo' ? 'rev-2' : null),
		})
	})

	afterEach(() => {
		db.close()
		rmSync(tempDir, { recursive: true, force: true })
	})

	test('deduplicates symlinked HF blobs when measuring disk usage', () => {
		const blobDir = join(tempDir, 'blobs')
		const snapDir = join(tempDir, 'snap')
		mkdirSync(blobDir, { recursive: true })
		mkdirSync(snapDir, { recursive: true })
		const blobFile = join(blobDir, 'blob1')
		writeFileSync(blobFile, 'x'.repeat(2048))
		symlinkSync(blobFile, join(snapDir, 'model-a.safetensors'))
		symlinkSync(blobFile, join(snapDir, 'model-b.safetensors'))

		const stats = computeDeduplicatedDirStats(snapDir)
		expect(stats.fileCount).toBe(2)
		expect(stats.sizeBytes).toBe(2048)
	})

	test('installs atomically, verifies integrity, detects corruption, and upgrades with rollback', async () => {
		const srcV1 = join(tempDir, 'src-v1')
		mkdirSync(srcV1, { recursive: true })
		writeFileSync(join(srcV1, 'config.json'), '{"model_type":"whisper"}')
		writeFileSync(join(srcV1, 'weights.safetensors'), 'v1-binary-data')

		const installed = manager.installFromLocalDirectory({
			id: 'demo-weight',
			displayName: 'Demo Weight',
			sourceKind: 'huggingface',
			sourceRepo: 'mlx-community/demo',
			sourceDir: srcV1,
			revision: 'rev-1',
			quantization: 'fp16',
			license: 'MIT',
		})
		expect(installed.activeRevision).toBe('rev-1')
		expect(installed.fileCount).toBe(2)
		expect(installed.status).toBe('installed')

		const verified = manager.verifyWeight('demo-weight')
		expect(verified.ok).toBe(true)

		// Corrupt one file on disk and ensure verify catches it
		const snapshotDir = manager.resolveSnapshotDir(installed)
		writeFileSync(join(snapshotDir, 'weights.safetensors'), 'tampered!')
		const corrupted = manager.verifyWeight('demo-weight')
		expect(corrupted.ok).toBe(false)
		expect(db.getWeightAsset('demo-weight')?.status).toBe('corrupted')

		// Check remote update
		const updateInfo = await manager.checkUpdate('demo-weight')
		expect(updateInfo.updateAvailable).toBe(true)
		expect(updateInfo.latestRemoteRevision).toBe('rev-2')

		// Failed smoke check must roll back cleanly to rev-1
		const srcV2 = join(tempDir, 'src-v2')
		mkdirSync(srcV2, { recursive: true })
		writeFileSync(join(srcV2, 'config.json'), '{"model_type":"whisper","v":2}')
		writeFileSync(join(srcV2, 'weights.safetensors'), 'v2-bigger-binary-payload')

		await expect(
			manager.upgradeWeight('demo-weight', {
				newRevision: 'rev-2',
				sourceDir: srcV2,
				smokeCheck: async () => {
					throw new Error('smoke failed')
				},
			}),
		).rejects.toThrow('smoke failed')
		expect(db.getWeightAsset('demo-weight')?.activeRevision).toBe('rev-1')
		expect(existsSync(join(paths.weightsSnapshotsDir, 'demo-weight', 'rev-2'))).toBe(false)

		// Successful upgrade swaps activeRevision and removes old revision
		const upgraded = await manager.upgradeWeight('demo-weight', {
			newRevision: 'rev-2',
			sourceDir: srcV2,
			quantization: 'bf16',
			smokeCheck: async (dir) => {
				expect(existsSync(join(dir, 'config.json'))).toBe(true)
			},
		})
		expect(upgraded.activeRevision).toBe('rev-2')
		expect(upgraded.quantization).toBe('bf16')
		expect(upgraded.latestRemoteRevision).toBeNull()
		expect(existsSync(join(paths.weightsSnapshotsDir, 'demo-weight', 'rev-1'))).toBe(false)
	})

	test('previews deletion, stops runtimes, deletes models/snapshots, and GCs orphan blobs & staging', async () => {
		const src = join(tempDir, 'src-del')
		mkdirSync(src, { recursive: true })
		writeFileSync(join(src, 'model.bin'), 'A'.repeat(4096))

		manager.installFromLocalDirectory({
			id: 'del-weight',
			displayName: 'Delete Me',
			sourceRepo: 'local/del',
			sourceDir: src,
			revision: 'v1',
			license: 'MIT',
		})

		const now = new Date().toISOString()
		db.upsertRuntime({
			id: 'rt-1',
			displayName: 'RT1',
			driver: 'mock',
			kind: 'stt',
			venvRelPath: 'rt-1',
			host: '127.0.0.1',
			port: 18250,
			residency: 'ondemand',
			idleUnloadSec: 60,
			estResidentMb: 100,
			estPeakMb: 200,
			config: {},
			enabled: true,
			createdAt: now,
			updatedAt: now,
		})
		db.upsertModel({
			id: 'del-model',
			displayName: 'Del Model',
			task: 'stt',
			family: 'Whisper',
			vendor: 'openai',
			runtimeId: 'rt-1',
			weightAssetId: 'del-weight',
			upstreamModelRef: 'del-model',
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
			defaults: {},
			enabled: true,
			createdAt: now,
			updatedAt: now,
		})
		db.setAlias('stt/temp', 'del-model')

		// Create an orphan HF blob and a stale staging folder
		const orphanBlob = join(paths.weightsHfBlobsDir, 'deadbeef')
		writeFileSync(orphanBlob, 'B'.repeat(1024))
		const staleStage = join(paths.weightsStagingDir, 'interrupted-op')
		mkdirSync(staleStage, { recursive: true })
		writeFileSync(join(staleStage, 'partial.bin'), 'C'.repeat(512))

		const breakdownBefore = computeDiskBreakdown(paths)
		expect(breakdownBefore.weightsBytes).toBe(4096)
		expect(breakdownBefore.orphanBlobsCount).toBe(1)
		expect(breakdownBefore.stagingCount).toBe(1)
		expect(breakdownBefore.reclaimableBytes).toBe(1536)

		const preview = manager.getDeletePreview('del-weight')
		expect(preview.affectedModelIds).toEqual(['del-model'])
		expect(preview.affectedAliases).toEqual(['stt/temp'])
		expect(preview.affectedRuntimeIds).toEqual(['rt-1'])

		const stopped: string[] = []
		const result = await manager.deleteWeight('del-weight', {
			onStopRuntime: (rtId) => {
				stopped.push(rtId)
			},
		})
		expect(stopped).toEqual(['rt-1'])
		expect(result.deletedModels).toEqual(['del-model'])
		expect(result.orphanBlobsRemoved).toBe(1)
		expect(result.reclaimedBytes).toBe(4096 + 1536)
		expect(db.getWeightAsset('del-weight')).toBeNull()
		expect(db.getModel('del-model')).toBeNull()
		expect(db.getAlias('stt/temp')).toBeNull()
		expect(existsSync(orphanBlob)).toBe(false)
		expect(existsSync(staleStage)).toBe(false)

		const breakdownAfter = computeDiskBreakdown(paths)
		expect(breakdownAfter.weightsBytes).toBe(0)
		expect(breakdownAfter.reclaimableBytes).toBe(0)
	})
})
