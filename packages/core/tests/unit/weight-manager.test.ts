import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	rmSync,
	symlinkSync,
	truncateSync,
	writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { KiwyDatabase } from '../../src/db/database.ts'
import { ensureKiwyHome, type KiwyHomePaths } from '../../src/home.ts'
import {
	computeDeduplicatedDirStats,
	computeDiskBreakdown,
	WeightManager,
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

		// Missing directory, nested directory, symlinked directory, and broken symlink
		expect(computeDeduplicatedDirStats(join(tempDir, 'does-not-exist')).fileCount).toBe(0)
		const nestedSrc = join(tempDir, 'nested-src')
		mkdirSync(join(nestedSrc, 'sub'), { recursive: true })
		writeFileSync(join(nestedSrc, 'sub', 'tok.json'), '{}')
		const linkedDir = join(tempDir, 'linked-dir')
		mkdirSync(linkedDir, { recursive: true })
		writeFileSync(join(linkedDir, 'extra.bin'), '12345')
		symlinkSync(linkedDir, join(nestedSrc, 'sub-link'))
		const brokenDir = join(tempDir, 'broken-dir')
		mkdirSync(brokenDir, { recursive: true })
		symlinkSync(join(tempDir, 'missing-target'), join(brokenDir, 'broken-link'))
		expect(computeDeduplicatedDirStats(brokenDir).fileCount).toBe(0)
		const nestedStats = computeDeduplicatedDirStats(nestedSrc)
		expect(nestedStats.fileCount).toBe(2)

		// Sparse > 16 MiB file exercises head+tail quick hashing
		const largeDir = join(tempDir, 'large-src')
		mkdirSync(largeDir, { recursive: true })
		const largeFile = join(largeDir, 'big.safetensors')
		writeFileSync(largeFile, 'head')
		truncateSync(largeFile, 17 * 1024 * 1024)
		const largeAsset = manager.installFromLocalDirectory({
			id: 'large-weight',
			displayName: 'Large Weight',
			sourceRepo: 'local/large',
			sourceDir: largeDir,
			revision: 'v1',
			license: 'MIT',
		})
		expect(largeAsset.sizeBytes).toBe(17 * 1024 * 1024)

		// Install nested symlinked tree in move mode, and verify computeDiskBreakdown follows symlinked dirs
		const installedNested = manager.installFromLocalDirectory({
			id: 'nested-weight',
			displayName: 'Nested Weight',
			sourceRepo: 'local/nested',
			sourceDir: nestedSrc,
			revision: 'v1',
			license: 'MIT',
			mode: 'move',
		})
		expect(installedNested.fileCount).toBe(2)
		expect(existsSync(nestedSrc)).toBe(false)
		symlinkSync(linkedDir, join(manager.resolveSnapshotDir(installedNested), 'extra-dir-link'))
		expect(computeDiskBreakdown(paths).weightsBytes).toBeGreaterThan(0)
		// Re-install same revision exercises existing target cleanup
		writeFileSync(join(largeDir, 'big.safetensors'), 'small')
		const reinstalled = manager.installFromLocalDirectory({
			id: 'large-weight',
			displayName: 'Large Weight',
			sourceRepo: 'local/large',
			sourceDir: largeDir,
			revision: 'v1',
			license: 'MIT',
		})
		expect(reinstalled.sizeBytes).toBe(5)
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

		// Guard errors on missing/invalid inputs
		expect(() =>
			manager.installFromLocalDirectory({
				id: '../bad',
				displayName: 'Bad',
				sourceRepo: 'local/bad',
				sourceDir: tempDir,
				license: 'MIT',
			}),
		).toThrow('Invalid weight asset ID')
		expect(() =>
			manager.installFromLocalDirectory({
				id: 'bad-rev',
				displayName: 'Bad Rev',
				sourceRepo: 'local/bad',
				sourceDir: tempDir,
				revision: '../bad',
				license: 'MIT',
			}),
		).toThrow('Invalid revision ID')
		expect(() =>
			manager.installFromLocalDirectory({
				id: 'missing-dir',
				displayName: 'Missing',
				sourceRepo: 'local/missing',
				sourceDir: join(tempDir, 'nope'),
				license: 'MIT',
			}),
		).toThrow('does not exist')
		const emptyDir = join(tempDir, 'empty-dir')
		mkdirSync(emptyDir, { recursive: true })
		expect(() =>
			manager.installFromLocalDirectory({
				id: 'empty-dir',
				displayName: 'Empty',
				sourceRepo: 'local/empty',
				sourceDir: emptyDir,
				license: 'MIT',
			}),
		).toThrow('contains no files')
		expect(() => manager.verifyWeight('missing-weight')).toThrow('Weight asset not found')
		await expect(manager.checkUpdate('missing-weight')).rejects.toThrow('Weight asset not found')
		expect(() => manager.getDeletePreview('missing-weight')).toThrow('Weight asset not found')
		await expect(manager.deleteWeight('missing-weight')).rejects.toThrow('Weight asset not found')
		await expect(
			manager.upgradeWeight('missing-weight', { newRevision: 'v2', sourceDir: src }),
		).rejects.toThrow('Weight asset not found')

		const wRow = manager.installFromLocalDirectory({
			id: 'missing-snap-weight',
			displayName: 'Missing Snap',
			sourceRepo: 'local/snap',
			sourceDir: src,
			revision: 'v1',
			license: 'MIT',
		})
		await expect(
			manager.upgradeWeight('missing-snap-weight', { newRevision: '../bad', sourceDir: src }),
		).rejects.toThrow('Invalid revision ID')
		await expect(
			manager.upgradeWeight('missing-snap-weight', { newRevision: 'v1', sourceDir: src }),
		).rejects.toThrow('already on revision')
		await expect(
			manager.upgradeWeight('missing-snap-weight', {
				newRevision: 'v2',
				sourceDir: join(tempDir, 'no-such-src'),
			}),
		).rejects.toThrow('does not exist')
		await expect(
			manager.upgradeWeight('missing-snap-weight', { newRevision: 'v2', sourceDir: emptyDir }),
		).rejects.toThrow('contains no files')

		rmSync(manager.resolveSnapshotDir(wRow), { recursive: true, force: true })
		const missingSnapVerify = manager.verifyWeight('missing-snap-weight')
		expect(missingSnapVerify.ok).toBe(false)
		expect(missingSnapVerify.reason).toContain('missing on disk')
	})

	test('caches runtimes directory size within TTL and refreshes on expiry or bypass', () => {
		const rtFile = join(paths.runtimesDir, 'venv-marker.bin')
		writeFileSync(rtFile, 'a'.repeat(1024))
		const baseMs = 1_000_000

		const first = computeDiskBreakdown(paths, { nowMs: baseMs })
		expect(first.runtimesBytes).toBe(1024)

		writeFileSync(join(paths.runtimesDir, 'extra.bin'), 'b'.repeat(512))
		const cached = computeDiskBreakdown(paths, { nowMs: baseMs + 30_000 })
		expect(cached.runtimesBytes).toBe(1024)

		const bypassed = computeDiskBreakdown(paths, {
			nowMs: baseMs + 30_000,
			bypassRuntimesCache: true,
		})
		expect(bypassed.runtimesBytes).toBe(1536)

		writeFileSync(join(paths.runtimesDir, 'later.bin'), 'c'.repeat(256))
		const expired = computeDiskBreakdown(paths, { nowMs: baseMs + 95_000 })
		expect(expired.runtimesBytes).toBe(1792)
	})
})
