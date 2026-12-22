import { createHash, randomUUID } from 'node:crypto'
import {
	closeSync,
	constants,
	copyFileSync,
	existsSync,
	lstatSync,
	mkdirSync,
	openSync,
	readdirSync,
	readFileSync,
	readSync,
	realpathSync,
	renameSync,
	rmSync,
	statSync,
	unlinkSync,
} from 'node:fs'
import { join, relative } from 'node:path'

import type { DiskBreakdown, WeightSourceKind } from '@kiwy/shared'
import { isValidLogicalId } from '@kiwy/shared'

import type { KiwyDatabase, WeightAssetRow } from '../db/database.ts'
import type { KiwyHomePaths } from '../home.ts'
import { resolveInside } from '../home.ts'

export interface DirStats {
	sizeBytes: number
	fileCount: number
	manifestSha256: string
}

export interface InstallLocalWeightInput {
	id: string
	displayName: string
	sourceKind?: WeightSourceKind
	sourceRepo: string
	sourceDir: string
	revision?: string
	quantization?: string | null
	license: string
	mode?: 'copy' | 'move'
}

export interface UpgradeWeightInput {
	newRevision: string
	sourceDir: string
	quantization?: string | null
	smokeCheck?: (snapshotAbsDir: string) => Promise<void> | void
	removePreviousRevision?: boolean
}

export interface VerifyWeightResult {
	assetId: string
	ok: boolean
	reason: string | null
	sizeBytes: number
	fileCount: number
	manifestSha256: string | null
	verifiedAt: string
}

export interface DeleteWeightPreview {
	assetId: string
	sizeBytes: number
	affectedModelIds: string[]
	affectedAliases: string[]
	affectedRuntimeIds: string[]
}

export interface DeleteWeightResult {
	assetId: string
	deletedModels: string[]
	stoppedRuntimes: string[]
	reclaimedBytes: number
	orphanBlobsRemoved: number
}

export interface GcResult {
	reclaimedBytes: number
	orphanBlobsRemoved: number
	stagingDirsRemoved: number
}

export type RemoteRevisionChecker = (sourceRepo: string) => Promise<string | null>

export function computeDeduplicatedDirStats(rootDir: string): DirStats {
	if (!existsSync(rootDir)) {
		return { sizeBytes: 0, fileCount: 0, manifestSha256: createHash('sha256').digest('hex') }
	}
	const seenInodes = new Set<string>()
	const entries: Array<{ relPath: string; size: number; fileHash: string }> = []
	let totalBytes = 0
	let fileCount = 0

	const walk = (currentDir: string): void => {
		const names = readdirSync(currentDir).sort()
		for (const name of names) {
			const abs = join(currentDir, name)
			let lst: ReturnType<typeof lstatSync>
			try {
				lst = lstatSync(abs)
			} catch {
				continue
			}
			if (lst.isDirectory()) {
				walk(abs)
				continue
			}
			let realTarget = abs
			let st = lst
			if (lst.isSymbolicLink()) {
				try {
					realTarget = realpathSync(abs)
					st = statSync(realTarget)
				} catch {
					continue
				}
				if (st.isDirectory()) {
					walk(abs)
					continue
				}
			}
			if (!st.isFile()) continue

			const inodeKey = `${st.dev}:${st.ino}`
			if (!seenInodes.has(inodeKey)) {
				seenInodes.add(inodeKey)
				totalBytes += st.size
			}
			fileCount += 1
			const relPath = relative(rootDir, abs).replaceAll('\\', '/')
			const fileHash = hashFileQuick(realTarget, st.size)
			entries.push({ relPath, size: st.size, fileHash })
		}
	}

	walk(rootDir)
	entries.sort((a, b) => a.relPath.localeCompare(b.relPath))
	const manifest = createHash('sha256')
	for (const entry of entries) {
		manifest.update(`${entry.relPath}:${entry.size}:${entry.fileHash}\n`)
	}

	return {
		sizeBytes: totalBytes,
		fileCount,
		manifestSha256: manifest.digest('hex'),
	}
}

export function computeDeduplicatedSizeBytes(rootDir: string): number {
	if (!existsSync(rootDir)) return 0
	const seenInodes = new Set<string>()
	let totalBytes = 0

	const walk = (currentDir: string): void => {
		for (const name of readdirSync(currentDir)) {
			const abs = join(currentDir, name)
			let lst: ReturnType<typeof lstatSync>
			try {
				lst = lstatSync(abs)
			} catch {
				continue
			}
			if (lst.isDirectory()) {
				walk(abs)
				continue
			}
			let st = lst
			if (lst.isSymbolicLink()) {
				try {
					st = statSync(realpathSync(abs))
				} catch {
					continue
				}
				if (st.isDirectory()) {
					walk(abs)
					continue
				}
			}
			if (!st.isFile()) continue
			const inodeKey = `${st.dev}:${st.ino}`
			if (!seenInodes.has(inodeKey)) {
				seenInodes.add(inodeKey)
				totalBytes += st.size
			}
		}
	}

	walk(rootDir)
	return totalBytes
}

function hashFileQuick(filePath: string, fileSize: number): string {
	// Hash full contents for <= 16 MiB files; for multi-GB safetensors, read only head+tail
	// via positional readSync to keep integrity verification O(1) memory and fast.
	if (fileSize <= 16 * 1024 * 1024) {
		return createHash('sha256').update(readFileSync(filePath)).digest('hex')
	}
	const chunkLen = 64 * 1024
	const head = Buffer.alloc(chunkLen)
	const tail = Buffer.alloc(chunkLen)
	const fd = openSync(filePath, 'r')
	try {
		readSync(fd, head, 0, chunkLen, 0)
		readSync(fd, tail, 0, chunkLen, Math.max(0, fileSize - chunkLen))
	} finally {
		closeSync(fd)
	}
	return createHash('sha256')
		.update(String(fileSize))
		.update(':')
		.update(head)
		.update(tail)
		.digest('hex')
}

function copyFileFast(srcPath: string, dstPath: string): void {
	try {
		copyFileSync(srcPath, dstPath, constants.COPYFILE_FICLONE)
	} catch {
		copyFileSync(srcPath, dstPath)
	}
}

function copyTreeResolvingSymlinks(srcDir: string, dstDir: string): void {
	mkdirSync(dstDir, { recursive: true })
	for (const name of readdirSync(srcDir)) {
		const srcPath = join(srcDir, name)
		const dstPath = join(dstDir, name)
		const lst = lstatSync(srcPath)
		if (lst.isDirectory()) {
			copyTreeResolvingSymlinks(srcPath, dstPath)
			continue
		}
		if (lst.isSymbolicLink()) {
			const resolved = realpathSync(srcPath)
			const st = statSync(resolved)
			if (st.isDirectory()) {
				copyTreeResolvingSymlinks(resolved, dstPath)
			} else if (st.isFile()) {
				copyFileFast(resolved, dstPath)
			}
			continue
		}
		if (lst.isFile()) {
			copyFileFast(srcPath, dstPath)
		}
	}
}

function collectLiveSnapshotInodes(snapshotsDir: string): Set<string> {
	const live = new Set<string>()
	if (!existsSync(snapshotsDir)) return live
	const walk = (dir: string): void => {
		for (const name of readdirSync(dir)) {
			const abs = join(dir, name)
			let lst: ReturnType<typeof lstatSync>
			try {
				lst = lstatSync(abs)
			} catch {
				continue
			}
			if (lst.isDirectory()) {
				walk(abs)
				continue
			}
			let st = lst
			if (lst.isSymbolicLink()) {
				try {
					st = statSync(realpathSync(abs))
				} catch {
					continue
				}
				if (st.isDirectory()) {
					walk(abs)
					continue
				}
			}
			if (st.isFile()) {
				live.add(`${st.dev}:${st.ino}`)
			}
		}
	}
	walk(snapshotsDir)
	return live
}

function findOrphanBlobs(paths: KiwyHomePaths): Array<{ path: string; sizeBytes: number }> {
	if (!existsSync(paths.weightsHfBlobsDir)) return []
	const liveInodes = collectLiveSnapshotInodes(paths.weightsSnapshotsDir)
	const orphans: Array<{ path: string; sizeBytes: number }> = []
	for (const name of readdirSync(paths.weightsHfBlobsDir)) {
		const abs = join(paths.weightsHfBlobsDir, name)
		let st: ReturnType<typeof lstatSync>
		try {
			st = lstatSync(abs)
		} catch {
			continue
		}
		if (!st.isFile()) continue
		const inodeKey = `${st.dev}:${st.ino}`
		if (!liveInodes.has(inodeKey)) {
			orphans.push({ path: abs, sizeBytes: st.size })
		}
	}
	return orphans
}

const RUNTIMES_SIZE_CACHE_TTL_MS = 60_000
const runtimesSizeCache = new Map<string, { bytes: number; expiresAtMs: number }>()

function getCachedRuntimesSizeBytes(
	runtimesDir: string,
	options: { nowMs?: number; bypassRuntimesCache?: boolean } = {},
): number {
	const nowMs = options.nowMs ?? Date.now()
	if (!options.bypassRuntimesCache) {
		const cached = runtimesSizeCache.get(runtimesDir)
		if (cached && nowMs < cached.expiresAtMs) {
			return cached.bytes
		}
	}
	const bytes = computeDeduplicatedSizeBytes(runtimesDir)
	runtimesSizeCache.set(runtimesDir, { bytes, expiresAtMs: nowMs + RUNTIMES_SIZE_CACHE_TTL_MS })
	return bytes
}

export function computeDiskBreakdown(
	paths: KiwyHomePaths,
	options: { nowMs?: number; bypassRuntimesCache?: boolean } = {},
): DiskBreakdown {
	const weightsBytes = computeDeduplicatedSizeBytes(paths.weightsSnapshotsDir)
	// Python .venv trees hold ~100k files; cache to avoid 1s+ APFS lstat stalls per poll.
	const runtimesBytes = getCachedRuntimesSizeBytes(paths.runtimesDir, options)
	const voicesBytes = computeDeduplicatedSizeBytes(paths.voicesDir)
	const jobsBytes = computeDeduplicatedSizeBytes(paths.jobsDir)

	const orphans = findOrphanBlobs(paths)
	const orphanBytes = orphans.reduce((sum, item) => sum + item.sizeBytes, 0)
	const stagingEntries = existsSync(paths.weightsStagingDir)
		? readdirSync(paths.weightsStagingDir)
		: []
	const stagingBytes = computeDeduplicatedSizeBytes(paths.weightsStagingDir)
	const reclaimableBytes = orphanBytes + stagingBytes

	return {
		weightsBytes,
		runtimesBytes,
		voicesBytes,
		jobsBytes,
		reclaimableBytes,
		totalBytes: weightsBytes + runtimesBytes + voicesBytes + jobsBytes + reclaimableBytes,
		orphanBlobsCount: orphans.length,
		stagingCount: stagingEntries.length,
	}
}

export class WeightManager {
	private readonly paths: KiwyHomePaths
	private readonly db: KiwyDatabase
	private readonly checkRemoteRevision: RemoteRevisionChecker

	constructor(
		paths: KiwyHomePaths,
		db: KiwyDatabase,
		options: { checkRemoteRevision?: RemoteRevisionChecker } = {},
	) {
		this.paths = paths
		this.db = db
		this.checkRemoteRevision = options.checkRemoteRevision ?? defaultRemoteRevisionChecker
	}

	resolveSnapshotDir(asset: WeightAssetRow): string {
		return resolveInside(this.paths.weightsDir, asset.storageRelPath)
	}

	installFromLocalDirectory(input: InstallLocalWeightInput): WeightAssetRow {
		if (!isValidLogicalId(input.id)) {
			throw new Error(`Invalid weight asset ID: ${input.id}`)
		}
		const revision = (input.revision ?? 'local').trim()
		if (!isValidLogicalId(revision)) {
			throw new Error(`Invalid revision ID: ${revision}`)
		}
		if (!existsSync(input.sourceDir)) {
			throw new Error(`Source weight directory does not exist: ${input.sourceDir}`)
		}

		const stageDir = join(this.paths.weightsStagingDir, `${input.id}-${randomUUID().slice(0, 8)}`)
		const assetRootDir = resolveInside(this.paths.weightsSnapshotsDir, input.id)
		const targetRelPath = join('snapshots', input.id, revision)
		const targetAbsDir = resolveInside(this.paths.weightsDir, targetRelPath)

		try {
			copyTreeResolvingSymlinks(input.sourceDir, stageDir)
			const stats = computeDeduplicatedDirStats(stageDir)
			if (stats.fileCount === 0) {
				throw new Error('Source weight directory contains no files')
			}

			mkdirSync(assetRootDir, { recursive: true })
			if (existsSync(targetAbsDir)) {
				rmSync(targetAbsDir, { recursive: true, force: true })
			}
			renameSync(stageDir, targetAbsDir)

			if (input.mode === 'move') {
				rmSync(input.sourceDir, { recursive: true, force: true })
			}

			const now = new Date().toISOString()
			const existing = this.db.getWeightAsset(input.id)
			const row: WeightAssetRow = {
				id: input.id,
				displayName: input.displayName,
				sourceKind: input.sourceKind ?? 'local_import',
				sourceRepo: input.sourceRepo,
				activeRevision: revision,
				latestRemoteRevision: existing?.latestRemoteRevision ?? null,
				quantization: input.quantization ?? null,
				license: input.license,
				storageRelPath: targetRelPath,
				sizeBytes: stats.sizeBytes,
				fileCount: stats.fileCount,
				manifestSha256: stats.manifestSha256,
				status: 'installed',
				installedAt: existing?.installedAt ?? now,
				verifiedAt: now,
				updatedAt: now,
			}
			this.db.upsertWeightAsset(row)
			return row
		} catch (error) {
			rmSync(stageDir, { recursive: true, force: true })
			throw error
		}
	}

	verifyWeight(assetId: string): VerifyWeightResult {
		const asset = this.db.getWeightAsset(assetId)
		if (!asset) {
			throw new Error(`Weight asset not found: ${assetId}`)
		}
		const now = new Date().toISOString()
		const absDir = this.resolveSnapshotDir(asset)
		if (!existsSync(absDir)) {
			this.db.upsertWeightAsset({
				...asset,
				status: 'corrupted',
				updatedAt: now,
			})
			return {
				assetId,
				ok: false,
				reason: 'Snapshot directory is missing on disk',
				sizeBytes: 0,
				fileCount: 0,
				manifestSha256: null,
				verifiedAt: now,
			}
		}

		const stats = computeDeduplicatedDirStats(absDir)
		const expectedHash = asset.manifestSha256
		const ok =
			stats.fileCount > 0 && (expectedHash === null || stats.manifestSha256 === expectedHash)
		const reason =
			stats.fileCount === 0
				? 'Snapshot directory is empty'
				: !ok
					? 'Manifest SHA-256 mismatch (files modified or corrupted)'
					: null

		this.db.upsertWeightAsset({
			...asset,
			sizeBytes: stats.sizeBytes,
			fileCount: stats.fileCount,
			manifestSha256: ok ? stats.manifestSha256 : asset.manifestSha256,
			status: ok ? 'installed' : 'corrupted',
			verifiedAt: ok ? now : asset.verifiedAt,
			updatedAt: now,
		})

		return {
			assetId,
			ok,
			reason,
			sizeBytes: stats.sizeBytes,
			fileCount: stats.fileCount,
			manifestSha256: stats.manifestSha256,
			verifiedAt: now,
		}
	}

	async checkUpdate(assetId: string): Promise<{
		assetId: string
		activeRevision: string
		latestRemoteRevision: string | null
		updateAvailable: boolean
	}> {
		const asset = this.db.getWeightAsset(assetId)
		if (!asset) {
			throw new Error(`Weight asset not found: ${assetId}`)
		}
		const latest = await this.checkRemoteRevision(asset.sourceRepo)
		const sameRev =
			latest !== null &&
			(latest === asset.activeRevision ||
				(asset.activeRevision.length >= 7 && latest.startsWith(asset.activeRevision)) ||
				(latest.length >= 7 && asset.activeRevision.startsWith(latest)))
		const updateAvailable = latest !== null && !sameRev
		const now = new Date().toISOString()
		this.db.upsertWeightAsset({
			...asset,
			latestRemoteRevision: updateAvailable ? latest : null,
			updatedAt: now,
		})
		return {
			assetId,
			activeRevision: asset.activeRevision,
			latestRemoteRevision: latest,
			updateAvailable,
		}
	}

	async upgradeWeight(assetId: string, input: UpgradeWeightInput): Promise<WeightAssetRow> {
		const asset = this.db.getWeightAsset(assetId)
		if (!asset) {
			throw new Error(`Weight asset not found: ${assetId}`)
		}
		if (!isValidLogicalId(input.newRevision)) {
			throw new Error(`Invalid revision ID: ${input.newRevision}`)
		}
		if (input.newRevision === asset.activeRevision) {
			throw new Error(`Weight ${assetId} is already on revision ${input.newRevision}`)
		}
		if (!existsSync(input.sourceDir)) {
			throw new Error(`Upgrade source directory does not exist: ${input.sourceDir}`)
		}

		const now = new Date().toISOString()
		this.db.upsertWeightAsset({ ...asset, status: 'upgrading', updatedAt: now })

		const stageDir = join(
			this.paths.weightsStagingDir,
			`upgrade-${assetId}-${randomUUID().slice(0, 8)}`,
		)
		const newRelPath = join('snapshots', assetId, input.newRevision)
		const newAbsDir = resolveInside(this.paths.weightsDir, newRelPath)
		const prevAbsDir = this.resolveSnapshotDir(asset)

		try {
			copyTreeResolvingSymlinks(input.sourceDir, stageDir)
			const stats = computeDeduplicatedDirStats(stageDir)
			if (stats.fileCount === 0) {
				throw new Error('Upgrade source directory contains no files')
			}

			mkdirSync(resolveInside(this.paths.weightsSnapshotsDir, assetId), { recursive: true })
			if (existsSync(newAbsDir)) {
				rmSync(newAbsDir, { recursive: true, force: true })
			}
			renameSync(stageDir, newAbsDir)

			if (input.smokeCheck) {
				await input.smokeCheck(newAbsDir)
			}

			const doneAt = new Date().toISOString()
			const updated: WeightAssetRow = {
				...asset,
				activeRevision: input.newRevision,
				latestRemoteRevision:
					asset.latestRemoteRevision === input.newRevision ? null : asset.latestRemoteRevision,
				quantization: input.quantization !== undefined ? input.quantization : asset.quantization,
				storageRelPath: newRelPath,
				sizeBytes: stats.sizeBytes,
				fileCount: stats.fileCount,
				manifestSha256: stats.manifestSha256,
				status: 'installed',
				verifiedAt: doneAt,
				updatedAt: doneAt,
			}
			this.db.upsertWeightAsset(updated)

			if (input.removePreviousRevision !== false && prevAbsDir !== newAbsDir) {
				rmSync(prevAbsDir, { recursive: true, force: true })
			}

			return updated
		} catch (error) {
			rmSync(stageDir, { recursive: true, force: true })
			rmSync(newAbsDir, { recursive: true, force: true })
			this.db.upsertWeightAsset({
				...asset,
				status: 'installed',
				updatedAt: new Date().toISOString(),
			})
			throw error
		}
	}

	getDeletePreview(assetId: string): DeleteWeightPreview {
		const asset = this.db.getWeightAsset(assetId)
		if (!asset) {
			throw new Error(`Weight asset not found: ${assetId}`)
		}
		const models = this.db.listModelsByWeightAsset(assetId)
		const aliases = new Set<string>()
		const runtimes = new Set<string>()
		for (const model of models) {
			runtimes.add(model.runtimeId)
			for (const alias of this.db.listAliasesForModel(model.id)) {
				aliases.add(alias)
			}
		}
		return {
			assetId,
			sizeBytes: asset.sizeBytes,
			affectedModelIds: models.map((m) => m.id),
			affectedAliases: [...aliases].sort(),
			affectedRuntimeIds: [...runtimes].sort(),
		}
	}

	async deleteWeight(
		assetId: string,
		options: { onStopRuntime?: (runtimeId: string) => Promise<void> | void } = {},
	): Promise<DeleteWeightResult> {
		const asset = this.db.getWeightAsset(assetId)
		if (!asset) {
			throw new Error(`Weight asset not found: ${assetId}`)
		}

		this.db.upsertWeightAsset({
			...asset,
			status: 'deleting',
			updatedAt: new Date().toISOString(),
		})

		const affectedModels = this.db.listModelsByWeightAsset(assetId)
		const runtimeIds = [...new Set(affectedModels.map((m) => m.runtimeId))]
		for (const runtimeId of runtimeIds) {
			if (options.onStopRuntime) {
				await options.onStopRuntime(runtimeId)
			}
		}

		const deletedModels: string[] = []
		for (const model of affectedModels) {
			if (this.db.deleteModel(model.id)) {
				deletedModels.push(model.id)
			}
		}

		const assetRootDir = resolveInside(this.paths.weightsSnapshotsDir, assetId)
		const snapshotBytes = computeDeduplicatedSizeBytes(assetRootDir)
		this.db.deleteWeightAssetRow(assetId)
		rmSync(assetRootDir, { recursive: true, force: true })

		const gc = this.runGc()

		return {
			assetId,
			deletedModels,
			stoppedRuntimes: runtimeIds,
			reclaimedBytes: snapshotBytes + gc.reclaimedBytes,
			orphanBlobsRemoved: gc.orphanBlobsRemoved,
		}
	}

	runGc(): GcResult {
		let reclaimedBytes = 0
		let orphanBlobsRemoved = 0
		let stagingDirsRemoved = 0

		for (const orphan of findOrphanBlobs(this.paths)) {
			try {
				unlinkSync(orphan.path)
				reclaimedBytes += orphan.sizeBytes
				orphanBlobsRemoved += 1
			} catch {
				// Skip concurrent removal.
			}
		}

		if (existsSync(this.paths.weightsStagingDir)) {
			for (const name of readdirSync(this.paths.weightsStagingDir)) {
				const abs = join(this.paths.weightsStagingDir, name)
				const bytes = computeDeduplicatedSizeBytes(abs)
				rmSync(abs, { recursive: true, force: true })
				reclaimedBytes += bytes
				stagingDirsRemoved += 1
			}
		}

		return {
			reclaimedBytes,
			orphanBlobsRemoved,
			stagingDirsRemoved,
		}
	}
}

async function defaultRemoteRevisionChecker(sourceRepo: string): Promise<string | null> {
	if (!sourceRepo.includes('/')) return null
	try {
		const res = await fetch(`https://huggingface.co/api/models/${sourceRepo}`, {
			headers: { Accept: 'application/json' },
			signal: AbortSignal.timeout(5000),
		})
		if (!res.ok) return null
		const body = (await res.json()) as { sha?: unknown }
		return typeof body.sha === 'string' && body.sha.length > 0 ? body.sha : null
	} catch {
		return null
	}
}
