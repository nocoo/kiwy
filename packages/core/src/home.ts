import { chmodSync, existsSync, mkdirSync } from 'node:fs'
import { homedir } from 'node:os'
import { isAbsolute, join, relative, resolve } from 'node:path'

export interface KiwyHomePaths {
	root: string
	dbFile: string
	weightsDir: string
	weightsHfDir: string
	weightsHfBlobsDir: string
	weightsSnapshotsDir: string
	weightsStagingDir: string
	runtimesDir: string
	voicesDir: string
	jobsDir: string
	logsDir: string
}

export function resolveKiwyHome(override?: string): KiwyHomePaths {
	const raw = override?.trim() || process.env.KIWY_HOME?.trim() || join(homedir(), '.kiwy')
	const root = resolve(raw)
	const weightsDir = join(root, 'weights')
	const weightsHfDir = join(weightsDir, 'hf')
	return {
		root,
		dbFile: join(root, 'kiwy.sqlite'),
		weightsDir,
		weightsHfDir,
		weightsHfBlobsDir: join(weightsHfDir, 'hub', 'blobs'),
		weightsSnapshotsDir: join(weightsDir, 'snapshots'),
		weightsStagingDir: join(weightsDir, 'staging'),
		runtimesDir: join(root, 'runtimes'),
		voicesDir: join(root, 'voices'),
		jobsDir: join(root, 'jobs'),
		logsDir: join(root, 'logs'),
	}
}

export function ensureKiwyHome(override?: string): KiwyHomePaths {
	const paths = resolveKiwyHome(override)
	const dirs = [
		paths.root,
		paths.weightsDir,
		paths.weightsHfDir,
		paths.weightsHfBlobsDir,
		paths.weightsSnapshotsDir,
		paths.weightsStagingDir,
		paths.runtimesDir,
		paths.voicesDir,
		paths.jobsDir,
		paths.logsDir,
	]
	for (const dir of dirs) {
		if (!existsSync(dir)) {
			mkdirSync(dir, { recursive: true, mode: 0o700 })
		}
	}
	try {
		chmodSync(paths.root, 0o700)
	} catch {
		// Best-effort on filesystems that ignore POSIX chmod.
	}
	return paths
}

export function resolveInside(baseDir: string, relPath: string): string {
	const resolvedBase = resolve(baseDir)
	const target = resolve(resolvedBase, relPath)
	const rel = relative(resolvedBase, target)
	if (rel.startsWith('..') || isAbsolute(rel)) {
		throw new Error(`Path escapes allowed root: ${relPath}`)
	}
	return target
}

export function getForbiddenHostRoots(paths: KiwyHomePaths): string[] {
	const roots = new Set<string>([paths.root, paths.weightsDir, paths.voicesDir, paths.runtimesDir])
	const userHome = homedir()
	if (userHome) {
		roots.add(join(userHome, '.kiwy'))
		roots.add(join(userHome, '.cache', 'huggingface'))
		roots.add(join(userHome, 'workspace', 'references'))
	}
	return [...roots]
}
