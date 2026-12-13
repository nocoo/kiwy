import { existsSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'

export function findRepoRoot(startDir = import.meta.dir): string {
	let current = resolve(startDir)
	for (let depth = 0; depth < 8; depth += 1) {
		const pkgPath = join(current, 'package.json')
		if (existsSync(pkgPath)) {
			const pkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as { name?: string }
			if (pkg.name === 'kiwy') {
				return current
			}
		}
		const parent = dirname(current)
		if (parent === current) break
		current = parent
	}
	return resolve(startDir)
}

export function getKiwyVersion(startDir = import.meta.dir): string {
	const root = findRepoRoot(startDir)
	const pkgPath = join(root, 'package.json')
	if (existsSync(pkgPath)) {
		const pkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as { version?: string }
		if (typeof pkg.version === 'string' && pkg.version.trim()) {
			return pkg.version.trim()
		}
	}
	return '0.0.0'
}
