const SLUG_RE = /^[a-z0-9][a-z0-9._/-]{0,63}$/

export function isValidLogicalId(value: string): boolean {
	const trimmed = value.trim()
	if (!SLUG_RE.test(trimmed)) return false
	if (trimmed.includes('..') || trimmed.startsWith('/') || trimmed.endsWith('/')) return false
	return true
}

export function formatBytes(bytes: number): string {
	if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
	const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'] as const
	let value = bytes
	let idx = 0
	while (value >= 1024 && idx < units.length - 1) {
		value /= 1024
		idx += 1
	}
	const digits = idx === 0 ? 0 : value >= 100 ? 0 : value >= 10 ? 1 : 2
	return `${value.toFixed(digits)} ${units[idx]}`
}

export function formatDurationMs(ms: number | null | undefined): string {
	if (ms === null || ms === undefined || !Number.isFinite(ms) || ms < 0) return '—'
	if (ms < 1000) return `${Math.round(ms)} ms`
	const totalSec = ms / 1000
	if (totalSec < 60) return `${totalSec.toFixed(1)}s`
	const mins = Math.floor(totalSec / 60)
	const remSec = Math.round(totalSec % 60)
	if (mins < 60) return `${mins}m ${String(remSec).padStart(2, '0')}s`
	const hours = Math.floor(mins / 60)
	const remMins = mins % 60
	return `${hours}h ${String(remMins).padStart(2, '0')}m`
}

export function formatRtfx(rtfx: number | null | undefined): string {
	if (rtfx === null || rtfx === undefined || !Number.isFinite(rtfx) || rtfx <= 0) return '—'
	return `${rtfx.toFixed(rtfx >= 10 ? 1 : 2)}x`
}

export function isColdModel(
	lastUsedAt: string | null,
	thresholdDays = 30,
	nowMs = Date.now(),
): boolean {
	if (!lastUsedAt) return true
	const parsed = Date.parse(lastUsedAt)
	if (!Number.isFinite(parsed)) return true
	const ageMs = nowMs - parsed
	return ageMs >= thresholdDays * 24 * 60 * 60 * 1000
}

export function containsHostPathLeak(payload: unknown, forbiddenRoots: readonly string[]): boolean {
	const serialized = typeof payload === 'string' ? payload : JSON.stringify(payload)
	if (!serialized) return false
	for (const root of forbiddenRoots) {
		const cleaned = root.trim()
		if (cleaned && serialized.includes(cleaned)) {
			return true
		}
	}
	return false
}
