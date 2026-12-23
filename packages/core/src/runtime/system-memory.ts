import { execFileSync } from 'node:child_process'
import { freemem, totalmem } from 'node:os'

export interface HostMemorySnapshot {
	totalMemBytes: number
	availableMemBytes: number
	swapUsedBytes: number
}

export function parseVmStatOutput(output: string, totalMemBytes: number): HostMemorySnapshot {
	const pageSizeMatch = /page size of (\d+) bytes/i.exec(output)
	const pageSize = pageSizeMatch ? Number(pageSizeMatch[1]) : 16384

	const readPages = (label: string): number => {
		const re = new RegExp(`${label}:\\s+(\\d+)\\.`, 'i')
		const m = re.exec(output)
		return m ? Number(m[1]) : 0
	}

	const activePages = readPages('Pages active')
	const wiredPages = readPages('Pages wired down')
	const compressorPages = readPages('Pages occupied by compressor')
	const usedMemBytes = Math.min(
		totalMemBytes,
		(activePages + wiredPages + compressorPages) * pageSize,
	)
	const availableMemBytes = Math.max(0, totalMemBytes - usedMemBytes)

	return {
		totalMemBytes,
		availableMemBytes,
		swapUsedBytes: 0,
	}
}

export function parseSysctlSwapUsedBytes(output: string): number {
	const match = /used\s*=\s*([\d.]+)\s*([KMGT]?)/i.exec(output)
	if (!match) return 0
	const value = Number(match[1])
	const unit = (match[2] ?? '').toUpperCase()
	const multipliers: Record<string, number> = {
		T: 1024 ** 4,
		G: 1024 ** 3,
		M: 1024 ** 2,
		K: 1024,
	}
	return Math.round(value * (multipliers[unit] ?? 1))
}

export function parseFootprintOutput(output: string): Map<number, number> {
	const result = new Map<number, number>()
	let currentPid: number | null = null
	for (const line of output.split('\n')) {
		const headerMatch = /\[(\d+)\]:\s+\d+-bit/i.exec(line)
		if (headerMatch) {
			const pid = Number(headerMatch[1])
			currentPid = Number.isInteger(pid) && pid > 0 ? pid : null
			continue
		}
		if (currentPid === null) continue
		const fpMatch = /^\s*phys_footprint:\s+(\d+)\s*B\s*$/i.exec(line)
		if (fpMatch) {
			const bytes = Number(fpMatch[1])
			if (Number.isFinite(bytes) && bytes > 0) {
				result.set(currentPid, Math.round(bytes))
			}
			currentPid = null
		}
	}
	return result
}

export function readHostMemorySnapshot(
	platform: NodeJS.Platform = process.platform,
	runCmd: (cmd: string, args: string[]) => string = (cmd, args) =>
		execFileSync(cmd, args, { encoding: 'utf8', timeout: 1500 }),
): HostMemorySnapshot {
	const total = totalmem()
	if (platform === 'darwin') {
		try {
			const snap = parseVmStatOutput(runCmd('vm_stat', []), total)
			try {
				snap.swapUsedBytes = parseSysctlSwapUsedBytes(runCmd('sysctl', ['vm.swapusage']))
			} catch {
				snap.swapUsedBytes = 0
			}
			return snap
		} catch {
			return { totalMemBytes: total, availableMemBytes: freemem(), swapUsedBytes: 0 }
		}
	}
	return {
		totalMemBytes: total,
		availableMemBytes: freemem(),
		swapUsedBytes: 0,
	}
}

export interface ProcessStat {
	pid: number
	rssBytes: number
	cpuPercent: number
	uptimeSec: number
}

export function parseElapsedSeconds(raw: string): number {
	const text = raw.trim()
	if (!text) return 0
	const dashIdx = text.indexOf('-')
	const days = dashIdx >= 0 ? Number(text.slice(0, dashIdx)) || 0 : 0
	const rest = dashIdx >= 0 ? text.slice(dashIdx + 1) : text
	const parts = rest.split(':').map((p) => Number(p) || 0)
	if (parts.length === 3) {
		return days * 86400 + (parts[0] ?? 0) * 3600 + (parts[1] ?? 0) * 60 + (parts[2] ?? 0)
	}
	if (parts.length === 2) {
		return days * 86400 + (parts[0] ?? 0) * 60 + (parts[1] ?? 0)
	}
	return days * 86400 + (parts[0] ?? 0)
}

export function parsePsStatsOutput(output: string): Map<number, ProcessStat> {
	const result = new Map<number, ProcessStat>()
	for (const line of output.split('\n')) {
		const trimmed = line.trim()
		if (!trimmed) continue
		const parts = trimmed.split(/\s+/)
		if (parts.length < 4) continue
		const pid = Number(parts[0])
		const rssKb = Number(parts[1])
		const cpuPercent = Number(parts[2])
		const uptimeSec = parseElapsedSeconds(parts[3] ?? '')
		if (!Number.isFinite(pid) || pid <= 0) continue
		result.set(pid, {
			pid,
			rssBytes: Number.isFinite(rssKb) && rssKb > 0 ? Math.round(rssKb * 1024) : 0,
			cpuPercent:
				Number.isFinite(cpuPercent) && cpuPercent >= 0 ? Number(cpuPercent.toFixed(1)) : 0,
			uptimeSec,
		})
	}
	return result
}

export function readProcessStats(
	pids: readonly number[],
	runCmd: (cmd: string, args: string[]) => string = (cmd, args) =>
		execFileSync(cmd, args, { encoding: 'utf8', timeout: 1500 }),
	platform: NodeJS.Platform = process.platform,
): Map<number, ProcessStat> {
	const valid = [...new Set(pids.filter((pid) => Number.isInteger(pid) && pid > 0))]
	if (valid.length === 0) return new Map()
	try {
		const output = runCmd('ps', ['-o', 'pid=,rss=,%cpu=,etime=', '-p', valid.join(',')])
		const stats = parsePsStatsOutput(output)
		if (platform === 'darwin' && stats.size > 0) {
			try {
				// ps RSS omits Apple Silicon Metal/MLX IOAccelerator unified memory allocations.
				const fpOutput = runCmd('footprint', [
					'--noCategories',
					'--format=bytes',
					...valid.map(String),
				])
				for (const [pid, footprintBytes] of parseFootprintOutput(fpOutput)) {
					const existing = stats.get(pid)
					if (existing && footprintBytes > 0) {
						existing.rssBytes = footprintBytes
					}
				}
			} catch {
				// Keep ps RSS when footprint is unavailable.
			}
		}
		return stats
	} catch {
		return new Map()
	}
}
