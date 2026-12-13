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

	const freePages = readPages('Pages free')
	const inactivePages = readPages('Pages inactive')
	const speculativePages = readPages('Pages speculative')
	const purgeablePages = readPages('Pages purgeable')
	const availableMemBytes = Math.min(
		totalMemBytes,
		(freePages + inactivePages + speculativePages + purgeablePages) * pageSize,
	)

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

export function parseMemoryPressureFreeBytes(output: string, totalMemBytes: number): number {
	const match = /memory free percentage:\s*(\d+)%/i.exec(output)
	if (!match) return 0
	const pct = Math.min(100, Math.max(0, Number(match[1])))
	return Math.round((totalMemBytes * pct) / 100)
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
				const pressureFree = parseMemoryPressureFreeBytes(runCmd('memory_pressure', []), total)
				if (pressureFree > snap.availableMemBytes) {
					snap.availableMemBytes = pressureFree
				}
			} catch {
				// Keep vm_stat fallback if memory_pressure is unavailable.
			}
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
