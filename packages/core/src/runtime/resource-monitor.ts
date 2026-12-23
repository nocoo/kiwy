import { cpus, loadavg } from 'node:os'

import type {
	RuntimeTelemetryEntry,
	SystemTelemetryResponse,
	TelemetrySeriesPoint,
} from '@kiwy/shared'

import type { RuntimeManager } from './runtime-manager.ts'
import {
	type HostMemorySnapshot,
	type ProcessStat,
	readHostMemorySnapshot,
	readProcessStats,
} from './system-memory.ts'

export interface ResourceMonitorOptions {
	getMemorySnapshot?: () => HostMemorySnapshot
	getProcessStats?: (pids: readonly number[]) => Map<number, ProcessStat>
	now?: () => number
	maxPoints?: number
	minSampleIntervalMs?: number
}

export class ResourceMonitor {
	private readonly runtimes: RuntimeManager
	private readonly getMemorySnapshot: () => HostMemorySnapshot
	private readonly getProcessStats: (pids: readonly number[]) => Map<number, ProcessStat>
	private readonly now: () => number
	private readonly maxPoints: number
	private readonly minSampleIntervalMs: number
	private readonly series: TelemetrySeriesPoint[] = []
	private lastSampleMs = 0

	constructor(runtimes: RuntimeManager, options: ResourceMonitorOptions = {}) {
		this.runtimes = runtimes
		this.getMemorySnapshot = options.getMemorySnapshot ?? readHostMemorySnapshot
		this.getProcessStats = options.getProcessStats ?? readProcessStats
		this.now = options.now ?? (() => Date.now())
		this.maxPoints = options.maxPoints ?? 60
		this.minSampleIntervalMs = options.minSampleIntervalMs ?? 1500
	}

	measureActiveWorkersMemoryBytes(): number {
		const activeRuntimes = this.runtimes
			.listPublicRuntimes()
			.filter((rt) => rt.status !== 'stopped')
		if (activeRuntimes.length === 0) return 0
		const pids = activeRuntimes
			.map((rt) => rt.pid)
			.filter((pid): pid is number => typeof pid === 'number' && pid > 0)
		const statsByPid = pids.length > 0 ? this.getProcessStats(pids) : new Map<number, ProcessStat>()
		let total = 0
		for (const rt of activeRuntimes) {
			const stat = rt.pid ? statsByPid.get(rt.pid) : undefined
			total += stat && stat.rssBytes > 0 ? stat.rssBytes : rt.vramMb * 1024 * 1024
		}
		return total
	}

	sample(): SystemTelemetryResponse {
		const nowMs = this.now()
		const sampledAt = new Date(nowMs).toISOString()
		const mem = this.getMemorySnapshot()
		const usedMemBytes = Math.max(0, mem.totalMemBytes - mem.availableMemBytes)
		const publicRuntimes = this.runtimes.listPublicRuntimes()
		const activeWorkloads = this.runtimes.getActiveWorkloads()

		const pidsToProbe: number[] = [process.pid]
		for (const rt of publicRuntimes) {
			if (rt.pid && rt.pid > 0 && rt.status !== 'stopped') {
				pidsToProbe.push(rt.pid)
			}
		}
		const statsByPid = this.getProcessStats(pidsToProbe)
		const selfStat = statsByPid.get(process.pid)
		const selfMem = process.memoryUsage()
		const controlPlaneRssBytes = selfStat?.rssBytes || selfMem.rss
		const controlPlaneCpuPercent = selfStat?.cpuPercent ?? 0

		let workersRssBytes = 0
		let workersCpuPercent = 0
		const byRuntimeMb: Record<string, number> = {}

		const runtimeEntries: RuntimeTelemetryEntry[] = publicRuntimes.map((rt) => {
			const isActive = rt.status !== 'stopped'
			const procStat = isActive && rt.pid ? statsByPid.get(rt.pid) : undefined
			const rssBytes = isActive
				? procStat && procStat.rssBytes > 0
					? procStat.rssBytes
					: rt.vramMb * 1024 * 1024
				: 0
			const cpuPercent = isActive ? (procStat?.cpuPercent ?? 0) : 0
			const uptimeSec = isActive ? (procStat?.uptimeSec ?? 0) : 0

			if (isActive) {
				workersRssBytes += rssBytes
				workersCpuPercent += cpuPercent
				byRuntimeMb[rt.id] = Number((rssBytes / (1024 * 1024)).toFixed(1))
			}

			return {
				runtimeId: rt.id,
				displayName: rt.displayName,
				kind: rt.kind,
				driver: rt.driver,
				port: rt.port,
				residency: rt.residency,
				status: rt.status,
				pid: rt.pid,
				loadedModels: rt.loadedModels,
				activeStreams: rt.activeStreams ?? 0,
				idleUnloadSec: rt.idleUnloadSec,
				lastUsedAt: rt.lastUsedAt,
				estResidentMb: rt.estResidentMb,
				estPeakMb: rt.estPeakMb,
				vramMb: rt.vramMb,
				rssBytes,
				cpuPercent,
				uptimeSec,
				recentLogs: this.runtimes.getLogs(rt.id, 12),
			}
		})

		const hostMemUsedPercent =
			mem.totalMemBytes > 0
				? Math.min(100, Math.round((usedMemBytes / mem.totalMemBytes) * 100))
				: 0

		const point: TelemetrySeriesPoint = {
			ts: sampledAt,
			hostMemUsedGb: Number((usedMemBytes / 1024 ** 3).toFixed(2)),
			hostMemUsedPercent,
			swapUsedGb: Number((mem.swapUsedBytes / 1024 ** 3).toFixed(2)),
			controlPlaneRssMb: Number((controlPlaneRssBytes / (1024 * 1024)).toFixed(1)),
			controlPlaneCpuPercent: Number(controlPlaneCpuPercent.toFixed(1)),
			workersRssMb: Number((workersRssBytes / (1024 * 1024)).toFixed(1)),
			workersCpuPercent: Number(workersCpuPercent.toFixed(1)),
			activeWorkloadsCount: activeWorkloads.length,
			byRuntimeMb,
		}

		if (this.series.length === 0 || nowMs - this.lastSampleMs >= this.minSampleIntervalMs) {
			this.series.push(point)
			if (this.series.length > this.maxPoints) {
				this.series.shift()
			}
			this.lastSampleMs = nowMs
		}

		return {
			sampledAt,
			host: {
				totalMemBytes: mem.totalMemBytes,
				availableMemBytes: mem.availableMemBytes,
				usedMemBytes,
				swapUsedBytes: mem.swapUsedBytes,
				cpuCores: cpus().length,
				loadAvg1m: Number((loadavg()[0] ?? 0).toFixed(2)),
			},
			controlPlane: {
				pid: process.pid,
				rssBytes: controlPlaneRssBytes,
				heapUsedBytes: selfMem.heapUsed,
				cpuPercent: Number(controlPlaneCpuPercent.toFixed(1)),
				uptimeSec: Math.round(process.uptime()),
			},
			runtimes: runtimeEntries,
			activeWorkloads,
			series: [...this.series],
		}
	}
}
