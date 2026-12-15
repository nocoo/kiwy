import {
	type ActiveWorkloadSnapshot,
	type RuntimeTelemetryEntry,
	type SystemTelemetryResponse,
	formatBytes,
} from '@kiwy/shared'
import { type BadgeToneValue, memoryTone, swapUsageTone } from './badge-format.state.ts'

export interface MemorySlice {
	key: 'control_plane' | 'workers' | 'other_host' | 'available'
	label: string
	gb: number
	bytes: number
	formatted: string
	percent: number
}

export interface MemorySeriesRow {
	time: string
	controlPlaneMb: number
	workersMb: number
	[runtimeId: string]: string | number
}

export interface CpuSeriesRow {
	time: string
	controlPlaneCpu: number
	workersCpu: number
	activeWorkloads: number
}

export interface RuntimeResourceRow {
	runtime: RuntimeTelemetryEntry
	rssFormatted: string
	peakBudgetFormatted: string
	budgetPercent: number
	budgetTone: 'default' | 'warning' | 'danger'
	uptimeFormatted: string
	idleCountdownLabel: string
	isActive: boolean
}

export interface ResourcesViewModel {
	sampledAtLabel: string
	controlPlaneRssFormatted: string
	controlPlaneHeapFormatted: string
	controlPlaneCpuFormatted: string
	controlPlaneUptimeFormatted: string
	controlPlanePid: number
	workersRssFormatted: string
	workersCpuFormatted: string
	activeRuntimesCount: number
	totalRuntimesCount: number
	hostMemoryUsedPercent: number
	hostMemoryTone: 'default' | 'warning' | 'danger'
	hostMemoryAvailableFormatted: string
	hostMemoryTotalFormatted: string
	hostSwapFormatted: string
	hostSwapTone: BadgeToneValue
	hostCpuCores: number
	hostLoadAvg1m: number
	activeWorkloads: ActiveWorkloadSnapshot[]
	memorySlices: MemorySlice[]
	activeRuntimeSeriesIds: string[]
	memorySeries: MemorySeriesRow[]
	cpuSeries: CpuSeriesRow[]
	runtimeRows: RuntimeResourceRow[]
}

function pad2(n: number): string {
	return String(n).padStart(2, '0')
}

export function formatTimeHms(iso: string): string {
	const ms = Date.parse(iso)
	if (Number.isNaN(ms)) return '--:--:--'
	const d = new Date(ms)
	return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`
}

export function formatUptimeSec(seconds: number): string {
	if (!Number.isFinite(seconds) || seconds <= 0) return '—'
	const s = Math.floor(seconds)
	if (s < 60) return `${s}s`
	const m = Math.floor(s / 60)
	if (m < 60) return `${m}m ${s % 60}s`
	const h = Math.floor(m / 60)
	if (h < 24) return `${h}h ${m % 60}m`
	const d = Math.floor(h / 24)
	return `${d}d ${h % 24}h`
}

export function formatIdlePolicyLabel(rt: RuntimeTelemetryEntry, nowMs: number): string {
	if (rt.residency === 'pinned') return 'Pinned'
	if (rt.status === 'stopped') return `TTL ${rt.idleUnloadSec}s`
	if (rt.status === 'busy' || rt.activeStreams > 0) return 'Active'
	if (!rt.lastUsedAt || rt.idleUnloadSec <= 0) return `TTL ${rt.idleUnloadSec}s`
	const elapsedSec = Math.max(0, Math.floor((nowMs - Date.parse(rt.lastUsedAt)) / 1000))
	const remainingSec = Math.max(0, rt.idleUnloadSec - elapsedSec)
	return `${formatUptimeSec(remainingSec)} left`
}

export function buildResourcesViewModel(
	telemetry: SystemTelemetryResponse | null,
	nowMs = Date.now(),
): ResourcesViewModel {
	if (!telemetry) {
		return {
			sampledAtLabel: '—',
			controlPlaneRssFormatted: '0 B',
			controlPlaneHeapFormatted: '0 B',
			controlPlaneCpuFormatted: '0.0%',
			controlPlaneUptimeFormatted: '—',
			controlPlanePid: 0,
			workersRssFormatted: '0 B',
			workersCpuFormatted: '0.0%',
			activeRuntimesCount: 0,
			totalRuntimesCount: 0,
			hostMemoryUsedPercent: 0,
			hostMemoryTone: 'default',
			hostMemoryAvailableFormatted: '0 B',
			hostMemoryTotalFormatted: '0 B',
			hostSwapFormatted: '0 B',
			hostSwapTone: 'success',
			hostCpuCores: 0,
			hostLoadAvg1m: 0,
			activeWorkloads: [],
			memorySlices: [],
			activeRuntimeSeriesIds: [],
			memorySeries: [],
			cpuSeries: [],
			runtimeRows: [],
		}
	}

	const { host, controlPlane, runtimes, activeWorkloads, series } = telemetry
	const activeRuntimes = runtimes.filter((rt) => rt.status !== 'stopped')
	const workersRssBytes = activeRuntimes.reduce((sum, rt) => sum + rt.rssBytes, 0)
	const workersCpu = activeRuntimes.reduce((sum, rt) => sum + rt.cpuPercent, 0)
	const hostMemoryUsedPercent =
		host.totalMemBytes > 0
			? Math.min(100, Math.round((host.usedMemBytes / host.totalMemBytes) * 100))
			: 0

	const otherHostBytes = Math.max(0, host.usedMemBytes - controlPlane.rssBytes - workersRssBytes)
	const toGb = (bytes: number) => Number((bytes / 1024 ** 3).toFixed(2))
	const toPct = (bytes: number) =>
		host.totalMemBytes > 0 ? Math.round((bytes / host.totalMemBytes) * 1000) / 10 : 0

	const memorySlices: MemorySlice[] = [
		{
			key: 'workers',
			label: 'Loaded Models',
			bytes: workersRssBytes,
			gb: toGb(workersRssBytes),
			formatted: formatBytes(workersRssBytes),
			percent: toPct(workersRssBytes),
		},
		{
			key: 'control_plane',
			label: 'Kiwy Control Plane',
			bytes: controlPlane.rssBytes,
			gb: toGb(controlPlane.rssBytes),
			formatted: formatBytes(controlPlane.rssBytes),
			percent: toPct(controlPlane.rssBytes),
		},
		{
			key: 'other_host',
			label: 'Other Host Apps',
			bytes: otherHostBytes,
			gb: toGb(otherHostBytes),
			formatted: formatBytes(otherHostBytes),
			percent: toPct(otherHostBytes),
		},
		{
			key: 'available',
			label: 'Available Unified RAM',
			bytes: host.availableMemBytes,
			gb: toGb(host.availableMemBytes),
			formatted: formatBytes(host.availableMemBytes),
			percent: toPct(host.availableMemBytes),
		},
	]

	const runtimeIdsSeen = new Set<string>()
	for (const pt of series) {
		for (const id of Object.keys(pt.byRuntimeMb)) {
			runtimeIdsSeen.add(id)
		}
	}
	const activeRuntimeSeriesIds = [...runtimeIdsSeen].sort()

	const memorySeries: MemorySeriesRow[] = series.map((pt) => {
		const row: MemorySeriesRow = {
			time: formatTimeHms(pt.ts),
			controlPlaneMb: pt.controlPlaneRssMb,
			workersMb: pt.workersRssMb,
		}
		for (const id of activeRuntimeSeriesIds) {
			row[id] = pt.byRuntimeMb[id] ?? 0
		}
		return row
	})

	const cpuSeries: CpuSeriesRow[] = series.map((pt) => ({
		time: formatTimeHms(pt.ts),
		controlPlaneCpu: pt.controlPlaneCpuPercent,
		workersCpu: pt.workersCpuPercent,
		activeWorkloads: pt.activeWorkloadsCount,
	}))

	const statusRank = (status: RuntimeTelemetryEntry['status']): number => {
		if (status === 'busy') return 0
		if (status === 'starting') return 1
		if (status === 'ready') return 2
		if (status === 'error') return 3
		return 4
	}

	const runtimeRows: RuntimeResourceRow[] = [...runtimes]
		.sort(
			(a, b) =>
				statusRank(a.status) - statusRank(b.status) ||
				b.rssBytes - a.rssBytes ||
				b.estPeakMb - a.estPeakMb ||
				a.runtimeId.localeCompare(b.runtimeId),
		)
		.map((rt) => {
			const isActive = rt.status !== 'stopped'
			const rssMb = rt.rssBytes / (1024 * 1024)
			const budgetPercent =
				isActive && rt.estPeakMb > 0 ? Math.min(100, Math.round((rssMb / rt.estPeakMb) * 100)) : 0
			return {
				runtime: rt,
				rssFormatted: isActive ? formatBytes(rt.rssBytes) : '0 B',
				peakBudgetFormatted: formatBytes(rt.estPeakMb * 1024 * 1024),
				budgetPercent,
				budgetTone: memoryTone(budgetPercent),
				uptimeFormatted: isActive ? formatUptimeSec(rt.uptimeSec) : '—',
				idleCountdownLabel: formatIdlePolicyLabel(rt, nowMs),
				isActive,
			}
		})

	return {
		sampledAtLabel: formatTimeHms(telemetry.sampledAt),
		controlPlaneRssFormatted: formatBytes(controlPlane.rssBytes),
		controlPlaneHeapFormatted: formatBytes(controlPlane.heapUsedBytes),
		controlPlaneCpuFormatted: `${controlPlane.cpuPercent.toFixed(1)}%`,
		controlPlaneUptimeFormatted: formatUptimeSec(controlPlane.uptimeSec),
		controlPlanePid: controlPlane.pid,
		workersRssFormatted: formatBytes(workersRssBytes),
		workersCpuFormatted: `${workersCpu.toFixed(1)}%`,
		activeRuntimesCount: activeRuntimes.length,
		totalRuntimesCount: runtimes.length,
		hostMemoryUsedPercent,
		hostMemoryTone: memoryTone(hostMemoryUsedPercent),
		hostMemoryAvailableFormatted: formatBytes(host.availableMemBytes),
		hostMemoryTotalFormatted: formatBytes(host.totalMemBytes),
		hostSwapFormatted: formatBytes(host.swapUsedBytes),
		hostSwapTone: swapUsageTone(host.swapUsedBytes),
		hostCpuCores: host.cpuCores,
		hostLoadAvg1m: host.loadAvg1m,
		activeWorkloads,
		memorySlices,
		activeRuntimeSeriesIds,
		memorySeries,
		cpuSeries,
		runtimeRows,
	}
}
