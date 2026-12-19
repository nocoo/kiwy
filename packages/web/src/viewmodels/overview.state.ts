import {
	formatBytes,
	formatDurationMs,
	isColdModel,
	type PublicModel,
	type PublicRuntime,
	type SystemResources,
	type UsageSummaryResponse,
} from '@kiwy/shared'

import { type BadgeToneValue, memoryTone, swapUsageTone } from './badge-format.state.ts'

export interface DiskChartSlice {
	key: 'weights' | 'runtimes' | 'voices' | 'jobs' | 'reclaimable'
	label: string
	bytes: number
	gb: number
	formatted: string
}

export interface OverviewViewModel {
	totalStorageFormatted: string
	weightsBytesFormatted: string
	reclaimableBytesFormatted: string
	reclaimableBytes: number
	installedModelsCount: number
	activeRuntimesCount: number
	totalRuntimesCount: number
	callsLast30Days: number
	totalCalls: number
	totalAudioFormatted: string
	memoryUsedPercent: number
	memoryTone: 'default' | 'warning' | 'danger'
	memoryAvailableFormatted: string
	memoryTotalFormatted: string
	swapUsedFormatted: string
	workersVramFormatted: string
	swapWarning: boolean
	swapTone: BadgeToneValue
	diskSlices: DiskChartSlice[]
	coldModels: PublicModel[]
	coldReclaimableFormatted: string
}

export function buildOverviewViewModel(
	resources: SystemResources | null,
	models: readonly PublicModel[],
	runtimes: readonly PublicRuntime[],
	usage: UsageSummaryResponse | null,
	nowMs = Date.now(),
): OverviewViewModel {
	const disk = resources?.disk ?? {
		weightsBytes: 0,
		runtimesBytes: 0,
		voicesBytes: 0,
		jobsBytes: 0,
		reclaimableBytes: 0,
		totalBytes: 0,
		orphanBlobsCount: 0,
		stagingCount: 0,
	}

	const totalMem = resources?.totalMemBytes ?? 0
	const availMem = resources?.availableMemBytes ?? 0
	const usedMem = Math.max(0, totalMem - availMem)
	const memoryUsedPercent = totalMem > 0 ? Math.min(100, Math.round((usedMem / totalMem) * 100)) : 0
	const swapUsedBytes = resources?.swapUsedBytes ?? 0

	const activeRuntimesCount = runtimes.filter(
		(rt) => rt.status === 'ready' || rt.status === 'busy' || rt.status === 'starting',
	).length

	const coldModels = models
		.filter((m) => isColdModel(m.usage.lastUsedAt, 30, nowMs))
		.sort((a, b) => b.sizeBytes - a.sizeBytes)
	const coldBytes = coldModels.reduce((sum, m) => sum + m.sizeBytes, 0)

	const toGb = (bytes: number) => Number((bytes / 1024 ** 3).toFixed(3))
	const diskSlices: DiskChartSlice[] = [
		{
			key: 'weights',
			label: 'Weights',
			bytes: disk.weightsBytes,
			gb: toGb(disk.weightsBytes),
			formatted: formatBytes(disk.weightsBytes),
		},
		{
			key: 'runtimes',
			label: 'Runtimes',
			bytes: disk.runtimesBytes,
			gb: toGb(disk.runtimesBytes),
			formatted: formatBytes(disk.runtimesBytes),
		},
		{
			key: 'voices',
			label: 'Voices',
			bytes: disk.voicesBytes,
			gb: toGb(disk.voicesBytes),
			formatted: formatBytes(disk.voicesBytes),
		},
		{
			key: 'jobs',
			label: 'Jobs',
			bytes: disk.jobsBytes,
			gb: toGb(disk.jobsBytes),
			formatted: formatBytes(disk.jobsBytes),
		},
		{
			key: 'reclaimable',
			label: 'Reclaimable',
			bytes: disk.reclaimableBytes,
			gb: toGb(disk.reclaimableBytes),
			formatted: formatBytes(disk.reclaimableBytes),
		},
	]

	return {
		totalStorageFormatted: formatBytes(disk.totalBytes),
		weightsBytesFormatted: formatBytes(disk.weightsBytes),
		reclaimableBytesFormatted: formatBytes(disk.reclaimableBytes),
		reclaimableBytes: disk.reclaimableBytes,
		installedModelsCount: models.length,
		activeRuntimesCount,
		totalRuntimesCount: runtimes.length,
		callsLast30Days: usage?.callsLast30Days ?? 0,
		totalCalls: usage?.totalCalls ?? 0,
		totalAudioFormatted: formatDurationMs(usage?.totalAudioDurationMs ?? 0),
		memoryUsedPercent,
		memoryTone: memoryTone(memoryUsedPercent),
		memoryAvailableFormatted: formatBytes(availMem),
		memoryTotalFormatted: formatBytes(totalMem),
		swapUsedFormatted: formatBytes(swapUsedBytes),
		workersVramFormatted: formatBytes(resources?.workersVramBytes ?? 0),
		swapWarning: swapUsedBytes > 512 * 1024 * 1024,
		swapTone: swapUsageTone(swapUsedBytes),
		diskSlices,
		coldModels,
		coldReclaimableFormatted: formatBytes(coldBytes),
	}
}
