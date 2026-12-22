import { describe, expect, test } from 'bun:test'

import type { SystemTelemetryResponse } from '@kiwy/shared'

import {
	CHROMATIC_CHART_PALETTE,
	getDiskSliceColor,
	getMemorySliceColor,
	getSeriesColor,
	NEUTRAL_FREE_COLOR,
	NEUTRAL_OTHER_COLOR,
} from '../../src/viewmodels/chart-palette.state.ts'
import {
	buildResourcesViewModel,
	buildRuntimeStatusSignature,
	formatIdlePolicyLabel,
	formatTimeHms,
	formatUptimeSec,
} from '../../src/viewmodels/resources.state.ts'

describe('chart-palette.state ViewModel', () => {
	test('uses chromatic tokens for active series and reserves gray for neutral semantics', () => {
		expect(CHROMATIC_CHART_PALETTE.length).toBeGreaterThanOrEqual(10)
		expect(CHROMATIC_CHART_PALETTE).not.toContain(NEUTRAL_OTHER_COLOR)
		expect(CHROMATIC_CHART_PALETTE).not.toContain(NEUTRAL_FREE_COLOR)

		expect(getSeriesColor(0)).toBe(CHROMATIC_CHART_PALETTE[0] ?? '')
		expect(getSeriesColor(4)).not.toBe(NEUTRAL_OTHER_COLOR)
		expect(getSeriesColor(-1)).toBe(
			CHROMATIC_CHART_PALETTE[CHROMATIC_CHART_PALETTE.length - 1] ?? '',
		)

		expect(getMemorySliceColor('workers')).not.toBe(NEUTRAL_OTHER_COLOR)
		expect(getMemorySliceColor('control_plane')).not.toBe(NEUTRAL_OTHER_COLOR)
		expect(getMemorySliceColor('other_host')).toBe(NEUTRAL_OTHER_COLOR)
		expect(getMemorySliceColor('available')).toBe(NEUTRAL_FREE_COLOR)

		for (const key of ['weights', 'runtimes', 'voices', 'jobs', 'reclaimable'] as const) {
			const c = getDiskSliceColor(key)
			expect(c).not.toBe(NEUTRAL_OTHER_COLOR)
			expect(c).not.toBe(NEUTRAL_FREE_COLOR)
		}
	})
})

describe('resources.state ViewModel', () => {
	test('handles null telemetry and formats time/uptime helpers cleanly', () => {
		const empty = buildResourcesViewModel(null)
		expect(empty.hostMemoryUsedPercent).toBe(0)
		expect(empty.runtimeRows).toEqual([])
		expect(empty.rssSlices).toEqual([])
		expect(empty.memorySlices).toEqual([])
		expect(empty.workerSeries).toEqual([])
		expect(empty.hasUnattributedWorkerCpu).toBe(false)

		expect(formatTimeHms('invalid')).toBe('--:--:--')
		expect(formatTimeHms('2026-12-15T01:02:03.000Z')).toMatch(/^\d{2}:\d{2}:\d{2}$/)
		expect(formatUptimeSec(0)).toBe('—')
		expect(formatUptimeSec(45)).toBe('45s')
		expect(formatUptimeSec(125)).toBe('2m 5s')
		expect(formatUptimeSec(3720)).toBe('1h 2m')
		expect(formatUptimeSec(90000)).toBe('1d 1h')
	})

	test('builds memory slices, time series, active workloads, and sorted runtime rows', () => {
		const nowMs = Date.parse('2026-12-15T01:10:00.000Z')
		const telemetry: SystemTelemetryResponse = {
			sampledAt: '2026-12-15T01:10:00.000Z',
			host: {
				totalMemBytes: 128 * 1024 ** 3,
				availableMemBytes: 80 * 1024 ** 3,
				usedMemBytes: 48 * 1024 ** 3,
				swapUsedBytes: 4 * 1024 ** 3,
				cpuCores: 16,
				loadAvg1m: 3.45,
			},
			controlPlane: {
				pid: 1001,
				rssBytes: 120 * 1024 ** 2,
				heapUsedBytes: 48 * 1024 ** 2,
				cpuPercent: 1.8,
				uptimeSec: 3600,
			},
			activeWorkloads: [
				{
					id: 'wk_1',
					runtimeId: 'fish-drama',
					modelId: 'fish-drama-3',
					task: 'tts',
					startedAt: '2026-12-15T01:09:55.000Z',
					elapsedMs: 5000,
					phase: 'inferring',
				},
			],
			runtimes: [
				{
					runtimeId: 'mlx-audio-cohere',
					displayName: 'Cohere Transcribe',
					kind: 'stt',
					driver: 'mlx-audio-stt',
					port: 18182,
					residency: 'ondemand',
					status: 'stopped',
					pid: null,
					loadedModels: [],
					activeStreams: 0,
					idleUnloadSec: 600,
					lastUsedAt: null,
					estResidentMb: 4200,
					estPeakMb: 5200,
					vramMb: 0,
					rssBytes: 0,
					cpuPercent: 0,
					uptimeSec: 0,
					recentLogs: [],
				},
				{
					runtimeId: 'mlx-whisper',
					displayName: 'MLX Whisper',
					kind: 'stt',
					driver: 'mlx-whisper',
					port: 18180,
					residency: 'pinned',
					status: 'ready',
					pid: 2002,
					loadedModels: ['whisper-large-v3-turbo'],
					activeStreams: 0,
					idleUnloadSec: 0,
					lastUsedAt: '2026-12-15T01:08:00.000Z',
					estResidentMb: 1800,
					estPeakMb: 2400,
					vramMb: 1800,
					rssBytes: 1800 * 1024 ** 2,
					cpuPercent: 4.2,
					uptimeSec: 600,
					recentLogs: [],
				},
				{
					runtimeId: 'fish-drama',
					displayName: 'Fish Audio Drama',
					kind: 'tts',
					driver: 'fish-drama',
					port: 18183,
					residency: 'exclusive',
					status: 'busy',
					pid: 3003,
					loadedModels: ['fish-drama-3'],
					activeStreams: 0,
					idleUnloadSec: 300,
					lastUsedAt: '2026-12-15T01:09:55.000Z',
					estResidentMb: 40000,
					estPeakMb: 45000,
					vramMb: 40000,
					rssBytes: 40000 * 1024 ** 2,
					cpuPercent: 88.5,
					uptimeSec: 30,
					recentLogs: [{ ts: '2026-12-15T01:09:56.000Z', stream: 'stdout', line: 'synthesizing' }],
				},
			],
			series: [
				{
					ts: '2026-12-15T01:09:58.000Z',
					hostMemUsedGb: 47.5,
					hostMemUsedPercent: 37,
					swapUsedGb: 4.0,
					controlPlaneRssMb: 120,
					controlPlaneCpuPercent: 1.5,
					workersRssMb: 41800,
					workersCpuPercent: 90.0,
					activeWorkloadsCount: 1,
					byRuntimeMb: { 'fish-drama': 40000, 'mlx-whisper': 1800 },
				},
				{
					ts: '2026-12-15T01:10:00.000Z',
					hostMemUsedGb: 48.0,
					hostMemUsedPercent: 38,
					swapUsedGb: 4.0,
					controlPlaneRssMb: 120,
					controlPlaneCpuPercent: 1.8,
					workersRssMb: 41800,
					workersCpuPercent: 92.7,
					activeWorkloadsCount: 1,
					byRuntimeMb: { 'fish-drama': 40000, 'mlx-whisper': 1800 },
				},
			],
		}

		const liveCpuByTs = new Map<string, Record<string, number>>([
			['2026-12-15T01:10:00.000Z', { 'fish-drama': 88.5, 'mlx-whisper': 4.2 }],
		])
		const vm = buildResourcesViewModel(telemetry, nowMs, liveCpuByTs)
		expect(vm.activeRuntimesCount).toBe(2)
		expect(vm.totalRuntimesCount).toBe(3)
		expect(vm.hostMemoryUsedPercent).toBe(38)
		expect(vm.hostSwapTone).toBe('warning')
		expect(vm.workerSeries.map((s) => s.runtimeId)).toEqual(['fish-drama', 'mlx-whisper'])
		expect(vm.workerSeries.map((s) => s.label)).toEqual(['fish-drama-3', 'whisper-large-v3-turbo'])
		expect(vm.rssSlices.map((s) => s.key)).toEqual(['fish-drama', 'mlx-whisper', 'control_plane'])
		// RSS slice colors match per-model CPU stack colors
		expect(vm.rssSlices[0]?.color).toBe(vm.workerSeries[0]?.color)
		expect(vm.rssSlices[1]?.color).toBe(vm.workerSeries[1]?.color)
		expect(vm.cpuSeries.length).toBe(2)
		// Historical point without per-runtime map falls back to neutral otherWorkersCpu
		expect(vm.hasUnattributedWorkerCpu).toBe(true)
		expect(vm.cpuSeries[0]?.otherWorkersCpu).toBe(90.0)
		expect(vm.cpuSeries[0]?.['fish-drama']).toBe(0)
		// Live point attributes CPU per loaded model runtime
		expect(vm.cpuSeries[1]?.otherWorkersCpu).toBe(0)
		expect(vm.cpuSeries[1]?.['fish-drama']).toBe(88.5)
		expect(vm.cpuSeries[1]?.['mlx-whisper']).toBe(4.2)
		expect(vm.memorySlices.length).toBe(4)
		expect(vm.memorySlices.find((s) => s.key === 'other_host')?.color).toBe(NEUTRAL_OTHER_COLOR)
		expect(vm.memorySlices.find((s) => s.key === 'available')?.color).toBe(NEUTRAL_FREE_COLOR)
		// Busy first, then ready, then stopped
		expect(vm.runtimeRows.map((r) => r.runtime.runtimeId)).toEqual([
			'fish-drama',
			'mlx-whisper',
			'mlx-audio-cohere',
		])
		expect(vm.runtimeRows[0]?.idleCountdownLabel).toBe('Active')
		expect(vm.runtimeRows[1]?.idleCountdownLabel).toBe('Pinned')
		expect(vm.runtimeRows[2]?.idleCountdownLabel).toBe('TTL 600s')

		const firstRt = telemetry.runtimes[0]
		if (firstRt) {
			expect(
				formatIdlePolicyLabel(
					{ ...firstRt, status: 'ready', lastUsedAt: '2026-12-15T01:05:00.000Z' },
					nowMs,
				),
			).toBe('5m 0s left')
			expect(
				formatIdlePolicyLabel(
					{
						...firstRt,
						status: 'ready',
						idleUnloadSec: 300,
						lastUsedAt: '2026-12-15T01:05:00.000Z',
					},
					nowMs,
				),
			).toBe('Due')
		}

		expect(
			buildRuntimeStatusSignature([
				{ id: 'mlx-audio-jev', status: 'ready' },
				{ id: 'mlx-fish-atd', status: 'stopped' },
			]),
		).toBe('mlx-audio-jev:ready|mlx-fish-atd:stopped')
		expect(
			buildRuntimeStatusSignature([
				{ id: 'mlx-fish-atd', status: 'stopped' },
				{ id: 'mlx-audio-jev', status: 'ready' },
			]),
		).toBe('mlx-audio-jev:ready|mlx-fish-atd:stopped')
		expect(
			buildRuntimeStatusSignature([
				{ id: 'mlx-fish-atd', status: 'stopped' },
				{ id: 'mlx-audio-jev', status: 'stopped' },
			]),
		).toBe('mlx-audio-jev:stopped|mlx-fish-atd:stopped')
	})
})
