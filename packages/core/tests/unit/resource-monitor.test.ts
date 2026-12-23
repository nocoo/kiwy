import { afterEach, describe, expect, test } from 'bun:test'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { seedMockCatalog } from '../../src/catalog.ts'
import { KiwyDatabase } from '../../src/db/database.ts'
import { DriverRegistry } from '../../src/drivers/registry.ts'
import { ensureKiwyHome } from '../../src/home.ts'
import { ResourceMonitor } from '../../src/runtime/resource-monitor.ts'
import { RuntimeManager } from '../../src/runtime/runtime-manager.ts'
import {
	parseElapsedSeconds,
	parsePsStatsOutput,
	readProcessStats,
} from '../../src/runtime/system-memory.ts'
import { WeightManager } from '../../src/weights/weight-manager.ts'

const tempDirs: string[] = []

afterEach(() => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop()
		if (dir) rmSync(dir, { recursive: true, force: true })
	}
})

describe('Process stats parsing and ResourceMonitor', () => {
	test('parses ps elapsed time formats and process stats output cleanly', () => {
		expect(parseElapsedSeconds('')).toBe(0)
		expect(parseElapsedSeconds('45')).toBe(45)
		expect(parseElapsedSeconds('05:12')).toBe(312)
		expect(parseElapsedSeconds('01:02:03')).toBe(3723)
		expect(parseElapsedSeconds('2-03:04:05')).toBe(2 * 86400 + 3 * 3600 + 4 * 60 + 5)

		const parsed = parsePsStatsOutput(
			['  1234  524288  12.4   05:10', '  5678  1048576  45.2 1-00:00:01', 'bad line'].join('\n'),
		)
		expect(parsed.size).toBe(2)
		expect(parsed.get(1234)).toEqual({
			pid: 1234,
			rssBytes: 524288 * 1024,
			cpuPercent: 12.4,
			uptimeSec: 310,
		})
		expect(parsed.get(5678)?.uptimeSec).toBe(86401)

		expect(readProcessStats([]).size).toBe(0)
		expect(readProcessStats([1234], () => '1234 1024 3.5 00:30', 'linux').get(1234)?.rssBytes).toBe(
			1024 * 1024,
		)
		expect(
			readProcessStats(
				[1234],
				(cmd) =>
					cmd === 'footprint'
						? 'python [1234]: 64-bit Footprint: 9999 B\n    phys_footprint: 9999 B\n'
						: '1234 1024 3.5 00:30',
				'darwin',
			).get(1234)?.rssBytes,
		).toBe(9999)
		expect(
			readProcessStats(
				[1234],
				(cmd) => {
					if (cmd === 'footprint') throw new Error('footprint unavailable')
					return '1234 1024 3.5 00:30'
				},
				'darwin',
			).get(1234)?.rssBytes,
		).toBe(1024 * 1024)
		expect(
			readProcessStats([1234], () => {
				throw new Error('ps unavailable')
			}).size,
		).toBe(0)
	})

	test('samples control plane, active runtimes, and maintains bounded time-series ring buffer', async () => {
		const dir = mkdtempSync(join(tmpdir(), 'kiwy-monitor-'))
		tempDirs.push(dir)
		const paths = ensureKiwyHome(dir)
		const db = new KiwyDatabase(paths.dbFile)
		seedMockCatalog(paths, db)
		const weights = new WeightManager(paths, db)
		const drivers = new DriverRegistry({ forceMock: true })
		let fakeNow = Date.parse('2026-12-15T01:00:00.000Z')
		const runtimes = new RuntimeManager(paths, db, weights, drivers, {
			repoRoot: process.cwd(),
			now: () => fakeNow,
			getMemorySnapshot: () => ({
				totalMemBytes: 128 * 1024 ** 3,
				availableMemBytes: 80 * 1024 ** 3,
				swapUsedBytes: 2 * 1024 ** 3,
			}),
		})

		const targetRtId = db.listRuntimes()[0]?.id ?? 'mock-stt'
		await runtimes.startRuntime(targetRtId)
		const monitor = new ResourceMonitor(runtimes, {
			now: () => fakeNow,
			maxPoints: 3,
			minSampleIntervalMs: 1000,
			getMemorySnapshot: () => ({
				totalMemBytes: 128 * 1024 ** 3,
				availableMemBytes: 80 * 1024 ** 3,
				swapUsedBytes: 2 * 1024 ** 3,
			}),
			getProcessStats: (pids) => {
				const map = new Map<
					number,
					{ pid: number; rssBytes: number; cpuPercent: number; uptimeSec: number }
				>()
				for (const pid of pids) {
					map.set(pid, {
						pid,
						rssBytes: pid === process.pid ? 128 * 1024 ** 2 : 2048 * 1024 ** 2,
						cpuPercent: pid === process.pid ? 2.5 : 35.0,
						uptimeSec: 120,
					})
				}
				return map
			},
		})

		const s1 = monitor.sample()
		expect(s1.controlPlane.pid).toBe(process.pid)
		expect(s1.controlPlane.rssBytes).toBe(128 * 1024 ** 2)
		expect(s1.host.totalMemBytes).toBe(128 * 1024 ** 3)
		expect(s1.series.length).toBe(1)

		// Rapid call within minSampleIntervalMs reuses ring buffer without pushing duplicate
		fakeNow += 200
		expect(monitor.sample().series.length).toBe(1)

		// Advance time past maxPoints to verify FIFO ring eviction
		for (let i = 0; i < 4; i += 1) {
			fakeNow += 2000
			monitor.sample()
		}
		const latest = monitor.sample()
		expect(latest.series.length).toBe(3)
		const whisperRt = latest.runtimes.find((r) => r.runtimeId === targetRtId)
		expect(whisperRt?.status).toBe('ready')
		expect(whisperRt?.rssBytes).toBeGreaterThan(0)
		expect(monitor.measureActiveWorkersMemoryBytes()).toBe(128 * 1024 ** 2)

		// Exercise default ResourceMonitor options and live activeWorkloads tracking via stream lease
		const firstModel = db.listModels()[0]
		if (firstModel) {
			const lease = await runtimes.acquireStream(firstModel)
			const defaultMonitor = new ResourceMonitor(runtimes)
			const liveSample = defaultMonitor.sample()
			expect(liveSample.activeWorkloads.length).toBe(1)
			expect(liveSample.activeWorkloads[0]?.phase).toBe('streaming')
			lease.release()
			expect(runtimes.getActiveWorkloads().length).toBe(0)
		}

		await runtimes.stopAll()
		expect(monitor.measureActiveWorkersMemoryBytes()).toBe(0)
		db.close()
	})
})
