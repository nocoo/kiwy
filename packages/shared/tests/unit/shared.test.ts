import { describe, expect, test } from 'bun:test'

import {
	containsHostPathLeak,
	formatBytes,
	formatDurationMs,
	formatRtfx,
	isColdModel,
	isValidLogicalId,
} from '../../src/format.ts'

describe('@kiwy/shared format & validation helpers', () => {
	test('validates logical model/asset/alias IDs and rejects traversal', () => {
		expect(isValidLogicalId('whisper-large-v3-turbo')).toBe(true)
		expect(isValidLogicalId('stt/default')).toBe(true)
		expect(isValidLogicalId('cohere-transcribe-2.0')).toBe(true)
		expect(isValidLogicalId('')).toBe(false)
		expect(isValidLogicalId('../escape')).toBe(false)
		expect(isValidLogicalId('/abs/path')).toBe(false)
		expect(isValidLogicalId('trailing/')).toBe(false)
		expect(isValidLogicalId('UPPER_CASE')).toBe(false)
	})

	test('formats byte sizes cleanly across units', () => {
		expect(formatBytes(0)).toBe('0 B')
		expect(formatBytes(-5)).toBe('0 B')
		expect(formatBytes(512)).toBe('512 B')
		expect(formatBytes(1536)).toBe('1.50 KiB')
		expect(formatBytes(15 * 1024 * 1024)).toBe('15.0 MiB')
		expect(formatBytes(256 * 1024 * 1024)).toBe('256 MiB')
		expect(formatBytes(39.28 * 1024 ** 3)).toBe('39.3 GiB')
	})

	test('formats durations and RTFx cleanly', () => {
		expect(formatDurationMs(null)).toBe('—')
		expect(formatDurationMs(-1)).toBe('—')
		expect(formatDurationMs(420)).toBe('420 ms')
		expect(formatDurationMs(12_300)).toBe('12.3s')
		expect(formatDurationMs(125_000)).toBe('2m 05s')
		expect(formatDurationMs(3_900_000)).toBe('1h 05m')
		expect(formatRtfx(null)).toBe('—')
		expect(formatRtfx(0)).toBe('—')
		expect(formatRtfx(1.49)).toBe('1.49x')
		expect(formatRtfx(79.42)).toBe('79.4x')
	})

	test('detects cold models and host path leaks', () => {
		const now = Date.parse('2026-12-13T12:00:00Z')
		expect(isColdModel(null, 30, now)).toBe(true)
		expect(isColdModel('invalid-date', 30, now)).toBe(true)
		expect(isColdModel('2026-12-10T12:00:00Z', 30, now)).toBe(false)
		expect(isColdModel('2026-11-01T12:00:00Z', 30, now)).toBe(true)

		expect(containsHostPathLeak({ id: 'whisper' }, ['/Users/nocoo/.kiwy'])).toBe(false)
		expect(
			containsHostPathLeak({ path: '/Users/nocoo/.kiwy/weights/w' }, ['/Users/nocoo/.kiwy']),
		).toBe(true)
		expect(containsHostPathLeak('', ['/Users/nocoo/.kiwy'])).toBe(false)
	})
})
