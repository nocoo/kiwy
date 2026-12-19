import type { JobStatus, PublicJobRecord, UsageEvent } from '@kiwy/shared'

import type { SemanticTone } from './models.state.ts'

export interface UsageFilterState {
	modelId: string
	caller: string
	status: 'all' | 'ok' | 'error'
}

export function filterUsageEvents(
	events: readonly UsageEvent[],
	filter: UsageFilterState,
): UsageEvent[] {
	const callerQuery = filter.caller.trim().toLowerCase()
	return events.filter((event) => {
		if (filter.modelId !== 'all' && event.modelId !== filter.modelId) return false
		if (filter.status !== 'all' && event.status !== filter.status) return false
		if (callerQuery && !event.caller.toLowerCase().includes(callerQuery)) return false
		return true
	})
}

export function computeJobProgressPercent(job: PublicJobRecord): number {
	if (job.status === 'completed') return 100
	if (job.totalSegments <= 0) return 0
	const base = Math.round((job.completedSegments / job.totalSegments) * 90)
	if (job.status === 'postprocessing') return Math.max(base, 92)
	if (job.status === 'verifying') return Math.max(base, 96)
	return Math.min(90, base)
}

export function jobStatusTone(status: JobStatus): SemanticTone {
	switch (status) {
		case 'completed':
			return 'success'
		case 'queued':
		case 'planning':
		case 'running':
		case 'postprocessing':
		case 'verifying':
			return 'warning'
		case 'failed':
			return 'danger'
		default:
			return 'neutral'
	}
}

export interface UsageTimeSeries {
	modelIds: string[]
	points: Array<Record<string, string | number>>
}

function pad2(value: number): string {
	return String(value).padStart(2, '0')
}

function formatTimeBucket(
	ms: number,
	granularity: 'minute' | 'hour' | 'day',
): {
	key: string
	label: string
} {
	const d = new Date(ms)
	const mo = pad2(d.getMonth() + 1)
	const day = pad2(d.getDate())
	const hr = pad2(d.getHours())
	const min = pad2(d.getMinutes())
	if (granularity === 'day') {
		const key = `${d.getFullYear()}-${mo}-${day}`
		return { key, label: `${mo}-${day}` }
	}
	if (granularity === 'hour') {
		const key = `${d.getFullYear()}-${mo}-${day}T${hr}`
		return { key, label: `${mo}-${day} ${hr}:00` }
	}
	const key = `${d.getFullYear()}-${mo}-${day}T${hr}:${min}`
	return { key, label: `${hr}:${min}` }
}

export function buildUsageTimeSeries(events: readonly UsageEvent[]): UsageTimeSeries {
	const parsed: Array<{ ms: number; modelId: string }> = []
	const modelTotals = new Map<string, number>()

	for (const ev of events) {
		const ms = Date.parse(ev.createdAt)
		if (Number.isNaN(ms)) continue
		parsed.push({ ms, modelId: ev.modelId })
		modelTotals.set(ev.modelId, (modelTotals.get(ev.modelId) ?? 0) + 1)
	}

	if (parsed.length === 0) {
		return { modelIds: [], points: [] }
	}

	parsed.sort((a, b) => a.ms - b.ms)
	const first = parsed[0]
	const last = parsed[parsed.length - 1]
	const spanMs = first && last ? last.ms - first.ms : 0
	const granularity: 'minute' | 'hour' | 'day' =
		spanMs > 48 * 3600 * 1000 ? 'day' : spanMs > 2 * 3600 * 1000 ? 'hour' : 'minute'

	const modelIds = [...modelTotals.entries()]
		.sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
		.slice(0, 8)
		.map(([id]) => id)
	const allowed = new Set(modelIds)

	const buckets = new Map<string, Record<string, string | number>>()
	for (const item of parsed) {
		if (!allowed.has(item.modelId)) continue
		const { key, label } = formatTimeBucket(item.ms, granularity)
		let row = buckets.get(key)
		if (!row) {
			row = { time: label }
			for (const id of modelIds) {
				row[id] = 0
			}
			buckets.set(key, row)
		}
		row[item.modelId] = Number(row[item.modelId] ?? 0) + 1
	}

	return {
		modelIds,
		points: [...buckets.values()],
	}
}
