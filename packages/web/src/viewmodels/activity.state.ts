import type { JobStatus, PublicJobRecord, UsageEvent, UsageSummaryResponse } from '@kiwy/shared'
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
		case 'running':
		case 'planning':
		case 'postprocessing':
		case 'verifying':
			return 'info'
		case 'queued':
			return 'warning'
		case 'failed':
			return 'danger'
		default:
			return 'neutral'
	}
}

export interface UsageChartPoint {
	modelId: string
	calls: number
	avgRtfx: number
}

export function buildUsageChartPoints(summary: UsageSummaryResponse | null): UsageChartPoint[] {
	if (!summary) return []
	return summary.byModel.slice(0, 8).map((row) => ({
		modelId: row.modelId,
		calls: row.totalCalls,
		avgRtfx: row.avgRtfx ? Number(row.avgRtfx.toFixed(1)) : 0,
	}))
}
