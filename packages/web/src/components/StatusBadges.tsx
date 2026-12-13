import type { ModelTask, RuntimeStatus } from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { formatRuntimeStatusLabel, formatTaskLabel } from '../viewmodels/badge-format.state.ts'
import { runtimeStatusTone } from '../viewmodels/models.state.ts'

export function TaskTag({ task }: { task: ModelTask | 'job_tts' }) {
	const tone =
		task === 'stt' ? 'info' : task === 'tts' || task === 'job_tts' ? 'success' : 'neutral'
	return (
		<Badge tone={tone} variant="outline" className="shrink-0 whitespace-nowrap">
			{formatTaskLabel(task)}
		</Badge>
	)
}

export function RuntimeStatusBadge({ status }: { status: RuntimeStatus }) {
	return (
		<Badge tone={runtimeStatusTone(status)} dot>
			{formatRuntimeStatusLabel(status)}
		</Badge>
	)
}
