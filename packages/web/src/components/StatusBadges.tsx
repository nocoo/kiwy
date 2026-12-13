import type { ModelTask, RuntimeStatus } from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { TagBadge } from '@nocoo/basalt/components/tag-badge'
import { formatRuntimeStatusLabel, formatTaskLabel } from '../viewmodels/badge-format.state.ts'
import { runtimeStatusTone } from '../viewmodels/models.state.ts'

export function TaskTag({ task }: { task: ModelTask | 'job_tts' }) {
	return (
		<TagBadge
			name={formatTaskLabel(task)}
			colorKey={task === 'job_tts' ? 'tts' : task}
			size="sm"
			className="shrink-0 whitespace-nowrap"
		/>
	)
}

export function RuntimeStatusBadge({ status }: { status: RuntimeStatus }) {
	return (
		<Badge tone={runtimeStatusTone(status)} dot>
			{formatRuntimeStatusLabel(status)}
		</Badge>
	)
}
