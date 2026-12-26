import type { ModelTask, RuntimeStatus } from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { TAG_COLORS, type TagColor } from '@nocoo/basalt/components/tag-badge'
import {
	Activity,
	AudioWaveform,
	MessageSquare,
	Mic,
	Timer,
	Users,
	Volume2,
} from '@nocoo/basalt/icons'
import type { ComponentType } from 'react'

import { formatRuntimeStatusLabel, formatTaskLabel } from '../viewmodels/badge-format.state.ts'
import { runtimeStatusTone } from '../viewmodels/models.state.ts'

type TaskIcon = ComponentType<{ className?: string; 'aria-hidden'?: boolean }>

const TASK_STYLES: Record<ModelTask | 'job_tts', { color: TagColor; icon: TaskIcon }> = {
	stt: { color: 'blue', icon: Mic },
	tts: { color: 'success', icon: Volume2 },
	job_tts: { color: 'success', icon: Volume2 },
	alignment: { color: 'amber', icon: Timer },
	diarization: { color: 'violet', icon: Users },
	audio_decision: { color: 'rose', icon: AudioWaveform },
	audio_chat: { color: 'teal', icon: MessageSquare },
	turn_detection: { color: 'info', icon: Activity },
}

export function TaskTag({ task }: { task: ModelTask | 'job_tts' }) {
	const { color, icon: Icon } = TASK_STYLES[task]
	return (
		<span
			data-tag-color={color}
			className={`basalt-ui inline-flex shrink-0 items-center rounded-basalt-full border basalt-inline basalt-capsule font-medium whitespace-nowrap ${TAG_COLORS[color].className}`}
		>
			<Icon aria-hidden />
			<span>{formatTaskLabel(task)}</span>
		</span>
	)
}

export function RuntimeStatusBadge({ status }: { status: RuntimeStatus }) {
	return (
		<Badge tone={runtimeStatusTone(status)} dot>
			{formatRuntimeStatusLabel(status)}
		</Badge>
	)
}
