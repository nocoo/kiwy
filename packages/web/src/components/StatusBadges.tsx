import type { ModelTask, RuntimeStatus } from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { AudioWaveform, MessageSquare, Mic, Timer, Users, Volume2 } from '@nocoo/basalt/icons'
import { formatRuntimeStatusLabel, formatTaskLabel } from '../viewmodels/badge-format.state.ts'
import { runtimeStatusTone } from '../viewmodels/models.state.ts'

export function TaskTag({ task }: { task: ModelTask | 'job_tts' }) {
	const isStt = task === 'stt'
	const isTts = task === 'tts' || task === 'job_tts'
	const isAlignment = task === 'alignment'
	const tone = isStt ? 'info' : isTts ? 'success' : isAlignment ? 'warning' : 'neutral'
	const Icon = isStt
		? Mic
		: isTts
			? Volume2
			: isAlignment
				? Timer
				: task === 'diarization'
					? Users
					: task === 'audio_chat'
						? MessageSquare
						: AudioWaveform
	return (
		<Badge
			tone={tone}
			className="inline-flex shrink-0 items-center gap-1.5 px-2.5 py-0.5 font-semibold tracking-wide whitespace-nowrap"
		>
			<Icon className="size-3.5 shrink-0" aria-hidden="true" />
			<span>{formatTaskLabel(task)}</span>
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
