import type {
	DriverKind,
	JobStatus,
	ModelTask,
	RuntimeResidency,
	RuntimeStatus,
	WeightStatus,
} from '@kiwy/shared'

export type BadgeToneValue = 'neutral' | 'info' | 'success' | 'warning' | 'danger'

export function formatTaskLabel(task: ModelTask | 'job_tts'): string {
	switch (task) {
		case 'stt':
			return 'STT'
		case 'tts':
		case 'job_tts':
			return 'TTS'
		case 'alignment':
			return 'Alignment'
		case 'diarization':
			return 'Diarization'
		case 'audio_decision':
			return 'Audio Decision'
		case 'audio_chat':
			return 'Audio Chat'
		case 'turn_detection':
			return 'Turn Detection'
	}
}

const RUNTIME_STATUS_LABELS: Record<RuntimeStatus, string> = {
	stopped: 'Stopped',
	starting: 'Starting',
	ready: 'Ready',
	busy: 'Busy',
	unloading: 'Unloading',
	error: 'Error',
}

export function formatRuntimeStatusLabel(status: RuntimeStatus): string {
	return RUNTIME_STATUS_LABELS[status]
}

const WEIGHT_STATUS_LABELS: Record<WeightStatus, string> = {
	installed: 'Installed',
	downloading: 'Downloading',
	upgrading: 'Upgrading',
	corrupted: 'Corrupted',
	deleting: 'Deleting',
}

export function formatWeightStatusLabel(status: WeightStatus): string {
	return WEIGHT_STATUS_LABELS[status]
}

const JOB_STATUS_LABELS: Record<JobStatus, string> = {
	queued: 'Queued',
	planning: 'Planning',
	running: 'Running',
	postprocessing: 'Post-processing',
	verifying: 'Verifying',
	completed: 'Completed',
	failed: 'Failed',
	cancelled: 'Cancelled',
}

export function formatJobStatusLabel(status: JobStatus): string {
	return JOB_STATUS_LABELS[status]
}

const RESIDENCY_LABELS: Record<RuntimeResidency, string> = {
	pinned: 'Pinned',
	ondemand: 'On Demand',
	exclusive: 'Exclusive',
}

export function formatResidencyLabel(residency: RuntimeResidency): string {
	return RESIDENCY_LABELS[residency]
}

const DRIVER_LABELS: Record<DriverKind, string> = {
	'mlx-whisper': 'MLX Whisper',
	'mlx-audio-stt': 'MLX-Audio STT',
	'mlx-audio-aligner': 'MLX-Audio Aligner',
	'mlx-audio-jev': 'MLX-Audio Jev',
	'mlx-audio-diarizer': 'MLX-Audio Diarizer',
	'mlx-fish-thinker': 'MLX Fish Thinker',
	'mlx-fish-atd': 'MLX Fish ATD',
	'fish-drama': 'Fish Drama',
	'mlx-audio-tts': 'MLX-Audio TTS',
	mock: 'Mock',
}

export function formatDriverLabel(driver: DriverKind): string {
	return DRIVER_LABELS[driver]
}

const WARNING_LABELS: Record<string, string> = {
	prompt_ignored: 'Prompt Ignored',
	word_timestamps_unsupported: 'No Word Timestamps',
	text_ignored: 'Text Ignored',
}

export function formatWarningLabel(code: string): string {
	const known = WARNING_LABELS[code]
	if (known) return known
	return code
		.split('_')
		.filter(Boolean)
		.map((part) => part.charAt(0).toUpperCase() + part.slice(1))
		.join(' ')
}

export function formatRequestOutcome(
	status: 'ok' | 'error' | 'cancelled',
	httpStatus: number,
): string {
	const label = status === 'ok' ? 'OK' : status === 'error' ? 'Error' : 'Cancelled'
	return `${httpStatus} ${label}`
}

export function requestOutcomeTone(status: 'ok' | 'error' | 'cancelled'): BadgeToneValue {
	if (status === 'ok') return 'success'
	if (status === 'cancelled') return 'warning'
	return 'danger'
}

export function swapUsageTone(swapUsedBytes: number): BadgeToneValue {
	if (swapUsedBytes >= 32 * 1024 ** 3) return 'danger'
	if (swapUsedBytes >= 1024 ** 3) return 'warning'
	return 'success'
}

export function formatShortRevision(revision: string): string {
	return revision.length > 8 ? revision.slice(0, 8) : revision
}

export function formatAliasLabel(alias: string): string {
	return alias.trim()
}

export function formatCallCount(count: number): string {
	return `${count.toLocaleString('en-US')} ${count === 1 ? 'call' : 'calls'}`
}

export function memoryTone(percentUsed: number): 'default' | 'warning' | 'danger' {
	if (percentUsed >= 90) return 'danger'
	if (percentUsed >= 75) return 'warning'
	return 'default'
}
