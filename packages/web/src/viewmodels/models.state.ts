import { type PublicModel, type RuntimeStatus, type WeightStatus, isColdModel } from '@kiwy/shared'

export type SemanticTone = 'neutral' | 'info' | 'success' | 'warning' | 'danger'

export interface ModelFilterState {
	task: 'all' | 'stt' | 'tts'
	query: string
	coldOnly: boolean
	sortBy: 'size' | 'calls' | 'name'
}

export function filterAndSortModels(
	models: readonly PublicModel[],
	filter: ModelFilterState,
	nowMs = Date.now(),
): PublicModel[] {
	const q = filter.query.trim().toLowerCase()
	const filtered = models.filter((model) => {
		if (filter.task !== 'all' && model.task !== filter.task) return false
		if (filter.coldOnly && !isColdModel(model.usage.lastUsedAt, 30, nowMs)) return false
		if (q) {
			const hay =
				`${model.id} ${model.displayName} ${model.family} ${model.vendor} ${model.aliases.join(' ')}`.toLowerCase()
			if (!hay.includes(q)) return false
		}
		return true
	})

	return [...filtered].sort((a, b) => {
		if (filter.sortBy === 'calls') {
			return b.usage.callsLast30Days - a.usage.callsLast30Days || a.id.localeCompare(b.id)
		}
		if (filter.sortBy === 'name') {
			return a.displayName.localeCompare(b.displayName)
		}
		return b.sizeBytes - a.sizeBytes || a.id.localeCompare(b.id)
	})
}

export interface CapabilityBadge {
	label: string
	tone: SemanticTone
}

export function summarizeCapabilities(model: PublicModel): CapabilityBadge[] {
	const caps = model.capabilities
	if (caps.task === 'stt') {
		const tags: CapabilityBadge[] = [
			caps.streaming
				? { label: 'Streaming', tone: 'success' }
				: { label: 'Batch Only', tone: 'neutral' },
		]
		if (caps.wordTimestamps) tags.push({ label: 'Word Timestamps', tone: 'success' })
		tags.push(
			caps.hotwords.supported
				? { label: 'Hotwords', tone: 'success' }
				: { label: 'No Hotwords', tone: 'danger' },
		)
		return tags
	}
	const tags: CapabilityBadge[] = [
		{ label: `${(caps.nativeSampleRate / 1000).toFixed(1)} kHz Native`, tone: 'neutral' },
	]
	if (caps.voiceCloning) tags.push({ label: 'Voice Cloning', tone: 'success' })
	if (caps.asyncJob) tags.push({ label: 'Async Longform', tone: 'success' })
	if (caps.maxSyncTokens) {
		tags.push({ label: `Sync ≤ ${caps.maxSyncTokens} Tok`, tone: 'warning' })
	}
	return tags
}

export function runtimeStatusTone(status: RuntimeStatus): SemanticTone {
	switch (status) {
		case 'ready':
			return 'success'
		case 'busy':
		case 'starting':
		case 'unloading':
			return 'warning'
		case 'error':
			return 'danger'
		default:
			return 'neutral'
	}
}

export function weightStatusTone(status: WeightStatus): SemanticTone {
	switch (status) {
		case 'installed':
			return 'success'
		case 'downloading':
		case 'upgrading':
			return 'warning'
		case 'corrupted':
		case 'deleting':
			return 'danger'
	}
}
