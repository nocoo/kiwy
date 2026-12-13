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

export function summarizeCapabilities(model: PublicModel): string[] {
	const caps = model.capabilities
	if (caps.task === 'stt') {
		const tags: string[] = [caps.streaming ? 'Streaming' : 'Batch Only']
		if (caps.wordTimestamps) tags.push('Word Timestamps')
		tags.push(caps.hotwords.supported ? 'Hotwords' : 'No Hotwords')
		return tags
	}
	const tags: string[] = [`${(caps.nativeSampleRate / 1000).toFixed(1)} kHz Native`]
	if (caps.voiceCloning) tags.push('Voice Cloning')
	if (caps.asyncJob) tags.push('Async Longform')
	if (caps.maxSyncTokens) tags.push(`Sync <= ${caps.maxSyncTokens} tok`)
	return tags
}

export function runtimeStatusTone(status: RuntimeStatus): SemanticTone {
	switch (status) {
		case 'ready':
			return 'success'
		case 'busy':
			return 'info'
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
			return 'info'
		case 'corrupted':
		case 'deleting':
			return 'danger'
	}
}
