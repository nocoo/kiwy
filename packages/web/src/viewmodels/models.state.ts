import { type PublicModel, type RuntimeStatus, type WeightStatus, isColdModel } from '@kiwy/shared'

export type SemanticTone = 'neutral' | 'info' | 'success' | 'warning' | 'danger'
export type ModelSortKey = 'type' | 'name' | 'size' | 'calls'
export type SortDirection = 'asc' | 'desc'

export interface ModelFilterState {
	task:
		| 'all'
		| 'stt'
		| 'tts'
		| 'alignment'
		| 'diarization'
		| 'audio_decision'
		| 'audio_chat'
		| 'turn_detection'
	query: string
	coldOnly: boolean
	sortBy: ModelSortKey
	sortDir: SortDirection
}

const TASK_SORT_ORDER: Record<PublicModel['task'], number> = {
	stt: 0,
	tts: 1,
	alignment: 2,
	diarization: 3,
	audio_decision: 4,
	audio_chat: 5,
	turn_detection: 6,
}

export function defaultSortDirection(key: ModelSortKey): SortDirection {
	return key === 'size' || key === 'calls' ? 'desc' : 'asc'
}

export function toggleModelSort(
	current: Pick<ModelFilterState, 'sortBy' | 'sortDir'>,
	key: ModelSortKey,
): { sortBy: ModelSortKey; sortDir: SortDirection } {
	if (current.sortBy === key) {
		return { sortBy: key, sortDir: current.sortDir === 'asc' ? 'desc' : 'asc' }
	}
	return { sortBy: key, sortDir: defaultSortDirection(key) }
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

	const dir = filter.sortDir === 'asc' ? 1 : -1

	return [...filtered].sort((a, b) => {
		if (filter.sortBy === 'type') {
			const taskDiff = (TASK_SORT_ORDER[a.task] - TASK_SORT_ORDER[b.task]) * dir
			return taskDiff || b.sizeBytes - a.sizeBytes || a.id.localeCompare(b.id)
		}
		if (filter.sortBy === 'calls') {
			const callsDiff = (a.usage.callsLast30Days - b.usage.callsLast30Days) * dir
			return callsDiff || b.sizeBytes - a.sizeBytes || a.id.localeCompare(b.id)
		}
		if (filter.sortBy === 'name') {
			const nameDiff = a.displayName.localeCompare(b.displayName) * dir
			return nameDiff || b.sizeBytes - a.sizeBytes || a.id.localeCompare(b.id)
		}
		const sizeDiff = (a.sizeBytes - b.sizeBytes) * dir
		return sizeDiff || TASK_SORT_ORDER[a.task] - TASK_SORT_ORDER[b.task] || a.id.localeCompare(b.id)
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
	if (caps.task === 'alignment') {
		const tags: CapabilityBadge[] = [
			{ label: `${caps.resolutionMs} ms Grid`, tone: 'neutral' },
			{ label: `Max ${caps.maxDurationSec}s`, tone: 'neutral' },
			caps.supportsPretokenizedUnits
				? { label: 'Pretokenized Units', tone: 'success' }
				: { label: 'Text Only', tone: 'neutral' },
			{ label: `${caps.languages.length} Languages`, tone: 'info' },
		]
		return tags
	}
	if (caps.task === 'audio_decision') {
		const tags: CapabilityBadge[] = [
			{ label: caps.tasks.join('/'), tone: 'info' },
			{ label: `Max ${caps.maxDurationSec}s`, tone: 'neutral' },
		]
		if (caps.supportsBatchQueries) {
			tags.push({ label: 'Batch Queries', tone: 'success' })
		}
		return tags
	}
	if (caps.task === 'diarization') {
		const tags: CapabilityBadge[] = [
			caps.streaming
				? { label: 'Streaming', tone: 'success' }
				: { label: 'Batch Only', tone: 'neutral' },
			{ label: `Up to ${caps.maxSpeakers} Speakers`, tone: 'info' },
		]
		if (caps.supportsOverlap) {
			tags.push({ label: 'Overlap', tone: 'neutral' })
		}
		return tags
	}
	if (caps.task === 'audio_chat') {
		const tags: CapabilityBadge[] = [
			caps.streaming
				? { label: 'Streaming', tone: 'success' }
				: { label: 'Sync Only', tone: 'neutral' },
		]
		if (caps.thinking) tags.push({ label: 'Thinking', tone: 'info' })
		if (caps.toolCalling) tags.push({ label: 'Tool Calling', tone: 'success' })
		tags.push({ label: `Max ${caps.maxAudioDurationSec}s`, tone: 'neutral' })
		return tags
	}
	if (caps.task === 'turn_detection') {
		return [
			caps.streaming
				? { label: 'Streaming', tone: 'success' }
				: { label: 'Batch Only', tone: 'neutral' },
			{ label: `${caps.chunkMs} ms Tick`, tone: 'info' },
			{ label: `Preroll ${caps.prerollChunks}`, tone: 'neutral' },
		]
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
		case 'stopped':
		case 'error':
			return 'danger'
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

export function hasWeightUpdate(model: PublicModel): boolean {
	const remote = model.latestRemoteRevision?.trim()
	const active = model.activeRevision.trim()
	if (!remote) return false
	if (remote === active) return false
	if (active.length >= 7 && remote.startsWith(active)) return false
	if (remote.length >= 7 && active.startsWith(remote)) return false
	return true
}

export function buildUpgradeAgentPrompt(model: PublicModel): string {
	const targetRev = model.latestRemoteRevision ?? 'main'
	const repo = model.sourceRepo || model.upstreamModelRef
	const stageDir = `/tmp/kiwy-upgrade-${model.weightAssetId}`
	return [
		`Upgrade Kiwy local model \`${model.id}\` (${model.displayName}) to the latest upstream revision and verify live inference.`,
		'',
		'## Context',
		'- Repo: `~/workspace/personal/kiwy`',
		`- Managed store: \`~/.kiwy/weights/\` (snapshots) & \`~/.kiwy/runtimes/${model.runtimeId}/.venv\``,
		`- Model ID: \`${model.id}\` (task: \`${model.task}\`, runtime: \`${model.runtimeId}\`)`,
		`- Weight Asset ID: \`${model.weightAssetId}\``,
		`- Upstream Repo: \`${repo}\``,
		`- Revision: \`${model.activeRevision}\` -> \`${targetRev}\``,
		`- Quantization: \`${model.quantization ?? 'Native'}\``,
		'',
		'## Steps',
		`1. Download the target Hugging Face snapshot into \`${stageDir}\` (use local proxy if needed):`,
		'   ```bash',
		`   rm -rf ${stageDir}`,
		`   hf download ${repo} --revision ${targetRev} --local-dir ${stageDir}`,
		'   ```',
		'2. Atomically upgrade the weight via Kiwy Control Plane (supports automatic rollback on failure):',
		'   ```bash',
		`   curl -sf -X POST http://127.0.0.1:37070/api/weights/${model.weightAssetId}/upgrade \\`,
		'     -H "Content-Type: application/json" \\',
		`     -d '{"newRevision":"${targetRev}","sourceDir":"${stageDir}"}'`,
		'   ```',
		'3. Verify SHA-256 manifest, run live MLX inference smoke, and GC old unreferenced blobs:',
		'   ```bash',
		'   cd ~/workspace/personal/kiwy',
		`   bun run kiwy -- weights verify ${model.weightAssetId}`,
		`   bun run kiwy -- smoke ${model.id}`,
		'   bun run kiwy -- weights gc',
		`   rm -rf ${stageDir}`,
		'   ```',
		'4. If the new snapshot requires a newer Python engine version, update `scripts/setup-runtimes.ts`, rebuild via `bun run runtimes:setup` (never `mv .venv/`), and re-run `bun run check && bun run test:unit && bun run test:workers`.',
	].join('\n')
}
