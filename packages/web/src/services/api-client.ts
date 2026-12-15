import type {
	DiskBreakdown,
	LegacyMigrationReport,
	LiveHealthResponse,
	ModelAlias,
	OpenAiTranscriptionResponse,
	PublicJobRecord,
	PublicModel,
	PublicRuntime,
	PublicVoiceProfile,
	PublicWeightAsset,
	SystemResources,
	SystemTelemetryResponse,
	UsageEvent,
	UsageSummaryResponse,
} from '@kiwy/shared'

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
	const res = await fetch(url, init)
	const data = (await res.json().catch(() => ({}))) as Record<string, unknown>
	if (!res.ok) {
		const errObj = data.error as { message?: string } | undefined
		throw new Error(errObj?.message || `HTTP ${res.status}`)
	}
	return data as T
}

export interface DeletePreviewResponse {
	assetId: string
	sizeBytes: number
	affectedModelIds: string[]
	affectedAliases: string[]
	affectedRuntimeIds: string[]
}

export interface SttPlaygroundResult {
	response: OpenAiTranscriptionResponse
	decodeMs: number
	queueMs: number
	resolvedModel: string
	warnings: string[]
}

export interface TtsPlaygroundResult {
	audioBlobUrl: string
	sampleRate: number
	durationMs: number
	decodeMs: number
	resolvedModel: string
}

export const kiwyApi = {
	fetchLive: () => requestJson<LiveHealthResponse>('/api/live'),
	fetchSystemResources: () => requestJson<SystemResources>('/api/system/resources'),
	fetchSystemTelemetry: () => requestJson<SystemTelemetryResponse>('/api/system/telemetry'),
	fetchModelsAndAliases: () =>
		requestJson<{ models: PublicModel[]; aliases: ModelAlias[] }>('/api/models'),
	fetchWeights: () =>
		requestJson<{ weights: PublicWeightAsset[]; disk: DiskBreakdown }>('/api/weights'),
	fetchRuntimes: () => requestJson<{ runtimes: PublicRuntime[] }>('/api/runtimes'),
	fetchVoices: () => requestJson<{ voices: PublicVoiceProfile[] }>('/api/voices'),
	fetchJobs: () => requestJson<{ jobs: PublicJobRecord[] }>('/api/jobs'),
	fetchUsageSummary: () => requestJson<UsageSummaryResponse>('/api/usage/summary'),
	fetchUsageEvents: (limit = 100) =>
		requestJson<{ events: UsageEvent[] }>(`/api/usage/events?limit=${limit}`),

	runGc: () =>
		requestJson<{
			reclaimedBytes: number
			orphanBlobsRemoved: number
			stagingDirsRemoved: number
			disk: DiskBreakdown
		}>('/api/weights/gc', { method: 'POST' }),

	verifyWeight: (assetId: string) =>
		requestJson<{ assetId: string; ok: boolean; reason: string | null }>(
			`/api/weights/${encodeURIComponent(assetId)}/verify`,
			{ method: 'POST' },
		),

	checkWeightUpdate: (assetId: string) =>
		requestJson<{
			assetId: string
			activeRevision: string
			latestRemoteRevision: string | null
			updateAvailable: boolean
		}>(`/api/weights/${encodeURIComponent(assetId)}/check-update`, { method: 'POST' }),

	upgradeWeight: (
		assetId: string,
		body: { newRevision: string; sourceDir: string; quantization?: string | null },
	) =>
		requestJson<{ weight: { id: string; activeRevision: string } }>(
			`/api/weights/${encodeURIComponent(assetId)}/upgrade`,
			{
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(body),
			},
		),

	getDeletePreview: (assetId: string) =>
		requestJson<DeletePreviewResponse>(
			`/api/weights/${encodeURIComponent(assetId)}/delete-preview`,
		),

	deleteWeight: (assetId: string) =>
		requestJson<{ assetId: string; reclaimedBytes: number }>(
			`/api/weights/${encodeURIComponent(assetId)}`,
			{ method: 'DELETE' },
		),

	runtimeAction: (runtimeId: string, action: 'start' | 'stop' | 'restart' | 'unload' | 'smoke') =>
		requestJson<Record<string, unknown>>(
			`/api/runtimes/${encodeURIComponent(runtimeId)}/${action}`,
			{ method: 'POST' },
		),

	upsertAlias: (alias: string, targetModelId: string, description = '') =>
		requestJson<{ alias: ModelAlias }>(`/api/aliases/${encodeURIComponent(alias)}`, {
			method: 'PUT',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ targetModelId, description }),
		}),

	deleteAlias: (alias: string) =>
		requestJson<{ deleted: boolean }>(`/api/aliases/${encodeURIComponent(alias)}`, {
			method: 'DELETE',
		}),

	migrateLegacyDryRun: () =>
		requestJson<LegacyMigrationReport>('/api/weights/migrate', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ dryRun: true, mode: 'copy' }),
		}),

	async runSttPlayground(params: {
		model: string
		audioBlob: Blob
		filename: string
		language?: string
		prompt?: string
	}): Promise<SttPlaygroundResult> {
		const form = new FormData()
		form.append('file', params.audioBlob, params.filename)
		form.append('model', params.model)
		form.append('response_format', 'verbose_json')
		form.append('timestamp_granularities[]', 'word')
		if (params.language && params.language !== 'auto') {
			form.append('language', params.language)
		}
		if (params.prompt?.trim()) {
			form.append('prompt', params.prompt.trim())
		}
		const res = await fetch('/v1/audio/transcriptions', {
			method: 'POST',
			headers: { 'X-Kiwy-Caller': 'playground' },
			body: form,
		})
		const body = (await res.json()) as OpenAiTranscriptionResponse & {
			error?: { message?: string }
		}
		if (!res.ok) {
			throw new Error(body.error?.message || `HTTP ${res.status}`)
		}
		const warningsRaw = res.headers.get('X-Kiwy-Warnings') ?? ''
		return {
			response: body,
			decodeMs: Number(res.headers.get('X-Decode-Ms') ?? 0),
			queueMs: Number(res.headers.get('X-Kiwy-Queue-Ms') ?? 0),
			resolvedModel: res.headers.get('X-Kiwy-Model') ?? params.model,
			warnings: warningsRaw ? warningsRaw.split(',').filter(Boolean) : [],
		}
	},

	async runTtsPlayground(params: {
		model: string
		input: string
		voice?: string
		speed?: number
		instructions?: string
	}): Promise<TtsPlaygroundResult> {
		const res = await fetch('/v1/audio/speech', {
			method: 'POST',
			headers: {
				'Content-Type': 'application/json',
				'X-Kiwy-Caller': 'playground',
			},
			body: JSON.stringify({
				model: params.model,
				input: params.input,
				voice: params.voice || undefined,
				speed: params.speed ?? 1.0,
				instructions: params.instructions || undefined,
				response_format: 'wav',
			}),
		})
		if (!res.ok) {
			const data = (await res.json().catch(() => ({}))) as { error?: { message?: string } }
			throw new Error(data.error?.message || `HTTP ${res.status}`)
		}
		const blob = await res.blob()
		return {
			audioBlobUrl: URL.createObjectURL(blob),
			sampleRate: Number(res.headers.get('X-Audio-Sample-Rate') ?? 44100),
			durationMs: Number(res.headers.get('X-Audio-Duration-Ms') ?? 0),
			decodeMs: Number(res.headers.get('X-Decode-Ms') ?? 0),
			resolvedModel: res.headers.get('X-Kiwy-Model') ?? params.model,
		}
	},

	uploadVoice: async (params: {
		id: string
		displayName: string
		language: string
		gender: string
		referenceText: string
		file: Blob
		filename: string
	}) => {
		const form = new FormData()
		form.append('id', params.id)
		form.append('displayName', params.displayName)
		form.append('language', params.language)
		form.append('gender', params.gender)
		form.append('referenceText', params.referenceText)
		form.append('file', params.file, params.filename)
		return requestJson<{ voice: PublicVoiceProfile }>('/api/voices', {
			method: 'POST',
			body: form,
		})
	},

	transcribeVoice: (voiceId: string, model = 'stt/default') =>
		requestJson<{ voice: PublicVoiceProfile; sttModelId: string }>(
			`/api/voices/${encodeURIComponent(voiceId)}/transcribe`,
			{
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({ model }),
			},
		),

	updateVoice: (
		voiceId: string,
		patch: { referenceText?: string; transcriptVerified?: boolean; displayName?: string },
	) =>
		requestJson<{ voice: PublicVoiceProfile }>(`/api/voices/${encodeURIComponent(voiceId)}`, {
			method: 'PATCH',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(patch),
		}),

	deleteVoice: (voiceId: string) =>
		requestJson<{ deleted: boolean }>(`/api/voices/${encodeURIComponent(voiceId)}`, {
			method: 'DELETE',
		}),

	submitLongformJob: (params: {
		model: string
		voice?: string
		verifySttModel?: string
		preset: 'raw' | 'podcast-target-v2'
		input: string
	}) =>
		requestJson<{ job: PublicJobRecord }>('/api/jobs/tts', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({
				model: params.model,
				voice: params.voice || null,
				verifySttModel: params.verifySttModel || null,
				preset: params.preset,
				input: params.input,
			}),
		}),

	cancelJob: (jobId: string) =>
		requestJson<{ job: PublicJobRecord }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
			method: 'POST',
		}),

	resumeJob: (jobId: string) =>
		requestJson<{ job: PublicJobRecord }>(`/api/jobs/${encodeURIComponent(jobId)}/resume`, {
			method: 'POST',
		}),
}
