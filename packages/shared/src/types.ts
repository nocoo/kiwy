export type ModelTask =
	'stt' | 'tts' | 'alignment' | 'diarization' | 'audio_decision' | 'audio_chat' | 'turn_detection'

export type DriverKind =
	| 'mlx-whisper'
	| 'mlx-audio-stt'
	| 'mlx-audio-aligner'
	| 'mlx-audio-jev'
	| 'mlx-audio-diarizer'
	| 'mlx-fish-thinker'
	| 'mlx-fish-atd'
	| 'fish-drama'
	| 'mlx-audio-tts'
	| 'mock'

export type RuntimeKind =
	| 'stt'
	| 'tts'
	| 'alignment'
	| 'diarization'
	| 'audio_decision'
	| 'audio_chat'
	| 'turn_detection'
	| 'both'

export type RuntimeResidency = 'pinned' | 'ondemand' | 'exclusive'

export type RuntimeStatus = 'stopped' | 'starting' | 'ready' | 'busy' | 'unloading' | 'error'

export type WeightStatus = 'installed' | 'downloading' | 'upgrading' | 'corrupted' | 'deleting'

export type WeightSourceKind = 'huggingface' | 'local_import'

export type JobStatus =
	| 'queued'
	| 'planning'
	| 'running'
	| 'postprocessing'
	| 'verifying'
	| 'completed'
	| 'failed'
	| 'cancelled'

export interface SttCapabilities {
	task: 'stt'
	batch: boolean
	streaming: boolean
	partials: boolean
	wordTimestamps: boolean
	diarization: boolean
	hotwords: {
		supported: boolean
		mechanism?: 'initial_prompt' | 'system_prompt' | 'prompt'
		maxTokens?: number
	}
	autoLanguage: boolean
	languages: string[]
}

export interface TtsCapabilities {
	task: 'tts'
	sync: boolean
	streaming: boolean
	asyncJob: boolean
	voiceCloning: boolean
	presetVoices: boolean
	multiSpeaker: boolean
	instruct: boolean
	nativeSampleRate: number
	maxSyncTokens?: number
	supportedFormats: Array<'wav' | 'mp3' | 'pcm'>
}

export interface AlignmentCapabilities {
	task: 'alignment'
	resolutionMs: number
	maxDurationSec: number
	supportsPretokenizedUnits: boolean
	languages: string[]
}

export interface AudioDecisionCapabilities {
	task: 'audio_decision'
	tasks: Array<'choice' | 'noul' | 'score'>
	maxDurationSec: number
	supportsBatchQueries: boolean
	languages: string[]
}

export interface DiarizationCapabilities {
	task: 'diarization'
	batch: boolean
	streaming: boolean
	maxSpeakers: number
	supportsOverlap: boolean
	supportsEmbeddings: boolean
	frameStepMs: number
}

export interface AudioChatCapabilities {
	task: 'audio_chat'
	streaming: boolean
	thinking: boolean
	toolCalling: boolean
	multiTurnAudio: boolean
	maxAudioDurationSec: number
	languages: string[]
}

export interface TurnDetectionCapabilities {
	task: 'turn_detection'
	batch: boolean
	streaming: boolean
	chunkMs: number
	maxContextChunks: number
	prerollChunks: number
	languages: string[]
}

export type ModelCapabilities =
	| SttCapabilities
	| TtsCapabilities
	| AlignmentCapabilities
	| AudioDecisionCapabilities
	| DiarizationCapabilities
	| AudioChatCapabilities
	| TurnDetectionCapabilities

export interface PublicWeightAsset {
	id: string
	displayName: string
	sourceKind: WeightSourceKind
	sourceRepo: string
	activeRevision: string
	latestRemoteRevision: string | null
	quantization: string | null
	license: string
	sizeBytes: number
	fileCount: number
	manifestSha256: string | null
	status: WeightStatus
	installedAt: string
	verifiedAt: string | null
	updatedAt: string
}

export interface PublicRuntime {
	id: string
	displayName: string
	driver: DriverKind
	kind: RuntimeKind
	host: string
	port: number
	residency: RuntimeResidency
	idleUnloadSec: number
	estResidentMb: number
	estPeakMb: number
	enabled: boolean
	status: RuntimeStatus
	pid: number | null
	vramMb: number
	activeStreams?: number
	lastUsedAt: string | null
	loadedModels: string[]
	lastError: string | null
}

export interface ModelUsageRollup {
	modelId: string
	totalCalls: number
	okCalls: number
	errorCalls: number
	totalAudioDurationMs: number
	avgDecodeMs: number | null
	avgRtfx: number | null
	lastUsedAt: string | null
	callsLast30Days: number
}

export interface PublicModel {
	id: string
	displayName: string
	task: ModelTask
	family: string
	vendor: string
	runtimeId: string
	weightAssetId: string
	upstreamModelRef: string
	sourceRepo?: string
	capabilities: ModelCapabilities
	defaults: Record<string, unknown>
	enabled: boolean
	aliases: string[]
	runtimeStatus: RuntimeStatus
	sizeBytes: number
	license: string
	quantization: string | null
	activeRevision: string
	latestRemoteRevision: string | null
	usage: ModelUsageRollup
}

export interface ModelAlias {
	alias: string
	targetModelId: string
	description: string
	updatedAt: string
}

export interface PublicVoiceProfile {
	id: string
	displayName: string
	language: string
	gender: 'male' | 'female' | 'neutral' | 'unknown'
	audioSha256: string
	sampleRate: number
	channels: number
	durationMs: number
	sizeBytes: number
	referenceText: string
	transcriptVerified: boolean
	consentNote: string
	compatibleFamilies: string[]
	createdAt: string
	updatedAt: string
}

export interface UsageEvent {
	id: string
	requestId: string
	task:
		| 'stt'
		| 'tts'
		| 'alignment'
		| 'diarization'
		| 'audio_decision'
		| 'audio_chat'
		| 'turn_detection'
		| 'job_tts'
	modelId: string
	aliasUsed: string | null
	runtimeId: string
	caller: string
	voiceId: string | null
	status: 'ok' | 'error' | 'cancelled'
	httpStatus: number
	audioDurationMs: number | null
	inputChars: number | null
	outputChars: number | null
	outputBytes: number | null
	queueMs: number
	decodeMs: number | null
	totalMs: number
	rtfx: number | null
	warnings: string[]
	errorMessage: string | null
	createdAt: string
}

export interface UsageSummaryResponse {
	totalCalls: number
	callsLast30Days: number
	totalAudioDurationMs: number
	byModel: ModelUsageRollup[]
	byCaller: Array<{ caller: string; calls: number; lastUsedAt: string | null }>
}

export interface PublicJobRecord {
	id: string
	kind: 'tts_longform'
	status: JobStatus
	modelId: string
	voiceId: string | null
	verifySttModelId: string | null
	preset: 'raw' | 'podcast-target-v2'
	sourceSha256: string
	totalSegments: number
	completedSegments: number
	outputDurationMs: number | null
	summary: Record<string, unknown>
	errorMessage: string | null
	artifacts: string[]
	createdAt: string
	startedAt: string | null
	finishedAt: string | null
	updatedAt: string
}

export interface DiskBreakdown {
	weightsBytes: number
	runtimesBytes: number
	voicesBytes: number
	jobsBytes: number
	reclaimableBytes: number
	totalBytes: number
	orphanBlobsCount: number
	stagingCount: number
}

export interface SystemResources {
	totalMemBytes: number
	availableMemBytes: number
	swapUsedBytes: number
	workersVramBytes: number
	disk: DiskBreakdown
}

export interface LiveHealthResponse {
	ok: boolean
	version: string
	uptimeSec: number
	homeInitialized: boolean
	mockWorkers: boolean
}

export interface OpenAiWordTiming {
	word: string
	start: number
	end: number
}

export interface OpenAiTranscriptionResponse {
	task?: 'transcribe'
	language?: string
	duration?: number
	text: string
	words?: OpenAiWordTiming[]
}

export interface AlignmentWordTiming {
	unit: string
	startMs: number
	endMs: number
}

export interface AlignmentDiagnostics {
	unitCount: number
	zeroDurationCount: number
	clampedCount: number
	monotonicRepaired: boolean
	healthScore: number
}

export interface AlignmentResponse {
	task: 'align'
	model: string
	duration: number
	resolutionMs: number
	speechOnsetMs: number | null
	speechOffsetMs: number | null
	words: AlignmentWordTiming[]
	diagnostics: AlignmentDiagnostics
}

export type AudioDecisionTaskKind = 'choice' | 'noul' | 'score'

export type AudioDecisionCriteria = string[] | number[] | Record<string, string | null>

export interface AudioDecisionQuery {
	id?: string
	task: AudioDecisionTaskKind
	question: string
	criteria?: AudioDecisionCriteria
	scoreValues?: number[]
}

export interface AudioDecisionAnswer {
	id: string
	task: AudioDecisionTaskKind
	choice?: string
	probabilities?: Record<string, number>
	noul?: number
	score?: number
}

export interface AudioDecisionResponse {
	task: 'audio_decision'
	model: string
	duration: number
	results: AudioDecisionAnswer[]
}

export interface DiarizationSegmentEntry {
	startMs: number
	endMs: number
	loSample?: number
	hiSample?: number
	run?: string
	localSpeaker: number
	speaker: string
	voice?: string | null
	overlap: boolean
}

export type DiarizationActivityTuple = [lo: number, hi: number, run: string]
export type DiarizationAssignmentTuple = [run: string, voice: string | null]

export interface DiarizationBatchEvent {
	type: 'batch'
	seq: number
	lo: number
	hi: number
	activity: DiarizationActivityTuple[]
	assignments: DiarizationAssignmentTuple[]
}

export interface DiarizationResponse {
	task: 'diarization'
	model: string
	duration: number
	sampleRate?: number
	samples?: number
	speakers: string[]
	activity?: DiarizationActivityTuple[]
	assignments?: DiarizationAssignmentTuple[]
	segments: DiarizationSegmentEntry[]
}

export interface ChatCompletionAudioPart {
	type: 'input_audio'
	input_audio: {
		data: string
		format?: string
	}
}

export interface ChatCompletionTextPart {
	type: 'text'
	text: string
}

export type ChatCompletionContentPart = ChatCompletionTextPart | ChatCompletionAudioPart

export interface ChatCompletionMessage {
	role: string
	content: string | ChatCompletionContentPart[] | null
	name?: string
	tool_call_id?: string
	tool_calls?: unknown[]
}

export interface ChatCompletionUsage {
	prompt_tokens: number
	completion_tokens: number
	total_tokens: number
}

export interface ChatCompletionChoice {
	index: number
	message: {
		role: 'assistant'
		content: string
	}
	finish_reason: string | null
}

export interface ChatCompletionResponse {
	id: string
	object: 'chat.completion'
	created: number
	model: string
	choices: ChatCompletionChoice[]
	usage?: ChatCompletionUsage
	kiwy?: {
		audioDurationSec: number
		ttftMs: number
		decodeMs: number
	}
}

export interface TurnDetectionEvent {
	type: 'turn_start' | 'eager' | 'resumed' | 'turn_end' | 'context_reset'
	chunk?: number
	endMs?: number
	start_ms?: number
	how?: string
	trigger?: string
	reason?: string
	ctx_ticks?: number
}

export interface TurnDetectionChunk {
	chunk: number
	endMs: number
	raw: string
	token: string
	rule: string | null
	pEot: number
	pSpeak: number
	stepMs: number
	events: TurnDetectionEvent[]
}

export interface TurnDetectionResponse {
	task: 'turn_detection'
	model: string
	duration: number
	chunkMs: number
	prerollChunks: number
	medianStepMs: number
	chunks: TurnDetectionChunk[]
	events: TurnDetectionEvent[]
}

export interface OpenAiModelEntry {
	id: string
	object: 'model'
	owned_by: string
	kiwy: {
		task: ModelTask
		family: string
		runtimeId: string
		runtimeStatus: RuntimeStatus
		aliases: string[]
		quantization: string | null
		sizeBytes: number
		license: string
		capabilities: ModelCapabilities
	}
}

export interface LegacyAssetCandidate {
	kind: 'weight' | 'voice'
	assetId: string
	modelId: string
	sourceLabel: string
	exists: boolean
	sizeBytes: number
	alreadyMigrated: boolean
	action: 'migrate' | 'skip_exists' | 'missing'
}

export interface LegacyMigrationReport {
	dryRun: boolean
	mode: 'copy' | 'move'
	items: LegacyAssetCandidate[]
	totalMigratableBytes: number
	migratedCount: number
}

export interface ProcessTelemetry {
	pid: number
	rssBytes: number
	heapUsedBytes: number
	cpuPercent: number
	uptimeSec: number
}

export interface ActiveWorkloadSnapshot {
	id: string
	runtimeId: string
	modelId: string
	task: ModelTask
	startedAt: string
	elapsedMs: number
	phase: string
}

export interface RuntimeLogItem {
	ts: string
	stream: 'stdout' | 'stderr' | 'system'
	line: string
}

export interface RuntimeTelemetryEntry {
	runtimeId: string
	displayName: string
	kind: RuntimeKind
	driver: DriverKind
	port: number
	residency: RuntimeResidency
	status: RuntimeStatus
	pid: number | null
	loadedModels: string[]
	activeStreams: number
	idleUnloadSec: number
	lastUsedAt: string | null
	estResidentMb: number
	estPeakMb: number
	vramMb: number
	rssBytes: number
	cpuPercent: number
	uptimeSec: number
	recentLogs: RuntimeLogItem[]
}

export interface TelemetrySeriesPoint {
	ts: string
	hostMemUsedGb: number
	hostMemUsedPercent: number
	swapUsedGb: number
	controlPlaneRssMb: number
	controlPlaneCpuPercent: number
	workersRssMb: number
	workersCpuPercent: number
	activeWorkloadsCount: number
	byRuntimeMb: Record<string, number>
}

export interface SystemTelemetryResponse {
	sampledAt: string
	host: {
		totalMemBytes: number
		availableMemBytes: number
		usedMemBytes: number
		swapUsedBytes: number
		cpuCores: number
		loadAvg1m: number
	}
	controlPlane: ProcessTelemetry
	runtimes: RuntimeTelemetryEntry[]
	activeWorkloads: ActiveWorkloadSnapshot[]
	series: TelemetrySeriesPoint[]
}
