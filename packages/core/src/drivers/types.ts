import type {
	AlignmentDiagnostics,
	AlignmentWordTiming,
	AudioDecisionAnswer,
	AudioDecisionQuery,
	ChatCompletionMessage,
	ChatCompletionResponse,
	DiarizationSegmentEntry,
	DriverKind,
	OpenAiWordTiming,
	SttCapabilities,
	TurnDetectionChunk,
	TurnDetectionEvent,
} from '@kiwy/shared'
import type { ModelRow, RuntimeRow } from '../db/database.ts'
import type { KiwyHomePaths } from '../home.ts'

export interface WorkerLaunchSpec {
	command: string[]
	cwd: string
	env: Record<string, string>
}

export interface DriverLaunchContext {
	paths: KiwyHomePaths
	repoRoot: string
	runtime: RuntimeRow
	primaryModel: ModelRow
	weightAbsDir: string
}

export interface DriverCallContext {
	runtime: RuntimeRow
	model: ModelRow
	weightAbsDir: string
	baseUrl: string
	signal?: AbortSignal
}

export interface NormalizedSttRequest {
	audioBytes: Uint8Array
	filename: string
	mimeType: string
	language?: string
	prompt?: string
	wordTimestamps: boolean
}

export interface NormalizedSttResult {
	text: string
	language: string
	durationSec: number
	words: OpenAiWordTiming[]
	decodeMs: number
	warnings: string[]
}

export interface NormalizedTtsRequest {
	input: string
	chunks?: string[]
	voice?: string
	referenceAudioAbsPath?: string
	referenceText?: string
	speed: number
	instructions?: string
	seed?: number
	maxTokens?: number
	sampleRate?: number | null
}

export interface NormalizedTtsResult {
	audioBytes: Uint8Array
	sampleRate: number
	durationMs: number
	decodeMs: number
	warnings: string[]
	hitMaxTokens?: boolean
	generatedFrames?: number
}

export interface NormalizedAlignmentRequest {
	audioBytes: Uint8Array
	filename: string
	mimeType: string
	units?: string[]
	text?: string
	language?: string
}

export interface NormalizedAlignmentResult {
	model: string
	durationSec: number
	resolutionMs: number
	speechOnsetMs: number | null
	speechOffsetMs: number | null
	words: AlignmentWordTiming[]
	diagnostics: AlignmentDiagnostics
	decodeMs: number
	warnings: string[]
}

export interface NormalizedAudioDecisionRequest {
	audioBytes: Uint8Array
	filename: string
	mimeType: string
	queries: AudioDecisionQuery[]
}

export interface NormalizedAudioDecisionResult {
	model: string
	durationSec: number
	results: AudioDecisionAnswer[]
	decodeMs: number
	warnings: string[]
}

export interface NormalizedDiarizationRequest {
	audioBytes: Uint8Array
	filename: string
	mimeType: string
	prefix?: string
}

export interface NormalizedDiarizationResult {
	model: string
	durationSec: number
	speakers: string[]
	segments: DiarizationSegmentEntry[]
	decodeMs: number
	warnings: string[]
}

export interface NormalizedAudioChatRequest {
	messages: ChatCompletionMessage[]
	tools?: unknown[]
	temperature?: number
	topP?: number
	topK?: number
	maxTokens?: number
	enableThinking?: boolean
	stream: boolean
}

export interface NormalizedAudioChatResult {
	response: ChatCompletionResponse
	audioDurationSec: number
	decodeMs: number
	warnings: string[]
}

export interface NormalizedTurnDetectionRequest {
	audioBytes: Uint8Array
	filename: string
	mimeType: string
	prerollChunks?: number
	playing?: boolean
}

export interface NormalizedTurnDetectionResult {
	model: string
	durationSec: number
	chunkMs: number
	prerollChunks: number
	medianStepMs: number
	chunks: TurnDetectionChunk[]
	events: TurnDetectionEvent[]
	decodeMs: number
	warnings: string[]
}

export class WorkerHttpError extends Error {
	readonly httpStatus: number
	readonly code: string
	readonly extra?: Record<string, unknown>

	constructor(httpStatus: number, code: string, message: string, extra?: Record<string, unknown>) {
		super(message)
		this.name = 'WorkerHttpError'
		this.httpStatus = httpStatus
		this.code = code
		this.extra = extra
	}
}

export interface RuntimeDriver {
	readonly kind: DriverKind
	readonly inProcess?: boolean
	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec
	transcribe?(req: NormalizedSttRequest, ctx: DriverCallContext): Promise<NormalizedSttResult>
	synthesize?(req: NormalizedTtsRequest, ctx: DriverCallContext): Promise<NormalizedTtsResult>
	align?(
		req: NormalizedAlignmentRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedAlignmentResult>
	decide?(
		req: NormalizedAudioDecisionRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedAudioDecisionResult>
	diarize?(
		req: NormalizedDiarizationRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedDiarizationResult>
	chat?(req: NormalizedAudioChatRequest, ctx: DriverCallContext): Promise<NormalizedAudioChatResult>
	chatStream?(req: NormalizedAudioChatRequest, ctx: DriverCallContext): Promise<Response>
	detectTurns?(
		req: NormalizedTurnDetectionRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedTurnDetectionResult>
	unload?(ctx: DriverCallContext): Promise<void>
}

const AUTO_LANGUAGE_ALIASES = new Set(['', 'auto', 'multi', 'zh-en', 'en-zh', 'none'])

export function normalizeSttLanguage(
	language: string | undefined,
	stripRegion = false,
): string | undefined {
	if (!language) return undefined
	const cleaned = language.trim().toLowerCase()
	if (AUTO_LANGUAGE_ALIASES.has(cleaned)) {
		return undefined
	}
	if (stripRegion && cleaned.includes('-')) {
		return cleaned.split('-')[0] || undefined
	}
	return cleaned
}

export function evaluateSttWarnings(
	capabilities: SttCapabilities,
	req: { prompt?: string; wordTimestamps: boolean },
): string[] {
	const warnings: string[] = []
	if (req.prompt?.trim() && !capabilities.hotwords.supported) {
		warnings.push('prompt_ignored')
	}
	if (req.wordTimestamps && !capabilities.wordTimestamps) {
		warnings.push('word_timestamps_unsupported')
	}
	return warnings
}

export function hasSpeakableText(text: string): boolean {
	return /[\p{L}\p{N}]/u.test(text)
}

export function estimateTokenCount(text: string): number {
	const trimmed = text.trim()
	if (!trimmed) return 0
	// Conservative approximation: ~1 token per CJK char, ~1 token per 4 Latin chars.
	let tokens = 0
	let asciiRun = 0
	for (const ch of trimmed) {
		const code = ch.codePointAt(0) ?? 0
		if (code > 0x2e7f) {
			if (asciiRun > 0) {
				tokens += Math.ceil(asciiRun / 4)
				asciiRun = 0
			}
			tokens += 1
		} else if (/\s/.test(ch)) {
			if (asciiRun > 0) {
				tokens += Math.ceil(asciiRun / 4)
				asciiRun = 0
			}
		} else {
			asciiRun += 1
		}
	}
	if (asciiRun > 0) {
		tokens += Math.ceil(asciiRun / 4)
	}
	return tokens
}

function formatTimestamp(sec: number, separator: ',' | '.'): string {
	const safe = Math.max(0, sec)
	const hours = Math.floor(safe / 3600)
	const mins = Math.floor((safe % 3600) / 60)
	const secs = Math.floor(safe % 60)
	const ms = Math.round((safe - Math.floor(safe)) * 1000)
	return `${String(hours).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}${separator}${String(ms).padStart(3, '0')}`
}

export function formatSrt(result: NormalizedSttResult): string {
	const start = result.words[0]?.start ?? 0
	const end = result.words[result.words.length - 1]?.end ?? Math.max(0.5, result.durationSec)
	return `1\n${formatTimestamp(start, ',')} --> ${formatTimestamp(end, ',')}\n${result.text}\n`
}

export function formatVtt(result: NormalizedSttResult): string {
	const start = result.words[0]?.start ?? 0
	const end = result.words[result.words.length - 1]?.end ?? Math.max(0.5, result.durationSec)
	return `WEBVTT\n\n${formatTimestamp(start, '.')} --> ${formatTimestamp(end, '.')}\n${result.text}\n`
}

const RESERVED_ALIGNMENT_TOKENS = [
	'<timestamp>',
	'<|audio_start|>',
	'<|audio_pad|>',
	'<|audio_end|>',
] as const

export function parseAlignmentUnits(raw: string): string[] {
	let parsed: unknown
	try {
		parsed = JSON.parse(raw)
	} catch {
		throw new WorkerHttpError(400, 'invalid_units', 'units must be a valid JSON string array')
	}
	if (!Array.isArray(parsed) || parsed.length === 0) {
		throw new WorkerHttpError(400, 'invalid_units', 'units must be a non-empty JSON string array')
	}
	const units: string[] = []
	for (let i = 0; i < parsed.length; i += 1) {
		const item = parsed[i]
		if (typeof item !== 'string' || !item.trim()) {
			throw new WorkerHttpError(400, 'invalid_units', `units[${i}] must be a non-empty string`)
		}
		for (const token of RESERVED_ALIGNMENT_TOKENS) {
			if (item.includes(token)) {
				throw new WorkerHttpError(
					400,
					'invalid_units',
					`units[${i}] must not contain reserved token '${token}'`,
				)
			}
		}
		units.push(item)
	}
	return units
}

const VALID_DECISION_TASKS = new Set(['choice', 'noul', 'score'])

export function parseAudioDecisionQueries(raw: string): AudioDecisionQuery[] {
	let parsed: unknown
	try {
		parsed = JSON.parse(raw)
	} catch {
		throw new WorkerHttpError(400, 'invalid_queries', 'queries must be a valid JSON array')
	}
	if (!Array.isArray(parsed) || parsed.length === 0) {
		throw new WorkerHttpError(400, 'invalid_queries', 'queries must be a non-empty JSON array')
	}
	const out: AudioDecisionQuery[] = []
	for (let i = 0; i < parsed.length; i += 1) {
		const item = parsed[i]
		if (!item || typeof item !== 'object' || Array.isArray(item)) {
			throw new WorkerHttpError(400, 'invalid_queries', `queries[${i}] must be an object`)
		}
		const rec = item as Record<string, unknown>
		const task = typeof rec.task === 'string' ? rec.task.trim().toLowerCase() : ''
		if (!VALID_DECISION_TASKS.has(task)) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${i}].task must be choice, noul, or score`,
			)
		}
		const question = typeof rec.question === 'string' ? rec.question.trim() : ''
		if (!question) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${i}].question must be a non-empty string`,
			)
		}
		const id = typeof rec.id === 'string' && rec.id.trim() ? rec.id.trim() : `q${i + 1}`
		const query: AudioDecisionQuery = {
			id,
			task: task as AudioDecisionQuery['task'],
			question,
		}
		if (task === 'choice') {
			const criteria = rec.criteria
			if (
				!Array.isArray(criteria) ||
				criteria.length < 2 ||
				!criteria.every((c) => typeof c === 'string' && c.trim().length > 0)
			) {
				throw new WorkerHttpError(
					400,
					'invalid_queries',
					`queries[${i}].criteria must contain at least 2 non-empty strings`,
				)
			}
			query.criteria = criteria.map((c) => String(c).trim())
		} else if (task === 'score' && rec.scoreValues !== undefined) {
			const vals = rec.scoreValues
			if (
				!Array.isArray(vals) ||
				vals.length === 0 ||
				!vals.every((v) => typeof v === 'number' && Number.isFinite(v))
			) {
				throw new WorkerHttpError(
					400,
					'invalid_queries',
					`queries[${i}].scoreValues must be a non-empty numeric array`,
				)
			}
			query.scoreValues = vals
		}
		out.push(query)
	}
	return out
}

export function parseChatMessages(raw: unknown): ChatCompletionMessage[] {
	if (!Array.isArray(raw) || raw.length === 0) {
		throw new WorkerHttpError(400, 'invalid_messages', 'messages must be a non-empty array')
	}
	const out: ChatCompletionMessage[] = []
	for (let i = 0; i < raw.length; i += 1) {
		const item = raw[i]
		if (!item || typeof item !== 'object' || Array.isArray(item)) {
			throw new WorkerHttpError(400, 'invalid_messages', `messages[${i}] must be an object`)
		}
		const rec = item as Record<string, unknown>
		const role = typeof rec.role === 'string' ? rec.role.trim() : ''
		if (!role) {
			throw new WorkerHttpError(400, 'invalid_messages', `messages[${i}].role is required`)
		}
		const content = rec.content
		if (
			content !== null &&
			content !== undefined &&
			typeof content !== 'string' &&
			!Array.isArray(content)
		) {
			throw new WorkerHttpError(
				400,
				'invalid_messages',
				`messages[${i}].content must be a string, array, or null`,
			)
		}
		out.push(rec as unknown as ChatCompletionMessage)
	}
	return out
}
