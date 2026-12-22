import type {
	AlignmentDiagnostics,
	AlignmentWordTiming,
	AudioDecisionAnswer,
	AudioDecisionQuery,
	ChatCompletionMessage,
	ChatCompletionResponse,
	DiarizationActivityTuple,
	DiarizationAssignmentTuple,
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
	sampleRate?: number
	samples?: number
	speakers: string[]
	activity?: DiarizationActivityTuple[]
	assignments?: DiarizationAssignmentTuple[]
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
const MIN_DECISION_CRITERIA = 2
const MAX_DECISION_CRITERIA = 10

function isPlainRecord(value: unknown): value is Record<string, unknown> {
	return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

function parseOrderedStringCriteria(raw: unknown, index: number, task: string): string[] {
	if (
		!Array.isArray(raw) ||
		raw.length < MIN_DECISION_CRITERIA ||
		raw.length > MAX_DECISION_CRITERIA
	) {
		throw new WorkerHttpError(
			400,
			'invalid_queries',
			`queries[${index}].criteria must contain ${MIN_DECISION_CRITERIA}-${MAX_DECISION_CRITERIA} ordered non-empty strings for ${task} task`,
		)
	}
	const trimmed: string[] = []
	const seen = new Set<string>()
	for (const item of raw) {
		if (typeof item !== 'string' || !item.trim()) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${index}].criteria must contain ${MIN_DECISION_CRITERIA}-${MAX_DECISION_CRITERIA} distinct non-empty strings for ${task} task`,
			)
		}
		const val = item.trim()
		if (seen.has(val)) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${index}].criteria entries must be distinct for ${task} task`,
			)
		}
		seen.add(val)
		trimmed.push(val)
	}
	return trimmed
}

function parseChoiceCriteria(
	raw: unknown,
	index: number,
): string[] | Record<string, string | null> {
	if (Array.isArray(raw)) {
		return parseOrderedStringCriteria(raw, index, 'choice')
	}
	if (!isPlainRecord(raw)) {
		throw new WorkerHttpError(
			400,
			'invalid_queries',
			`queries[${index}].criteria must be ${MIN_DECISION_CRITERIA}-${MAX_DECISION_CRITERIA} distinct non-empty strings or an option map`,
		)
	}
	const entries = Object.entries(raw)
	if (entries.length < MIN_DECISION_CRITERIA || entries.length > MAX_DECISION_CRITERIA) {
		throw new WorkerHttpError(
			400,
			'invalid_queries',
			`queries[${index}].criteria must contain ${MIN_DECISION_CRITERIA}-${MAX_DECISION_CRITERIA} option keys`,
		)
	}
	const out: Record<string, string | null> = {}
	for (const [rawKey, rawVal] of entries) {
		const key = rawKey.trim()
		if (!key || Object.hasOwn(out, key)) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${index}].criteria must map distinct non-empty option keys to descriptions or null`,
			)
		}
		if (rawVal !== null && (typeof rawVal !== 'string' || !rawVal.trim())) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${index}].criteria[${JSON.stringify(key)}] must be a non-empty string or null`,
			)
		}
		Object.defineProperty(out, key, {
			value: rawVal === null ? null : rawVal.trim(),
			enumerable: true,
			configurable: true,
			writable: true,
		})
	}
	return out
}

function parseNoulCriteria(raw: unknown, index: number): [number, number] | Record<string, string> {
	if (Array.isArray(raw)) {
		if (raw.length === 2 && raw[0] === 0 && raw[1] === 1) {
			return [0, 1]
		}
		throw new WorkerHttpError(
			400,
			'invalid_queries',
			`queries[${index}].criteria for noul task must be [0, 1] or a true/false description object`,
		)
	}
	if (isPlainRecord(raw)) {
		const keys = Object.keys(raw)
		if (
			keys.length === 2 &&
			Object.hasOwn(raw, 'true') &&
			Object.hasOwn(raw, 'false') &&
			typeof raw.true === 'string' &&
			raw.true.trim().length > 0 &&
			typeof raw.false === 'string' &&
			raw.false.trim().length > 0
		) {
			return { true: raw.true.trim(), false: raw.false.trim() }
		}
	}
	throw new WorkerHttpError(
		400,
		'invalid_queries',
		`queries[${index}].criteria for noul task must be [0, 1] or a true/false description object`,
	)
}

function parseScoreValues(raw: unknown, expectedLength: number, index: number): number[] {
	if (!Array.isArray(raw) || raw.length !== expectedLength) {
		throw new WorkerHttpError(
			400,
			'invalid_queries',
			`queries[${index}].scoreValues must contain one number per score criteria level (${expectedLength})`,
		)
	}
	const out: number[] = []
	for (let k = 0; k < raw.length; k += 1) {
		const v = raw[k]
		if (typeof v !== 'number' || !Number.isFinite(v)) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${index}].scoreValues must contain finite numbers`,
			)
		}
		const prev = out[k - 1]
		if (prev !== undefined && !(prev < v)) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${index}].scoreValues must be strictly increasing`,
			)
		}
		out.push(v)
	}
	return out
}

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
		if (!isPlainRecord(item)) {
			throw new WorkerHttpError(400, 'invalid_queries', `queries[${i}] must be an object`)
		}
		const task = typeof item.task === 'string' ? item.task.trim().toLowerCase() : ''
		if (!VALID_DECISION_TASKS.has(task)) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${i}].task must be choice, noul, or score`,
			)
		}
		const question = typeof item.question === 'string' ? item.question.trim() : ''
		if (!question) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${i}].question must be a non-empty string`,
			)
		}
		if (task !== 'score' && item.scoreValues !== undefined) {
			throw new WorkerHttpError(
				400,
				'invalid_queries',
				`queries[${i}].scoreValues is only supported for score task`,
			)
		}
		const id = typeof item.id === 'string' && item.id.trim() ? item.id.trim() : `q${i + 1}`
		const query: AudioDecisionQuery = {
			id,
			task: task as AudioDecisionQuery['task'],
			question,
		}
		if (task === 'choice') {
			query.criteria = parseChoiceCriteria(item.criteria, i)
		} else if (task === 'noul') {
			if (item.criteria !== undefined) {
				query.criteria = parseNoulCriteria(item.criteria, i)
			}
		} else {
			const criteria = parseOrderedStringCriteria(item.criteria, i, 'score')
			query.criteria = criteria
			if (item.scoreValues !== undefined) {
				query.scoreValues = parseScoreValues(item.scoreValues, criteria.length, i)
			}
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
