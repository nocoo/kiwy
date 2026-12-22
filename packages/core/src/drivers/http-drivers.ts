import { existsSync } from 'node:fs'
import { join } from 'node:path'

import type {
	AlignmentCapabilities,
	AlignmentResponse,
	AudioDecisionResponse,
	ChatCompletionResponse,
	DiarizationResponse,
	OpenAiWordTiming,
	SttCapabilities,
	TurnDetectionResponse,
} from '@kiwy/shared'

import { parseWavBuffer } from '../audio/wav.ts'
import type {
	DriverCallContext,
	DriverLaunchContext,
	NormalizedAlignmentRequest,
	NormalizedAlignmentResult,
	NormalizedAudioChatRequest,
	NormalizedAudioChatResult,
	NormalizedAudioDecisionRequest,
	NormalizedAudioDecisionResult,
	NormalizedDiarizationRequest,
	NormalizedDiarizationResult,
	NormalizedSttRequest,
	NormalizedSttResult,
	NormalizedTtsRequest,
	NormalizedTtsResult,
	NormalizedTurnDetectionRequest,
	NormalizedTurnDetectionResult,
	RuntimeDriver,
	WorkerLaunchSpec,
} from './types.ts'
import { evaluateSttWarnings, normalizeSttLanguage, WorkerHttpError } from './types.ts'

export type FetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Response>

function buildStandardPythonLaunchSpec(
	workerFolder: string,
	ctx: DriverLaunchContext,
	extraArgs: string[] = [],
	extraEnv: Record<string, string> = {},
): WorkerLaunchSpec {
	const workerDir = join(ctx.repoRoot, 'workers', workerFolder)
	const workerScript = join(workerDir, 'worker.py')
	const venvDir = join(ctx.paths.runtimesDir, ctx.runtime.venvRelPath, '.venv')
	const venvPython = join(venvDir, 'bin', 'python')
	const workerArgs = [
		workerScript,
		'--host',
		ctx.runtime.host,
		'--port',
		String(ctx.runtime.port),
		'--weight-dir',
		ctx.weightAbsDir,
		'--model-id',
		ctx.primaryModel.upstreamModelRef,
		...extraArgs,
	]
	const command = existsSync(venvPython)
		? [venvPython, ...workerArgs]
		: ['uv', 'run', '--project', workerDir, 'python', ...workerArgs]
	return {
		command,
		cwd: workerDir,
		env: {
			UV_PROJECT_ENVIRONMENT: venvDir,
			HF_HOME: ctx.paths.weightsHfDir,
			HF_HUB_OFFLINE: '1',
			PYTHONUNBUFFERED: '1',
			...extraEnv,
		},
	}
}

async function callWorkerStt(
	fetchFn: FetchLike,
	req: NormalizedSttRequest,
	ctx: DriverCallContext,
	options: { stripLanguageRegion: boolean },
): Promise<NormalizedSttResult> {
	const caps = ctx.model.capabilities as SttCapabilities
	const warnings = evaluateSttWarnings(caps, {
		prompt: req.prompt,
		wordTimestamps: req.wordTimestamps,
	})
	const form = new FormData()
	const copied = new Uint8Array(req.audioBytes.byteLength)
	copied.set(req.audioBytes)
	form.append('file', new Blob([copied], { type: req.mimeType || 'audio/wav' }), req.filename)
	form.append('model', ctx.model.upstreamModelRef)
	form.append('weight_dir', ctx.weightAbsDir)
	form.append('response_format', 'verbose_json')

	const normalizedLang = normalizeSttLanguage(req.language, options.stripLanguageRegion)
	if (normalizedLang) {
		form.append('language', normalizedLang)
	}
	if (req.prompt?.trim() && caps.hotwords.supported) {
		form.append('prompt', req.prompt.trim())
	}
	if (req.wordTimestamps && caps.wordTimestamps) {
		form.append('timestamp_granularities[]', 'word')
	}

	const started = performance.now()
	const res = await fetchFn(`${ctx.baseUrl}/v1/audio/transcriptions`, {
		method: 'POST',
		body: form,
		signal: ctx.signal,
	})
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText)
		throw new Error(`Worker STT failed (${res.status}): ${detail}`)
	}

	const headerDecodeMs = Number(res.headers.get('X-Decode-Ms'))
	const decodeMs =
		Number.isFinite(headerDecodeMs) && headerDecodeMs > 0
			? headerDecodeMs
			: performance.now() - started
	const payload = (await res.json()) as {
		text?: string
		language?: string
		duration?: number
		words?: OpenAiWordTiming[]
	}

	return {
		text: String(payload.text ?? ''),
		language: String(payload.language ?? normalizedLang ?? 'auto'),
		durationSec: Number(payload.duration ?? 0),
		words: Array.isArray(payload.words) ? payload.words : [],
		decodeMs,
		warnings,
	}
}

async function callWorkerTts(
	fetchFn: FetchLike,
	req: NormalizedTtsRequest,
	ctx: DriverCallContext,
): Promise<NormalizedTtsResult> {
	const started = performance.now()
	const payload: Record<string, unknown> = {
		model: ctx.model.upstreamModelRef,
		weight_dir: ctx.weightAbsDir,
		input: req.input,
		voice: req.voice,
		reference_audio_path: req.referenceAudioAbsPath,
		reference_text: req.referenceText,
		speed: req.speed,
		instructions: req.instructions,
		seed: req.seed,
	}
	if (req.chunks && req.chunks.length > 0) {
		payload.chunks = req.chunks
	}
	if (req.maxTokens !== undefined) {
		payload.max_tokens = req.maxTokens
	}
	const res = await fetchFn(`${ctx.baseUrl}/v1/audio/speech`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(payload),
		signal: ctx.signal,
	})
	if (!res.ok) {
		await parseWorkerError(res, 'worker_tts_failed', 'Worker TTS')
	}

	const headerDecodeMs = Number(res.headers.get('X-Decode-Ms'))
	const decodeMs =
		Number.isFinite(headerDecodeMs) && headerDecodeMs > 0
			? headerDecodeMs
			: performance.now() - started
	const hitMaxHeader = res.headers.get('X-Hit-Max-Tokens')?.trim().toLowerCase()
	const hitMaxTokens = hitMaxHeader === 'true' ? true : hitMaxHeader === 'false' ? false : undefined
	const framesHeader = res.headers.get('X-Generated-Frames')
	const parsedFrames = framesHeader !== null ? Number(framesHeader) : Number.NaN
	const generatedFrames =
		Number.isInteger(parsedFrames) && parsedFrames >= 0 ? parsedFrames : undefined
	const warnings: string[] = []
	if (hitMaxTokens === true) {
		warnings.push('hit_max_tokens')
	}

	const audioBytes = new Uint8Array(await res.arrayBuffer())
	const wavInfo = parseWavBuffer(audioBytes)

	return {
		audioBytes,
		sampleRate: wavInfo.sampleRate,
		durationMs: wavInfo.durationMs,
		decodeMs,
		warnings,
		hitMaxTokens,
		generatedFrames,
	}
}

async function callWorkerUnload(fetchFn: FetchLike, ctx: DriverCallContext): Promise<void> {
	await fetchFn(`${ctx.baseUrl}/internal/unload`, {
		method: 'POST',
		signal: ctx.signal ?? AbortSignal.timeout(5000),
	}).catch(() => undefined)
}

async function parseWorkerError(
	res: Response,
	fallbackCode: string,
	label: string,
): Promise<never> {
	const rawText = await res.text().catch(() => res.statusText)
	let parsedErr: Record<string, unknown> | null = null
	try {
		const json = JSON.parse(rawText) as { error?: unknown }
		if (json.error && typeof json.error === 'object' && !Array.isArray(json.error)) {
			parsedErr = json.error as Record<string, unknown>
		}
	} catch {
		// Fall back to plain worker error text.
	}
	if (parsedErr && typeof parsedErr.code === 'string') {
		const { code, message, ...extra } = parsedErr
		throw new WorkerHttpError(
			res.status,
			code,
			typeof message === 'string' && message ? message : `${label} failed (${res.status})`,
			Object.keys(extra).length > 0 ? extra : undefined,
		)
	}
	throw new WorkerHttpError(res.status, fallbackCode, `${label} failed (${res.status}): ${rawText}`)
}

async function callWorkerAlignment(
	fetchFn: FetchLike,
	req: NormalizedAlignmentRequest,
	ctx: DriverCallContext,
): Promise<NormalizedAlignmentResult> {
	const caps = ctx.model.capabilities as AlignmentCapabilities
	const form = new FormData()
	const copied = new Uint8Array(req.audioBytes.byteLength)
	copied.set(req.audioBytes)
	form.append('file', new Blob([copied], { type: req.mimeType || 'audio/wav' }), req.filename)
	form.append('model', ctx.model.upstreamModelRef)
	form.append('weight_dir', ctx.weightAbsDir)
	if (req.units && req.units.length > 0) {
		form.append('units', JSON.stringify(req.units))
	} else if (req.text?.trim()) {
		form.append('text', req.text)
	}
	if (req.language?.trim()) {
		form.append('language', req.language.trim())
	}

	const started = performance.now()
	const res = await fetchFn(`${ctx.baseUrl}/v1/audio/alignments`, {
		method: 'POST',
		body: form,
		signal: ctx.signal,
	})
	if (!res.ok) {
		await parseWorkerError(res, 'worker_alignment_failed', 'Worker alignment')
	}

	const headerDecodeMs = Number(res.headers.get('X-Decode-Ms'))
	const decodeMs =
		Number.isFinite(headerDecodeMs) && headerDecodeMs > 0
			? headerDecodeMs
			: performance.now() - started
	const payload = (await res.json()) as Partial<AlignmentResponse>
	const words = Array.isArray(payload.words) ? payload.words : []
	const diagnostics = payload.diagnostics ?? {
		unitCount: words.length,
		zeroDurationCount: 0,
		clampedCount: 0,
		monotonicRepaired: false,
		healthScore: 1,
	}

	return {
		model: ctx.model.id,
		durationSec: Number(payload.duration ?? 0),
		resolutionMs: Number(payload.resolutionMs ?? caps.resolutionMs ?? 80),
		speechOnsetMs: typeof payload.speechOnsetMs === 'number' ? payload.speechOnsetMs : null,
		speechOffsetMs: typeof payload.speechOffsetMs === 'number' ? payload.speechOffsetMs : null,
		words,
		diagnostics,
		decodeMs,
		warnings: [],
	}
}

async function callWorkerDecision(
	fetchFn: FetchLike,
	req: NormalizedAudioDecisionRequest,
	ctx: DriverCallContext,
): Promise<NormalizedAudioDecisionResult> {
	const form = new FormData()
	const copied = new Uint8Array(req.audioBytes.byteLength)
	copied.set(req.audioBytes)
	form.append('file', new Blob([copied], { type: req.mimeType || 'audio/wav' }), req.filename)
	form.append('model', ctx.model.upstreamModelRef)
	form.append('weight_dir', ctx.weightAbsDir)
	form.append('queries', JSON.stringify(req.queries))

	const started = performance.now()
	const res = await fetchFn(`${ctx.baseUrl}/v1/audio/decisions`, {
		method: 'POST',
		body: form,
		signal: ctx.signal,
	})
	if (!res.ok) {
		await parseWorkerError(res, 'worker_decision_failed', 'Worker audio decision')
	}

	const headerDecodeMs = Number(res.headers.get('X-Decode-Ms'))
	const decodeMs =
		Number.isFinite(headerDecodeMs) && headerDecodeMs > 0
			? headerDecodeMs
			: performance.now() - started
	const payload = (await res.json()) as Partial<AudioDecisionResponse>

	return {
		model: ctx.model.id,
		durationSec: Number(payload.duration ?? 0),
		results: Array.isArray(payload.results) ? payload.results : [],
		decodeMs,
		warnings: [],
	}
}

async function callWorkerDiarization(
	fetchFn: FetchLike,
	req: NormalizedDiarizationRequest,
	ctx: DriverCallContext,
): Promise<NormalizedDiarizationResult> {
	const form = new FormData()
	const copied = new Uint8Array(req.audioBytes.byteLength)
	copied.set(req.audioBytes)
	form.append('file', new Blob([copied], { type: req.mimeType || 'audio/wav' }), req.filename)
	form.append('model', ctx.model.upstreamModelRef)
	form.append('weight_dir', ctx.weightAbsDir)
	if (req.prefix?.trim()) {
		form.append('prefix', req.prefix.trim())
	}

	const started = performance.now()
	const res = await fetchFn(`${ctx.baseUrl}/v1/audio/diarization`, {
		method: 'POST',
		body: form,
		signal: ctx.signal,
	})
	if (!res.ok) {
		await parseWorkerError(res, 'worker_diarization_failed', 'Worker diarization')
	}

	const headerDecodeMs = Number(res.headers.get('X-Decode-Ms'))
	const decodeMs =
		Number.isFinite(headerDecodeMs) && headerDecodeMs > 0
			? headerDecodeMs
			: performance.now() - started
	const payload = (await res.json()) as Partial<DiarizationResponse>

	return {
		model: ctx.model.id,
		durationSec: Number(payload.duration ?? 0),
		...(typeof payload.sampleRate === 'number' ? { sampleRate: payload.sampleRate } : {}),
		...(typeof payload.samples === 'number' ? { samples: payload.samples } : {}),
		speakers: Array.isArray(payload.speakers) ? payload.speakers : [],
		...(Array.isArray(payload.activity) ? { activity: payload.activity } : {}),
		...(Array.isArray(payload.assignments) ? { assignments: payload.assignments } : {}),
		segments: Array.isArray(payload.segments) ? payload.segments : [],
		decodeMs,
		warnings: [],
	}
}

function buildAudioChatPayload(
	req: NormalizedAudioChatRequest,
	ctx: DriverCallContext,
	stream: boolean,
): Record<string, unknown> {
	const body: Record<string, unknown> = {
		model: ctx.model.id,
		weight_dir: ctx.weightAbsDir,
		messages: req.messages,
		stream,
	}
	if (req.tools && req.tools.length > 0) body.tools = req.tools
	if (typeof req.temperature === 'number') body.temperature = req.temperature
	if (typeof req.topP === 'number') body.top_p = req.topP
	if (typeof req.topK === 'number') body.top_k = req.topK
	if (typeof req.maxTokens === 'number') body.max_tokens = req.maxTokens
	if (typeof req.enableThinking === 'boolean') {
		body.chat_template_kwargs = { enable_thinking: req.enableThinking }
	}
	return body
}

async function callWorkerAudioChat(
	fetchFn: FetchLike,
	req: NormalizedAudioChatRequest,
	ctx: DriverCallContext,
): Promise<NormalizedAudioChatResult> {
	const started = performance.now()
	const res = await fetchFn(`${ctx.baseUrl}/v1/chat/completions`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(buildAudioChatPayload(req, ctx, false)),
		signal: ctx.signal,
	})
	if (!res.ok) {
		await parseWorkerError(res, 'worker_audio_chat_failed', 'Worker audio chat')
	}

	const headerDecodeMs = Number(res.headers.get('X-Decode-Ms'))
	const decodeMs =
		Number.isFinite(headerDecodeMs) && headerDecodeMs > 0
			? headerDecodeMs
			: performance.now() - started
	const payload = (await res.json()) as ChatCompletionResponse
	payload.model = ctx.model.id
	const audioDurationSec = Number(payload.kiwy?.audioDurationSec ?? 0)

	return {
		response: payload,
		audioDurationSec,
		decodeMs,
		warnings: [],
	}
}

async function callWorkerAudioChatStream(
	fetchFn: FetchLike,
	req: NormalizedAudioChatRequest,
	ctx: DriverCallContext,
): Promise<Response> {
	const res = await fetchFn(`${ctx.baseUrl}/v1/chat/completions`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(buildAudioChatPayload(req, ctx, true)),
		signal: ctx.signal,
	})
	if (!res.ok) {
		await parseWorkerError(res, 'worker_audio_chat_failed', 'Worker audio chat stream')
	}
	return res
}

async function callWorkerTurnDetection(
	fetchFn: FetchLike,
	req: NormalizedTurnDetectionRequest,
	ctx: DriverCallContext,
): Promise<NormalizedTurnDetectionResult> {
	const form = new FormData()
	const copied = new Uint8Array(req.audioBytes.byteLength)
	copied.set(req.audioBytes)
	form.append('file', new Blob([copied], { type: req.mimeType || 'audio/wav' }), req.filename)
	form.append('model', ctx.model.id)
	form.append('weight_dir', ctx.weightAbsDir)
	if (typeof req.prerollChunks === 'number') {
		form.append('preroll_chunks', String(req.prerollChunks))
	}
	if (typeof req.playing === 'boolean') {
		form.append('playing', req.playing ? 'true' : 'false')
	}

	const started = performance.now()
	const res = await fetchFn(`${ctx.baseUrl}/v1/audio/turn-detection`, {
		method: 'POST',
		body: form,
		signal: ctx.signal,
	})
	if (!res.ok) {
		await parseWorkerError(res, 'worker_turn_detection_failed', 'Worker turn detection')
	}

	const headerDecodeMs = Number(res.headers.get('X-Decode-Ms'))
	const decodeMs =
		Number.isFinite(headerDecodeMs) && headerDecodeMs > 0
			? headerDecodeMs
			: performance.now() - started
	const payload = (await res.json()) as Partial<TurnDetectionResponse>

	return {
		model: ctx.model.id,
		durationSec: Number(payload.duration ?? 0),
		chunkMs: Number(payload.chunkMs ?? 320),
		prerollChunks: Number(payload.prerollChunks ?? req.prerollChunks ?? 4),
		medianStepMs: Number(payload.medianStepMs ?? 0),
		chunks: Array.isArray(payload.chunks) ? payload.chunks : [],
		events: Array.isArray(payload.events) ? payload.events : [],
		decodeMs,
		warnings: [],
	}
}

export class MlxWhisperDriver implements RuntimeDriver {
	readonly kind = 'mlx-whisper' as const
	private readonly fetchFn: FetchLike

	constructor(fetchFn: FetchLike = fetch) {
		this.fetchFn = fetchFn
	}

	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec {
		return buildStandardPythonLaunchSpec('mlx-whisper', ctx)
	}

	transcribe(req: NormalizedSttRequest, ctx: DriverCallContext): Promise<NormalizedSttResult> {
		return callWorkerStt(this.fetchFn, req, ctx, { stripLanguageRegion: true })
	}

	unload(ctx: DriverCallContext): Promise<void> {
		return callWorkerUnload(this.fetchFn, ctx)
	}
}

export class MlxAudioSttDriver implements RuntimeDriver {
	readonly kind = 'mlx-audio-stt' as const
	private readonly fetchFn: FetchLike

	constructor(fetchFn: FetchLike = fetch) {
		this.fetchFn = fetchFn
	}

	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec {
		const family =
			typeof ctx.runtime.config.sttFamily === 'string'
				? ctx.runtime.config.sttFamily
				: ctx.primaryModel.family.toLowerCase()
		return buildStandardPythonLaunchSpec('mlx-audio-stt', ctx, ['--family', family])
	}

	transcribe(req: NormalizedSttRequest, ctx: DriverCallContext): Promise<NormalizedSttResult> {
		return callWorkerStt(this.fetchFn, req, ctx, { stripLanguageRegion: true })
	}

	unload(ctx: DriverCallContext): Promise<void> {
		return callWorkerUnload(this.fetchFn, ctx)
	}
}

export class FishDramaDriver implements RuntimeDriver {
	readonly kind = 'fish-drama' as const
	private readonly fetchFn: FetchLike

	constructor(fetchFn: FetchLike = fetch) {
		this.fetchFn = fetchFn
	}

	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec {
		return buildStandardPythonLaunchSpec('fish-drama', ctx, [], {
			HF_HUB_OFFLINE: '1',
		})
	}

	synthesize(req: NormalizedTtsRequest, ctx: DriverCallContext): Promise<NormalizedTtsResult> {
		return callWorkerTts(this.fetchFn, req, ctx)
	}

	unload(ctx: DriverCallContext): Promise<void> {
		return callWorkerUnload(this.fetchFn, ctx)
	}
}

export class MlxAudioTtsDriver implements RuntimeDriver {
	readonly kind = 'mlx-audio-tts' as const
	private readonly fetchFn: FetchLike

	constructor(fetchFn: FetchLike = fetch) {
		this.fetchFn = fetchFn
	}

	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec {
		return buildStandardPythonLaunchSpec('mlx-audio-tts', ctx)
	}

	synthesize(req: NormalizedTtsRequest, ctx: DriverCallContext): Promise<NormalizedTtsResult> {
		return callWorkerTts(this.fetchFn, req, ctx)
	}

	unload(ctx: DriverCallContext): Promise<void> {
		return callWorkerUnload(this.fetchFn, ctx)
	}
}

export class MlxAudioAlignerDriver implements RuntimeDriver {
	readonly kind = 'mlx-audio-aligner' as const
	private readonly fetchFn: FetchLike

	constructor(fetchFn: FetchLike = fetch) {
		this.fetchFn = fetchFn
	}

	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec {
		return buildStandardPythonLaunchSpec('mlx-audio-aligner', ctx)
	}

	align(
		req: NormalizedAlignmentRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedAlignmentResult> {
		return callWorkerAlignment(this.fetchFn, req, ctx)
	}

	unload(ctx: DriverCallContext): Promise<void> {
		return callWorkerUnload(this.fetchFn, ctx)
	}
}

export class MlxAudioJevDriver implements RuntimeDriver {
	readonly kind = 'mlx-audio-jev' as const
	private readonly fetchFn: FetchLike

	constructor(fetchFn: FetchLike = fetch) {
		this.fetchFn = fetchFn
	}

	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec {
		return buildStandardPythonLaunchSpec('mlx-audio-jev', ctx)
	}

	decide(
		req: NormalizedAudioDecisionRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedAudioDecisionResult> {
		return callWorkerDecision(this.fetchFn, req, ctx)
	}

	unload(ctx: DriverCallContext): Promise<void> {
		return callWorkerUnload(this.fetchFn, ctx)
	}
}

export class MlxAudioDiarizerDriver implements RuntimeDriver {
	readonly kind = 'mlx-audio-diarizer' as const
	private readonly fetchFn: FetchLike

	constructor(fetchFn: FetchLike = fetch) {
		this.fetchFn = fetchFn
	}

	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec {
		const preset =
			typeof ctx.runtime.config.preset === 'string' ? ctx.runtime.config.preset : 'very_low'
		return buildStandardPythonLaunchSpec('mlx-audio-diarizer', ctx, ['--preset', preset])
	}

	diarize(
		req: NormalizedDiarizationRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedDiarizationResult> {
		return callWorkerDiarization(this.fetchFn, req, ctx)
	}

	unload(ctx: DriverCallContext): Promise<void> {
		return callWorkerUnload(this.fetchFn, ctx)
	}
}

export class MlxFishThinkerDriver implements RuntimeDriver {
	readonly kind = 'mlx-fish-thinker' as const
	private readonly fetchFn: FetchLike

	constructor(fetchFn: FetchLike = fetch) {
		this.fetchFn = fetchFn
	}

	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec {
		return buildStandardPythonLaunchSpec('mlx-fish-thinker', ctx, [], {
			HF_HUB_OFFLINE: '1',
		})
	}

	chat(
		req: NormalizedAudioChatRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedAudioChatResult> {
		return callWorkerAudioChat(this.fetchFn, req, ctx)
	}

	chatStream(req: NormalizedAudioChatRequest, ctx: DriverCallContext): Promise<Response> {
		return callWorkerAudioChatStream(this.fetchFn, req, ctx)
	}

	unload(ctx: DriverCallContext): Promise<void> {
		return callWorkerUnload(this.fetchFn, ctx)
	}
}

export class MlxFishAtdDriver implements RuntimeDriver {
	readonly kind = 'mlx-fish-atd' as const
	private readonly fetchFn: FetchLike

	constructor(fetchFn: FetchLike = fetch) {
		this.fetchFn = fetchFn
	}

	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec {
		return buildStandardPythonLaunchSpec('mlx-fish-atd', ctx, [], {
			HF_HUB_OFFLINE: '1',
		})
	}

	detectTurns(
		req: NormalizedTurnDetectionRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedTurnDetectionResult> {
		return callWorkerTurnDetection(this.fetchFn, req, ctx)
	}

	unload(ctx: DriverCallContext): Promise<void> {
		return callWorkerUnload(this.fetchFn, ctx)
	}
}
