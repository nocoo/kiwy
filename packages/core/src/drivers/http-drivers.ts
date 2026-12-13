import { existsSync } from 'node:fs'
import { join } from 'node:path'
import type { OpenAiWordTiming, SttCapabilities } from '@kiwy/shared'
import { parseWavBuffer } from '../audio/wav.ts'
import type {
	DriverCallContext,
	DriverLaunchContext,
	NormalizedSttRequest,
	NormalizedSttResult,
	NormalizedTtsRequest,
	NormalizedTtsResult,
	RuntimeDriver,
	WorkerLaunchSpec,
} from './types.ts'
import { evaluateSttWarnings, normalizeSttLanguage } from './types.ts'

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
	const res = await fetchFn(`${ctx.baseUrl}/v1/audio/speech`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({
			model: ctx.model.upstreamModelRef,
			weight_dir: ctx.weightAbsDir,
			input: req.input,
			voice: req.voice,
			reference_audio_path: req.referenceAudioAbsPath,
			reference_text: req.referenceText,
			speed: req.speed,
			instructions: req.instructions,
			seed: req.seed,
		}),
		signal: ctx.signal,
	})
	if (!res.ok) {
		const detail = await res.text().catch(() => res.statusText)
		throw new Error(`Worker TTS failed (${res.status}): ${detail}`)
	}

	const headerDecodeMs = Number(res.headers.get('X-Decode-Ms'))
	const decodeMs =
		Number.isFinite(headerDecodeMs) && headerDecodeMs > 0
			? headerDecodeMs
			: performance.now() - started
	const audioBytes = new Uint8Array(await res.arrayBuffer())
	const wavInfo = parseWavBuffer(audioBytes)

	return {
		audioBytes,
		sampleRate: wavInfo.sampleRate,
		durationMs: wavInfo.durationMs,
		decodeMs,
		warnings: [],
	}
}

async function callWorkerUnload(fetchFn: FetchLike, ctx: DriverCallContext): Promise<void> {
	await fetchFn(`${ctx.baseUrl}/internal/unload`, {
		method: 'POST',
		signal: ctx.signal,
	}).catch(() => undefined)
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
