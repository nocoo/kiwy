import type {
	AlignmentCapabilities,
	AlignmentWordTiming,
	AudioChatCapabilities,
	AudioDecisionAnswer,
	AudioDecisionCapabilities,
	ChatCompletionResponse,
	DiarizationSegmentEntry,
	OpenAiWordTiming,
	SttCapabilities,
	TtsCapabilities,
	TurnDetectionChunk,
	TurnDetectionEvent,
} from '@kiwy/shared'

import { createSyntheticWav, parseWavBuffer } from '../audio/wav.ts'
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

export class MockRuntimeDriver implements RuntimeDriver {
	readonly kind = 'mock' as const
	readonly inProcess = true

	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec {
		return {
			command: ['mock-worker', ctx.runtime.id],
			cwd: ctx.paths.root,
			env: {},
		}
	}

	async transcribe(
		req: NormalizedSttRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedSttResult> {
		const caps = ctx.model.capabilities as SttCapabilities
		const warnings = evaluateSttWarnings(caps, {
			prompt: req.prompt,
			wordTimestamps: req.wordTimestamps,
		})

		let durationSec: number
		try {
			const info = parseWavBuffer(req.audioBytes)
			durationSec = Math.max(0.05, info.durationMs / 1000)
		} catch {
			durationSec = Math.max(0.1, Number((req.audioBytes.byteLength / 32000).toFixed(2)))
		}

		const lang = normalizeSttLanguage(req.language, true) ?? 'zh'
		const baseTokens =
			lang === 'en'
				? ['Kiwy', 'local', 'speech', 'gateway', 'ready']
				: ['Kiwy', '本地', '语音', '网关', '运行正常']
		if (req.prompt?.trim() && caps.hotwords.supported) {
			baseTokens.push(req.prompt.trim().split(/\s+/)[0] ?? '')
		}
		const cleanTokens = baseTokens.filter(Boolean)
		const text = lang === 'en' ? cleanTokens.join(' ') : cleanTokens.join('')

		const words: OpenAiWordTiming[] = []
		if (req.wordTimestamps && caps.wordTimestamps && cleanTokens.length > 0) {
			const step = durationSec / cleanTokens.length
			for (let i = 0; i < cleanTokens.length; i += 1) {
				const token = cleanTokens[i]
				if (!token) continue
				words.push({
					word: token,
					start: Number((i * step).toFixed(3)),
					end: Number(((i + 1) * step).toFixed(3)),
				})
			}
		}

		return {
			text,
			language: lang,
			durationSec: Number(durationSec.toFixed(3)),
			words,
			decodeMs: 18.5,
			warnings,
		}
	}

	async synthesize(
		req: NormalizedTtsRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedTtsResult> {
		const caps = ctx.model.capabilities as TtsCapabilities
		const sampleRate = caps.nativeSampleRate || 44100
		const textSource = req.chunks && req.chunks.length > 0 ? req.chunks.join(' ') : req.input
		const durationMs = Math.min(8000, Math.max(300, textSource.trim().length * 55))
		const freqHz = req.voice === 'lizheng' ? 220 : 330
		const audioBytes = createSyntheticWav({
			durationMs,
			sampleRate,
			channels: 1,
			freqHz,
		})
		const generatedFrames = Math.max(1, Math.round((durationMs * sampleRate) / 1000 / 2048))
		const hitMaxTokens = req.maxTokens !== undefined && generatedFrames >= req.maxTokens
		const warnings = hitMaxTokens ? ['hit_max_tokens'] : []
		return {
			audioBytes,
			sampleRate,
			durationMs,
			decodeMs: 24.0,
			warnings,
			hitMaxTokens,
			generatedFrames,
		}
	}

	async align(
		req: NormalizedAlignmentRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedAlignmentResult> {
		const caps = ctx.model.capabilities as AlignmentCapabilities
		const resolutionMs = caps.resolutionMs || 80
		const maxDurationSec = caps.maxDurationSec || 300

		let durationSec: number
		try {
			const info = parseWavBuffer(req.audioBytes)
			durationSec = Math.max(0.08, info.durationMs / 1000)
		} catch {
			durationSec = Math.max(0.08, Number((req.audioBytes.byteLength / 32000).toFixed(3)))
		}

		if (durationSec > maxDurationSec) {
			throw new WorkerHttpError(
				400,
				'audio_too_long',
				`Audio duration (${durationSec.toFixed(2)}s) exceeds maximum allowed ${maxDurationSec}s; split audio into chunks <= ${maxDurationSec}s.`,
				{ maxDurationSec, durationSec: Number(durationSec.toFixed(3)) },
			)
		}

		const units = req.units ? [...req.units] : tokenizeMockText(req.text ?? '')
		if (units.length === 0) {
			throw new WorkerHttpError(
				400,
				'empty_alignment_units',
				'Text produced zero alignable units after tokenization.',
			)
		}

		const totalMs = Math.round(durationSec * 1000)
		const words: AlignmentWordTiming[] = []
		let zeroDurationCount = 0
		for (let i = 0; i < units.length; i += 1) {
			const unit = units[i]
			if (!unit) continue
			const rawStart = (i * totalMs) / units.length
			const rawEnd = ((i + 1) * totalMs) / units.length
			const startMs = Math.floor(rawStart / resolutionMs) * resolutionMs
			const endMs = Math.max(startMs, Math.round(rawEnd / resolutionMs) * resolutionMs)
			if (endMs <= startMs) {
				zeroDurationCount += 1
			}
			words.push({ unit, startMs, endMs })
		}

		const validWords = words.filter((w) => w.endMs > w.startMs)
		const speechOnsetMs = validWords[0]?.startMs ?? null
		const speechOffsetMs = validWords[validWords.length - 1]?.endMs ?? null
		const healthScore = Number(
			Math.max(0, 1 - zeroDurationCount / Math.max(1, 2 * words.length)).toFixed(4),
		)

		return {
			model: ctx.model.id,
			durationSec: Number(durationSec.toFixed(3)),
			resolutionMs,
			speechOnsetMs,
			speechOffsetMs,
			words,
			diagnostics: {
				unitCount: words.length,
				zeroDurationCount,
				clampedCount: 0,
				monotonicRepaired: false,
				healthScore,
			},
			decodeMs: 14.2,
			warnings: [],
		}
	}

	async decide(
		req: NormalizedAudioDecisionRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedAudioDecisionResult> {
		const caps = ctx.model.capabilities as AudioDecisionCapabilities
		const maxDurationSec = caps.maxDurationSec || 30
		let durationSec: number
		try {
			const info = parseWavBuffer(req.audioBytes)
			durationSec = Math.max(0.1, info.durationMs / 1000)
		} catch {
			durationSec = Math.max(0.1, Number((req.audioBytes.byteLength / 32000).toFixed(3)))
		}
		if (durationSec > maxDurationSec) {
			throw new WorkerHttpError(
				400,
				'audio_too_long',
				`Audio duration (${durationSec.toFixed(2)}s) exceeds maximum allowed ${maxDurationSec}s.`,
				{ maxDurationSec, durationSec: Number(durationSec.toFixed(3)) },
			)
		}

		const results: AudioDecisionAnswer[] = req.queries.map((q, idx) => {
			const id = q.id || `q${idx + 1}`
			if (q.task === 'choice') {
				const keys = Array.isArray(q.criteria)
					? q.criteria.map(String)
					: q.criteria && typeof q.criteria === 'object'
						? Object.keys(q.criteria)
						: ['Option A', 'Option B']
				const chosen = keys[0] ?? 'Option A'
				const probs: Record<string, number> = {}
				const restProb = keys.length > 1 ? Number((0.08 / (keys.length - 1)).toFixed(4)) : 0
				for (const opt of keys) {
					probs[opt] = opt === chosen ? 0.92 : restProb
				}
				return { id, task: 'choice', choice: chosen, probabilities: probs }
			}
			if (q.task === 'noul') {
				return { id, task: 'noul', noul: 0.06 }
			}
			const levelCount = Array.isArray(q.criteria) ? q.criteria.length : 5
			const scoreVals = q.scoreValues ?? Array.from({ length: levelCount }, (_, k) => k)
			const mid = scoreVals[Math.floor(scoreVals.length / 2)] ?? 0
			return { id, task: 'score', score: mid }
		})

		return {
			model: ctx.model.id,
			durationSec: Number(durationSec.toFixed(3)),
			results,
			decodeMs: 28.4,
			warnings: [],
		}
	}

	async diarize(
		req: NormalizedDiarizationRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedDiarizationResult> {
		let durationMs: number
		try {
			durationMs = Math.max(200, parseWavBuffer(req.audioBytes).durationMs)
		} catch {
			durationMs = Math.max(200, Math.round((req.audioBytes.byteLength / 32000) * 1000))
		}
		const prefix = req.prefix?.trim() || 'speaker'
		const half = Math.max(100, Math.floor(durationMs / 2))
		const totalSamples = Math.max(3200, Math.round((durationMs / 1000) * 16000))
		const halfSamples = Math.max(1600, Math.floor(totalSamples / 2))
		const segments: DiarizationSegmentEntry[] = [
			{
				startMs: 0,
				endMs: half,
				loSample: 0,
				hiSample: halfSamples,
				run: 'e0:s0',
				localSpeaker: 0,
				speaker: `${prefix}-1`,
				voice: `${prefix}-1`,
				overlap: false,
			},
			{
				startMs: half,
				endMs: durationMs,
				loSample: halfSamples,
				hiSample: totalSamples,
				run: 'e0:s1',
				localSpeaker: 1,
				speaker: `${prefix}-2`,
				voice: `${prefix}-2`,
				overlap: false,
			},
		]
		return {
			model: ctx.model.id,
			durationSec: Number((durationMs / 1000).toFixed(3)),
			sampleRate: 16000,
			samples: totalSamples,
			speakers: [`${prefix}-1`, `${prefix}-2`],
			activity: [
				[0, halfSamples, 'e0:s0'],
				[halfSamples, totalSamples, 'e0:s1'],
			],
			assignments: [
				['e0:s0', `${prefix}-1`],
				['e0:s1', `${prefix}-2`],
			],
			segments,
			decodeMs: 16.5,
			warnings: [],
		}
	}

	async chat(
		req: NormalizedAudioChatRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedAudioChatResult> {
		const caps = ctx.model.capabilities as AudioChatCapabilities
		const maxDur = caps.maxAudioDurationSec || 180
		const audioDurationSec = measureMockChatAudioDurationSec(req.messages)
		if (audioDurationSec > maxDur) {
			throw new WorkerHttpError(
				400,
				'audio_too_long',
				`Total audio duration (${audioDurationSec.toFixed(2)}s) exceeds maximum allowed ${maxDur}s.`,
				{ maxDurationSec: maxDur, durationSec: Number(audioDurationSec.toFixed(3)) },
			)
		}
		const content = buildMockAudioChatReply(req)
		const response: ChatCompletionResponse = {
			id: 'chatcmpl-mock-thinker',
			object: 'chat.completion',
			created: Math.floor(Date.now() / 1000),
			model: ctx.model.id,
			choices: [
				{
					index: 0,
					message: {
						role: 'assistant',
						content,
					},
					finish_reason: 'stop',
				},
			],
			usage: {
				prompt_tokens: 24,
				completion_tokens: 12,
				total_tokens: 36,
			},
			kiwy: {
				audioDurationSec: Number(audioDurationSec.toFixed(3)),
				ttftMs: 12.0,
				decodeMs: 26.5,
			},
		}
		return {
			response,
			audioDurationSec: Number(audioDurationSec.toFixed(3)),
			decodeMs: 26.5,
			warnings: [],
		}
	}

	async chatStream(req: NormalizedAudioChatRequest, ctx: DriverCallContext): Promise<Response> {
		const result = await this.chat(req, ctx)
		const content = result.response.choices[0]?.message.content ?? ''
		const created = result.response.created
		const chunks = [
			`data: ${JSON.stringify({ id: result.response.id, object: 'chat.completion.chunk', created, model: ctx.model.id, choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }] })}\n\n`,
			`data: ${JSON.stringify({ id: result.response.id, object: 'chat.completion.chunk', created, model: ctx.model.id, choices: [{ index: 0, delta: { content }, finish_reason: null }] })}\n\n`,
			`data: ${JSON.stringify({ id: result.response.id, object: 'chat.completion.chunk', created, model: ctx.model.id, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] })}\n\n`,
			'data: [DONE]\n\n',
		]
		return new Response(chunks.join(''), {
			status: 200,
			headers: { 'Content-Type': 'text/event-stream; charset=utf-8' },
		})
	}

	async detectTurns(
		req: NormalizedTurnDetectionRequest,
		ctx: DriverCallContext,
	): Promise<NormalizedTurnDetectionResult> {
		let durationMs: number
		try {
			durationMs = Math.max(320, parseWavBuffer(req.audioBytes).durationMs)
		} catch {
			durationMs = Math.max(320, Math.round((req.audioBytes.byteLength / 32000) * 1000))
		}
		const nChunks = Math.max(1, Math.floor(durationMs / 320))
		const chunks: TurnDetectionChunk[] = []
		const events: TurnDetectionEvent[] = []
		for (let i = 0; i < nChunks; i += 1) {
			const endMs = (i + 1) * 320
			const isStart = i === 0
			const isEnd = i === nChunks - 1 && nChunks > 1
			const tok = isStart ? 'taken' : isEnd ? 'turn_end' : 'speak'
			const evs: TurnDetectionEvent[] = isStart
				? [{ type: 'turn_start', start_ms: 0, how: 'taken' }]
				: isEnd
					? [{ type: 'turn_end', trigger: 'model' }]
					: []
			chunks.push({
				chunk: i,
				endMs,
				raw: tok,
				token: tok,
				rule: null,
				pEot: isEnd ? 0.94 : 0.02,
				pSpeak: isEnd ? 0.03 : 0.96,
				stepMs: 12.5,
				events: evs,
			})
			for (const ev of evs) {
				events.push({ chunk: i, endMs, ...ev })
			}
		}
		return {
			model: ctx.model.id,
			durationSec: Number((durationMs / 1000).toFixed(3)),
			chunkMs: 320,
			prerollChunks: req.prerollChunks ?? 4,
			medianStepMs: 12.5,
			chunks,
			events,
			decodeMs: Number((nChunks * 12.5).toFixed(2)),
			warnings: [],
		}
	}

	async unload(): Promise<void> {
		// In-process mock has no resident GPU memory.
	}
}

function measureMockChatAudioDurationSec(messages: NormalizedAudioChatRequest['messages']): number {
	let totalSec = 0
	for (const msg of messages) {
		if (!Array.isArray(msg.content)) continue
		for (const part of msg.content) {
			if (part.type !== 'input_audio') continue
			const raw = part.input_audio.data.includes(',')
				? (part.input_audio.data.split(',')[1] ?? '')
				: part.input_audio.data
			const bytes = new Uint8Array(Buffer.from(raw, 'base64'))
			try {
				totalSec += Math.max(0.05, parseWavBuffer(bytes).durationMs / 1000)
			} catch {
				totalSec += Math.max(0.05, bytes.byteLength / 32000)
			}
		}
	}
	return totalSec
}

function buildMockAudioChatReply(req: NormalizedAudioChatRequest): string {
	const textReply =
		req.tools && req.tools.length > 0
			? 'Kiwy Thinker mock response with tool context ready.'
			: 'Kiwy Thinker mock audio reasoning ready.'
	if (req.enableThinking) {
		return `<think>\nAnalyzing audio clip and user prompt.\n</think>\n${textReply}`
	}
	return textReply
}

function tokenizeMockText(text: string): string[] {
	const units: string[] = []
	let latin = ''
	const flushLatin = () => {
		if (latin) {
			units.push(latin)
			latin = ''
		}
	}
	for (const ch of text.trim()) {
		const code = ch.codePointAt(0) ?? 0
		const isCjk =
			(code >= 0x4e00 && code <= 0x9fff) ||
			(code >= 0x3400 && code <= 0x4dbf) ||
			(code >= 0x3040 && code <= 0x30ff) ||
			(code >= 0xac00 && code <= 0xd7af)
		if (isCjk) {
			flushLatin()
			units.push(ch)
		} else if (/[\p{L}\p{N}']/u.test(ch)) {
			latin += ch
		} else {
			flushLatin()
		}
	}
	flushLatin()
	return units
}
