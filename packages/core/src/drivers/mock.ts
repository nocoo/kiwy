import type { OpenAiWordTiming, SttCapabilities, TtsCapabilities } from '@kiwy/shared'
import { createSyntheticWav, parseWavBuffer } from '../audio/wav.ts'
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

		let durationSec = 1.0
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
		const durationMs = Math.min(8000, Math.max(300, req.input.trim().length * 55))
		const freqHz = req.voice === 'lizheng' ? 220 : 330
		const audioBytes = createSyntheticWav({
			durationMs,
			sampleRate,
			channels: 1,
			freqHz,
		})
		return {
			audioBytes,
			sampleRate,
			durationMs,
			decodeMs: 24.0,
			warnings: [],
		}
	}

	async unload(): Promise<void> {
		// In-process mock has no resident GPU memory.
	}
}
