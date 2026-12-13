import type { DriverKind, OpenAiWordTiming, SttCapabilities } from '@kiwy/shared'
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
	voice?: string
	referenceAudioAbsPath?: string
	referenceText?: string
	speed: number
	instructions?: string
	seed?: number
	sampleRate?: number | null
}

export interface NormalizedTtsResult {
	audioBytes: Uint8Array
	sampleRate: number
	durationMs: number
	decodeMs: number
	warnings: string[]
}

export interface RuntimeDriver {
	readonly kind: DriverKind
	readonly inProcess?: boolean
	buildLaunchSpec(ctx: DriverLaunchContext): WorkerLaunchSpec
	transcribe?(req: NormalizedSttRequest, ctx: DriverCallContext): Promise<NormalizedSttResult>
	synthesize?(req: NormalizedTtsRequest, ctx: DriverCallContext): Promise<NormalizedTtsResult>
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
