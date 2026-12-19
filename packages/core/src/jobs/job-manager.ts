import { createHash, randomUUID } from 'node:crypto'
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import type { PublicJobRecord } from '@kiwy/shared'

import { concatPcm16Wavs, parseWavBuffer } from '../audio/wav.ts'
import type { JobRow, KiwyDatabase } from '../db/database.ts'
import { toPublicJobRecord } from '../db/database.ts'
import type { KiwyHomePaths } from '../home.ts'
import { resolveInside } from '../home.ts'

export interface SubmitLongformTtsInput {
	modelId: string
	voiceId?: string | null
	verifySttModelId?: string | null
	preset?: 'raw' | 'podcast-target-v2'
	text: string
	maxChunkChars?: number
	speed?: number
	instructions?: string
	seed?: number
}

export interface JobSegmentPlan {
	index: number
	text: string
	fileName: string
}

export interface JobPlanFile {
	jobId: string
	modelId: string
	voiceId: string | null
	preset: 'raw' | 'podcast-target-v2'
	speed: number
	instructions?: string
	seed?: number
	segments: JobSegmentPlan[]
}

export interface JobExecutionHooks {
	synthesizeSegment: (params: {
		modelId: string
		voiceId: string | null
		text: string
		speed: number
		instructions?: string
		seed?: number
	}) => Promise<{
		audioBytes: Uint8Array
		sampleRate: number
		durationMs: number
		decodeMs: number
	}>
	verifyAudioWithStt?: (params: {
		sttModelId: string
		audioBytes: Uint8Array
	}) => Promise<{ text: string; decodeMs: number }>
}

export function splitLongformText(text: string, maxChunkChars = 120): string[] {
	const normalized = text.replace(/\r\n/g, '\n').trim()
	if (!normalized) return []
	const budget = Math.max(20, maxChunkChars)

	const rawUnits = normalized
		.split(/(?<=[。！？.!?\n])\s*/u)
		.map((s) => s.trim())
		.filter(Boolean)

	const chunks: string[] = []
	let current = ''

	const flush = () => {
		if (current.trim()) {
			chunks.push(current.trim())
			current = ''
		}
	}

	for (const unit of rawUnits) {
		if (unit.length > budget) {
			flush()
			for (let i = 0; i < unit.length; i += budget) {
				chunks.push(unit.slice(i, i + budget).trim())
			}
			continue
		}
		if (!current) {
			current = unit
		} else if (current.length + 1 + unit.length <= budget) {
			current = `${current} ${unit}`
		} else {
			flush()
			current = unit
		}
	}
	flush()
	return chunks
}

export class JobManager {
	private readonly paths: KiwyHomePaths
	private readonly db: KiwyDatabase
	private readonly hooks: JobExecutionHooks
	private readonly cancelledIds = new Set<string>()
	private readonly runningPromises = new Map<string, Promise<void>>()
	private readonly listeners = new Map<string, Set<(record: PublicJobRecord) => void>>()

	constructor(paths: KiwyHomePaths, db: KiwyDatabase, hooks: JobExecutionHooks) {
		this.paths = paths
		this.db = db
		this.hooks = hooks
	}

	submitLongformTts(input: SubmitLongformTtsInput): PublicJobRecord {
		const segments = splitLongformText(input.text, input.maxChunkChars ?? 120)
		if (segments.length === 0) {
			throw new Error('Job text cannot be empty')
		}

		const jobId = `job-${randomUUID().slice(0, 12)}`
		const now = new Date().toISOString()
		const workDir = resolveInside(this.paths.jobsDir, jobId)
		mkdirSync(workDir, { recursive: true })

		const plan: JobPlanFile = {
			jobId,
			modelId: input.modelId,
			voiceId: input.voiceId ?? null,
			preset: input.preset ?? 'podcast-target-v2',
			speed: input.speed ?? 1.0,
			instructions: input.instructions,
			seed: input.seed,
			segments: segments.map((segText, idx) => ({
				index: idx,
				text: segText,
				fileName: `seg-${String(idx + 1).padStart(3, '0')}.wav`,
			})),
		}
		writeFileSync(join(workDir, 'plan.json'), JSON.stringify(plan, null, 2))
		writeFileSync(join(workDir, 'source.txt'), input.text)

		const row: JobRow = {
			id: jobId,
			kind: 'tts_longform',
			status: 'queued',
			modelId: input.modelId,
			voiceId: input.voiceId ?? null,
			verifySttModelId: input.verifySttModelId ?? null,
			preset: plan.preset,
			sourceSha256: createHash('sha256').update(input.text).digest('hex'),
			totalSegments: plan.segments.length,
			completedSegments: 0,
			outputDurationMs: null,
			workRelDir: jobId,
			summary: {},
			errorMessage: null,
			createdAt: now,
			startedAt: null,
			finishedAt: null,
			updatedAt: now,
		}
		this.db.upsertJob(row)
		const pub = this.toPublic(row)
		this.emit(pub)
		this.scheduleExecution(jobId)
		return pub
	}

	listJobs(limit = 50): PublicJobRecord[] {
		return this.db.listJobs(limit).map((row) => this.toPublic(row))
	}

	getJob(jobId: string): PublicJobRecord | null {
		const row = this.db.getJob(jobId)
		return row ? this.toPublic(row) : null
	}

	getArtifactBytes(jobId: string, fileName: string): { bytes: Uint8Array; contentType: string } {
		const row = this.db.getJob(jobId)
		if (!row) {
			throw new Error(`Job not found: ${jobId}`)
		}
		if (fileName.includes('/') || fileName.includes('\\') || fileName.includes('..')) {
			throw new Error(`Invalid artifact name: ${fileName}`)
		}
		const workDir = resolveInside(this.paths.jobsDir, row.workRelDir)
		const filePath = resolveInside(workDir, fileName)
		if (!existsSync(filePath)) {
			throw new Error(`Artifact not found: ${fileName}`)
		}
		const contentType = fileName.endsWith('.wav')
			? 'audio/wav'
			: fileName.endsWith('.json')
				? 'application/json'
				: 'text/plain; charset=utf-8'
		return { bytes: new Uint8Array(readFileSync(filePath)), contentType }
	}

	cancelJob(jobId: string): PublicJobRecord {
		const row = this.db.getJob(jobId)
		if (!row) {
			throw new Error(`Job not found: ${jobId}`)
		}
		this.cancelledIds.add(jobId)
		if (row.status !== 'completed' && row.status !== 'failed') {
			const now = new Date().toISOString()
			const updated: JobRow = {
				...row,
				status: 'cancelled',
				finishedAt: now,
				updatedAt: now,
			}
			this.db.upsertJob(updated)
			const pub = this.toPublic(updated)
			this.emit(pub)
			return pub
		}
		return this.toPublic(row)
	}

	resumeJob(jobId: string): PublicJobRecord {
		const row = this.db.getJob(jobId)
		if (!row) {
			throw new Error(`Job not found: ${jobId}`)
		}
		this.cancelledIds.delete(jobId)
		const now = new Date().toISOString()
		const updated: JobRow = {
			...row,
			status: 'queued',
			errorMessage: null,
			finishedAt: null,
			updatedAt: now,
		}
		this.db.upsertJob(updated)
		const pub = this.toPublic(updated)
		this.emit(pub)
		this.scheduleExecution(jobId)
		return pub
	}

	subscribe(jobId: string, listener: (record: PublicJobRecord) => void): () => void {
		let set = this.listeners.get(jobId)
		if (!set) {
			set = new Set()
			this.listeners.set(jobId, set)
		}
		set.add(listener)
		return () => {
			set?.delete(listener)
		}
	}

	async waitForJob(jobId: string): Promise<PublicJobRecord | null> {
		const running = this.runningPromises.get(jobId)
		if (running) {
			await running
		}
		return this.getJob(jobId)
	}

	private scheduleExecution(jobId: string): void {
		if (this.runningPromises.has(jobId)) return
		const promise = this.runJob(jobId).finally(() => {
			this.runningPromises.delete(jobId)
		})
		this.runningPromises.set(jobId, promise)
	}

	private async runJob(jobId: string): Promise<void> {
		const initial = this.db.getJob(jobId)
		if (!initial) return
		const workDir = resolveInside(this.paths.jobsDir, initial.workRelDir)
		const planPath = join(workDir, 'plan.json')
		if (!existsSync(planPath)) {
			this.failJob(initial, 'Missing plan.json checkpoint')
			return
		}
		const plan = JSON.parse(readFileSync(planPath, 'utf8')) as JobPlanFile

		const now = new Date().toISOString()
		let current: JobRow = {
			...initial,
			status: 'running',
			startedAt: initial.startedAt ?? now,
			updatedAt: now,
		}
		this.db.upsertJob(current)
		this.emit(this.toPublic(current))

		try {
			const segmentBuffers: Uint8Array[] = []
			let completed = 0
			let totalDecodeMs = 0

			for (const seg of plan.segments) {
				if (this.cancelledIds.has(jobId)) {
					return
				}
				const segPath = join(workDir, seg.fileName)
				let wavBytes: Uint8Array
				if (existsSync(segPath)) {
					wavBytes = new Uint8Array(readFileSync(segPath))
				} else {
					const synth = await this.hooks.synthesizeSegment({
						modelId: plan.modelId,
						voiceId: plan.voiceId,
						text: seg.text,
						speed: plan.speed,
						instructions: plan.instructions,
						seed: plan.seed !== undefined ? plan.seed + seg.index : undefined,
					})
					wavBytes = synth.audioBytes
					totalDecodeMs += synth.decodeMs
					writeFileSync(segPath, wavBytes)
				}
				segmentBuffers.push(wavBytes)
				completed += 1
				current = {
					...current,
					completedSegments: completed,
					updatedAt: new Date().toISOString(),
				}
				this.db.upsertJob(current)
				this.emit(this.toPublic(current))
			}

			if (this.cancelledIds.has(jobId)) return

			current = {
				...current,
				status: 'postprocessing',
				updatedAt: new Date().toISOString(),
			}
			this.db.upsertJob(current)
			this.emit(this.toPublic(current))

			const masterWav = concatPcm16Wavs(
				segmentBuffers,
				plan.preset === 'podcast-target-v2' ? 180 : 0,
			)
			const masterInfo = parseWavBuffer(masterWav)
			writeFileSync(join(workDir, 'master.wav'), masterWav)

			const summary: Record<string, unknown> = {
				sampleRate: masterInfo.sampleRate,
				channels: masterInfo.channels,
				totalDecodeMs: Math.round(totalDecodeMs),
				preset: plan.preset,
			}

			const verifyModelId = current.verifySttModelId
			if (verifyModelId && this.hooks.verifyAudioWithStt) {
				current = {
					...current,
					status: 'verifying',
					updatedAt: new Date().toISOString(),
				}
				this.db.upsertJob(current)
				this.emit(this.toPublic(current))

				const sttResult = await this.hooks.verifyAudioWithStt({
					sttModelId: verifyModelId,
					audioBytes: masterWav,
				})
				const verifyReport = {
					sttModelId: verifyModelId,
					transcript: sttResult.text,
					decodeMs: sttResult.decodeMs,
					passed: sttResult.text.trim().length > 0,
				}
				writeFileSync(join(workDir, 'verify.json'), JSON.stringify(verifyReport, null, 2))
				summary.verification = verifyReport
			}

			const doneAt = new Date().toISOString()
			current = {
				...current,
				status: 'completed',
				outputDurationMs: masterInfo.durationMs,
				summary,
				finishedAt: doneAt,
				updatedAt: doneAt,
			}
			this.db.upsertJob(current)
			this.emit(this.toPublic(current))
		} catch (error) {
			this.failJob(current, error instanceof Error ? error.message : String(error))
		}
	}

	private failJob(row: JobRow, message: string): void {
		const now = new Date().toISOString()
		const failed: JobRow = {
			...row,
			status: 'failed',
			errorMessage: message,
			finishedAt: now,
			updatedAt: now,
		}
		this.db.upsertJob(failed)
		this.emit(this.toPublic(failed))
	}

	private toPublic(row: JobRow): PublicJobRecord {
		const workDir = resolveInside(this.paths.jobsDir, row.workRelDir)
		const artifacts = existsSync(workDir) ? readdirSync(workDir).sort() : []
		return toPublicJobRecord(row, artifacts)
	}

	private emit(record: PublicJobRecord): void {
		const set = this.listeners.get(record.id)
		if (!set) return
		for (const listener of set) {
			listener(record)
		}
	}
}
