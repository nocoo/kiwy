import { createHash } from 'node:crypto'
import { existsSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs'

import type { PublicVoiceProfile } from '@kiwy/shared'
import { isValidLogicalId } from '@kiwy/shared'

import { parseWavBuffer } from '../audio/wav.ts'
import type { KiwyDatabase, VoiceProfileRow } from '../db/database.ts'
import { toPublicVoiceProfile } from '../db/database.ts'
import type { KiwyHomePaths } from '../home.ts'
import { resolveInside } from '../home.ts'

export interface CreateVoiceInput {
	id: string
	displayName: string
	language?: string
	gender?: PublicVoiceProfile['gender']
	audioBytes: Uint8Array
	referenceText: string
	transcriptVerified?: boolean
	consentNote?: string
	compatibleFamilies?: string[]
}

export interface UpdateVoicePatch {
	displayName?: string
	language?: string
	gender?: PublicVoiceProfile['gender']
	referenceText?: string
	transcriptVerified?: boolean
	consentNote?: string
	compatibleFamilies?: string[]
}

export class VoiceManager {
	private readonly paths: KiwyHomePaths
	private readonly db: KiwyDatabase

	constructor(paths: KiwyHomePaths, db: KiwyDatabase) {
		this.paths = paths
		this.db = db
	}

	createVoice(input: CreateVoiceInput): PublicVoiceProfile {
		if (!isValidLogicalId(input.id) || input.id.includes('/')) {
			throw new Error(`Invalid voice profile ID: ${input.id}`)
		}
		const wavInfo = parseWavBuffer(input.audioBytes)
		const audioSha256 = createHash('sha256').update(input.audioBytes).digest('hex')
		const relPath = `${input.id}.wav`
		const absPath = resolveInside(this.paths.voicesDir, relPath)
		writeFileSync(absPath, input.audioBytes)

		const now = new Date().toISOString()
		const existing = this.db.getVoiceProfile(input.id)
		const row: VoiceProfileRow = {
			id: input.id,
			displayName: input.displayName.trim() || input.id,
			language: input.language?.trim() || 'zh',
			gender: input.gender ?? 'unknown',
			audioRelPath: relPath,
			audioSha256,
			sampleRate: wavInfo.sampleRate,
			channels: wavInfo.channels,
			durationMs: wavInfo.durationMs,
			sizeBytes: input.audioBytes.byteLength,
			referenceText: input.referenceText,
			transcriptVerified: input.transcriptVerified ?? false,
			consentNote: input.consentNote ?? '',
			compatibleFamilies: input.compatibleFamilies ?? ['Fish Drama'],
			createdAt: existing?.createdAt ?? now,
			updatedAt: now,
		}
		this.db.upsertVoiceProfile(row)
		return toPublicVoiceProfile(row)
	}

	listVoices(): PublicVoiceProfile[] {
		return this.db.listVoiceProfiles().map(toPublicVoiceProfile)
	}

	getVoice(id: string): PublicVoiceProfile | null {
		const row = this.db.getVoiceProfile(id)
		return row ? toPublicVoiceProfile(row) : null
	}

	updateVoice(id: string, patch: UpdateVoicePatch): PublicVoiceProfile {
		const existing = this.db.getVoiceProfile(id)
		if (!existing) {
			throw new Error(`Voice profile not found: ${id}`)
		}
		const updated: VoiceProfileRow = {
			...existing,
			displayName:
				patch.displayName !== undefined ? patch.displayName.trim() : existing.displayName,
			language: patch.language !== undefined ? patch.language.trim() : existing.language,
			gender: patch.gender !== undefined ? patch.gender : existing.gender,
			referenceText:
				patch.referenceText !== undefined ? patch.referenceText : existing.referenceText,
			transcriptVerified:
				patch.transcriptVerified !== undefined
					? patch.transcriptVerified
					: existing.transcriptVerified,
			consentNote: patch.consentNote !== undefined ? patch.consentNote : existing.consentNote,
			compatibleFamilies:
				patch.compatibleFamilies !== undefined
					? patch.compatibleFamilies
					: existing.compatibleFamilies,
			updatedAt: new Date().toISOString(),
		}
		this.db.upsertVoiceProfile(updated)
		return toPublicVoiceProfile(updated)
	}

	getVerifiedAudio(id: string): {
		profile: VoiceProfileRow
		audioBytes: Uint8Array
		absPath: string
	} {
		const profile = this.db.getVoiceProfile(id)
		if (!profile) {
			throw new Error(`Voice profile not found: ${id}`)
		}
		const absPath = resolveInside(this.paths.voicesDir, profile.audioRelPath)
		if (!existsSync(absPath)) {
			throw new Error(`Voice audio file missing for profile: ${id}`)
		}
		const audioBytes = new Uint8Array(readFileSync(absPath))
		const actualSha = createHash('sha256').update(audioBytes).digest('hex')
		if (actualSha !== profile.audioSha256) {
			throw new Error(`Voice audio integrity check failed (SHA-256 mismatch) for profile: ${id}`)
		}
		return { profile, audioBytes, absPath }
	}

	deleteVoice(id: string): boolean {
		const existing = this.db.getVoiceProfile(id)
		if (!existing) return false
		const absPath = resolveInside(this.paths.voicesDir, existing.audioRelPath)
		const removed = this.db.deleteVoiceProfileRow(id)
		if (existsSync(absPath)) {
			unlinkSync(absPath)
		}
		return removed
	}
}
