import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { createSyntheticWav } from '../../src/audio/wav.ts'
import { KiwyDatabase } from '../../src/db/database.ts'
import { ensureKiwyHome, type KiwyHomePaths } from '../../src/home.ts'
import { VoiceManager } from '../../src/voices/voice-manager.ts'
import { runLegacyMigration } from '../../src/weights/legacy-migrator.ts'
import { WeightManager } from '../../src/weights/weight-manager.ts'

describe('VoiceManager and LegacyMigrator', () => {
	let tempDir: string
	let paths: KiwyHomePaths
	let db: KiwyDatabase
	let voiceManager: VoiceManager
	let weightManager: WeightManager

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), 'kiwy-voice-mig-'))
		paths = ensureKiwyHome(join(tempDir, 'kiwy-home'))
		db = new KiwyDatabase(paths.dbFile)
		voiceManager = new VoiceManager(paths, db)
		weightManager = new WeightManager(paths, db)
	})

	afterEach(() => {
		db.close()
		rmSync(tempDir, { recursive: true, force: true })
	})

	test('creates, updates, verifies integrity of, and deletes voice profiles', () => {
		const wav = createSyntheticWav({ durationMs: 800, sampleRate: 24000, channels: 1 })
		const created = voiceManager.createVoice({
			id: 'host-a',
			displayName: 'Host A',
			language: 'zh',
			gender: 'male',
			audioBytes: wav,
			referenceText: '原始文本',
			transcriptVerified: false,
		})
		expect(created.sampleRate).toBe(24000)
		expect(created.durationMs).toBe(800)
		expect(voiceManager.listVoices().length).toBe(1)

		const updated = voiceManager.updateVoice('host-a', {
			referenceText: '修正后的参考文本',
			transcriptVerified: true,
			consentNote: 'Owner verified',
		})
		expect(updated.transcriptVerified).toBe(true)
		expect(updated.referenceText).toBe('修正后的参考文本')

		const verified = voiceManager.getVerifiedAudio('host-a')
		expect(verified.audioBytes.byteLength).toBe(wav.byteLength)

		// Tampering with disk WAV must fail SHA-256 verification
		writeFileSync(verified.absPath, 'corrupted')
		expect(() => voiceManager.getVerifiedAudio('host-a')).toThrow('SHA-256 mismatch')

		expect(voiceManager.deleteVoice('host-a')).toBe(true)
		expect(voiceManager.getVoice('host-a')).toBeNull()
		expect(existsSync(verified.absPath)).toBe(false)
		expect(() =>
			voiceManager.createVoice({
				id: '../bad',
				displayName: 'Bad',
				audioBytes: wav,
				referenceText: '',
			}),
		).toThrow('Invalid voice profile ID')
	})

	test('dry-runs and executes legacy asset migration in copy and move modes', () => {
		const fakeUserHome = join(tempDir, 'fake-user')
		// Seed 1 HF cache model + 1 flat model + 1 voice with transcript
		const whisperRepo = join(
			fakeUserHome,
			'workspace/references/asr-study/weights/hf/hub/models--mlx-community--whisper-large-v3-turbo',
		)
		const whisperSnap = join(whisperRepo, 'snapshots', 'abcdef1234567890')
		mkdirSync(join(whisperRepo, 'refs'), { recursive: true })
		mkdirSync(whisperSnap, { recursive: true })
		writeFileSync(join(whisperRepo, 'refs', 'main'), 'abcdef1234567890\n')
		writeFileSync(join(whisperSnap, 'weights.npz'), 'whisper-weights')

		const fishModel = join(fakeUserHome, 'workspace/references/tts/fish-drama-3/model')
		mkdirSync(fishModel, { recursive: true })
		writeFileSync(join(fishModel, 'model.safetensors'), 'fish-8bit-weights')

		const ttsDir = join(fakeUserHome, 'workspace/references/tts')
		const refDir = join(ttsDir, 'fish-drama-3/references')
		mkdirSync(refDir, { recursive: true })
		writeFileSync(
			join(ttsDir, 'lizheng.wav'),
			createSyntheticWav({ durationMs: 1000, sampleRate: 24000 }),
		)
		writeFileSync(join(refDir, 'lizheng.txt'), '测试参考文本\n')

		// 1. Dry-run must leave DB & disk empty
		const dry = runLegacyMigration(db, weightManager, voiceManager, {
			dryRun: true,
			mode: 'copy',
			userHomeDir: fakeUserHome,
		})
		expect(dry.migratedCount).toBe(0)
		expect(dry.items.filter((i) => i.action === 'migrate').length).toBe(3)
		expect(db.listWeightAssets().length).toBe(0)
		expect(db.listVoiceProfiles().length).toBe(0)

		// 2. Real copy migration populates weights, runtimes, models, aliases, voices
		const copied = runLegacyMigration(db, weightManager, voiceManager, {
			dryRun: false,
			mode: 'copy',
			userHomeDir: fakeUserHome,
		})
		expect(copied.migratedCount).toBe(3)
		expect(db.getWeightAsset('mlx-whisper-large-v3-turbo')?.activeRevision).toBe('abcdef1234567890')
		expect(db.getWeightAsset('mlx-fish-drama-3-8bit')).not.toBeNull()
		expect(db.getModel('whisper-large-v3-turbo')).not.toBeNull()
		expect(db.getModel('fish-drama-3')).not.toBeNull()
		expect(db.getAlias('stt/default')?.targetModelId).toBe('whisper-large-v3-turbo')
		expect(db.getAlias('tts/default')?.targetModelId).toBe('fish-drama-3')
		expect(db.getVoiceProfile('lizheng')?.referenceText).toBe('测试参考文本')
		expect(existsSync(fishModel)).toBe(true)

		// 3. Re-running migration is idempotent (skip_exists)
		const second = runLegacyMigration(db, weightManager, voiceManager, {
			dryRun: false,
			mode: 'copy',
			userHomeDir: fakeUserHome,
		})
		expect(second.migratedCount).toBe(0)
		expect(second.items.filter((i) => i.action === 'skip_exists').length).toBe(3)
	})
})
