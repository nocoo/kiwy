import { describe, expect, test } from 'bun:test'

import {
	formatAliasLabel,
	formatCallCount,
	formatDriverLabel,
	formatJobStatusLabel,
	formatRequestOutcome,
	formatResidencyLabel,
	formatRuntimeStatusLabel,
	formatShortRevision,
	formatTaskLabel,
	formatWarningLabel,
	formatWeightStatusLabel,
	memoryTone,
	requestOutcomeTone,
	swapUsageTone,
} from '../../src/viewmodels/badge-format.state.ts'

describe('badge-format ViewModel', () => {
	test('normalizes labels to consistent casing', () => {
		expect(formatTaskLabel('stt')).toBe('STT')
		expect(formatTaskLabel('job_tts')).toBe('TTS')
		expect(formatTaskLabel('alignment')).toBe('Alignment')
		expect(formatTaskLabel('diarization')).toBe('Diarization')
		expect(formatTaskLabel('audio_decision')).toBe('Audio Decision')
		expect(formatTaskLabel('audio_chat')).toBe('Audio Chat')
		expect(formatTaskLabel('turn_detection')).toBe('Turn Detection')
		expect(formatRuntimeStatusLabel('ready')).toBe('Ready')
		expect(formatWeightStatusLabel('corrupted')).toBe('Corrupted')
		expect(formatJobStatusLabel('postprocessing')).toBe('Post-processing')
		expect(formatResidencyLabel('ondemand')).toBe('On Demand')
		expect(formatDriverLabel('fish-drama')).toBe('Fish Drama')
		expect(formatDriverLabel('mlx-audio-aligner')).toBe('MLX-Audio Aligner')
		expect(formatDriverLabel('mlx-audio-jev')).toBe('MLX-Audio Jev')
		expect(formatDriverLabel('mlx-audio-diarizer')).toBe('MLX-Audio Diarizer')
		expect(formatDriverLabel('mlx-fish-thinker')).toBe('MLX Fish Thinker')
		expect(formatDriverLabel('mlx-fish-atd')).toBe('MLX Fish ATD')
		expect(formatAliasLabel(' stt/default ')).toBe('stt/default')
	})

	test('humanizes warnings, outcomes, revisions, and counts', () => {
		expect(formatWarningLabel('prompt_ignored')).toBe('Prompt Ignored')
		expect(formatWarningLabel('word_timestamps_unsupported')).toBe('No Word Timestamps')
		expect(formatWarningLabel('text_ignored')).toBe('Text Ignored')
		expect(formatWarningLabel('custom_thing')).toBe('Custom Thing')
		expect(formatRequestOutcome('ok', 200)).toBe('200 OK')
		expect(formatRequestOutcome('error', 500)).toBe('500 Error')
		expect(formatRequestOutcome('cancelled', 499)).toBe('499 Cancelled')
		expect(formatShortRevision('fedc7cc92bab5a18')).toBe('fedc7cc9')
		expect(formatShortRevision('local')).toBe('local')
		expect(formatCallCount(1)).toBe('1 call')
		expect(formatCallCount(1200)).toBe('1,200 calls')
	})

	test('maps memory pressure, request outcome, and swap to traffic-light tones', () => {
		expect(memoryTone(40)).toBe('default')
		expect(memoryTone(80)).toBe('warning')
		expect(memoryTone(95)).toBe('danger')
		expect(requestOutcomeTone('ok')).toBe('success')
		expect(requestOutcomeTone('cancelled')).toBe('warning')
		expect(requestOutcomeTone('error')).toBe('danger')
		expect(swapUsageTone(0)).toBe('success')
		expect(swapUsageTone(4 * 1024 ** 3)).toBe('warning')
		expect(swapUsageTone(40 * 1024 ** 3)).toBe('danger')
	})
})
