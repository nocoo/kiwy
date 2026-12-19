import { describe, expect, test } from 'bun:test'

import {
	concatPcm16Wavs,
	createSyntheticWav,
	parseWavBuffer,
	transcodePcm16,
} from '../../src/audio/wav.ts'

describe('WAV RIFF parser and generator', () => {
	test('parses standard PCM16 WAV and WAV with extra JUNK chunk before data', () => {
		const standard = createSyntheticWav({ durationMs: 500, sampleRate: 16000, channels: 1 })
		const parsedStd = parseWavBuffer(standard)
		expect(parsedStd.sampleRate).toBe(16000)
		expect(parsedStd.channels).toBe(1)
		expect(parsedStd.bitsPerSample).toBe(16)
		expect(parsedStd.durationMs).toBe(500)
		expect(parsedStd.dataOffset).toBe(44)

		const withExtra = createSyntheticWav({
			durationMs: 250,
			sampleRate: 44100,
			channels: 2,
			includeExtraChunk: true,
		})
		const parsedExtra = parseWavBuffer(withExtra)
		expect(parsedExtra.sampleRate).toBe(44100)
		expect(parsedExtra.channels).toBe(2)
		expect(parsedExtra.durationMs).toBe(250)
		expect(parsedExtra.dataOffset).toBe(56)

		// Streaming WAV placeholder data chunk size (0x7fffff9b / 0xffffffff)
		const streamingWav = new Uint8Array(standard)
		new DataView(streamingWav.buffer).setUint32(40, 0x7fffff9b, true)
		const parsedStream = parseWavBuffer(streamingWav)
		expect(parsedStream.durationMs).toBe(500)
		expect(parsedStream.dataSize).toBe(standard.byteLength - 44)
	})

	test('concatenates multiple PCM16 WAV clips with silence gap', () => {
		const a = createSyntheticWav({ durationMs: 200, sampleRate: 24000, channels: 1 })
		const b = createSyntheticWav({ durationMs: 300, sampleRate: 24000, channels: 1 })
		const merged = concatPcm16Wavs([a, b], 100)
		const info = parseWavBuffer(merged)
		expect(info.sampleRate).toBe(24000)
		expect(info.channels).toBe(1)
		expect(info.durationMs).toBe(600)

		const mismatch = createSyntheticWav({ durationMs: 100, sampleRate: 16000, channels: 1 })
		expect(() => concatPcm16Wavs([a, mismatch])).toThrow('identical PCM16')
		expect(() => concatPcm16Wavs([])).toThrow('empty WAV list')
	})

	test('rejects malformed or truncated WAV buffers', () => {
		expect(() => parseWavBuffer(new Uint8Array(4))).toThrow('shorter than 12')
		expect(() => parseWavBuffer(new Uint8Array(20))).toThrow('expected RIFF/WAVE')

		const valid = createSyntheticWav({ durationMs: 50, sampleRate: 16000 })
		// Truncate in the middle of the data chunk
		expect(() => parseWavBuffer(valid.subarray(0, 50))).toThrow('exceeds buffer length')

		// Missing data chunk (only header + fmt)
		expect(() => parseWavBuffer(valid.subarray(0, 36))).toThrow('missing data chunk')

		// Missing fmt chunk
		const noFmt = new Uint8Array(20)
		noFmt.set(valid.subarray(0, 12), 0)
		noFmt.set(Buffer.from('data'), 12)
		expect(() => parseWavBuffer(noFmt)).toThrow('missing fmt chunk')
	})

	test('transcodes PCM16 WAV to raw PCM and resampled mono WAV', () => {
		const stereo44k = createSyntheticWav({ durationMs: 100, sampleRate: 44100, channels: 2 })
		const pcm16k = transcodePcm16(stereo44k, 'pcm', 16000)
		expect(pcm16k.byteLength % 2).toBe(0)
		expect(pcm16k.byteLength).toBeGreaterThan(2800)

		const wav24k = transcodePcm16(stereo44k, 'wav', 24000)
		const info24k = parseWavBuffer(wav24k)
		expect(info24k.sampleRate).toBe(24000)
		expect(info24k.channels).toBe(1)
		expect(info24k.durationMs).toBe(100)

		expect(() => transcodePcm16(stereo44k, 'pcm', 0)).toThrow('Invalid target sample rate')
	})
})
