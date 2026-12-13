export interface WavInfo {
	audioFormat: number
	channels: number
	sampleRate: number
	byteRate: number
	blockAlign: number
	bitsPerSample: number
	dataOffset: number
	dataSize: number
	durationMs: number
}

export function parseWavBuffer(bytes: Uint8Array): WavInfo {
	if (bytes.byteLength < 12) {
		throw new Error('Invalid WAV: buffer shorter than 12-byte RIFF header')
	}
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	const riff = readAscii(bytes, 0, 4)
	const wave = readAscii(bytes, 8, 4)
	if (riff !== 'RIFF' || wave !== 'WAVE') {
		throw new Error(`Invalid WAV header: expected RIFF/WAVE, got ${riff}/${wave}`)
	}

	let offset = 12
	let fmtFound = false
	let audioFormat = 0
	let channels = 0
	let sampleRate = 0
	let byteRate = 0
	let blockAlign = 0
	let bitsPerSample = 0
	let dataOffset = -1
	let dataSize = 0

	while (offset + 8 <= bytes.byteLength) {
		const chunkId = readAscii(bytes, offset, 4)
		const rawChunkSize = view.getUint32(offset + 4, true)
		const payloadStart = offset + 8
		// Streaming TTS exporters (e.g. CosyVoice/FFmpeg pipes) write 0xFFFFFFFF or ~INT32_MAX
		// as a placeholder data size when the stream length is unknown ahead of time.
		const isStreamingDataPlaceholder =
			chunkId === 'data' && (rawChunkSize === 0xffffffff || rawChunkSize >= 0x7fffff00)
		const chunkSize = isStreamingDataPlaceholder ? bytes.byteLength - payloadStart : rawChunkSize
		if (payloadStart + chunkSize > bytes.byteLength) {
			throw new Error(`Invalid WAV: chunk '${chunkId}' exceeds buffer length`)
		}

		if (chunkId === 'fmt ') {
			if (chunkSize < 16) {
				throw new Error('Invalid WAV: fmt chunk shorter than 16 bytes')
			}
			audioFormat = view.getUint16(payloadStart, true)
			channels = view.getUint16(payloadStart + 2, true)
			sampleRate = view.getUint32(payloadStart + 4, true)
			byteRate = view.getUint32(payloadStart + 8, true)
			blockAlign = view.getUint16(payloadStart + 12, true)
			bitsPerSample = view.getUint16(payloadStart + 14, true)
			fmtFound = true
		} else if (chunkId === 'data') {
			dataOffset = payloadStart
			dataSize = chunkSize
		}

		const paddedSize = chunkSize + (chunkSize % 2)
		offset = payloadStart + paddedSize
	}

	if (!fmtFound) {
		throw new Error('Invalid WAV: missing fmt chunk')
	}
	if (dataOffset < 0) {
		throw new Error('Invalid WAV: missing data chunk')
	}
	if (channels <= 0 || sampleRate <= 0 || bitsPerSample <= 0) {
		throw new Error('Invalid WAV: malformed audio parameters in fmt chunk')
	}

	const bytesPerFrame = blockAlign > 0 ? blockAlign : (channels * bitsPerSample) / 8
	const frameCount = bytesPerFrame > 0 ? dataSize / bytesPerFrame : 0
	const durationMs = Math.round((frameCount / sampleRate) * 1000)

	return {
		audioFormat,
		channels,
		sampleRate,
		byteRate,
		blockAlign,
		bitsPerSample,
		dataOffset,
		dataSize,
		durationMs,
	}
}

export interface SyntheticWavOptions {
	durationMs?: number
	sampleRate?: number
	channels?: number
	freqHz?: number
	amplitude?: number
	includeExtraChunk?: boolean
}

export function createSyntheticWav(options: SyntheticWavOptions = {}): Uint8Array {
	const durationMs = Math.max(10, Math.round(options.durationMs ?? 500))
	const sampleRate = options.sampleRate ?? 16000
	const channels = options.channels ?? 1
	const freqHz = options.freqHz ?? 440
	const amplitude = Math.min(1, Math.max(0, options.amplitude ?? 0.25))
	const bitsPerSample = 16
	const bytesPerSample = bitsPerSample / 8
	const blockAlign = channels * bytesPerSample
	const byteRate = sampleRate * blockAlign
	const numFrames = Math.max(1, Math.round((sampleRate * durationMs) / 1000))
	const dataSize = numFrames * blockAlign
	const extraChunkBytes = options.includeExtraChunk ? 12 : 0
	const totalSize = 44 + extraChunkBytes + dataSize

	const buffer = new Uint8Array(totalSize)
	const view = new DataView(buffer.buffer)

	writeAscii(buffer, 0, 'RIFF')
	view.setUint32(4, totalSize - 8, true)
	writeAscii(buffer, 8, 'WAVE')

	writeAscii(buffer, 12, 'fmt ')
	view.setUint32(16, 16, true)
	view.setUint16(20, 1, true)
	view.setUint16(22, channels, true)
	view.setUint32(24, sampleRate, true)
	view.setUint32(28, byteRate, true)
	view.setUint16(32, blockAlign, true)
	view.setUint16(34, bitsPerSample, true)

	let cursor = 36
	if (options.includeExtraChunk) {
		writeAscii(buffer, cursor, 'JUNK')
		view.setUint32(cursor + 4, 4, true)
		view.setUint32(cursor + 8, 0, true)
		cursor += 12
	}

	writeAscii(buffer, cursor, 'data')
	view.setUint32(cursor + 4, dataSize, true)
	cursor += 8

	for (let i = 0; i < numFrames; i += 1) {
		const sample = Math.round(Math.sin((2 * Math.PI * freqHz * i) / sampleRate) * 32767 * amplitude)
		for (let c = 0; c < channels; c += 1) {
			view.setInt16(cursor, sample, true)
			cursor += 2
		}
	}

	return buffer
}

export function concatPcm16Wavs(wavBuffers: readonly Uint8Array[], gapMs = 0): Uint8Array {
	if (wavBuffers.length === 0) {
		throw new Error('Cannot concatenate empty WAV list')
	}
	const parsed = wavBuffers.map((buf) => ({ buf, info: parseWavBuffer(buf) }))
	const first = parsed[0]
	if (!first) {
		throw new Error('Cannot concatenate empty WAV list')
	}
	const { sampleRate, channels, bitsPerSample } = first.info
	if (bitsPerSample !== 16) {
		throw new Error(`concatPcm16Wavs requires 16-bit PCM, got ${bitsPerSample}-bit`)
	}

	const blockAlign = channels * 2
	const gapFrames = gapMs > 0 ? Math.round((sampleRate * gapMs) / 1000) : 0
	const gapBytes = gapFrames * blockAlign

	let totalDataSize = 0
	for (let i = 0; i < parsed.length; i += 1) {
		const item = parsed[i]
		if (!item) continue
		if (
			item.info.sampleRate !== sampleRate ||
			item.info.channels !== channels ||
			item.info.bitsPerSample !== 16
		) {
			throw new Error('All WAV buffers must share identical PCM16 sampleRate and channels')
		}
		totalDataSize += item.info.dataSize
		if (i < parsed.length - 1) {
			totalDataSize += gapBytes
		}
	}

	const out = new Uint8Array(44 + totalDataSize)
	const view = new DataView(out.buffer)
	writeAscii(out, 0, 'RIFF')
	view.setUint32(4, 36 + totalDataSize, true)
	writeAscii(out, 8, 'WAVE')
	writeAscii(out, 12, 'fmt ')
	view.setUint32(16, 16, true)
	view.setUint16(20, 1, true)
	view.setUint16(22, channels, true)
	view.setUint32(24, sampleRate, true)
	view.setUint32(28, sampleRate * blockAlign, true)
	view.setUint16(32, blockAlign, true)
	view.setUint16(34, 16, true)
	writeAscii(out, 36, 'data')
	view.setUint32(40, totalDataSize, true)

	let cursor = 44
	for (let i = 0; i < parsed.length; i += 1) {
		const item = parsed[i]
		if (!item) continue
		const slice = item.buf.subarray(item.info.dataOffset, item.info.dataOffset + item.info.dataSize)
		out.set(slice, cursor)
		cursor += item.info.dataSize
		if (i < parsed.length - 1 && gapBytes > 0) {
			cursor += gapBytes
		}
	}

	return out
}

export function transcodePcm16(
	wavBytes: Uint8Array,
	format: 'wav' | 'pcm',
	targetSampleRate: number,
): Uint8Array {
	if (!Number.isFinite(targetSampleRate) || targetSampleRate <= 0) {
		throw new Error(`Invalid target sample rate: ${targetSampleRate}`)
	}
	const info = parseWavBuffer(wavBytes)
	if (info.bitsPerSample !== 16) {
		throw new Error(`transcodePcm16 requires 16-bit PCM, got ${info.bitsPerSample}-bit`)
	}
	const bytesPerFrame = info.channels * 2
	const inFrames = Math.floor(info.dataSize / bytesPerFrame)
	const view = new DataView(wavBytes.buffer, wavBytes.byteOffset, wavBytes.byteLength)

	const mono = new Int16Array(inFrames)
	for (let i = 0; i < inFrames; i += 1) {
		const base = info.dataOffset + i * bytesPerFrame
		let sum = 0
		for (let ch = 0; ch < info.channels; ch += 1) {
			sum += view.getInt16(base + ch * 2, true)
		}
		mono[i] = Math.round(sum / info.channels)
	}

	let resampled = mono
	if (targetSampleRate !== info.sampleRate && inFrames > 0) {
		const outFrames = Math.max(1, Math.round((inFrames * targetSampleRate) / info.sampleRate))
		resampled = new Int16Array(outFrames)
		for (let i = 0; i < outFrames; i += 1) {
			const srcPos = (i * info.sampleRate) / targetSampleRate
			const lo = Math.min(inFrames - 1, Math.floor(srcPos))
			const hi = Math.min(inFrames - 1, lo + 1)
			const frac = srcPos - lo
			const loVal = mono[lo] ?? 0
			const hiVal = mono[hi] ?? 0
			resampled[i] = Math.round(loVal * (1 - frac) + hiVal * frac)
		}
	}

	const pcmBytes = new Uint8Array(resampled.length * 2)
	const pcmView = new DataView(pcmBytes.buffer)
	for (let i = 0; i < resampled.length; i += 1) {
		pcmView.setInt16(i * 2, resampled[i] ?? 0, true)
	}

	if (format === 'pcm') {
		return pcmBytes
	}

	const out = new Uint8Array(44 + pcmBytes.byteLength)
	const outView = new DataView(out.buffer)
	writeAscii(out, 0, 'RIFF')
	outView.setUint32(4, 36 + pcmBytes.byteLength, true)
	writeAscii(out, 8, 'WAVE')
	writeAscii(out, 12, 'fmt ')
	outView.setUint32(16, 16, true)
	outView.setUint16(20, 1, true)
	outView.setUint16(22, 1, true)
	outView.setUint32(24, targetSampleRate, true)
	outView.setUint32(28, targetSampleRate * 2, true)
	outView.setUint16(32, 2, true)
	outView.setUint16(34, 16, true)
	writeAscii(out, 36, 'data')
	outView.setUint32(40, pcmBytes.byteLength, true)
	out.set(pcmBytes, 44)
	return out
}

function readAscii(bytes: Uint8Array, start: number, length: number): string {
	let out = ''
	for (let i = 0; i < length; i += 1) {
		out += String.fromCharCode(bytes[start + i] ?? 0)
	}
	return out
}

function writeAscii(bytes: Uint8Array, start: number, text: string): void {
	for (let i = 0; i < text.length; i += 1) {
		bytes[start + i] = text.charCodeAt(i)
	}
}
