export function createBrowserTestWav(durationMs = 800, sampleRate = 16000): Uint8Array {
	const frames = Math.max(1, Math.round((sampleRate * durationMs) / 1000))
	const dataSize = frames * 2
	const buf = new Uint8Array(44 + dataSize)
	const view = new DataView(buf.buffer)
	const writeStr = (offset: number, s: string) => {
		for (let i = 0; i < s.length; i += 1) {
			buf[offset + i] = s.charCodeAt(i)
		}
	}
	writeStr(0, 'RIFF')
	view.setUint32(4, 36 + dataSize, true)
	writeStr(8, 'WAVE')
	writeStr(12, 'fmt ')
	view.setUint32(16, 16, true)
	view.setUint16(20, 1, true)
	view.setUint16(22, 1, true)
	view.setUint32(24, sampleRate, true)
	view.setUint32(28, sampleRate * 2, true)
	view.setUint16(32, 2, true)
	view.setUint16(34, 16, true)
	writeStr(36, 'data')
	view.setUint32(40, dataSize, true)

	for (let i = 0; i < frames; i += 1) {
		const sample = Math.round(Math.sin((2 * Math.PI * 330 * i) / sampleRate) * 8000)
		view.setInt16(44 + i * 2, sample, true)
	}
	return buf
}

export function estimateClientTokenCount(text: string): number {
	const trimmed = text.trim()
	if (!trimmed) return 0
	let tokens = 0
	let ascii = 0
	for (const ch of trimmed) {
		const cp = ch.codePointAt(0) ?? 0
		if (cp > 0x2e7f) {
			if (ascii > 0) {
				tokens += Math.ceil(ascii / 4)
				ascii = 0
			}
			tokens += 1
		} else if (/\s/.test(ch)) {
			if (ascii > 0) {
				tokens += Math.ceil(ascii / 4)
				ascii = 0
			}
		} else {
			ascii += 1
		}
	}
	if (ascii > 0) tokens += Math.ceil(ascii / 4)
	return tokens
}

export function evaluateSyncTtsGuard(
	text: string,
	maxSyncTokens?: number,
): { estimatedTokens: number; exceedsSyncLimit: boolean } {
	const estimatedTokens = estimateClientTokenCount(text)
	const exceedsSyncLimit = Boolean(maxSyncTokens && estimatedTokens > maxSyncTokens)
	return { estimatedTokens, exceedsSyncLimit }
}
