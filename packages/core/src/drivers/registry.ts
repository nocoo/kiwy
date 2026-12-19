import type { DriverKind } from '@kiwy/shared'

import {
	type FetchLike,
	FishDramaDriver,
	MlxAudioAlignerDriver,
	MlxAudioDiarizerDriver,
	MlxAudioJevDriver,
	MlxAudioSttDriver,
	MlxAudioTtsDriver,
	MlxFishAtdDriver,
	MlxFishThinkerDriver,
	MlxWhisperDriver,
} from './http-drivers.ts'
import { MockRuntimeDriver } from './mock.ts'
import type { RuntimeDriver } from './types.ts'

export class DriverRegistry {
	private readonly drivers: Record<DriverKind, RuntimeDriver>
	private readonly forceMock: boolean

	constructor(options: { forceMock?: boolean; fetchFn?: FetchLike } = {}) {
		this.forceMock = options.forceMock ?? false
		const fetchFn = options.fetchFn ?? fetch
		this.drivers = {
			'mlx-whisper': new MlxWhisperDriver(fetchFn),
			'mlx-audio-stt': new MlxAudioSttDriver(fetchFn),
			'mlx-audio-aligner': new MlxAudioAlignerDriver(fetchFn),
			'mlx-audio-jev': new MlxAudioJevDriver(fetchFn),
			'mlx-audio-diarizer': new MlxAudioDiarizerDriver(fetchFn),
			'mlx-fish-thinker': new MlxFishThinkerDriver(fetchFn),
			'mlx-fish-atd': new MlxFishAtdDriver(fetchFn),
			'fish-drama': new FishDramaDriver(fetchFn),
			'mlx-audio-tts': new MlxAudioTtsDriver(fetchFn),
			mock: new MockRuntimeDriver(),
		}
	}

	resolve(kind: DriverKind): RuntimeDriver {
		if (this.forceMock) {
			return this.drivers.mock
		}
		return this.drivers[kind]
	}
}
