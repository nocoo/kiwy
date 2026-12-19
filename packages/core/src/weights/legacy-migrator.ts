import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

import type { LegacyAssetCandidate, LegacyMigrationReport } from '@kiwy/shared'

import { findCatalogSpecByAssetId } from '../catalog.ts'
import type { KiwyDatabase } from '../db/database.ts'
import type { VoiceManager } from '../voices/voice-manager.ts'
import { computeDeduplicatedSizeBytes, type WeightManager } from './weight-manager.ts'

interface LegacyWeightSourceSpec {
	assetId: string
	modelId: string
	sourceLabel: string
	kind: 'hf_cache_dir' | 'flat_dir'
	relPathFromUserHome: string
	defaultRevision?: string
}

interface LegacyVoiceSourceSpec {
	voiceId: string
	displayName: string
	gender: 'male' | 'female' | 'neutral' | 'unknown'
	wavRelPathFromUserHome: string
	txtRelPathFromUserHome: string
}

const LEGACY_WEIGHT_SOURCES: readonly LegacyWeightSourceSpec[] = [
	{
		assetId: 'mlx-whisper-large-v3-turbo',
		modelId: 'whisper-large-v3-turbo',
		sourceLabel: 'asr-study/weights/hf/.../whisper-large-v3-turbo',
		kind: 'hf_cache_dir',
		relPathFromUserHome:
			'workspace/references/asr-study/weights/hf/hub/models--mlx-community--whisper-large-v3-turbo',
	},
	{
		assetId: 'mlx-qwen3-asr-1.7b-bf16',
		modelId: 'qwen3-asr-1.7b',
		sourceLabel: 'asr-study/weights/hf/.../Qwen3-ASR-1.7B-bf16',
		kind: 'hf_cache_dir',
		relPathFromUserHome:
			'workspace/references/asr-study/weights/hf/hub/models--mlx-community--Qwen3-ASR-1.7B-bf16',
	},
	{
		assetId: 'mlx-cohere-transcribe-2.0-bf16',
		modelId: 'cohere-transcribe-2.0',
		sourceLabel: 'asr-study/weights/hf/.../cohere-transcribe-2.0-bf16',
		kind: 'hf_cache_dir',
		relPathFromUserHome:
			'workspace/references/asr-study/weights/hf/hub/models--mlx-community--cohere-transcribe-2.0-bf16',
	},
	{
		assetId: 'mlx-cohere-transcribe-2.0-nano-bf16',
		modelId: 'cohere-transcribe-2.0-nano',
		sourceLabel: 'asr-study/weights/hf/.../cohere-transcribe-2.0-nano-bf16',
		kind: 'hf_cache_dir',
		relPathFromUserHome:
			'workspace/references/asr-study/weights/hf/hub/models--mlx-community--cohere-transcribe-2.0-nano-bf16',
	},
	{
		assetId: 'mlx-whisper-small',
		modelId: 'whisper-small-mlx',
		sourceLabel: '.cache/huggingface/hub/.../whisper-small-mlx',
		kind: 'hf_cache_dir',
		relPathFromUserHome: '.cache/huggingface/hub/models--mlx-community--whisper-small-mlx',
	},
	{
		assetId: 'mlx-fish-drama-3-8bit',
		modelId: 'fish-drama-3',
		sourceLabel: 'references/tts/fish-drama-3/model',
		kind: 'flat_dir',
		relPathFromUserHome: 'workspace/references/tts/fish-drama-3/model',
		defaultRevision: 'fedc7cc92bab5a18',
	},
	{
		assetId: 'mlx-qwen-audio-3.1-jev-4bit',
		modelId: 'qwen-audio-3.1-jev-4bit',
		sourceLabel: '.cache/huggingface/hub/.../Qwen-Audio-3.1-Jev-MLX-4bit',
		kind: 'hf_cache_dir',
		relPathFromUserHome: '.cache/huggingface/hub/models--vanch007--Qwen-Audio-3.1-Jev-MLX-4bit',
	},
	{
		assetId: 'mlx-nemotron-3-diarization-8bit',
		modelId: 'nemotron-3-diarization-8bit',
		sourceLabel: '.cache/huggingface/hub/.../Nemotron-3-Diarization-8bit',
		kind: 'hf_cache_dir',
		relPathFromUserHome:
			'.cache/huggingface/hub/models--mlx-community--Nemotron-3-Diarization-8bit',
	},
]

const LEGACY_VOICE_SOURCES: readonly LegacyVoiceSourceSpec[] = [
	{
		voiceId: 'lizheng',
		displayName: 'Lizheng',
		gender: 'male',
		wavRelPathFromUserHome: 'workspace/references/tts/lizheng.wav',
		txtRelPathFromUserHome: 'workspace/references/tts/fish-drama-3/references/lizheng.txt',
	},
	{
		voiceId: 'liufei',
		displayName: 'Liufei',
		gender: 'female',
		wavRelPathFromUserHome: 'workspace/references/tts/liufei.wav',
		txtRelPathFromUserHome: 'workspace/references/tts/fish-drama-3/references/liufei.txt',
	},
	{
		voiceId: 'shuangkuaisisi',
		displayName: 'Shuangkuaisisi',
		gender: 'female',
		wavRelPathFromUserHome: 'workspace/references/tts/shuangkuaisisi.wav',
		txtRelPathFromUserHome: 'workspace/references/tts/fish-drama-3/references/shuangkuaisisi.txt',
	},
	{
		voiceId: 'longlangmoyue',
		displayName: 'Longlangmoyue',
		gender: 'unknown',
		wavRelPathFromUserHome: 'workspace/references/tts/longlangmoyue.wav',
		txtRelPathFromUserHome: 'workspace/references/tts/fish-drama-3/references/longlangmoyue.txt',
	},
	{
		voiceId: 'longyingdielin',
		displayName: 'Longyingdielin',
		gender: 'unknown',
		wavRelPathFromUserHome: 'workspace/references/tts/longyingdielin.wav',
		txtRelPathFromUserHome: 'workspace/references/tts/fish-drama-3/references/longyingdielin.txt',
	},
]

export interface MigrateLegacyOptions {
	dryRun: boolean
	mode: 'copy' | 'move'
	userHomeDir?: string
}

function resolveHfSnapshot(repoCacheDir: string): { snapshotDir: string; revision: string } | null {
	if (!existsSync(repoCacheDir)) return null
	const refsMain = join(repoCacheDir, 'refs', 'main')
	const snapshotsDir = join(repoCacheDir, 'snapshots')
	if (existsSync(refsMain)) {
		const rev = readFileSync(refsMain, 'utf8').trim()
		const candidate = join(snapshotsDir, rev)
		if (rev && existsSync(candidate)) {
			return { snapshotDir: candidate, revision: rev.slice(0, 16) }
		}
	}
	if (!existsSync(snapshotsDir)) return null
	const dirs = readdirSync(snapshotsDir).sort()
	const first = dirs[0]
	if (!first) return null
	return { snapshotDir: join(snapshotsDir, first), revision: first.slice(0, 16) }
}

export function runLegacyMigration(
	db: KiwyDatabase,
	weightManager: WeightManager,
	voiceManager: VoiceManager,
	options: MigrateLegacyOptions,
): LegacyMigrationReport {
	const baseHome = options.userHomeDir ?? homedir()
	const items: LegacyAssetCandidate[] = []
	let totalMigratableBytes = 0
	let migratedCount = 0

	for (const spec of LEGACY_WEIGHT_SOURCES) {
		const absSource = join(baseHome, spec.relPathFromUserHome)
		const alreadyMigrated = db.getWeightAsset(spec.assetId) !== null
		let snapshotDir: string | null = null
		let revision = spec.defaultRevision ?? 'local'

		if (spec.kind === 'hf_cache_dir') {
			const resolved = resolveHfSnapshot(absSource)
			if (resolved) {
				snapshotDir = resolved.snapshotDir
				revision = resolved.revision
			}
		} else if (existsSync(absSource)) {
			snapshotDir = absSource
		}

		const exists = snapshotDir !== null
		const sizeBytes = exists && snapshotDir ? computeDeduplicatedSizeBytes(snapshotDir) : 0
		const action: LegacyAssetCandidate['action'] = !exists
			? 'missing'
			: alreadyMigrated
				? 'skip_exists'
				: 'migrate'

		if (action === 'migrate') {
			totalMigratableBytes += sizeBytes
		}

		if (!options.dryRun && action === 'migrate' && snapshotDir) {
			const catalogSpec = findCatalogSpecByAssetId(spec.assetId)
			if (catalogSpec) {
				weightManager.installFromLocalDirectory({
					id: catalogSpec.assetId,
					displayName: catalogSpec.displayName,
					sourceKind: 'huggingface',
					sourceRepo: catalogSpec.sourceRepo,
					sourceDir: snapshotDir,
					revision,
					quantization: catalogSpec.quantization,
					license: catalogSpec.license,
					mode: options.mode,
				})
				const now = new Date().toISOString()
				if (!db.getRuntime(catalogSpec.runtime.id)) {
					db.upsertRuntime({
						id: catalogSpec.runtime.id,
						displayName: catalogSpec.runtime.displayName,
						driver: catalogSpec.runtime.driver,
						kind: catalogSpec.runtime.kind,
						venvRelPath: catalogSpec.runtime.id,
						host: '127.0.0.1',
						port: catalogSpec.runtime.port,
						residency: catalogSpec.runtime.residency,
						idleUnloadSec: catalogSpec.runtime.idleUnloadSec,
						estResidentMb: catalogSpec.runtime.estResidentMb,
						estPeakMb: catalogSpec.runtime.estPeakMb,
						config: catalogSpec.runtime.config,
						enabled: true,
						createdAt: now,
						updatedAt: now,
					})
				}
				db.upsertModel({
					id: catalogSpec.modelId,
					displayName: catalogSpec.displayName,
					task: catalogSpec.task,
					family: catalogSpec.family,
					vendor: catalogSpec.vendor,
					runtimeId: catalogSpec.runtime.id,
					weightAssetId: catalogSpec.assetId,
					upstreamModelRef: catalogSpec.upstreamModelRef,
					capabilities: catalogSpec.capabilities,
					defaults: catalogSpec.defaults,
					enabled: true,
					createdAt: now,
					updatedAt: now,
				})
				for (const alias of catalogSpec.defaultAliases) {
					if (!db.getAlias(alias)) {
						db.setAlias(alias, catalogSpec.modelId, `Default alias for ${catalogSpec.modelId}`)
					}
				}
				migratedCount += 1
			}
		}

		items.push({
			kind: 'weight',
			assetId: spec.assetId,
			modelId: spec.modelId,
			sourceLabel: spec.sourceLabel,
			exists,
			sizeBytes,
			alreadyMigrated,
			action,
		})
	}

	for (const voiceSpec of LEGACY_VOICE_SOURCES) {
		const wavPath = join(baseHome, voiceSpec.wavRelPathFromUserHome)
		const txtPath = join(baseHome, voiceSpec.txtRelPathFromUserHome)
		const exists = existsSync(wavPath)
		const alreadyMigrated = db.getVoiceProfile(voiceSpec.voiceId) !== null
		const sizeBytes = exists ? statSync(wavPath).size : 0
		const action: LegacyAssetCandidate['action'] = !exists
			? 'missing'
			: alreadyMigrated
				? 'skip_exists'
				: 'migrate'

		if (action === 'migrate') {
			totalMigratableBytes += sizeBytes
		}

		if (!options.dryRun && action === 'migrate') {
			const audioBytes = new Uint8Array(readFileSync(wavPath))
			const refText = existsSync(txtPath) ? readFileSync(txtPath, 'utf8').trim() : ''
			voiceManager.createVoice({
				id: voiceSpec.voiceId,
				displayName: voiceSpec.displayName,
				language: 'zh',
				gender: voiceSpec.gender,
				audioBytes,
				referenceText: refText,
				transcriptVerified: refText.length > 0,
				consentNote: 'Migrated from legacy local references',
				compatibleFamilies: ['Fish Drama'],
			})
			migratedCount += 1
		}

		items.push({
			kind: 'voice',
			assetId: voiceSpec.voiceId,
			modelId: voiceSpec.voiceId,
			sourceLabel: `references/tts/${voiceSpec.voiceId}.wav`,
			exists,
			sizeBytes,
			alreadyMigrated,
			action,
		})
	}

	return {
		dryRun: options.dryRun,
		mode: options.mode,
		items,
		totalMigratableBytes,
		migratedCount,
	}
}
