import { Database } from 'bun:sqlite'
import { chmodSync } from 'node:fs'
import type {
	DriverKind,
	JobStatus,
	ModelAlias,
	ModelCapabilities,
	ModelTask,
	ModelUsageRollup,
	PublicJobRecord,
	PublicVoiceProfile,
	PublicWeightAsset,
	RuntimeResidency,
	UsageEvent,
	UsageSummaryResponse,
	WeightSourceKind,
	WeightStatus,
} from '@kiwy/shared'

export interface WeightAssetRow {
	id: string
	displayName: string
	sourceKind: WeightSourceKind
	sourceRepo: string
	activeRevision: string
	latestRemoteRevision: string | null
	quantization: string | null
	license: string
	storageRelPath: string
	sizeBytes: number
	fileCount: number
	manifestSha256: string | null
	status: WeightStatus
	installedAt: string
	verifiedAt: string | null
	updatedAt: string
}

export interface RuntimeRow {
	id: string
	displayName: string
	driver: DriverKind
	kind: 'stt' | 'tts' | 'both'
	venvRelPath: string
	host: string
	port: number
	residency: RuntimeResidency
	idleUnloadSec: number
	estResidentMb: number
	estPeakMb: number
	config: Record<string, unknown>
	enabled: boolean
	createdAt: string
	updatedAt: string
}

export interface ModelRow {
	id: string
	displayName: string
	task: ModelTask
	family: string
	vendor: string
	runtimeId: string
	weightAssetId: string
	upstreamModelRef: string
	capabilities: ModelCapabilities
	defaults: Record<string, unknown>
	enabled: boolean
	createdAt: string
	updatedAt: string
}

export interface VoiceProfileRow extends PublicVoiceProfile {
	audioRelPath: string
}

export interface JobRow {
	id: string
	kind: 'tts_longform'
	status: JobStatus
	modelId: string
	voiceId: string | null
	verifySttModelId: string | null
	preset: 'raw' | 'podcast-target-v2'
	sourceSha256: string
	totalSegments: number
	completedSegments: number
	outputDurationMs: number | null
	workRelDir: string
	summary: Record<string, unknown>
	errorMessage: string | null
	createdAt: string
	startedAt: string | null
	finishedAt: string | null
	updatedAt: string
}

const SCHEMA_SQL = `
CREATE TABLE IF NOT EXISTS weight_assets (
  id TEXT PRIMARY KEY,
  display_name TEXT NOT NULL,
  source_kind TEXT NOT NULL,
  source_repo TEXT NOT NULL,
  active_revision TEXT NOT NULL,
  latest_remote_revision TEXT,
  quantization TEXT,
  license TEXT NOT NULL,
  storage_rel_path TEXT NOT NULL,
  size_bytes INTEGER NOT NULL,
  file_count INTEGER NOT NULL,
  manifest_sha256 TEXT,
  status TEXT NOT NULL,
  installed_at TEXT NOT NULL,
  verified_at TEXT,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runtimes (
  id TEXT PRIMARY KEY,
  display_name TEXT NOT NULL,
  driver TEXT NOT NULL,
  kind TEXT NOT NULL,
  venv_rel_path TEXT NOT NULL,
  host TEXT NOT NULL DEFAULT '127.0.0.1',
  port INTEGER NOT NULL UNIQUE,
  residency TEXT NOT NULL,
  idle_unload_sec INTEGER NOT NULL DEFAULT 600,
  est_resident_mb INTEGER NOT NULL DEFAULT 0,
  est_peak_mb INTEGER NOT NULL DEFAULT 0,
  config_json TEXT NOT NULL DEFAULT '{}',
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
  id TEXT PRIMARY KEY,
  display_name TEXT NOT NULL,
  task TEXT NOT NULL,
  family TEXT NOT NULL,
  vendor TEXT NOT NULL,
  runtime_id TEXT NOT NULL REFERENCES runtimes(id) ON DELETE RESTRICT,
  weight_asset_id TEXT NOT NULL REFERENCES weight_assets(id) ON DELETE RESTRICT,
  upstream_model_ref TEXT NOT NULL,
  capabilities_json TEXT NOT NULL,
  defaults_json TEXT NOT NULL DEFAULT '{}',
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_aliases (
  alias TEXT PRIMARY KEY,
  target_model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
  description TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS voice_profiles (
  id TEXT PRIMARY KEY,
  display_name TEXT NOT NULL,
  language TEXT NOT NULL DEFAULT 'zh',
  gender TEXT NOT NULL DEFAULT 'unknown',
  audio_rel_path TEXT NOT NULL,
  audio_sha256 TEXT NOT NULL,
  sample_rate INTEGER NOT NULL,
  channels INTEGER NOT NULL DEFAULT 1,
  duration_ms INTEGER NOT NULL,
  size_bytes INTEGER NOT NULL,
  reference_text TEXT NOT NULL,
  transcript_verified INTEGER NOT NULL DEFAULT 0,
  consent_note TEXT NOT NULL DEFAULT '',
  compatible_families_json TEXT NOT NULL DEFAULT '["Fish Drama"]',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS usage_events (
  id TEXT PRIMARY KEY,
  request_id TEXT NOT NULL,
  task TEXT NOT NULL,
  model_id TEXT NOT NULL,
  alias_used TEXT,
  runtime_id TEXT NOT NULL,
  caller TEXT NOT NULL DEFAULT 'unknown',
  voice_id TEXT,
  status TEXT NOT NULL,
  http_status INTEGER NOT NULL,
  audio_duration_ms INTEGER,
  input_chars INTEGER,
  output_chars INTEGER,
  output_bytes INTEGER,
  queue_ms REAL NOT NULL DEFAULT 0,
  decode_ms REAL,
  total_ms REAL NOT NULL,
  rtfx REAL,
  warnings_json TEXT NOT NULL DEFAULT '[]',
  error_message TEXT,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_usage_events_model_time ON usage_events(model_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_usage_events_time ON usage_events(created_at DESC);

CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  model_id TEXT NOT NULL,
  voice_id TEXT,
  verify_stt_model_id TEXT,
  preset TEXT NOT NULL DEFAULT 'podcast-target-v2',
  source_sha256 TEXT NOT NULL,
  total_segments INTEGER NOT NULL DEFAULT 0,
  completed_segments INTEGER NOT NULL DEFAULT 0,
  output_duration_ms INTEGER,
  work_rel_dir TEXT NOT NULL,
  summary_json TEXT NOT NULL DEFAULT '{}',
  error_message TEXT,
  created_at TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT,
  updated_at TEXT NOT NULL
);
`

export function toPublicWeightAsset(row: WeightAssetRow): PublicWeightAsset {
	return {
		id: row.id,
		displayName: row.displayName,
		sourceKind: row.sourceKind,
		sourceRepo: row.sourceRepo,
		activeRevision: row.activeRevision,
		latestRemoteRevision: row.latestRemoteRevision,
		quantization: row.quantization,
		license: row.license,
		sizeBytes: row.sizeBytes,
		fileCount: row.fileCount,
		manifestSha256: row.manifestSha256,
		status: row.status,
		installedAt: row.installedAt,
		verifiedAt: row.verifiedAt,
		updatedAt: row.updatedAt,
	}
}

export function toPublicVoiceProfile(row: VoiceProfileRow): PublicVoiceProfile {
	return {
		id: row.id,
		displayName: row.displayName,
		language: row.language,
		gender: row.gender,
		audioSha256: row.audioSha256,
		sampleRate: row.sampleRate,
		channels: row.channels,
		durationMs: row.durationMs,
		sizeBytes: row.sizeBytes,
		referenceText: row.referenceText,
		transcriptVerified: row.transcriptVerified,
		consentNote: row.consentNote,
		compatibleFamilies: row.compatibleFamilies,
		createdAt: row.createdAt,
		updatedAt: row.updatedAt,
	}
}

export function toPublicJobRecord(row: JobRow, artifacts: string[]): PublicJobRecord {
	return {
		id: row.id,
		kind: row.kind,
		status: row.status,
		modelId: row.modelId,
		voiceId: row.voiceId,
		verifySttModelId: row.verifySttModelId,
		preset: row.preset,
		sourceSha256: row.sourceSha256,
		totalSegments: row.totalSegments,
		completedSegments: row.completedSegments,
		outputDurationMs: row.outputDurationMs,
		summary: row.summary,
		errorMessage: row.errorMessage,
		artifacts,
		createdAt: row.createdAt,
		startedAt: row.startedAt,
		finishedAt: row.finishedAt,
		updatedAt: row.updatedAt,
	}
}

export class KiwyDatabase {
	readonly db: Database
	readonly filePath: string

	constructor(filePath: string) {
		this.filePath = filePath
		this.db = new Database(filePath, { create: true })
		this.db.exec('PRAGMA journal_mode = WAL;')
		this.db.exec('PRAGMA foreign_keys = ON;')
		this.db.exec('PRAGMA busy_timeout = 5000;')
		this.db.exec(SCHEMA_SQL)
		if (filePath !== ':memory:') {
			try {
				chmodSync(filePath, 0o600)
			} catch {
				// Best-effort POSIX permission enforcement.
			}
		}
	}

	close(): void {
		this.db.close()
	}

	upsertWeightAsset(asset: WeightAssetRow): void {
		this.db
			.query(
				`INSERT INTO weight_assets (
          id, display_name, source_kind, source_repo, active_revision,
          latest_remote_revision, quantization, license, storage_rel_path,
          size_bytes, file_count, manifest_sha256, status,
          installed_at, verified_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
          display_name = excluded.display_name,
          source_kind = excluded.source_kind,
          source_repo = excluded.source_repo,
          active_revision = excluded.active_revision,
          latest_remote_revision = excluded.latest_remote_revision,
          quantization = excluded.quantization,
          license = excluded.license,
          storage_rel_path = excluded.storage_rel_path,
          size_bytes = excluded.size_bytes,
          file_count = excluded.file_count,
          manifest_sha256 = excluded.manifest_sha256,
          status = excluded.status,
          verified_at = excluded.verified_at,
          updated_at = excluded.updated_at`,
			)
			.run(
				asset.id,
				asset.displayName,
				asset.sourceKind,
				asset.sourceRepo,
				asset.activeRevision,
				asset.latestRemoteRevision,
				asset.quantization,
				asset.license,
				asset.storageRelPath,
				asset.sizeBytes,
				asset.fileCount,
				asset.manifestSha256,
				asset.status,
				asset.installedAt,
				asset.verifiedAt,
				asset.updatedAt,
			)
	}

	getWeightAsset(id: string): WeightAssetRow | null {
		const row = this.db
			.query<Record<string, unknown>, [string]>('SELECT * FROM weight_assets WHERE id = ?')
			.get(id)
		return row ? mapWeightAssetRow(row) : null
	}

	listWeightAssets(): WeightAssetRow[] {
		const rows = this.db
			.query<Record<string, unknown>, []>(
				'SELECT * FROM weight_assets ORDER BY size_bytes DESC, id ASC',
			)
			.all()
		return rows.map(mapWeightAssetRow)
	}

	deleteWeightAssetRow(id: string): boolean {
		const res = this.db.query('DELETE FROM weight_assets WHERE id = ?').run(id)
		return res.changes > 0
	}

	upsertRuntime(rt: RuntimeRow): void {
		this.db
			.query(
				`INSERT INTO runtimes (
          id, display_name, driver, kind, venv_rel_path, host, port,
          residency, idle_unload_sec, est_resident_mb, est_peak_mb,
          config_json, enabled, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
          display_name = excluded.display_name,
          driver = excluded.driver,
          kind = excluded.kind,
          venv_rel_path = excluded.venv_rel_path,
          host = excluded.host,
          port = excluded.port,
          residency = excluded.residency,
          idle_unload_sec = excluded.idle_unload_sec,
          est_resident_mb = excluded.est_resident_mb,
          est_peak_mb = excluded.est_peak_mb,
          config_json = excluded.config_json,
          enabled = excluded.enabled,
          updated_at = excluded.updated_at`,
			)
			.run(
				rt.id,
				rt.displayName,
				rt.driver,
				rt.kind,
				rt.venvRelPath,
				rt.host,
				rt.port,
				rt.residency,
				rt.idleUnloadSec,
				rt.estResidentMb,
				rt.estPeakMb,
				JSON.stringify(rt.config),
				rt.enabled ? 1 : 0,
				rt.createdAt,
				rt.updatedAt,
			)
	}

	getRuntime(id: string): RuntimeRow | null {
		const row = this.db
			.query<Record<string, unknown>, [string]>('SELECT * FROM runtimes WHERE id = ?')
			.get(id)
		return row ? mapRuntimeRow(row) : null
	}

	listRuntimes(): RuntimeRow[] {
		const rows = this.db
			.query<Record<string, unknown>, []>('SELECT * FROM runtimes ORDER BY port ASC, id ASC')
			.all()
		return rows.map(mapRuntimeRow)
	}

	deleteRuntime(id: string): boolean {
		const res = this.db.query('DELETE FROM runtimes WHERE id = ?').run(id)
		return res.changes > 0
	}

	upsertModel(model: ModelRow): void {
		this.db
			.query(
				`INSERT INTO models (
          id, display_name, task, family, vendor, runtime_id, weight_asset_id,
          upstream_model_ref, capabilities_json, defaults_json, enabled,
          created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
          display_name = excluded.display_name,
          task = excluded.task,
          family = excluded.family,
          vendor = excluded.vendor,
          runtime_id = excluded.runtime_id,
          weight_asset_id = excluded.weight_asset_id,
          upstream_model_ref = excluded.upstream_model_ref,
          capabilities_json = excluded.capabilities_json,
          defaults_json = excluded.defaults_json,
          enabled = excluded.enabled,
          updated_at = excluded.updated_at`,
			)
			.run(
				model.id,
				model.displayName,
				model.task,
				model.family,
				model.vendor,
				model.runtimeId,
				model.weightAssetId,
				model.upstreamModelRef,
				JSON.stringify(model.capabilities),
				JSON.stringify(model.defaults),
				model.enabled ? 1 : 0,
				model.createdAt,
				model.updatedAt,
			)
	}

	getModel(id: string): ModelRow | null {
		const row = this.db
			.query<Record<string, unknown>, [string]>('SELECT * FROM models WHERE id = ?')
			.get(id)
		return row ? mapModelRow(row) : null
	}

	listModels(): ModelRow[] {
		const rows = this.db
			.query<Record<string, unknown>, []>('SELECT * FROM models ORDER BY task ASC, id ASC')
			.all()
		return rows.map(mapModelRow)
	}

	listModelsByWeightAsset(weightAssetId: string): ModelRow[] {
		const rows = this.db
			.query<Record<string, unknown>, [string]>(
				'SELECT * FROM models WHERE weight_asset_id = ? ORDER BY id ASC',
			)
			.all(weightAssetId)
		return rows.map(mapModelRow)
	}

	listModelsByRuntime(runtimeId: string): ModelRow[] {
		const rows = this.db
			.query<Record<string, unknown>, [string]>(
				'SELECT * FROM models WHERE runtime_id = ? ORDER BY id ASC',
			)
			.all(runtimeId)
		return rows.map(mapModelRow)
	}

	deleteModel(id: string): boolean {
		const res = this.db.query('DELETE FROM models WHERE id = ?').run(id)
		return res.changes > 0
	}

	setAlias(alias: string, targetModelId: string, description = ''): ModelAlias {
		const now = new Date().toISOString()
		this.db
			.query(
				`INSERT INTO model_aliases (alias, target_model_id, description, updated_at)
         VALUES (?, ?, ?, ?)
         ON CONFLICT(alias) DO UPDATE SET
           target_model_id = excluded.target_model_id,
           description = excluded.description,
           updated_at = excluded.updated_at`,
			)
			.run(alias, targetModelId, description, now)
		return { alias, targetModelId, description, updatedAt: now }
	}

	getAlias(alias: string): ModelAlias | null {
		const row = this.db
			.query<Record<string, unknown>, [string]>('SELECT * FROM model_aliases WHERE alias = ?')
			.get(alias)
		return row ? mapAliasRow(row) : null
	}

	listAliases(): ModelAlias[] {
		const rows = this.db
			.query<Record<string, unknown>, []>('SELECT * FROM model_aliases ORDER BY alias ASC')
			.all()
		return rows.map(mapAliasRow)
	}

	listAliasesForModel(modelId: string): string[] {
		const rows = this.db
			.query<{ alias: string }, [string]>(
				'SELECT alias FROM model_aliases WHERE target_model_id = ? ORDER BY alias ASC',
			)
			.all(modelId)
		return rows.map((r) => r.alias)
	}

	deleteAlias(alias: string): boolean {
		const res = this.db.query('DELETE FROM model_aliases WHERE alias = ?').run(alias)
		return res.changes > 0
	}

	resolveModelOrAlias(idOrAlias: string): { model: ModelRow; aliasUsed: string | null } | null {
		const direct = this.getModel(idOrAlias)
		if (direct) {
			return { model: direct, aliasUsed: null }
		}
		const aliasRow = this.getAlias(idOrAlias)
		if (!aliasRow) return null
		const target = this.getModel(aliasRow.targetModelId)
		if (!target) return null
		return { model: target, aliasUsed: aliasRow.alias }
	}

	upsertVoiceProfile(voice: VoiceProfileRow): void {
		this.db
			.query(
				`INSERT INTO voice_profiles (
          id, display_name, language, gender, audio_rel_path, audio_sha256,
          sample_rate, channels, duration_ms, size_bytes, reference_text,
          transcript_verified, consent_note, compatible_families_json,
          created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
          display_name = excluded.display_name,
          language = excluded.language,
          gender = excluded.gender,
          audio_rel_path = excluded.audio_rel_path,
          audio_sha256 = excluded.audio_sha256,
          sample_rate = excluded.sample_rate,
          channels = excluded.channels,
          duration_ms = excluded.duration_ms,
          size_bytes = excluded.size_bytes,
          reference_text = excluded.reference_text,
          transcript_verified = excluded.transcript_verified,
          consent_note = excluded.consent_note,
          compatible_families_json = excluded.compatible_families_json,
          updated_at = excluded.updated_at`,
			)
			.run(
				voice.id,
				voice.displayName,
				voice.language,
				voice.gender,
				voice.audioRelPath,
				voice.audioSha256,
				voice.sampleRate,
				voice.channels,
				voice.durationMs,
				voice.sizeBytes,
				voice.referenceText,
				voice.transcriptVerified ? 1 : 0,
				voice.consentNote,
				JSON.stringify(voice.compatibleFamilies),
				voice.createdAt,
				voice.updatedAt,
			)
	}

	getVoiceProfile(id: string): VoiceProfileRow | null {
		const row = this.db
			.query<Record<string, unknown>, [string]>('SELECT * FROM voice_profiles WHERE id = ?')
			.get(id)
		return row ? mapVoiceRow(row) : null
	}

	listVoiceProfiles(): VoiceProfileRow[] {
		const rows = this.db
			.query<Record<string, unknown>, []>('SELECT * FROM voice_profiles ORDER BY id ASC')
			.all()
		return rows.map(mapVoiceRow)
	}

	deleteVoiceProfileRow(id: string): boolean {
		const res = this.db.query('DELETE FROM voice_profiles WHERE id = ?').run(id)
		return res.changes > 0
	}

	recordUsageEvent(event: UsageEvent): void {
		this.db
			.query(
				`INSERT INTO usage_events (
          id, request_id, task, model_id, alias_used, runtime_id, caller,
          voice_id, status, http_status, audio_duration_ms, input_chars,
          output_chars, output_bytes, queue_ms, decode_ms, total_ms, rtfx,
          warnings_json, error_message, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			)
			.run(
				event.id,
				event.requestId,
				event.task,
				event.modelId,
				event.aliasUsed,
				event.runtimeId,
				event.caller,
				event.voiceId,
				event.status,
				event.httpStatus,
				event.audioDurationMs,
				event.inputChars,
				event.outputChars,
				event.outputBytes,
				event.queueMs,
				event.decodeMs,
				event.totalMs,
				event.rtfx,
				JSON.stringify(event.warnings),
				event.errorMessage,
				event.createdAt,
			)
	}

	listUsageEvents(
		options: { modelId?: string; caller?: string; limit?: number } = {},
	): UsageEvent[] {
		const clauses: string[] = []
		const params: Array<string | number> = []
		if (options.modelId) {
			clauses.push('model_id = ?')
			params.push(options.modelId)
		}
		if (options.caller) {
			clauses.push('caller = ?')
			params.push(options.caller)
		}
		const where = clauses.length > 0 ? `WHERE ${clauses.join(' AND ')}` : ''
		const limit = Math.min(500, Math.max(1, options.limit ?? 100))
		params.push(limit)
		const rows = this.db
			.query<Record<string, unknown>, Array<string | number>>(
				`SELECT * FROM usage_events ${where} ORDER BY created_at DESC LIMIT ?`,
			)
			.all(...params)
		return rows.map(mapUsageEventRow)
	}

	getUsageRollupForModel(modelId: string, nowMs = Date.now()): ModelUsageRollup {
		const cutoff = new Date(nowMs - 30 * 24 * 60 * 60 * 1000).toISOString()
		const row = this.db
			.query<Record<string, unknown>, [string, string]>(
				`SELECT
          COUNT(*) AS total_calls,
          SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_calls,
          SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS error_calls,
          COALESCE(SUM(COALESCE(audio_duration_ms, 0)), 0) AS total_audio_duration_ms,
          AVG(decode_ms) AS avg_decode_ms,
          AVG(rtfx) AS avg_rtfx,
          MAX(created_at) AS last_used_at,
          SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END) AS calls_last_30_days
        FROM usage_events
        WHERE model_id = ?`,
			)
			.get(cutoff, modelId)

		return {
			modelId,
			totalCalls: Number(row?.total_calls ?? 0),
			okCalls: Number(row?.ok_calls ?? 0),
			errorCalls: Number(row?.error_calls ?? 0),
			totalAudioDurationMs: Number(row?.total_audio_duration_ms ?? 0),
			avgDecodeMs:
				row?.avg_decode_ms === null || row?.avg_decode_ms === undefined
					? null
					: Number(row.avg_decode_ms),
			avgRtfx: row?.avg_rtfx === null || row?.avg_rtfx === undefined ? null : Number(row.avg_rtfx),
			lastUsedAt: typeof row?.last_used_at === 'string' ? row.last_used_at : null,
			callsLast30Days: Number(row?.calls_last_30_days ?? 0),
		}
	}

	getUsageSummary(nowMs = Date.now()): UsageSummaryResponse {
		const cutoff = new Date(nowMs - 30 * 24 * 60 * 60 * 1000).toISOString()
		const totals = this.db
			.query<Record<string, unknown>, [string]>(
				`SELECT
          COUNT(*) AS total_calls,
          SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END) AS calls_last_30_days,
          COALESCE(SUM(COALESCE(audio_duration_ms, 0)), 0) AS total_audio_duration_ms
        FROM usage_events`,
			)
			.get(cutoff)

		const byModelRows = this.db
			.query<Record<string, unknown>, [string]>(
				`SELECT
          model_id,
          COUNT(*) AS total_calls,
          SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_calls,
          SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS error_calls,
          COALESCE(SUM(COALESCE(audio_duration_ms, 0)), 0) AS total_audio_duration_ms,
          AVG(decode_ms) AS avg_decode_ms,
          AVG(rtfx) AS avg_rtfx,
          MAX(created_at) AS last_used_at,
          SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END) AS calls_last_30_days
        FROM usage_events
        GROUP BY model_id
        ORDER BY total_calls DESC, model_id ASC`,
			)
			.all(cutoff)

		const byCallerRows = this.db
			.query<Record<string, unknown>, []>(
				`SELECT
          caller,
          COUNT(*) AS calls,
          MAX(created_at) AS last_used_at
        FROM usage_events
        GROUP BY caller
        ORDER BY calls DESC, caller ASC`,
			)
			.all()

		return {
			totalCalls: Number(totals?.total_calls ?? 0),
			callsLast30Days: Number(totals?.calls_last_30_days ?? 0),
			totalAudioDurationMs: Number(totals?.total_audio_duration_ms ?? 0),
			byModel: byModelRows.map((row) => ({
				modelId: String(row.model_id),
				totalCalls: Number(row.total_calls ?? 0),
				okCalls: Number(row.ok_calls ?? 0),
				errorCalls: Number(row.error_calls ?? 0),
				totalAudioDurationMs: Number(row.total_audio_duration_ms ?? 0),
				avgDecodeMs:
					row.avg_decode_ms === null || row.avg_decode_ms === undefined
						? null
						: Number(row.avg_decode_ms),
				avgRtfx: row.avg_rtfx === null || row.avg_rtfx === undefined ? null : Number(row.avg_rtfx),
				lastUsedAt: typeof row.last_used_at === 'string' ? row.last_used_at : null,
				callsLast30Days: Number(row.calls_last_30_days ?? 0),
			})),
			byCaller: byCallerRows.map((row) => ({
				caller: String(row.caller),
				calls: Number(row.calls ?? 0),
				lastUsedAt: typeof row.last_used_at === 'string' ? row.last_used_at : null,
			})),
		}
	}

	upsertJob(job: JobRow): void {
		this.db
			.query(
				`INSERT INTO jobs (
          id, kind, status, model_id, voice_id, verify_stt_model_id, preset,
          source_sha256, total_segments, completed_segments, output_duration_ms,
          work_rel_dir, summary_json, error_message, created_at, started_at,
          finished_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
          status = excluded.status,
          total_segments = excluded.total_segments,
          completed_segments = excluded.completed_segments,
          output_duration_ms = excluded.output_duration_ms,
          summary_json = excluded.summary_json,
          error_message = excluded.error_message,
          started_at = excluded.started_at,
          finished_at = excluded.finished_at,
          updated_at = excluded.updated_at`,
			)
			.run(
				job.id,
				job.kind,
				job.status,
				job.modelId,
				job.voiceId,
				job.verifySttModelId,
				job.preset,
				job.sourceSha256,
				job.totalSegments,
				job.completedSegments,
				job.outputDurationMs,
				job.workRelDir,
				JSON.stringify(job.summary),
				job.errorMessage,
				job.createdAt,
				job.startedAt,
				job.finishedAt,
				job.updatedAt,
			)
	}

	getJob(id: string): JobRow | null {
		const row = this.db
			.query<Record<string, unknown>, [string]>('SELECT * FROM jobs WHERE id = ?')
			.get(id)
		return row ? mapJobRow(row) : null
	}

	listJobs(limit = 50): JobRow[] {
		const safeLimit = Math.min(200, Math.max(1, limit))
		const rows = this.db
			.query<Record<string, unknown>, [number]>(
				'SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?',
			)
			.all(safeLimit)
		return rows.map(mapJobRow)
	}
}

function parseJsonObject(raw: unknown): Record<string, unknown> {
	if (typeof raw !== 'string') return {}
	try {
		const parsed = JSON.parse(raw)
		return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
			? (parsed as Record<string, unknown>)
			: {}
	} catch {
		return {}
	}
}

function parseJsonStringArray(raw: unknown): string[] {
	if (typeof raw !== 'string') return []
	try {
		const parsed = JSON.parse(raw)
		return Array.isArray(parsed) ? parsed.map((v) => String(v)) : []
	} catch {
		return []
	}
}

function mapWeightAssetRow(row: Record<string, unknown>): WeightAssetRow {
	return {
		id: String(row.id),
		displayName: String(row.display_name),
		sourceKind: String(row.source_kind) as WeightSourceKind,
		sourceRepo: String(row.source_repo),
		activeRevision: String(row.active_revision),
		latestRemoteRevision:
			typeof row.latest_remote_revision === 'string' ? row.latest_remote_revision : null,
		quantization: typeof row.quantization === 'string' ? row.quantization : null,
		license: String(row.license),
		storageRelPath: String(row.storage_rel_path),
		sizeBytes: Number(row.size_bytes),
		fileCount: Number(row.file_count),
		manifestSha256: typeof row.manifest_sha256 === 'string' ? row.manifest_sha256 : null,
		status: String(row.status) as WeightStatus,
		installedAt: String(row.installed_at),
		verifiedAt: typeof row.verified_at === 'string' ? row.verified_at : null,
		updatedAt: String(row.updated_at),
	}
}

function mapRuntimeRow(row: Record<string, unknown>): RuntimeRow {
	return {
		id: String(row.id),
		displayName: String(row.display_name),
		driver: String(row.driver) as DriverKind,
		kind: String(row.kind) as 'stt' | 'tts' | 'both',
		venvRelPath: String(row.venv_rel_path),
		host: String(row.host),
		port: Number(row.port),
		residency: String(row.residency) as RuntimeResidency,
		idleUnloadSec: Number(row.idle_unload_sec),
		estResidentMb: Number(row.est_resident_mb),
		estPeakMb: Number(row.est_peak_mb),
		config: parseJsonObject(row.config_json),
		enabled: Number(row.enabled) === 1,
		createdAt: String(row.created_at),
		updatedAt: String(row.updated_at),
	}
}

function mapModelRow(row: Record<string, unknown>): ModelRow {
	return {
		id: String(row.id),
		displayName: String(row.display_name),
		task: String(row.task) as ModelTask,
		family: String(row.family),
		vendor: String(row.vendor),
		runtimeId: String(row.runtime_id),
		weightAssetId: String(row.weight_asset_id),
		upstreamModelRef: String(row.upstream_model_ref),
		capabilities: JSON.parse(String(row.capabilities_json)) as ModelCapabilities,
		defaults: parseJsonObject(row.defaults_json),
		enabled: Number(row.enabled) === 1,
		createdAt: String(row.created_at),
		updatedAt: String(row.updated_at),
	}
}

function mapAliasRow(row: Record<string, unknown>): ModelAlias {
	return {
		alias: String(row.alias),
		targetModelId: String(row.target_model_id),
		description: String(row.description),
		updatedAt: String(row.updated_at),
	}
}

function mapVoiceRow(row: Record<string, unknown>): VoiceProfileRow {
	return {
		id: String(row.id),
		displayName: String(row.display_name),
		language: String(row.language),
		gender: String(row.gender) as VoiceProfileRow['gender'],
		audioRelPath: String(row.audio_rel_path),
		audioSha256: String(row.audio_sha256),
		sampleRate: Number(row.sample_rate),
		channels: Number(row.channels),
		durationMs: Number(row.duration_ms),
		sizeBytes: Number(row.size_bytes),
		referenceText: String(row.reference_text),
		transcriptVerified: Number(row.transcript_verified) === 1,
		consentNote: String(row.consent_note),
		compatibleFamilies: parseJsonStringArray(row.compatible_families_json),
		createdAt: String(row.created_at),
		updatedAt: String(row.updated_at),
	}
}

function mapUsageEventRow(row: Record<string, unknown>): UsageEvent {
	return {
		id: String(row.id),
		requestId: String(row.request_id),
		task: String(row.task) as UsageEvent['task'],
		modelId: String(row.model_id),
		aliasUsed: typeof row.alias_used === 'string' ? row.alias_used : null,
		runtimeId: String(row.runtime_id),
		caller: String(row.caller),
		voiceId: typeof row.voice_id === 'string' ? row.voice_id : null,
		status: String(row.status) as UsageEvent['status'],
		httpStatus: Number(row.http_status),
		audioDurationMs:
			row.audio_duration_ms === null || row.audio_duration_ms === undefined
				? null
				: Number(row.audio_duration_ms),
		inputChars:
			row.input_chars === null || row.input_chars === undefined ? null : Number(row.input_chars),
		outputChars:
			row.output_chars === null || row.output_chars === undefined ? null : Number(row.output_chars),
		outputBytes:
			row.output_bytes === null || row.output_bytes === undefined ? null : Number(row.output_bytes),
		queueMs: Number(row.queue_ms),
		decodeMs: row.decode_ms === null || row.decode_ms === undefined ? null : Number(row.decode_ms),
		totalMs: Number(row.total_ms),
		rtfx: row.rtfx === null || row.rtfx === undefined ? null : Number(row.rtfx),
		warnings: parseJsonStringArray(row.warnings_json),
		errorMessage: typeof row.error_message === 'string' ? row.error_message : null,
		createdAt: String(row.created_at),
	}
}

function mapJobRow(row: Record<string, unknown>): JobRow {
	return {
		id: String(row.id),
		kind: String(row.kind) as 'tts_longform',
		status: String(row.status) as JobStatus,
		modelId: String(row.model_id),
		voiceId: typeof row.voice_id === 'string' ? row.voice_id : null,
		verifySttModelId: typeof row.verify_stt_model_id === 'string' ? row.verify_stt_model_id : null,
		preset: String(row.preset) as 'raw' | 'podcast-target-v2',
		sourceSha256: String(row.source_sha256),
		totalSegments: Number(row.total_segments),
		completedSegments: Number(row.completed_segments),
		outputDurationMs:
			row.output_duration_ms === null || row.output_duration_ms === undefined
				? null
				: Number(row.output_duration_ms),
		workRelDir: String(row.work_rel_dir),
		summary: parseJsonObject(row.summary_json),
		errorMessage: typeof row.error_message === 'string' ? row.error_message : null,
		createdAt: String(row.created_at),
		startedAt: typeof row.started_at === 'string' ? row.started_at : null,
		finishedAt: typeof row.finished_at === 'string' ? row.finished_at : null,
		updatedAt: String(row.updated_at),
	}
}
