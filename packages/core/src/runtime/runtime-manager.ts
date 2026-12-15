import { randomUUID } from 'node:crypto'
import { appendFileSync } from 'node:fs'
import { join } from 'node:path'
import type { ActiveWorkloadSnapshot, ModelTask, PublicRuntime, RuntimeStatus } from '@kiwy/shared'
import type { KiwyDatabase, ModelRow, RuntimeRow, WeightAssetRow } from '../db/database.ts'
import type { DriverRegistry } from '../drivers/registry.ts'
import type { DriverCallContext, WorkerLaunchSpec } from '../drivers/types.ts'
import type { KiwyHomePaths } from '../home.ts'
import type { WeightManager } from '../weights/weight-manager.ts'
import { type HostMemorySnapshot, readHostMemorySnapshot } from './system-memory.ts'

export interface ManagedProcess {
	pid: number
	kill: () => void
	exited: Promise<number | null>
}

export interface HealthProbeResult {
	ok: boolean
	loadedModels?: string[]
	vramMb?: number
}

export interface RuntimeLogEntry {
	ts: string
	stream: 'stdout' | 'stderr' | 'system'
	line: string
}

export class MemoryBudgetError extends Error {
	readonly requiredMb: number
	readonly availableMb: number
	readonly activeRuntimes: Array<{ id: string; estResidentMb: number; residency: string }>

	constructor(
		requiredMb: number,
		availableMb: number,
		activeRuntimes: Array<{ id: string; estResidentMb: number; residency: string }>,
	) {
		super(
			`Memory budget exceeded: need ~${requiredMb} MiB, available ~${Math.round(availableMb)} MiB`,
		)
		this.name = 'MemoryBudgetError'
		this.requiredMb = requiredMb
		this.availableMb = availableMb
		this.activeRuntimes = activeRuntimes
	}
}

interface LiveRuntimeState {
	status: RuntimeStatus
	pid: number | null
	vramMb: number
	activeStreams: number
	lastUsedAt: string | null
	loadedModels: string[]
	lastError: string | null
	process: ManagedProcess | null
	logs: RuntimeLogEntry[]
	logListeners: Set<(entry: RuntimeLogEntry) => void>
	queueTail: Promise<void>
}

export interface StreamLease {
	runtime: RuntimeRow
	model: ModelRow
	weightAbsDir: string
	baseUrl: string
	inProcess: boolean
	release: () => void
}

export interface RuntimeManagerOptions {
	repoRoot: string
	getMemorySnapshot?: () => HostMemorySnapshot
	spawnProcess?: (
		spec: WorkerLaunchSpec,
		onLog: (stream: 'stdout' | 'stderr', line: string) => void,
	) => ManagedProcess
	probeHealth?: (baseUrl: string) => Promise<HealthProbeResult>
	healthTimeoutMs?: number
	healthPollMs?: number
	now?: () => number
}

const MAX_LOG_RING = 300

export class RuntimeManager {
	private readonly paths: KiwyHomePaths
	private readonly db: KiwyDatabase
	private readonly weights: WeightManager
	private readonly drivers: DriverRegistry
	private readonly repoRoot: string
	private readonly getMemorySnapshot: () => HostMemorySnapshot
	private readonly spawnProcess: NonNullable<RuntimeManagerOptions['spawnProcess']>
	private readonly probeHealth: NonNullable<RuntimeManagerOptions['probeHealth']>
	private readonly healthTimeoutMs: number
	private readonly healthPollMs: number
	private readonly now: () => number
	private readonly states = new Map<string, LiveRuntimeState>()
	private readonly startingRuntimes = new Map<string, Promise<PublicRuntime>>()
	private readonly activeWorkloads = new Map<
		string,
		{
			id: string
			runtimeId: string
			modelId: string
			task: ModelTask
			startedAtMs: number
			phase: string
		}
	>()

	constructor(
		paths: KiwyHomePaths,
		db: KiwyDatabase,
		weights: WeightManager,
		drivers: DriverRegistry,
		options: RuntimeManagerOptions,
	) {
		this.paths = paths
		this.db = db
		this.weights = weights
		this.drivers = drivers
		this.repoRoot = options.repoRoot
		this.getMemorySnapshot = options.getMemorySnapshot ?? readHostMemorySnapshot
		this.spawnProcess = options.spawnProcess ?? defaultSpawnProcess
		this.probeHealth = options.probeHealth ?? defaultProbeHealth
		this.healthTimeoutMs = options.healthTimeoutMs ?? 120_000
		this.healthPollMs = options.healthPollMs ?? 200
		this.now = options.now ?? (() => Date.now())
	}

	private getOrInitState(runtimeId: string): LiveRuntimeState {
		let state = this.states.get(runtimeId)
		if (!state) {
			state = {
				status: 'stopped',
				pid: null,
				vramMb: 0,
				activeStreams: 0,
				lastUsedAt: null,
				loadedModels: [],
				lastError: null,
				process: null,
				logs: [],
				logListeners: new Set(),
				queueTail: Promise.resolve(),
			}
			this.states.set(runtimeId, state)
		}
		return state
	}

	getPublicRuntime(row: RuntimeRow): PublicRuntime {
		const state = this.getOrInitState(row.id)
		return {
			id: row.id,
			displayName: row.displayName,
			driver: row.driver,
			kind: row.kind,
			host: row.host,
			port: row.port,
			residency: row.residency,
			idleUnloadSec: row.idleUnloadSec,
			estResidentMb: row.estResidentMb,
			estPeakMb: row.estPeakMb,
			enabled: row.enabled,
			status: state.status,
			pid: state.pid,
			vramMb: state.vramMb,
			activeStreams: state.activeStreams,
			lastUsedAt: state.lastUsedAt,
			loadedModels: [...state.loadedModels],
			lastError: state.lastError,
		}
	}

	listPublicRuntimes(): PublicRuntime[] {
		return this.db.listRuntimes().map((row) => this.getPublicRuntime(row))
	}

	getRuntimeStatus(runtimeId: string): RuntimeStatus {
		return this.getOrInitState(runtimeId).status
	}

	getActiveWorkloads(): ActiveWorkloadSnapshot[] {
		const nowMs = this.now()
		return [...this.activeWorkloads.values()]
			.sort((a, b) => a.startedAtMs - b.startedAtMs)
			.map((w) => ({
				id: w.id,
				runtimeId: w.runtimeId,
				modelId: w.modelId,
				task: w.task,
				startedAt: new Date(w.startedAtMs).toISOString(),
				elapsedMs: Math.max(0, nowMs - w.startedAtMs),
				phase: w.phase,
			}))
	}

	getTotalWorkersVramBytes(): number {
		let mb = 0
		for (const state of this.states.values()) {
			if (state.status === 'ready' || state.status === 'busy') {
				mb += state.vramMb
			}
		}
		return Math.round(mb * 1024 * 1024)
	}

	appendLog(runtimeId: string, stream: RuntimeLogEntry['stream'], line: string): void {
		const trimmed = line.trimEnd()
		if (!trimmed) return
		const state = this.getOrInitState(runtimeId)
		const entry: RuntimeLogEntry = {
			ts: new Date(this.now()).toISOString(),
			stream,
			line: trimmed,
		}
		state.logs.push(entry)
		if (state.logs.length > MAX_LOG_RING) {
			state.logs.splice(0, state.logs.length - MAX_LOG_RING)
		}
		try {
			appendFileSync(
				join(this.paths.logsDir, `${runtimeId}.log`),
				`[${entry.ts}] [${stream}] ${trimmed}\n`,
			)
		} catch {
			// Best-effort log persistence.
		}
		for (const listener of state.logListeners) {
			listener(entry)
		}
	}

	getLogs(runtimeId: string, tail = 100): RuntimeLogEntry[] {
		const state = this.getOrInitState(runtimeId)
		return state.logs.slice(-Math.max(1, tail))
	}

	subscribeLogs(runtimeId: string, listener: (entry: RuntimeLogEntry) => void): () => void {
		const state = this.getOrInitState(runtimeId)
		state.logListeners.add(listener)
		return () => {
			state.logListeners.delete(listener)
		}
	}

	private async enforceMemoryBudget(target: RuntimeRow): Promise<void> {
		const requiredMb = Math.max(target.estPeakMb, target.estResidentMb)
		if (requiredMb <= 0) return

		// Exclusive runtimes (e.g. Fish Drama 3 ~49 GiB) proactively unload idle ondemand runtimes.
		if (target.residency === 'exclusive') {
			await this.evictIdleOndemandRuntimes(target.id, Number.POSITIVE_INFINITY)
		}

		let mem = this.getMemorySnapshot()
		let availableMb = mem.availableMemBytes / (1024 * 1024)
		if (availableMb >= requiredMb) return

		await this.evictIdleOndemandRuntimes(target.id, requiredMb - availableMb)
		mem = this.getMemorySnapshot()
		availableMb = mem.availableMemBytes / (1024 * 1024)
		if (availableMb < requiredMb) {
			const activeRuntimes = this.db
				.listRuntimes()
				.filter((rt) => {
					const st = this.getOrInitState(rt.id).status
					return st === 'ready' || st === 'busy'
				})
				.map((rt) => ({
					id: rt.id,
					estResidentMb: rt.estResidentMb,
					residency: rt.residency,
				}))
			throw new MemoryBudgetError(requiredMb, availableMb, activeRuntimes)
		}
	}

	private async evictIdleOndemandRuntimes(excludeId: string, needMb: number): Promise<number> {
		const candidates = this.db
			.listRuntimes()
			.filter((rt) => {
				if (rt.id === excludeId) return false
				if (rt.residency === 'pinned') return false
				const st = this.getOrInitState(rt.id)
				return st.status === 'ready' && st.activeStreams === 0
			})
			.sort((a, b) => {
				const aTs = Date.parse(this.getOrInitState(a.id).lastUsedAt ?? '') || 0
				const bTs = Date.parse(this.getOrInitState(b.id).lastUsedAt ?? '') || 0
				return aTs - bTs
			})

		let freedMb = 0
		for (const candidate of candidates) {
			if (freedMb >= needMb) break
			this.appendLog(
				candidate.id,
				'system',
				`Evicting idle runtime to free ~${candidate.estResidentMb} MiB`,
			)
			await this.stopRuntime(candidate.id)
			freedMb += Math.max(candidate.estResidentMb, 1)
		}
		return freedMb
	}

	async startRuntime(runtimeId: string, preferredModel?: ModelRow): Promise<PublicRuntime> {
		const runtime = this.db.getRuntime(runtimeId)
		if (!runtime) {
			throw new Error(`Runtime not found: ${runtimeId}`)
		}
		if (!runtime.enabled) {
			throw new Error(`Runtime is disabled: ${runtimeId}`)
		}
		const state = this.getOrInitState(runtimeId)
		if (state.status === 'ready' || state.status === 'busy') {
			return this.getPublicRuntime(runtime)
		}
		const inflight = this.startingRuntimes.get(runtimeId)
		if (inflight) {
			return inflight
		}

		const models = this.db.listModelsByRuntime(runtimeId)
		const primaryModel = preferredModel ?? models[0]
		if (!primaryModel) {
			throw new Error(`Runtime ${runtimeId} has no registered models`)
		}
		const weight = this.db.getWeightAsset(primaryModel.weightAssetId)
		if (!weight) {
			throw new Error(`Weight asset not found for model ${primaryModel.id}`)
		}

		// Register single-flight promise synchronously before any await so concurrent callers share one spawn.
		const startPromise = this.launchRuntime(runtime, state, models, primaryModel, weight).finally(
			() => {
				if (this.startingRuntimes.get(runtimeId) === startPromise) {
					this.startingRuntimes.delete(runtimeId)
				}
			},
		)
		this.startingRuntimes.set(runtimeId, startPromise)
		return startPromise
	}

	private async launchRuntime(
		runtime: RuntimeRow,
		state: LiveRuntimeState,
		models: ModelRow[],
		primaryModel: ModelRow,
		weight: WeightAssetRow,
	): Promise<PublicRuntime> {
		const runtimeId = runtime.id
		state.status = 'starting'
		state.lastError = null
		try {
			await this.enforceMemoryBudget(runtime)
		} catch (error) {
			if (state.status === 'starting') {
				state.status = 'stopped'
			}
			throw error
		}

		const driver = this.drivers.resolve(runtime.driver)
		const weightAbsDir = this.weights.resolveSnapshotDir(weight)

		if (driver.inProcess) {
			state.status = 'ready'
			state.pid = process.pid
			state.vramMb = runtime.estResidentMb
			state.loadedModels = models.map((m) => m.id)
			state.lastUsedAt = new Date(this.now()).toISOString()
			this.appendLog(runtimeId, 'system', `Started in-process ${driver.kind} runtime`)
			return this.getPublicRuntime(runtime)
		}

		const spec = driver.buildLaunchSpec({
			paths: this.paths,
			repoRoot: this.repoRoot,
			runtime,
			primaryModel,
			weightAbsDir,
		})
		this.appendLog(
			runtimeId,
			'system',
			`Launching ${runtime.driver} on ${runtime.host}:${runtime.port}`,
		)

		const proc = this.spawnProcess(spec, (stream, line) => {
			this.appendLog(runtimeId, stream, line)
		})
		state.process = proc
		state.pid = proc.pid

		proc.exited.then((code) => {
			if (state.process === proc) {
				state.process = null
				state.pid = null
				if (state.status !== 'unloading' && state.status !== 'stopped') {
					state.status = 'error'
					state.lastError = `Worker exited unexpectedly with code ${code ?? 'signal'}`
					this.appendLog(runtimeId, 'system', state.lastError)
				}
			}
		})

		const baseUrl = `http://${runtime.host}:${runtime.port}`
		const deadline = this.now() + this.healthTimeoutMs
		while (this.now() < deadline) {
			if (state.process !== proc) {
				throw new Error(state.lastError ?? `Worker ${runtimeId} exited before becoming ready`)
			}
			const health = await this.probeHealth(baseUrl).catch((): HealthProbeResult => ({ ok: false }))
			if (health.ok) {
				state.status = 'ready'
				state.vramMb = health.vramMb ?? runtime.estResidentMb
				state.loadedModels = health.loadedModels ?? models.map((m) => m.id)
				state.lastUsedAt = new Date(this.now()).toISOString()
				this.appendLog(
					runtimeId,
					'system',
					`Runtime ready (loaded: ${state.loadedModels.join(', ')})`,
				)
				return this.getPublicRuntime(runtime)
			}
			await Bun.sleep(this.healthPollMs)
		}

		proc.kill()
		state.process = null
		state.pid = null
		state.status = 'error'
		state.lastError = `Health probe timed out after ${this.healthTimeoutMs} ms`
		throw new Error(state.lastError)
	}

	async stopRuntime(runtimeId: string): Promise<PublicRuntime> {
		const runtime = this.db.getRuntime(runtimeId)
		if (!runtime) {
			throw new Error(`Runtime not found: ${runtimeId}`)
		}
		const state = this.getOrInitState(runtimeId)
		state.status = 'unloading'
		if (state.process) {
			const proc = state.process
			state.process = null
			proc.kill()
			await Promise.race([proc.exited.catch(() => null), Bun.sleep(2000)])
		}
		state.status = 'stopped'
		state.pid = null
		state.vramMb = 0
		state.activeStreams = 0
		state.loadedModels = []
		this.appendLog(runtimeId, 'system', 'Runtime stopped')
		return this.getPublicRuntime(runtime)
	}

	async unloadRuntime(runtimeId: string): Promise<PublicRuntime> {
		const runtime = this.db.getRuntime(runtimeId)
		if (!runtime) {
			throw new Error(`Runtime not found: ${runtimeId}`)
		}
		const state = this.getOrInitState(runtimeId)
		if (state.status === 'stopped') {
			return this.getPublicRuntime(runtime)
		}
		const driver = this.drivers.resolve(runtime.driver)
		const models = this.db.listModelsByRuntime(runtimeId)
		const firstModel = models[0]
		if (driver.unload && firstModel) {
			const weight = this.db.getWeightAsset(firstModel.weightAssetId)
			if (weight) {
				await driver.unload({
					runtime,
					model: firstModel,
					weightAbsDir: this.weights.resolveSnapshotDir(weight),
					baseUrl: `http://${runtime.host}:${runtime.port}`,
				})
			}
		}
		if (runtime.residency === 'exclusive' || !driver.inProcess) {
			return this.stopRuntime(runtimeId)
		}
		state.vramMb = 0
		state.loadedModels = []
		state.status = 'stopped'
		state.pid = null
		this.appendLog(runtimeId, 'system', 'Runtime weights unloaded')
		return this.getPublicRuntime(runtime)
	}

	async restartRuntime(runtimeId: string): Promise<PublicRuntime> {
		await this.stopRuntime(runtimeId)
		return this.startRuntime(runtimeId)
	}

	async stopAll(): Promise<void> {
		for (const rt of this.db.listRuntimes()) {
			const st = this.getOrInitState(rt.id).status
			if (st !== 'stopped') {
				await this.stopRuntime(rt.id)
			}
		}
	}

	async reapIdleRuntimes(): Promise<string[]> {
		const reaped: string[] = []
		const nowMs = this.now()
		for (const rt of this.db.listRuntimes()) {
			if (rt.residency === 'pinned' || rt.idleUnloadSec <= 0) continue
			const state = this.getOrInitState(rt.id)
			if (state.status !== 'ready' || state.activeStreams > 0 || !state.lastUsedAt) continue
			const idleMs = nowMs - Date.parse(state.lastUsedAt)
			if (idleMs >= rt.idleUnloadSec * 1000) {
				this.appendLog(rt.id, 'system', `Idle for ${Math.round(idleMs / 1000)}s; auto-unloading`)
				await this.unloadRuntime(rt.id)
				reaped.push(rt.id)
			}
		}
		return reaped
	}

	async executeOnModel<T>(
		model: ModelRow,
		task: (ctx: DriverCallContext, driver: ReturnType<DriverRegistry['resolve']>) => Promise<T>,
	): Promise<{ result: T; queueMs: number }> {
		const runtime = this.db.getRuntime(model.runtimeId)
		if (!runtime) {
			throw new Error(`Runtime not found: ${model.runtimeId}`)
		}
		const weight = this.db.getWeightAsset(model.weightAssetId)
		if (!weight) {
			throw new Error(`Weight asset not found: ${model.weightAssetId}`)
		}

		const state = this.getOrInitState(runtime.id)
		const enqueuedAt = performance.now()
		const prevTail = state.queueTail
		let release!: () => void
		state.queueTail = new Promise<void>((resolve) => {
			release = resolve
		})

		await prevTail
		const workloadId = `wk_${randomUUID().slice(0, 8)}`
		this.activeWorkloads.set(workloadId, {
			id: workloadId,
			runtimeId: runtime.id,
			modelId: model.id,
			task: model.task,
			startedAtMs: this.now(),
			phase: 'starting',
		})
		try {
			await this.startRuntime(runtime.id, model)
			const queueMs = Math.max(0, performance.now() - enqueuedAt)
			state.status = 'busy'
			const active = this.activeWorkloads.get(workloadId)
			if (active) active.phase = 'inferring'
			const driver = this.drivers.resolve(runtime.driver)
			const callCtx: DriverCallContext = {
				runtime,
				model,
				weightAbsDir: this.weights.resolveSnapshotDir(weight),
				baseUrl: `http://${runtime.host}:${runtime.port}`,
			}
			const result = await task(callCtx, driver)
			state.lastUsedAt = new Date(this.now()).toISOString()
			if (!state.loadedModels.includes(model.id)) {
				state.loadedModels.push(model.id)
			}
			if (!driver.inProcess && state.vramMb <= 0) {
				const health = await this.probeHealth(callCtx.baseUrl).catch(
					(): HealthProbeResult => ({ ok: false }),
				)
				state.vramMb = health.vramMb && health.vramMb > 0 ? health.vramMb : runtime.estResidentMb
			}
			state.status = 'ready'
			return { result, queueMs }
		} catch (error) {
			if (state.status === 'busy') {
				state.status = 'ready'
			}
			throw error
		} finally {
			this.activeWorkloads.delete(workloadId)
			release()
		}
	}

	async acquireStream(model: ModelRow): Promise<StreamLease> {
		const runtime = this.db.getRuntime(model.runtimeId)
		if (!runtime) {
			throw new Error(`Runtime not found: ${model.runtimeId}`)
		}
		const weight = this.db.getWeightAsset(model.weightAssetId)
		if (!weight) {
			throw new Error(`Weight asset not found: ${model.weightAssetId}`)
		}
		await this.startRuntime(runtime.id, model)
		const state = this.getOrInitState(runtime.id)
		const driver = this.drivers.resolve(runtime.driver)
		state.activeStreams += 1
		state.lastUsedAt = new Date(this.now()).toISOString()
		if (!state.loadedModels.includes(model.id)) {
			state.loadedModels.push(model.id)
		}
		const baseUrl = `http://${runtime.host}:${runtime.port}`
		const workloadId = `st_${randomUUID().slice(0, 8)}`
		this.activeWorkloads.set(workloadId, {
			id: workloadId,
			runtimeId: runtime.id,
			modelId: model.id,
			task: model.task,
			startedAtMs: this.now(),
			phase: 'streaming',
		})
		let released = false
		return {
			runtime,
			model,
			weightAbsDir: this.weights.resolveSnapshotDir(weight),
			baseUrl,
			inProcess: Boolean(driver.inProcess),
			release: () => {
				if (released) return
				released = true
				this.activeWorkloads.delete(workloadId)
				state.activeStreams = Math.max(0, state.activeStreams - 1)
				state.lastUsedAt = new Date(this.now()).toISOString()
				if (!driver.inProcess && state.status === 'ready') {
					void this.probeHealth(baseUrl)
						.then((h) => {
							if (h.ok && typeof h.vramMb === 'number' && h.vramMb > 0) {
								state.vramMb = h.vramMb
							}
						})
						.catch(() => undefined)
				}
			},
		}
	}
}

export function defaultSpawnProcess(
	spec: WorkerLaunchSpec,
	onLog: (stream: 'stdout' | 'stderr', line: string) => void,
): ManagedProcess {
	const proc = Bun.spawn(spec.command, {
		cwd: spec.cwd,
		env: { ...process.env, ...spec.env },
		stdout: 'pipe',
		stderr: 'pipe',
	})

	const pump = async (stream: 'stdout' | 'stderr', readable: ReadableStream<Uint8Array> | null) => {
		if (!readable) return
		const reader = readable.getReader()
		const decoder = new TextDecoder()
		let buf = ''
		while (true) {
			const { done, value } = await reader.read()
			if (done) break
			buf += decoder.decode(value, { stream: true })
			const lines = buf.split('\n')
			buf = lines.pop() ?? ''
			for (const line of lines) {
				onLog(stream, line)
			}
		}
		if (buf.trim()) {
			onLog(stream, buf)
		}
	}

	void pump('stdout', proc.stdout)
	void pump('stderr', proc.stderr)

	return {
		pid: proc.pid,
		kill: () => {
			try {
				proc.kill('SIGTERM')
			} catch {
				// Process already gone.
			}
		},
		exited: proc.exited,
	}
}

export async function defaultProbeHealth(baseUrl: string): Promise<HealthProbeResult> {
	const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1000) })
	if (!res.ok) return { ok: false }
	const body = (await res.json().catch(() => ({}))) as {
		status?: string
		loadedModels?: string[]
		vramMb?: number
	}
	return {
		ok: body.status === 'ok',
		loadedModels: Array.isArray(body.loadedModels) ? body.loadedModels.map(String) : undefined,
		vramMb: typeof body.vramMb === 'number' ? body.vramMb : undefined,
	}
}
