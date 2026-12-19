import { formatBytes } from '@kiwy/shared'

import { KiwyApp, startKiwyServer } from '../server/server.ts'
import { getKiwyVersion } from '../version.ts'
import { runLegacyMigration } from '../weights/legacy-migrator.ts'
import { computeDiskBreakdown } from '../weights/weight-manager.ts'

export interface CliOutput {
	exitCode: number
	stdout: string
	stderr: string
}

export interface RunCliOptions {
	homeDir?: string
	userHomeDir?: string
	mockWorkers?: boolean
	onServeStarted?: (info: { baseUrl: string; port: number; stop: () => Promise<void> }) => void
	waitForShutdown?: (onStop: () => Promise<void>) => Promise<void>
}

function readFlag(args: string[], name: string): string | undefined {
	const idx = args.indexOf(name)
	if (idx < 0) return undefined
	return args[idx + 1]
}

export async function runCli(args: string[], options: RunCliOptions = {}): Promise<CliOutput> {
	const cmd = args[0]
	const out: string[] = []
	const err: string[] = []

	if (!cmd || cmd === '--help' || cmd === '-h' || cmd === 'help') {
		out.push(
			`kiwy v${getKiwyVersion()} — Local STT, TTS & Alignment self-hosted model manager and gateway`,
			'',
			'Usage:',
			'  kiwy --version',
			'  kiwy serve [--port 37070] [--host 127.0.0.1] [--mock] [--static-dir <dir>]',
			'  kiwy status',
			'  kiwy models',
			'  kiwy weights [list|verify <id>|gc|delete <id>]',
			'  kiwy voices',
			'  kiwy smoke [--all|<model-id>]',
			'  kiwy migrate-legacy [--dry-run] [--mode copy|move]',
		)
		return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
	}

	if (cmd === '--version' || cmd === '-v' || cmd === 'version') {
		return { exitCode: 0, stdout: getKiwyVersion(), stderr: '' }
	}

	if (cmd === 'serve') {
		const port = Number(readFlag(args, '--port') ?? process.env.KIWY_DAEMON_PORT ?? 37070)
		const host = readFlag(args, '--host') ?? '127.0.0.1'
		const staticDir = readFlag(args, '--static-dir')
		const mockWorkers = args.includes('--mock') || options.mockWorkers
		const running = startKiwyServer({
			homeDir: options.homeDir,
			host,
			port,
			mockWorkers,
			staticDir,
		})
		out.push(
			`kiwy v${running.app.version} listening on ${running.baseUrl} (mock=${running.app.mockWorkers})`,
		)
		if (options.onServeStarted) {
			options.onServeStarted({
				baseUrl: running.baseUrl,
				port: running.port,
				stop: running.stop,
			})
			return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
		}
		if (options.waitForShutdown) {
			await options.waitForShutdown(() => running.stop())
		}
		return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
	}

	const app = new KiwyApp({
		homeDir: options.homeDir,
		mockWorkers: options.mockWorkers,
	})

	try {
		if (cmd === 'status') {
			const disk = computeDiskBreakdown(app.paths)
			const models = app.db.listModels()
			const taskCounts = new Map<string, number>()
			for (const m of models) {
				taskCounts.set(m.task, (taskCounts.get(m.task) ?? 0) + 1)
			}
			const breakdown =
				taskCounts.size > 0
					? ` (${[...taskCounts.entries()].map(([t, n]) => `${t}=${n}`).join(', ')})`
					: ''
			out.push(
				`Kiwy v${app.version}`,
				`Models:   ${models.length}${breakdown}`,
				`Weights:  ${app.db.listWeightAssets().length} (${formatBytes(disk.weightsBytes)})`,
				`Voices:   ${app.db.listVoiceProfiles().length} (${formatBytes(disk.voicesBytes)})`,
				`Reclaim:  ${formatBytes(disk.reclaimableBytes)} (orphans=${disk.orphanBlobsCount}, staging=${disk.stagingCount})`,
				`Total:    ${formatBytes(disk.totalBytes)}`,
			)
			return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
		}

		if (cmd === 'models') {
			const models = app.db.listModels()
			if (models.length === 0) {
				out.push('No models registered.')
			} else {
				for (const m of models) {
					const aliases = app.db.listAliasesForModel(m.id)
					const aliasStr = aliases.length > 0 ? ` [${aliases.join(', ')}]` : ''
					out.push(`${m.id} (${m.task} / ${m.family})${aliasStr}`)
				}
			}
			return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
		}

		if (cmd === 'weights') {
			const sub = args[1] ?? 'list'
			if (sub === 'list') {
				const list = app.db.listWeightAssets()
				if (list.length === 0) {
					out.push('No weight assets installed.')
				} else {
					for (const w of list) {
						out.push(`${w.id}\t${w.activeRevision}\t${formatBytes(w.sizeBytes)}\t${w.status}`)
					}
				}
				return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
			}
			if (sub === 'verify') {
				const id = args[2]
				if (!id) {
					err.push('Usage: kiwy weights verify <asset-id>')
					return { exitCode: 1, stdout: '', stderr: err.join('\n') }
				}
				const res = app.weights.verifyWeight(id)
				out.push(`${res.assetId}: ${res.ok ? 'OK' : `FAILED (${res.reason})`}`)
				return { exitCode: res.ok ? 0 : 1, stdout: out.join('\n'), stderr: '' }
			}
			if (sub === 'gc') {
				const gc = app.weights.runGc()
				out.push(
					`GC reclaimed ${formatBytes(gc.reclaimedBytes)} (orphanBlobs=${gc.orphanBlobsRemoved}, staging=${gc.stagingDirsRemoved})`,
				)
				return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
			}
			if (sub === 'delete') {
				const id = args[2]
				if (!id) {
					err.push('Usage: kiwy weights delete <asset-id>')
					return { exitCode: 1, stdout: '', stderr: err.join('\n') }
				}
				const res = await app.weights.deleteWeight(id)
				out.push(`Deleted ${res.assetId}, reclaimed ${formatBytes(res.reclaimedBytes)}`)
				return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
			}
		}

		if (cmd === 'voices') {
			const voices = app.voices.listVoices()
			if (voices.length === 0) {
				out.push('No voice profiles registered.')
			} else {
				for (const v of voices) {
					out.push(`${v.id}\t${v.language}\t${v.sampleRate}Hz\t${v.durationMs}ms`)
				}
			}
			return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
		}

		if (cmd === 'smoke') {
			const target = args[1]
			const modelIds =
				!target || target === '--all' ? app.db.listModels().map((m) => m.id) : [target]
			for (const id of modelIds) {
				const res = await app.runSmokeForModel(id)
				out.push(`[PASS] ${res.modelId} (${res.task}) ${res.decodeMs.toFixed(1)}ms — ${res.detail}`)
			}
			return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
		}

		if (cmd === 'migrate-legacy') {
			const dryRun = args.includes('--dry-run') || !args.includes('--execute')
			const modeFlag = readFlag(args, '--mode')
			const mode = modeFlag === 'move' ? 'move' : 'copy'
			const report = runLegacyMigration(app.db, app.weights, app.voices, {
				dryRun,
				mode,
				userHomeDir: options.userHomeDir,
			})
			out.push(
				`Legacy Migration (${report.dryRun ? 'DRY RUN' : `EXECUTED mode=${report.mode}`})`,
				`Total migratable: ${formatBytes(report.totalMigratableBytes)} | Migrated: ${report.migratedCount}`,
			)
			for (const item of report.items) {
				out.push(
					`  [${item.action}] ${item.kind.padEnd(6)} ${item.assetId.padEnd(36)} ${formatBytes(item.sizeBytes).padStart(10)}  (${item.sourceLabel})`,
				)
			}
			return { exitCode: 0, stdout: out.join('\n'), stderr: '' }
		}

		err.push(`Unknown command: ${cmd}`)
		return { exitCode: 1, stdout: '', stderr: err.join('\n') }
	} finally {
		await app.close()
	}
}
