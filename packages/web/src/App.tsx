import {
	formatBytes,
	type LiveHealthResponse,
	type ModelAlias,
	type PublicJobRecord,
	type PublicModel,
	type PublicRuntime,
	type PublicVoiceProfile,
	type SystemResources,
	type SystemTelemetryResponse,
	type UsageEvent,
	type UsageSummaryResponse,
} from '@kiwy/shared'
import { Toaster } from '@nocoo/basalt/components/toast'
import { TooltipProvider } from '@nocoo/basalt/components/tooltip'
import {
	ArrowUpCircle,
	CheckCircle2,
	Copy,
	Link2,
	ListChecks,
	Mic,
	Play,
	RefreshCw,
	ShieldAlert,
	ShieldCheck,
	Sparkles,
	Square,
	Trash2,
	Volume2,
	Zap,
} from '@nocoo/basalt/icons'
import { AccentProvider } from '@nocoo/basalt/providers/accent'
import { ThemeProvider } from '@nocoo/basalt/providers/theme'
import { useCallback, useEffect, useRef, useState } from 'react'

import rootPkg from '../../../package.json'
import { AppFrame } from './components/AppFrame.tsx'
import { notify } from './components/notify.tsx'
import { kiwyApi } from './services/api-client.ts'
import { type KiwyRoute, parseRoute, routeToPath } from './viewmodels/navigation.state.ts'
import { buildRuntimeStatusSignature } from './viewmodels/resources.state.ts'
import { JobsView } from './views/JobsView.tsx'
import { ModelsView } from './views/ModelsView.tsx'
import { OverviewView } from './views/OverviewView.tsx'
import { PlaygroundView } from './views/PlaygroundView.tsx'
import { ResourcesView } from './views/ResourcesView.tsx'
import { UsageView } from './views/UsageView.tsx'
import { VoicesView } from './views/VoicesView.tsx'

const RUNTIME_REFRESH_INTERVAL_MS = 5000

export function App() {
	const [route, setRoute] = useState<KiwyRoute>(() => parseRoute(window.location.pathname))
	const [collapsed, setCollapsed] = useState(false)
	const [loading, setLoading] = useState(true)
	const [busyId, setBusyId] = useState<string | null>(null)
	const [gcRunning, setGcRunning] = useState(false)

	const [live, setLive] = useState<LiveHealthResponse | null>(null)
	const [resources, setResources] = useState<SystemResources | null>(null)
	const [models, setModels] = useState<PublicModel[]>([])
	const [aliases, setAliases] = useState<ModelAlias[]>([])
	const [runtimes, setRuntimes] = useState<PublicRuntime[]>([])
	const [voices, setVoices] = useState<PublicVoiceProfile[]>([])
	const [jobs, setJobs] = useState<PublicJobRecord[]>([])
	const [usageSummary, setUsageSummary] = useState<UsageSummaryResponse | null>(null)
	const [usageEvents, setUsageEvents] = useState<UsageEvent[]>([])
	const [telemetry, setTelemetry] = useState<SystemTelemetryResponse | null>(null)
	const runtimeRefreshInFlightRef = useRef(false)
	const lastRuntimeSigRef = useRef('')

	const refreshRuntimeState = useCallback(async () => {
		if (runtimeRefreshInFlightRef.current) return
		runtimeRefreshInFlightRef.current = true
		try {
			const [modRes, rtRes] = await Promise.all([
				kiwyApi.fetchModelsAndAliases(),
				kiwyApi.fetchRuntimes(),
			])
			const prevSig = lastRuntimeSigRef.current
			const nextSig = buildRuntimeStatusSignature(rtRes.runtimes)
			setModels(modRes.models)
			setAliases(modRes.aliases)
			setRuntimes(rtRes.runtimes)
			lastRuntimeSigRef.current = nextSig
			if (prevSig && nextSig !== prevSig) {
				const sysRes = await kiwyApi.fetchSystemResources()
				setResources(sysRes)
			}
		} catch {
			// Keep last runtime snapshot during transient poll errors
		} finally {
			runtimeRefreshInFlightRef.current = false
		}
	}, [])

	const pollTelemetry = useCallback(async () => {
		try {
			const next = await kiwyApi.fetchSystemTelemetry()
			setTelemetry(next)
			const nextSig = buildRuntimeStatusSignature(
				next.runtimes.map((rt) => ({ id: rt.runtimeId, status: rt.status })),
			)
			if (lastRuntimeSigRef.current && nextSig !== lastRuntimeSigRef.current) {
				void refreshRuntimeState()
			}
		} catch {
			// Keep last telemetry snapshot during transient poll errors
		}
	}, [refreshRuntimeState])

	const refreshAll = useCallback(async () => {
		setLoading(true)
		try {
			const [liveRes, sysRes, modRes, rtRes, voiceRes, jobRes, sumRes, evRes] = await Promise.all([
				kiwyApi.fetchLive(),
				kiwyApi.fetchSystemResources(),
				kiwyApi.fetchModelsAndAliases(),
				kiwyApi.fetchRuntimes(),
				kiwyApi.fetchVoices(),
				kiwyApi.fetchJobs(),
				kiwyApi.fetchUsageSummary(),
				kiwyApi.fetchUsageEvents(100),
			])
			setLive(liveRes)
			setResources(sysRes)
			setModels(modRes.models)
			setAliases(modRes.aliases)
			setRuntimes(rtRes.runtimes)
			setVoices(voiceRes.voices)
			setJobs(jobRes.jobs)
			setUsageSummary(sumRes)
			setUsageEvents(evRes.events)
			lastRuntimeSigRef.current = buildRuntimeStatusSignature(rtRes.runtimes)
		} catch (error) {
			notify.danger('Failed to load Kiwy state', {
				description: error instanceof Error ? error.message : undefined,
			})
		} finally {
			setLoading(false)
		}
	}, [])

	useEffect(() => {
		void refreshAll()
	}, [refreshAll])

	useEffect(() => {
		const timer = window.setInterval(() => {
			if (!document.hidden) {
				void refreshRuntimeState()
			}
		}, RUNTIME_REFRESH_INTERVAL_MS)
		const onVisibility = () => {
			if (!document.hidden) {
				void refreshRuntimeState()
			}
		}
		document.addEventListener('visibilitychange', onVisibility)
		return () => {
			window.clearInterval(timer)
			document.removeEventListener('visibilitychange', onVisibility)
		}
	}, [refreshRuntimeState])

	useEffect(() => {
		const onPop = () => setRoute(parseRoute(window.location.pathname))
		window.addEventListener('popstate', onPop)
		return () => window.removeEventListener('popstate', onPop)
	}, [])

	const navigate = useCallback(
		(next: KiwyRoute) => {
			const nextPath = routeToPath(next)
			if (window.location.pathname !== nextPath) {
				window.history.pushState(null, '', nextPath)
			}
			setRoute(next)
			if (next === 'overview' || next === 'models') {
				void refreshRuntimeState()
			}
		},
		[refreshRuntimeState],
	)

	const handleRunGc = async () => {
		setGcRunning(true)
		try {
			const res = await kiwyApi.runGc()
			notify.success(`GC reclaimed ${formatBytes(res.reclaimedBytes)}`, {
				description: `${res.orphanBlobsRemoved} blobs, ${res.stagingDirsRemoved} staging`,
				icon: Trash2,
			})
			await refreshAll()
		} catch (error) {
			notify.danger('GC failed', {
				description: error instanceof Error ? error.message : undefined,
			})
		} finally {
			setGcRunning(false)
		}
	}

	const handleRuntimeAction = async (
		runtimeId: string,
		action: 'start' | 'stop' | 'restart' | 'unload' | 'smoke',
	) => {
		setBusyId(`${runtimeId}:${action}`)
		const actionIcon =
			action === 'smoke'
				? Zap
				: action === 'start'
					? Play
					: action === 'restart'
						? RefreshCw
						: Square
		try {
			await kiwyApi.runtimeAction(runtimeId, action)
			notify.success(`Runtime ${runtimeId}: ${action} succeeded`, { icon: actionIcon })
			await refreshAll()
		} catch (error) {
			notify.danger(`Runtime ${runtimeId}: ${action} failed`, {
				description: error instanceof Error ? error.message : undefined,
			})
		} finally {
			setBusyId(null)
		}
	}

	const handleVerifyWeight = async (assetId: string) => {
		setBusyId(`verify:${assetId}`)
		try {
			const res = await kiwyApi.verifyWeight(assetId)
			if (res.ok) {
				notify.success(`Weight ${assetId} verified intact`, { icon: ShieldCheck })
			} else {
				notify.danger(`Weight ${assetId} corrupted`, {
					description: res.reason ?? undefined,
					icon: ShieldAlert,
				})
			}
			await refreshAll()
		} catch (error) {
			notify.danger('Verify failed', {
				description: error instanceof Error ? error.message : undefined,
				icon: ShieldAlert,
			})
		} finally {
			setBusyId(null)
		}
	}

	const handleCheckUpdate = async (assetId: string) => {
		setBusyId(`check:${assetId}`)
		try {
			const res = await kiwyApi.checkWeightUpdate(assetId)
			if (res.updateAvailable) {
				notify.warning(`Update available for ${assetId}`, {
					description: `${res.activeRevision} → ${res.latestRemoteRevision}`,
					icon: ArrowUpCircle,
				})
			} else {
				notify.success(`${assetId} is up to date`, {
					description: `Active revision: ${res.activeRevision}`,
					icon: CheckCircle2,
				})
			}
			await refreshAll()
		} catch (error) {
			notify.danger('Update check failed', {
				description: error instanceof Error ? error.message : undefined,
			})
		} finally {
			setBusyId(null)
		}
	}

	const handleUpgradeWeight = async (assetId: string, newRevision: string, sourceDir: string) => {
		setBusyId(`upgrade:${assetId}`)
		try {
			const res = await kiwyApi.upgradeWeight(assetId, { newRevision, sourceDir })
			notify.success(`Upgraded ${res.weight.id}`, {
				description: `Active revision: ${res.weight.activeRevision}`,
				icon: ArrowUpCircle,
			})
			await refreshAll()
		} catch (error) {
			notify.danger('Upgrade failed', {
				description: error instanceof Error ? error.message : undefined,
			})
			throw error
		} finally {
			setBusyId(null)
		}
	}

	const handleDeleteWeight = async (assetId: string) => {
		setBusyId(`delete:${assetId}`)
		try {
			const res = await kiwyApi.deleteWeight(assetId)
			notify.success(`Deleted ${res.assetId}`, {
				description: `Reclaimed ${formatBytes(res.reclaimedBytes)}`,
				icon: Trash2,
			})
			await refreshAll()
		} catch (error) {
			notify.danger('Delete failed', {
				description: error instanceof Error ? error.message : undefined,
			})
		} finally {
			setBusyId(null)
		}
	}

	return (
		<ThemeProvider>
			<AccentProvider>
				<TooltipProvider>
					<Toaster
						position="bottom-right"
						toastOptions={{
							unstyled: true,
							classNames: {
								toast:
									'basalt-ui basalt-toast flex w-full items-center gap-2.5 rounded-basalt-md border border-basalt-border bg-basalt-popover px-3 py-2.5 text-basalt-sm leading-snug text-basalt-foreground shadow-basalt-floating [&_[data-content]]:min-w-0 [&_[data-content]]:flex-1',
								icon: 'flex size-5 shrink-0 items-center justify-center',
								title: 'text-basalt-sm font-medium leading-snug',
								description: 'mt-0.5 text-basalt-xs leading-normal text-basalt-muted-foreground',
								closeButton:
									'basalt-action basalt-action-icon order-last inline-flex shrink-0 cursor-pointer items-center justify-center rounded-basalt-sm text-basalt-muted-foreground hover:bg-basalt-hover hover:text-basalt-foreground',
							},
						}}
					/>
					<AppFrame
						activeRoute={route}
						version={live?.version ?? rootPkg.version}
						mockWorkers={live?.mockWorkers ?? false}
						collapsed={collapsed}
						onCollapsedChange={setCollapsed}
						onNavigate={navigate}
					>
						{route === 'overview' && (
							<OverviewView
								resources={resources}
								models={models}
								aliases={aliases}
								runtimes={runtimes}
								usage={usageSummary}
								loading={loading}
								gcRunning={gcRunning}
								onRefresh={() => void refreshAll()}
								onRunGc={() => void handleRunGc()}
								onGoToModels={() => navigate('models')}
							/>
						)}
						{route === 'models' && (
							<ModelsView
								models={models}
								aliases={aliases}
								runtimes={runtimes}
								busyId={busyId}
								onRuntimeAction={handleRuntimeAction}
								onVerifyWeight={handleVerifyWeight}
								onCheckUpdate={handleCheckUpdate}
								onUpgradeWeight={handleUpgradeWeight}
								onCopyPromptSuccess={() =>
									notify.success('Agent upgrade prompt copied', { icon: Copy })
								}
								onRequestDeletePreview={(id) => kiwyApi.getDeletePreview(id)}
								onConfirmDeleteWeight={handleDeleteWeight}
								onSaveAlias={async (alias, target, desc) => {
									await kiwyApi.upsertAlias(alias, target, desc)
									notify.success(`Alias ${alias} → ${target}`, { icon: Link2 })
									await refreshAll()
								}}
							/>
						)}
						{route === 'playground' && (
							<PlaygroundView
								models={models}
								voices={voices}
								onRunStt={async (params) => {
									const res = await kiwyApi.runSttPlayground(params)
									notify.success(`Transcribed in ${res.decodeMs.toFixed(1)} ms`, { icon: Mic })
									void refreshAll()
									return res
								}}
								onRunTts={async (params) => {
									const res = await kiwyApi.runTtsPlayground(params)
									notify.success(`Synthesized ${res.sampleRate} Hz WAV`, { icon: Volume2 })
									void refreshAll()
									return res
								}}
								onSubmitLongform={async ({ model, voice, input }) => {
									const res = await kiwyApi.submitLongformJob({
										model,
										voice,
										verifySttModel: 'stt/default',
										preset: 'podcast-target-v2',
										input,
									})
									notify.success(`Queued job ${res.job.id}`, { icon: ListChecks })
									await refreshAll()
									navigate('jobs')
								}}
							/>
						)}
						{route === 'voices' && (
							<VoicesView
								voices={voices}
								busyId={busyId}
								onUploadVoice={async (params) => {
									setBusyId('voice:upload')
									try {
										await kiwyApi.uploadVoice(params)
										notify.success(`Registered voice ${params.id}`, { icon: Mic })
										await refreshAll()
									} finally {
										setBusyId(null)
									}
								}}
								onTranscribeVoice={async (voiceId) => {
									setBusyId(`transcribe:${voiceId}`)
									try {
										await kiwyApi.transcribeVoice(voiceId)
										notify.success(`Drafted transcript for ${voiceId} via local STT`, {
											icon: Sparkles,
										})
										await refreshAll()
									} finally {
										setBusyId(null)
									}
								}}
								onSaveTranscript={async (voiceId, referenceText, verified) => {
									setBusyId(`save:${voiceId}`)
									try {
										await kiwyApi.updateVoice(voiceId, {
											referenceText,
											transcriptVerified: verified,
										})
										notify.success(`Updated transcript for ${voiceId}`, { icon: CheckCircle2 })
										await refreshAll()
									} finally {
										setBusyId(null)
									}
								}}
								onDeleteVoice={async (voiceId) => {
									setBusyId(`delete:${voiceId}`)
									try {
										await kiwyApi.deleteVoice(voiceId)
										notify.success(`Deleted voice ${voiceId}`, { icon: Trash2 })
										await refreshAll()
									} finally {
										setBusyId(null)
									}
								}}
							/>
						)}
						{route === 'jobs' && (
							<JobsView
								models={models}
								voices={voices}
								jobs={jobs}
								onSubmitJob={async (params) => {
									const res = await kiwyApi.submitLongformJob(params)
									notify.success(`Submitted longform job ${res.job.id}`, { icon: ListChecks })
									await refreshAll()
								}}
								onCancelJob={async (jobId) => {
									await kiwyApi.cancelJob(jobId)
									notify.warning(`Cancelled ${jobId}`, { icon: Square })
									await refreshAll()
								}}
								onResumeJob={async (jobId) => {
									await kiwyApi.resumeJob(jobId)
									notify.info(`Resumed ${jobId}`, { icon: Play })
									await refreshAll()
								}}
								onRefresh={() => void refreshAll()}
							/>
						)}
						{route === 'usage' && (
							<UsageView events={usageEvents} onRefresh={() => void refreshAll()} />
						)}
						{route === 'resources' && (
							<ResourcesView
								telemetry={telemetry}
								busyId={busyId}
								onPollTelemetry={pollTelemetry}
								onRuntimeAction={async (runtimeId, action) => {
									await handleRuntimeAction(runtimeId, action)
									await pollTelemetry()
								}}
							/>
						)}
					</AppFrame>
				</TooltipProvider>
			</AccentProvider>
		</ThemeProvider>
	)
}
