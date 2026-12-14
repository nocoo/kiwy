import {
	type LiveHealthResponse,
	type ModelAlias,
	type PublicJobRecord,
	type PublicModel,
	type PublicRuntime,
	type PublicVoiceProfile,
	type SystemResources,
	type UsageEvent,
	type UsageSummaryResponse,
	formatBytes,
} from '@kiwy/shared'
import { Toaster, toast } from '@nocoo/basalt/components/toast'
import { TooltipProvider } from '@nocoo/basalt/components/tooltip'
import { AccentProvider } from '@nocoo/basalt/providers/accent'
import { ThemeProvider } from '@nocoo/basalt/providers/theme'
import { useCallback, useEffect, useState } from 'react'
import { AppFrame } from './components/AppFrame.tsx'
import { kiwyApi } from './services/api-client.ts'
import { type KiwyRoute, parseRoute, routeToPath } from './viewmodels/navigation.state.ts'
import { JobsView } from './views/JobsView.tsx'
import { ModelsView } from './views/ModelsView.tsx'
import { OverviewView } from './views/OverviewView.tsx'
import { PlaygroundView } from './views/PlaygroundView.tsx'
import { UsageView } from './views/UsageView.tsx'
import { VoicesView } from './views/VoicesView.tsx'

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
		} catch (error) {
			toast.danger(error instanceof Error ? error.message : 'Failed to load Kiwy state')
		} finally {
			setLoading(false)
		}
	}, [])

	useEffect(() => {
		void refreshAll()
	}, [refreshAll])

	useEffect(() => {
		const onPop = () => setRoute(parseRoute(window.location.pathname))
		window.addEventListener('popstate', onPop)
		return () => window.removeEventListener('popstate', onPop)
	}, [])

	const navigate = useCallback((next: KiwyRoute) => {
		const nextPath = routeToPath(next)
		if (window.location.pathname !== nextPath) {
			window.history.pushState(null, '', nextPath)
		}
		setRoute(next)
	}, [])

	const handleRunGc = async () => {
		setGcRunning(true)
		try {
			const res = await kiwyApi.runGc()
			toast.success(
				`GC reclaimed ${formatBytes(res.reclaimedBytes)} (${res.orphanBlobsRemoved} blobs, ${res.stagingDirsRemoved} staging)`,
			)
			await refreshAll()
		} catch (error) {
			toast.danger(error instanceof Error ? error.message : 'GC failed')
		} finally {
			setGcRunning(false)
		}
	}

	const handleRuntimeAction = async (
		runtimeId: string,
		action: 'start' | 'stop' | 'restart' | 'unload' | 'smoke',
	) => {
		setBusyId(`${runtimeId}:${action}`)
		try {
			await kiwyApi.runtimeAction(runtimeId, action)
			toast.success(`Runtime ${runtimeId}: ${action} succeeded`)
			await refreshAll()
		} catch (error) {
			toast.danger(error instanceof Error ? error.message : 'Runtime action failed')
		} finally {
			setBusyId(null)
		}
	}

	const handleVerifyWeight = async (assetId: string) => {
		setBusyId(`verify:${assetId}`)
		try {
			const res = await kiwyApi.verifyWeight(assetId)
			if (res.ok) {
				toast.success(`Weight ${assetId} verified intact`)
			} else {
				toast.danger(`Weight ${assetId} corrupted: ${res.reason}`)
			}
			await refreshAll()
		} catch (error) {
			toast.danger(error instanceof Error ? error.message : 'Verify failed')
		} finally {
			setBusyId(null)
		}
	}

	const handleCheckUpdate = async (assetId: string) => {
		setBusyId(`check:${assetId}`)
		try {
			const res = await kiwyApi.checkWeightUpdate(assetId)
			toast.info(
				res.updateAvailable
					? `Update available for ${assetId}: ${res.latestRemoteRevision}`
					: `${assetId} is up to date (${res.activeRevision})`,
			)
			await refreshAll()
		} catch (error) {
			toast.danger(error instanceof Error ? error.message : 'Update check failed')
		} finally {
			setBusyId(null)
		}
	}

	const handleUpgradeWeight = async (assetId: string, newRevision: string, sourceDir: string) => {
		setBusyId(`upgrade:${assetId}`)
		try {
			const res = await kiwyApi.upgradeWeight(assetId, { newRevision, sourceDir })
			toast.success(`Upgraded ${res.weight.id} to ${res.weight.activeRevision}`)
			await refreshAll()
		} catch (error) {
			toast.danger(error instanceof Error ? error.message : 'Upgrade failed')
			throw error
		} finally {
			setBusyId(null)
		}
	}

	const handleDeleteWeight = async (assetId: string) => {
		setBusyId(`delete:${assetId}`)
		try {
			const res = await kiwyApi.deleteWeight(assetId)
			toast.success(`Deleted ${res.assetId}, reclaimed ${formatBytes(res.reclaimedBytes)}`)
			await refreshAll()
		} catch (error) {
			toast.danger(error instanceof Error ? error.message : 'Delete failed')
		} finally {
			setBusyId(null)
		}
	}

	return (
		<ThemeProvider>
			<AccentProvider>
				<TooltipProvider>
					<Toaster />
					<AppFrame
						activeRoute={route}
						version={live?.version ?? '0.1.0'}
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
								onCopyPromptSuccess={() => toast.success('Agent upgrade prompt copied')}
								onRequestDeletePreview={(id) => kiwyApi.getDeletePreview(id)}
								onConfirmDeleteWeight={handleDeleteWeight}
								onSaveAlias={async (alias, target, desc) => {
									await kiwyApi.upsertAlias(alias, target, desc)
									toast.success(`Alias ${alias} -> ${target}`)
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
									toast.success(`Transcribed in ${res.decodeMs.toFixed(1)} ms`)
									void refreshAll()
									return res
								}}
								onRunTts={async (params) => {
									const res = await kiwyApi.runTtsPlayground(params)
									toast.success(`Synthesized ${res.sampleRate} Hz WAV`)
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
									toast.success(`Queued job ${res.job.id}`)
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
										toast.success(`Registered voice ${params.id}`)
										await refreshAll()
									} finally {
										setBusyId(null)
									}
								}}
								onTranscribeVoice={async (voiceId) => {
									setBusyId(`transcribe:${voiceId}`)
									try {
										await kiwyApi.transcribeVoice(voiceId)
										toast.success(`Drafted transcript for ${voiceId} via local STT`)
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
										toast.success(`Updated transcript for ${voiceId}`)
										await refreshAll()
									} finally {
										setBusyId(null)
									}
								}}
								onDeleteVoice={async (voiceId) => {
									setBusyId(`delete:${voiceId}`)
									try {
										await kiwyApi.deleteVoice(voiceId)
										toast.success(`Deleted voice ${voiceId}`)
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
									toast.success(`Submitted longform job ${res.job.id}`)
									await refreshAll()
								}}
								onCancelJob={async (jobId) => {
									await kiwyApi.cancelJob(jobId)
									toast.info(`Cancelled ${jobId}`)
									await refreshAll()
								}}
								onResumeJob={async (jobId) => {
									await kiwyApi.resumeJob(jobId)
									toast.info(`Resumed ${jobId}`)
									await refreshAll()
								}}
								onRefresh={() => void refreshAll()}
							/>
						)}
						{route === 'usage' && (
							<UsageView events={usageEvents} onRefresh={() => void refreshAll()} />
						)}
					</AppFrame>
				</TooltipProvider>
			</AccentProvider>
		</ThemeProvider>
	)
}
