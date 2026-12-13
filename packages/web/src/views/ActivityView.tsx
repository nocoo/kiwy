import {
	type PublicJobRecord,
	type PublicModel,
	type PublicVoiceProfile,
	type UsageEvent,
	formatDurationMs,
	formatRtfx,
} from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import {
	ANIMATION_PROPS,
	AXIS_CONFIG,
	ChartFrame,
	GRID_PROPS,
	RESPONSIVE_CONTAINER_PROPS,
	chart,
	chartTooltipProps,
} from '@nocoo/basalt/components/chart'
import { Empty } from '@nocoo/basalt/components/empty'
import { Input } from '@nocoo/basalt/components/input'
import { Label } from '@nocoo/basalt/components/label'
import { LayerCard } from '@nocoo/basalt/components/layer-card'
import { Progress } from '@nocoo/basalt/components/progress'
import {
	Select,
	SelectContent,
	SelectItem,
	SelectTrigger,
	SelectValue,
} from '@nocoo/basalt/components/select'
import {
	Table,
	TableBody,
	TableCell,
	TableHead,
	TableHeader,
	TableRow,
} from '@nocoo/basalt/components/table'
import { Textarea } from '@nocoo/basalt/components/textarea'
import { Play, RefreshCw, Square } from '@nocoo/basalt/icons'
import { useState } from 'react'
import {
	CartesianGrid,
	Legend,
	Line,
	LineChart,
	ResponsiveContainer,
	Tooltip,
	XAxis,
	YAxis,
} from 'recharts'
import { CardHeading } from '../components/CardHeading.tsx'
import { WorkspacePageHeader } from '../components/WorkspacePageHeader.tsx'
import {
	type UsageFilterState,
	buildUsageTimeSeries,
	computeJobProgressPercent,
	filterUsageEvents,
	jobStatusTone,
} from '../viewmodels/activity.state.ts'
import {
	formatJobStatusLabel,
	formatRequestOutcome,
	formatWarningLabel,
	requestOutcomeTone,
} from '../viewmodels/badge-format.state.ts'

const MODEL_LINE_COLORS = [
	chart.primary,
	chart.rose,
	chart.green,
	chart.amber,
	chart.purple,
	chart.teal,
	chart.orange,
	chart.indigo,
] as const

export function ActivityView({
	models,
	voices,
	jobs,
	events,
	onSubmitJob,
	onCancelJob,
	onResumeJob,
	onRefresh,
}: {
	models: readonly PublicModel[]
	voices: readonly PublicVoiceProfile[]
	jobs: readonly PublicJobRecord[]
	events: readonly UsageEvent[]
	onSubmitJob: (params: {
		model: string
		voice?: string
		verifySttModel?: string
		preset: 'raw' | 'podcast-target-v2'
		input: string
	}) => Promise<void>
	onCancelJob: (jobId: string) => Promise<void>
	onResumeJob: (jobId: string) => Promise<void>
	onRefresh: () => void
}) {
	const ttsModels = models.filter((m) => m.task === 'tts')
	const sttModels = models.filter((m) => m.task === 'stt')

	const [jobModel, setJobModel] = useState(ttsModels[0]?.id ?? 'tts/default')
	const [jobVoice, setJobVoice] = useState(voices[0]?.id ?? '')
	const [verifyStt, setVerifyStt] = useState(sttModels[0]?.id ?? 'stt/default')
	const [script, setScript] = useState(
		'第一段：欢迎来到 Kiwy 本地语音播客流水线。第二段：每个分段都会保存断点产物，并自动调用本地 STT 质检。',
	)
	const [submitting, setSubmitting] = useState(false)
	const [usageFilter, setUsageFilter] = useState<UsageFilterState>({
		modelId: 'all',
		caller: '',
		status: 'all',
	})

	const visibleEvents = filterUsageEvents(events, usageFilter)
	const timeSeries = buildUsageTimeSeries(visibleEvents)

	const handleSubmit = async () => {
		if (!script.trim()) return
		setSubmitting(true)
		try {
			await onSubmitJob({
				model: jobModel || 'tts/default',
				voice: jobVoice || undefined,
				verifySttModel: verifyStt === 'none' ? undefined : verifyStt,
				preset: 'podcast-target-v2',
				input: script,
			})
		} finally {
			setSubmitting(false)
		}
	}

	return (
		<>
			<WorkspacePageHeader
				title="Longform Jobs & Usage Audit"
				description="Queue multi-segment TTS jobs with local STT self-verification and audit every gateway invocation."
				actions={
					<Button variant="outline" size="sm" onClick={onRefresh}>
						<RefreshCw className="size-4" />
						Refresh
					</Button>
				}
			/>

			<LayerCard>
				<CardHeading
					title="Submit Longform TTS Job"
					description="Chunks scripts, writes resumable segment checkpoints, and verifies output with local STT."
				/>
				<LayerCard.Body className="space-y-4">
					<div className="grid grid-cols-1 gap-4 md:grid-cols-3">
						<div className="flex flex-col gap-1.5">
							<Label>TTS Model</Label>
							<Select value={jobModel} onValueChange={setJobModel}>
								<SelectTrigger>
									<SelectValue />
								</SelectTrigger>
								<SelectContent>
									<SelectItem value="tts/default">tts/default</SelectItem>
									{ttsModels.map((m) => (
										<SelectItem key={m.id} value={m.id}>
											{m.displayName}
										</SelectItem>
									))}
								</SelectContent>
							</Select>
						</div>
						<div className="flex flex-col gap-1.5">
							<Label>Reference Voice</Label>
							<Select value={jobVoice} onValueChange={setJobVoice}>
								<SelectTrigger>
									<SelectValue placeholder="Voice profile" />
								</SelectTrigger>
								<SelectContent>
									{voices.map((v) => (
										<SelectItem key={v.id} value={v.id}>
											{v.displayName}
										</SelectItem>
									))}
								</SelectContent>
							</Select>
						</div>
						<div className="flex flex-col gap-1.5">
							<Label>Local STT Self-Verification</Label>
							<Select value={verifyStt} onValueChange={setVerifyStt}>
								<SelectTrigger>
									<SelectValue />
								</SelectTrigger>
								<SelectContent>
									<SelectItem value="none">Disabled</SelectItem>
									<SelectItem value="stt/default">stt/default</SelectItem>
									{sttModels.map((m) => (
										<SelectItem key={m.id} value={m.id}>
											{m.displayName}
										</SelectItem>
									))}
								</SelectContent>
							</Select>
						</div>
					</div>
					<Textarea rows={3} value={script} onChange={(e) => setScript(e.target.value)} />
					<div className="flex justify-end">
						<Button onClick={() => void handleSubmit()} loading={submitting}>
							<Play className="size-4" />
							Submit Longform Job
						</Button>
					</div>
				</LayerCard.Body>
			</LayerCard>

			<LayerCard>
				<CardHeading
					title="Async Job Queue"
					description="Segment progress, artifacts, and resumable checkpoints."
				/>
				<LayerCard.Body className="space-y-2">
					{jobs.length === 0 ? (
						<Empty
							size="sm"
							title="No jobs yet"
							description="Submitted longform jobs appear here."
						/>
					) : (
						jobs.map((job) => {
							const pct = computeJobProgressPercent(job)
							return (
								<div
									key={job.id}
									className="flex flex-col gap-2 rounded-basalt-md border border-basalt-border/60 bg-basalt-background/40 px-3 py-2.5 text-basalt-sm"
									data-testid={`job-row-${job.id}`}
								>
									<div className="flex flex-wrap items-center justify-between gap-2">
										<div className="flex items-center gap-2">
											<span className="font-mono font-medium">{job.id}</span>
											<Badge tone={jobStatusTone(job.status)} dot>
												{formatJobStatusLabel(job.status)}
											</Badge>
											<span className="text-basalt-xs text-basalt-muted-foreground tabular-nums">
												{job.modelId} · {job.completedSegments}/{job.totalSegments} segments
											</span>
										</div>
										<div className="flex items-center gap-2">
											{job.artifacts.includes('master.wav') && (
												<a
													href={`/api/jobs/${encodeURIComponent(job.id)}/artifacts/master.wav`}
													target="_blank"
													rel="noreferrer"
													className="text-basalt-xs font-medium text-basalt-primary underline-offset-2 hover:underline"
												>
													master.wav
												</a>
											)}
											{job.artifacts.includes('verify.json') && (
												<a
													href={`/api/jobs/${encodeURIComponent(job.id)}/artifacts/verify.json`}
													target="_blank"
													rel="noreferrer"
													className="text-basalt-xs font-medium text-basalt-primary underline-offset-2 hover:underline"
												>
													verify.json
												</a>
											)}
											{job.status === 'running' && (
												<Button
													size="sm"
													variant="outline"
													onClick={() => void onCancelJob(job.id)}
												>
													<Square className="size-3.5" />
													Cancel
												</Button>
											)}
											{(job.status === 'failed' || job.status === 'cancelled') && (
												<Button
													size="sm"
													variant="outline"
													onClick={() => void onResumeJob(job.id)}
												>
													<Play className="size-3.5" />
													Resume
												</Button>
											)}
										</div>
									</div>
									<Progress value={pct} />
								</div>
							)
						})
					)}
				</LayerCard.Body>
			</LayerCard>

			{timeSeries.points.length > 0 && (
				<LayerCard>
					<CardHeading
						title="Calls by Model Over Time"
						description="Per-model invocation timeline color-coded by logical model."
					/>
					<LayerCard.Body>
						<ChartFrame ariaLabel="Calls by model over time" size="md">
							<ResponsiveContainer {...RESPONSIVE_CONTAINER_PROPS}>
								<LineChart
									data={timeSeries.points}
									margin={{ top: 8, right: 16, left: 0, bottom: 0 }}
								>
									<CartesianGrid {...GRID_PROPS} vertical={false} />
									<XAxis dataKey="time" {...AXIS_CONFIG} />
									<YAxis {...AXIS_CONFIG} allowDecimals={false} width={36} />
									<Tooltip {...chartTooltipProps({ cursor: 'line' })} />
									<Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
									{timeSeries.modelIds.map((modelId, index) => (
										<Line
											key={modelId}
											type="monotone"
											dataKey={modelId}
											name={modelId}
											stroke={MODEL_LINE_COLORS[index % MODEL_LINE_COLORS.length]}
											strokeWidth={2}
											dot={{ r: 3 }}
											activeDot={{ r: 5 }}
											{...ANIMATION_PROPS}
										/>
									))}
								</LineChart>
							</ResponsiveContainer>
						</ChartFrame>
					</LayerCard.Body>
				</LayerCard>
			)}

			<LayerCard>
				<CardHeading
					title={`Request Audit Log (${visibleEvents.length})`}
					description="Every gateway call with caller, latency, RTFx, and capability warnings."
				/>
				<LayerCard.Body className="space-y-3 overflow-x-auto">
					<div className="flex flex-wrap items-center gap-2">
						<Input
							value={usageFilter.caller}
							onChange={(e) => setUsageFilter((prev) => ({ ...prev, caller: e.target.value }))}
							placeholder="Filter caller"
							aria-label="Filter by caller"
							className="w-44"
						/>
						<Select
							value={usageFilter.status}
							onValueChange={(v) =>
								setUsageFilter((prev) => ({ ...prev, status: v as UsageFilterState['status'] }))
							}
						>
							<SelectTrigger className="w-36" aria-label="Filter by status">
								<SelectValue />
							</SelectTrigger>
							<SelectContent>
								<SelectItem value="all">All Status</SelectItem>
								<SelectItem value="ok">OK</SelectItem>
								<SelectItem value="error">Error</SelectItem>
							</SelectContent>
						</Select>
					</div>
					<Table density="compact">
						<TableHeader>
							<TableRow>
								<TableHead>Model</TableHead>
								<TableHead>Caller</TableHead>
								<TableHead>Status</TableHead>
								<TableHead textAlign="end">Audio</TableHead>
								<TableHead textAlign="end">Decode · RTFx</TableHead>
								<TableHead>Warnings</TableHead>
							</TableRow>
						</TableHeader>
						<TableBody>
							{visibleEvents.map((ev) => (
								<TableRow key={ev.id}>
									<TableCell className="align-middle whitespace-nowrap">
										<div className="flex flex-col">
											<span className="font-mono text-basalt-xs font-medium">{ev.modelId}</span>
											{ev.aliasUsed && (
												<span className="font-mono text-basalt-xs text-basalt-muted-foreground">
													via {ev.aliasUsed}
												</span>
											)}
										</div>
									</TableCell>
									<TableCell className="align-middle whitespace-nowrap font-mono text-basalt-xs">
										{ev.caller}
									</TableCell>
									<TableCell className="align-middle">
										<Badge tone={requestOutcomeTone(ev.status)}>
											{formatRequestOutcome(ev.status, ev.httpStatus)}
										</Badge>
									</TableCell>
									<TableCell
										textAlign="end"
										className="align-middle whitespace-nowrap font-mono text-basalt-xs tabular-nums"
									>
										{formatDurationMs(ev.audioDurationMs)}
									</TableCell>
									<TableCell
										textAlign="end"
										className="align-middle whitespace-nowrap font-mono text-basalt-xs tabular-nums"
									>
										{ev.decodeMs ? `${ev.decodeMs.toFixed(1)} ms` : '—'} · {formatRtfx(ev.rtfx)}
									</TableCell>
									<TableCell className="align-middle">
										<div className="flex flex-wrap items-center gap-1">
											{ev.warnings.map((w) => (
												<Badge key={w} tone="warning">
													{formatWarningLabel(w)}
												</Badge>
											))}
										</div>
									</TableCell>
								</TableRow>
							))}
						</TableBody>
					</Table>
				</LayerCard.Body>
			</LayerCard>
		</>
	)
}
