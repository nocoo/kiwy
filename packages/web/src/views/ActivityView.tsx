import {
	type PublicJobRecord,
	type PublicModel,
	type PublicVoiceProfile,
	type UsageEvent,
	type UsageSummaryResponse,
	formatDurationMs,
	formatRtfx,
} from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import {
	ANIMATION_PROPS,
	AXIS_CONFIG,
	BAR_RADIUS,
	ChartFrame,
	GRID_PROPS,
	RESPONSIVE_CONTAINER_PROPS,
	chart,
} from '@nocoo/basalt/components/chart'
import { Input } from '@nocoo/basalt/components/input'
import { Label } from '@nocoo/basalt/components/label'
import { LayerCard } from '@nocoo/basalt/components/layer-card'
import { PageHeader } from '@nocoo/basalt/components/page-header'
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
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import {
	type UsageFilterState,
	buildUsageChartPoints,
	computeJobProgressPercent,
	filterUsageEvents,
	jobStatusTone,
} from '../viewmodels/activity.state.ts'

export function ActivityView({
	models,
	voices,
	jobs,
	events,
	summary,
	onSubmitJob,
	onCancelJob,
	onResumeJob,
	onRefresh,
}: {
	models: readonly PublicModel[]
	voices: readonly PublicVoiceProfile[]
	jobs: readonly PublicJobRecord[]
	events: readonly UsageEvent[]
	summary: UsageSummaryResponse | null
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
	const chartData = buildUsageChartPoints(summary)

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
		<div className="flex flex-col gap-6">
			<PageHeader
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
				<LayerCard.Header divided>
					<div>
						<LayerCard.Title>Submit Longform TTS Job</LayerCard.Title>
						<LayerCard.Description>
							Automatically chunks scripts, writes resumable segment checkpoints, and verifies
							output with local STT.
						</LayerCard.Description>
					</div>
				</LayerCard.Header>
				<LayerCard.Body className="flex flex-col gap-4">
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
				<LayerCard.Header divided>
					<LayerCard.Title>Async Job Queue</LayerCard.Title>
				</LayerCard.Header>
				<LayerCard.Body className="flex flex-col gap-3">
					{jobs.length === 0 ? (
						<p className="text-sm text-basalt-muted-foreground">No longform jobs submitted yet.</p>
					) : (
						jobs.map((job) => {
							const pct = computeJobProgressPercent(job)
							return (
								<div
									key={job.id}
									className="flex flex-col gap-2 rounded-basalt-md bg-basalt-muted/40 p-3 text-sm"
									data-testid={`job-row-${job.id}`}
								>
									<div className="flex flex-wrap items-center justify-between gap-2">
										<div className="flex items-center gap-2">
											<span className="font-mono font-medium">{job.id}</span>
											<Badge tone={jobStatusTone(job.status)} dot>
												{job.status}
											</Badge>
											<span className="text-xs text-basalt-muted-foreground">
												{job.modelId} · {job.completedSegments}/{job.totalSegments} segments
											</span>
										</div>
										<div className="flex items-center gap-2">
											{job.artifacts.includes('master.wav') && (
												<a
													href={`/api/jobs/${encodeURIComponent(job.id)}/artifacts/master.wav`}
													target="_blank"
													rel="noreferrer"
													className="text-xs font-medium text-basalt-primary underline"
												>
													master.wav
												</a>
											)}
											{job.artifacts.includes('verify.json') && (
												<a
													href={`/api/jobs/${encodeURIComponent(job.id)}/artifacts/verify.json`}
													target="_blank"
													rel="noreferrer"
													className="text-xs font-medium text-basalt-primary underline"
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

			{chartData.length > 0 && (
				<LayerCard>
					<LayerCard.Header divided>
						<LayerCard.Title>Calls by Model</LayerCard.Title>
					</LayerCard.Header>
					<LayerCard.Body>
						<ChartFrame ariaLabel="Calls by model" size="sm">
							<ResponsiveContainer {...RESPONSIVE_CONTAINER_PROPS}>
								<BarChart data={chartData} margin={{ top: 8, right: 16, left: 4, bottom: 4 }}>
									<CartesianGrid {...GRID_PROPS} />
									<XAxis dataKey="modelId" {...AXIS_CONFIG} />
									<YAxis {...AXIS_CONFIG} allowDecimals={false} />
									<Tooltip />
									<Bar
										dataKey="calls"
										fill={chart.teal}
										radius={BAR_RADIUS.vertical}
										{...ANIMATION_PROPS}
									/>
								</BarChart>
							</ResponsiveContainer>
						</ChartFrame>
					</LayerCard.Body>
				</LayerCard>
			)}

			<LayerCard>
				<LayerCard.Header divided>
					<div className="flex flex-wrap items-center justify-between gap-3">
						<LayerCard.Title>Request Audit Log ({visibleEvents.length})</LayerCard.Title>
						<div className="flex items-center gap-2">
							<Input
								value={usageFilter.caller}
								onChange={(e) => setUsageFilter((prev) => ({ ...prev, caller: e.target.value }))}
								placeholder="Filter caller..."
								className="w-44"
							/>
							<Select
								value={usageFilter.status}
								onValueChange={(v) =>
									setUsageFilter((prev) => ({
										...prev,
										status: v as UsageFilterState['status'],
									}))
								}
							>
								<SelectTrigger className="w-32">
									<SelectValue />
								</SelectTrigger>
								<SelectContent>
									<SelectItem value="all">All Status</SelectItem>
									<SelectItem value="ok">OK</SelectItem>
									<SelectItem value="error">Error</SelectItem>
								</SelectContent>
							</Select>
						</div>
					</div>
				</LayerCard.Header>
				<LayerCard.Body>
					<Table>
						<TableHeader>
							<TableRow>
								<TableHead>Model / Alias</TableHead>
								<TableHead>Caller</TableHead>
								<TableHead>Status</TableHead>
								<TableHead textAlign="end">Audio</TableHead>
								<TableHead textAlign="end">Decode / RTFx</TableHead>
								<TableHead>Warnings</TableHead>
							</TableRow>
						</TableHeader>
						<TableBody>
							{visibleEvents.map((ev) => (
								<TableRow key={ev.id}>
									<TableCell>
										<div className="flex flex-col">
											<span className="font-mono text-xs font-medium">{ev.modelId}</span>
											{ev.aliasUsed && (
												<span className="font-mono text-xs text-basalt-muted-foreground">
													via {ev.aliasUsed}
												</span>
											)}
										</div>
									</TableCell>
									<TableCell className="font-mono text-xs">{ev.caller}</TableCell>
									<TableCell>
										<Badge tone={ev.status === 'ok' ? 'success' : 'danger'}>
											{ev.httpStatus} {ev.status}
										</Badge>
									</TableCell>
									<TableCell textAlign="end" className="font-mono text-xs">
										{formatDurationMs(ev.audioDurationMs)}
									</TableCell>
									<TableCell textAlign="end" className="font-mono text-xs">
										{ev.decodeMs ? `${ev.decodeMs.toFixed(1)} ms` : '—'} / {formatRtfx(ev.rtfx)}
									</TableCell>
									<TableCell>
										<div className="flex flex-wrap gap-1">
											{ev.warnings.map((w) => (
												<Badge key={w} tone="warning">
													{w}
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
		</div>
	)
}
