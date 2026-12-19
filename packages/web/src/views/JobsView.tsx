import type { PublicJobRecord, PublicModel, PublicVoiceProfile } from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import { Empty } from '@nocoo/basalt/components/empty'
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
import { Textarea } from '@nocoo/basalt/components/textarea'
import { Play, RefreshCw, Square } from '@nocoo/basalt/icons'
import { useState } from 'react'

import { CardHeading } from '../components/CardHeading.tsx'
import { WorkspacePageHeader } from '../components/WorkspacePageHeader.tsx'
import { computeJobProgressPercent, jobStatusTone } from '../viewmodels/activity.state.ts'
import { formatJobStatusLabel } from '../viewmodels/badge-format.state.ts'

export function JobsView({
	models,
	voices,
	jobs,
	onSubmitJob,
	onCancelJob,
	onResumeJob,
	onRefresh,
}: {
	models: readonly PublicModel[]
	voices: readonly PublicVoiceProfile[]
	jobs: readonly PublicJobRecord[]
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
				title="Async Jobs"
				description="Queue multi-segment longform TTS jobs, inspect checkpoints, and download verified artifacts."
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
		</>
	)
}
