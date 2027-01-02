import { formatDurationMs, type SystemTelemetryResponse } from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import {
	AXIS_CONFIG,
	ChartFrame,
	chartTooltipProps,
	GRID_PROPS,
	RESPONSIVE_CONTAINER_PROPS,
} from '@nocoo/basalt/components/chart'
import { LayerCard } from '@nocoo/basalt/components/layer-card'
import { PageHeader } from '@nocoo/basalt/components/page-header'
import { Progress } from '@nocoo/basalt/components/progress'
import { SegmentControl } from '@nocoo/basalt/components/segment-control'
import { StatCard, StatGrid } from '@nocoo/basalt/components/stat-card'
import {
	Table,
	TableBody,
	TableCell,
	TableHead,
	TableHeader,
	TableRow,
} from '@nocoo/basalt/components/table'
import {
	Activity,
	Cpu,
	Gauge,
	HardDrive,
	Pause,
	Play,
	RefreshCw,
	Server,
	Square,
	Terminal,
	Zap,
} from '@nocoo/basalt/icons'
import { useEffect, useRef, useState } from 'react'
import {
	Bar,
	CartesianGrid,
	Cell,
	ComposedChart,
	Legend,
	Line,
	matchByDataKey,
	Pie,
	PieChart,
	ResponsiveContainer,
	Tooltip,
	XAxis,
	YAxis,
} from 'recharts'

import { CardHeading } from '../components/CardHeading.tsx'
import { RuntimeStatusBadge, TaskTag } from '../components/StatusBadges.tsx'
import { formatDriverLabel, formatResidencyLabel } from '../viewmodels/badge-format.state.ts'
import { getSeriesColor, NEUTRAL_OTHER_COLOR } from '../viewmodels/chart-palette.state.ts'
import { buildResourcesViewModel, formatTimeHms } from '../viewmodels/resources.state.ts'

const MATCH_BY_TS = matchByDataKey('ts')
const MATCH_BY_KEY = matchByDataKey('key')

const LIVE_TIMELINE_ANIMATION = {
	isAnimationActive: true,
	animationDuration: 420,
	animationEasing: 'ease-out' as const,
	animationMatchBy: MATCH_BY_TS,
}

const LIVE_PIE_ANIMATION = {
	isAnimationActive: true,
	animationDuration: 420,
	animationEasing: 'ease-out' as const,
	animationMatchBy: MATCH_BY_KEY,
}

const CPU_Y_DOMAIN: [number, (dataMax: number) => number] = [
	0,
	(dataMax) => Math.max(20, Math.ceil(dataMax / 10) * 10),
]

function formatPercentTick(value: unknown): string {
	return `${value}%`
}

function formatRssTooltipMb(value: unknown, name: unknown): [string, string] {
	const num = Number(value ?? 0)
	return [num >= 1024 ? `${(num / 1024).toFixed(2)} GiB` : `${num.toFixed(1)} MiB`, String(name)]
}

function formatCpuTooltip(value: unknown, name: unknown): [string, string] {
	return [`${Number(value ?? 0).toFixed(1)}%`, String(name)]
}

function formatGbTooltip(value: unknown, name: unknown): [string, string] {
	return [`${Number(value ?? 0).toFixed(2)} GiB`, String(name)]
}

export function ResourcesView({
	telemetry,
	busyId,
	onPollTelemetry,
	onRuntimeAction,
}: {
	telemetry: SystemTelemetryResponse | null
	busyId: string | null
	onPollTelemetry: () => Promise<void>
	onRuntimeAction: (
		runtimeId: string,
		action: 'start' | 'stop' | 'restart' | 'unload' | 'smoke',
	) => Promise<void>
}) {
	const [livePolling, setLivePolling] = useState(true)
	const [selectedRuntimeId, setSelectedRuntimeId] = useState<string>('')
	const liveCpuByTsRef = useRef<Map<string, Record<string, number>>>(new Map())

	useEffect(() => {
		void onPollTelemetry()
		if (!livePolling) return
		const timer = window.setInterval(() => {
			void onPollTelemetry()
		}, 2000)
		return () => window.clearInterval(timer)
	}, [livePolling, onPollTelemetry])

	if (telemetry) {
		const latestTs = telemetry.series[telemetry.series.length - 1]?.ts ?? telemetry.sampledAt
		const cpuSnapshot: Record<string, number> = {}
		for (const rt of telemetry.runtimes) {
			if (rt.status !== 'stopped') {
				cpuSnapshot[rt.runtimeId] = Number(rt.cpuPercent.toFixed(1))
			}
		}
		const map = liveCpuByTsRef.current
		map.set(latestTs, cpuSnapshot)
		if (telemetry.sampledAt !== latestTs) {
			map.set(telemetry.sampledAt, cpuSnapshot)
		}
		if (map.size > 120) {
			const oldestKey = map.keys().next().value
			if (oldestKey !== undefined) map.delete(oldestKey)
		}
	}

	const vm = buildResourcesViewModel(telemetry, Date.now(), liveCpuByTsRef.current)
	const inspectedRow =
		vm.runtimeRows.find((r) => r.runtime.runtimeId === selectedRuntimeId) ??
		vm.runtimeRows[0] ??
		null

	return (
		<>
			<PageHeader
				title="Local Resources & Telemetry"
				description="Live process footprint for the Kiwy control plane, loaded model workers, active workloads, and unified memory time-series."
				actions={
					<>
						<Badge tone={livePolling ? 'success' : 'neutral'} dot>
							{livePolling ? `Live · ${vm.sampledAtLabel}` : 'Paused'}
						</Badge>
						<Button variant="outline" size="sm" onClick={() => setLivePolling((prev) => !prev)}>
							{livePolling ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
							{livePolling ? 'Pause' : 'Resume'}
						</Button>
						<Button variant="outline" size="sm" onClick={() => void onPollTelemetry()}>
							<RefreshCw className="size-3.5" />
							Sample
						</Button>
					</>
				}
			/>

			<StatGrid columns={4}>
				<StatCard
					title="Kiwy Control Plane"
					value={vm.controlPlaneRssFormatted}
					subtitle={`Heap ${vm.controlPlaneHeapFormatted} · CPU ${vm.controlPlaneCpuFormatted} · PID ${vm.controlPlanePid || '—'}`}
					icon={<Server className="size-4" />}
					iconColor="text-basalt-link"
					loading={!telemetry}
				/>
				<StatCard
					title="Loaded Model Workers"
					value={vm.workersRssFormatted}
					subtitle={`${vm.activeRuntimesCount} of ${vm.totalRuntimesCount} runtimes · CPU ${vm.workersCpuFormatted}`}
					icon={<Cpu className="size-4" />}
					iconColor="text-basalt-info"
					loading={!telemetry}
				/>
				<StatCard
					title="Host Unified Memory"
					value={`${vm.hostMemoryUsedPercent}%`}
					subtitle={`${vm.hostMemoryAvailableFormatted} free / ${vm.hostMemoryTotalFormatted} · Swap ${vm.hostSwapFormatted}`}
					icon={<HardDrive className="size-4" />}
					iconColor="text-basalt-warning"
					loading={!telemetry}
				/>
				<StatCard
					title="Active Workloads"
					value={String(vm.activeWorkloads.length)}
					subtitle={`Load ${vm.hostLoadAvg1m.toFixed(2)} (${vm.hostCpuCores} cores) · Up ${vm.controlPlaneUptimeFormatted}`}
					icon={<Activity className="size-4" />}
					iconColor="text-basalt-success"
					loading={!telemetry}
				/>
			</StatGrid>

			<div className="grid min-w-0 grid-cols-1 gap-basalt-layout xl:grid-cols-3">
				<LayerCard className="flex min-w-0 flex-col">
					<CardHeading
						title="Kiwy Memory Footprint Distribution"
						description="Live physical footprint (incl. Metal GPU) split across control plane and active workers."
					/>
					{vm.rssSlices.length === 0 ? (
						<LayerCard.Empty title="Sampling telemetry…" description="Waiting for first sample." />
					) : (
						<LayerCard.Body className="flex flex-1 flex-col justify-between gap-4">
							<ChartFrame ariaLabel="Kiwy process RSS distribution" size="md">
								<ResponsiveContainer {...RESPONSIVE_CONTAINER_PROPS}>
									<PieChart>
										<Pie
											data={vm.rssSlices}
											dataKey="mb"
											nameKey="label"
											cx="50%"
											cy="50%"
											innerRadius="54%"
											outerRadius="80%"
											paddingAngle={2}
											{...LIVE_PIE_ANIMATION}
										>
											{vm.rssSlices.map((slice) => (
												<Cell key={slice.key} fill={slice.color} />
											))}
										</Pie>
										<Tooltip {...chartTooltipProps()} formatter={formatRssTooltipMb} />
									</PieChart>
								</ResponsiveContainer>
							</ChartFrame>
							<dl className="space-y-2 border-t border-basalt-border/60 pt-3 text-basalt-xs">
								{vm.rssSlices.map((slice) => (
									<div key={slice.key} className="flex items-center justify-between gap-2">
										<dt className="flex min-w-0 items-center gap-2 text-basalt-muted-foreground">
											<span
												className="size-2 shrink-0 rounded-basalt-full"
												style={{ backgroundColor: slice.color }}
											/>
											<span className="truncate font-mono">{slice.label}</span>
										</dt>
										<dd className="shrink-0 font-mono font-medium tabular-nums">
											{slice.formatted}{' '}
											<span className="text-basalt-muted-foreground">({slice.percent}%)</span>
										</dd>
									</div>
								))}
								<div className="flex items-center justify-between gap-2 border-t border-basalt-border/40 pt-2">
									<dt className="text-basalt-muted-foreground">Total Kiwy Footprint</dt>
									<dd className="font-mono font-medium tabular-nums">{vm.kiwyTotalRssFormatted}</dd>
								</div>
							</dl>
						</LayerCard.Body>
					)}
				</LayerCard>

				<LayerCard className="flex min-w-0 flex-col xl:col-span-2">
					<CardHeading
						title="Live CPU Telemetry Timeline"
						description="Model worker CPU% stacked per loaded model alongside control plane CPU% on a smooth rolling axis."
					/>
					{vm.cpuSeries.length === 0 ? (
						<LayerCard.Empty title="Sampling telemetry…" description="Waiting for first sample." />
					) : (
						<LayerCard.Body className="flex min-h-0 flex-1 flex-col">
							<ChartFrame
								ariaLabel="Live CPU telemetry timeline"
								size="lg"
								className="min-h-72 flex-1"
							>
								<ResponsiveContainer {...RESPONSIVE_CONTAINER_PROPS}>
									<ComposedChart
										data={vm.cpuSeries}
										margin={{ top: 8, right: 12, left: 0, bottom: 0 }}
									>
										<CartesianGrid {...GRID_PROPS} vertical={false} />
										<XAxis dataKey="time" {...AXIS_CONFIG} />
										<YAxis
											{...AXIS_CONFIG}
											width={48}
											domain={CPU_Y_DOMAIN}
											tickFormatter={formatPercentTick}
										/>
										<Tooltip
											{...chartTooltipProps({ cursor: 'line' })}
											formatter={formatCpuTooltip}
										/>
										<Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
										{vm.workerSeries.map((series) => (
											<Bar
												key={series.runtimeId}
												dataKey={series.runtimeId}
												name={series.label}
												stackId="workers"
												fill={series.color}
												fillOpacity={0.85}
												radius={[2, 2, 0, 0]}
												maxBarSize={16}
												{...LIVE_TIMELINE_ANIMATION}
											/>
										))}
										{vm.hasUnattributedWorkerCpu && (
											<Bar
												dataKey="otherWorkersCpu"
												name="Prior Workers"
												stackId="workers"
												fill={NEUTRAL_OTHER_COLOR}
												fillOpacity={0.55}
												radius={[2, 2, 0, 0]}
												maxBarSize={16}
												{...LIVE_TIMELINE_ANIMATION}
											/>
										)}
										<Line
											type="monotone"
											dataKey="controlPlaneCpu"
											name="kiwy-control-plane"
											stroke={getSeriesColor(0)}
											strokeWidth={2}
											dot={false}
											activeDot={{ r: 4 }}
											{...LIVE_TIMELINE_ANIMATION}
										/>
									</ComposedChart>
								</ResponsiveContainer>
							</ChartFrame>
						</LayerCard.Body>
					)}
				</LayerCard>
			</div>

			<div className="grid min-w-0 grid-cols-1 gap-basalt-layout xl:grid-cols-3">
				<LayerCard className="min-w-0">
					<CardHeading
						title="Unified Memory Allocation"
						description="Host RAM split across Kiwy, loaded models, other apps, and free headroom."
					/>
					<LayerCard.Body className="space-y-4">
						{vm.memorySlices.length > 0 && (
							<ChartFrame ariaLabel="Unified memory allocation" size="md">
								<ResponsiveContainer {...RESPONSIVE_CONTAINER_PROPS}>
									<PieChart>
										<Pie
											data={vm.memorySlices}
											dataKey="gb"
											nameKey="label"
											cx="50%"
											cy="50%"
											innerRadius="54%"
											outerRadius="80%"
											paddingAngle={2}
											{...LIVE_PIE_ANIMATION}
										>
											{vm.memorySlices.map((slice) => (
												<Cell key={slice.key} fill={slice.color} />
											))}
										</Pie>
										<Tooltip {...chartTooltipProps()} formatter={formatGbTooltip} />
									</PieChart>
								</ResponsiveContainer>
							</ChartFrame>
						)}
						<dl className="space-y-2 border-t border-basalt-border/60 pt-3 text-basalt-xs">
							{vm.memorySlices.map((slice) => (
								<div key={slice.key} className="flex items-center justify-between gap-2">
									<dt className="flex min-w-0 items-center gap-2 text-basalt-muted-foreground">
										<span
											className="size-2 shrink-0 rounded-basalt-full"
											style={{ backgroundColor: slice.color }}
										/>
										<span className="truncate">{slice.label}</span>
									</dt>
									<dd className="shrink-0 font-mono font-medium tabular-nums">
										{slice.formatted}{' '}
										<span className="text-basalt-muted-foreground">({slice.percent}%)</span>
									</dd>
								</div>
							))}
							<div className="flex items-center justify-between gap-2 border-t border-basalt-border/40 pt-2">
								<dt className="text-basalt-muted-foreground">Host Swap Used</dt>
								<dd className="whitespace-nowrap">
									<Badge tone={vm.hostSwapTone}>{vm.hostSwapFormatted}</Badge>
								</dd>
							</div>
						</dl>
					</LayerCard.Body>
				</LayerCard>

				<LayerCard className="flex min-w-0 flex-col xl:col-span-2">
					<CardHeading
						title="Live Active Workloads & Process Inspector"
						description="Real-time executing requests plus live worker diagnostics and recent console output."
					/>
					<LayerCard.Body className="flex min-h-0 flex-1 flex-col gap-4">
						<div className="shrink-0 space-y-2">
							<div className="flex flex-wrap items-center justify-between gap-2">
								<span className="flex items-center gap-2 text-basalt-xs font-medium text-basalt-muted-foreground">
									<Zap className="size-3.5 shrink-0 text-basalt-warning" />
									In-Flight Inference &amp; Streaming ({vm.activeWorkloads.length})
								</span>
								<Badge tone={vm.activeWorkloads.length > 0 ? 'warning' : 'success'} dot>
									{vm.activeWorkloads.length > 0 ? 'Processing' : 'Idle · Ready'}
								</Badge>
							</div>
							{vm.activeWorkloads.length === 0 ? (
								<div className="rounded-basalt-md border border-basalt-border/60 bg-basalt-background/40 p-3 text-basalt-xs text-basalt-muted-foreground">
									No inference requests currently executing. Trigger a Playground run, Smoke test,
									or downstream API call to inspect live latency and worker utilization here.
								</div>
							) : (
								<div className="space-y-2">
									{vm.activeWorkloads.map((wk) => (
										<div
											key={wk.id}
											className="flex flex-wrap items-center justify-between gap-2 rounded-basalt-md border border-basalt-border/60 bg-basalt-background/50 px-3 py-2 text-basalt-xs"
										>
											<div className="flex min-w-0 flex-wrap items-center gap-2">
												<TaskTag task={wk.task} />
												<span className="font-mono font-medium">{wk.modelId}</span>
												<span className="font-mono text-basalt-muted-foreground">
													on {wk.runtimeId}
												</span>
											</div>
											<div className="flex items-center gap-2">
												<Badge tone="warning" dot>
													{wk.phase}
												</Badge>
												<span className="font-mono tabular-nums text-basalt-muted-foreground">
													{formatDurationMs(wk.elapsedMs)}
												</span>
											</div>
										</div>
									))}
								</div>
							)}
						</div>

						{inspectedRow && (
							<div className="flex min-h-0 flex-1 flex-col gap-3 border-t border-basalt-border/60 pt-3">
								<div className="flex min-w-0 shrink-0 flex-wrap items-center justify-between gap-2">
									<span className="flex min-w-0 flex-wrap items-center gap-2 text-basalt-xs font-medium text-basalt-muted-foreground">
										<Terminal className="size-3.5 shrink-0" />
										Worker Log Stream ·{' '}
										<span className="truncate font-mono text-basalt-foreground">
											{inspectedRow.runtime.runtimeId}
										</span>
									</span>
									<SegmentControl
										appearance="surface"
										aria-label="Worker log stream"
										value={inspectedRow.runtime.runtimeId}
										onValueChange={setSelectedRuntimeId}
										options={vm.runtimeRows.map((row) => ({
											value: row.runtime.runtimeId,
											label: row.runtime.runtimeId,
										}))}
										className="max-w-full"
									/>
								</div>
								<div className="relative h-56 xl:h-auto xl:min-h-44 xl:flex-1">
									<div className="h-full overflow-y-auto rounded-basalt-md border border-basalt-border/60 bg-basalt-background/70 p-3 font-mono text-basalt-xs leading-relaxed xl:absolute xl:inset-0">
										{inspectedRow.runtime.recentLogs.length === 0 ? (
											<span className="text-basalt-muted-foreground">
												No recent log output for {inspectedRow.runtime.runtimeId}.
											</span>
										) : (
											inspectedRow.runtime.recentLogs.map((log, i) => (
												<div key={`${log.ts}-${i}`} className="flex min-w-0 gap-2">
													<span className="shrink-0 text-basalt-muted-foreground tabular-nums">
														{formatTimeHms(log.ts)}
													</span>
													<span
														className={`min-w-0 break-words ${
															log.stream === 'stderr'
																? 'text-basalt-danger'
																: log.stream === 'system'
																	? 'text-basalt-info'
																	: 'text-basalt-foreground'
														}`}
													>
														{log.line}
													</span>
												</div>
											))
										)}
									</div>
								</div>
							</div>
						)}
					</LayerCard.Body>
				</LayerCard>
			</div>

			<LayerCard>
				<LayerCard.Header divided>
					<div className="min-w-0 space-y-1">
						<LayerCard.Title>Process &amp; Model Runtime Resource Matrix</LayerCard.Title>
						<LayerCard.Description className="font-normal">
							Live physical footprint (incl. Metal GPU), CPU%, residency policy, loaded models, and
							peak budget headroom per process.
						</LayerCard.Description>
					</div>
				</LayerCard.Header>
				<div
					data-basalt-table-container=""
					data-edge="attached"
					className="min-w-0 overflow-x-auto"
				>
					<Table density="compact">
						<TableHeader>
							<TableRow>
								<TableHead>Process / Runtime</TableHead>
								<TableHead>Type</TableHead>
								<TableHead>Status</TableHead>
								<TableHead>PID · Port</TableHead>
								<TableHead>Memory / Peak Budget</TableHead>
								<TableHead textAlign="end">CPU</TableHead>
								<TableHead>Residency · TTL</TableHead>
								<TableHead textAlign="end">Control</TableHead>
							</TableRow>
						</TableHeader>
						<TableBody>
							<TableRow>
								<TableCell className="align-middle whitespace-nowrap">
									<div className="flex flex-col">
										<span className="font-medium">Kiwy Control Plane</span>
										<span className="font-mono text-basalt-xs text-basalt-muted-foreground">
											bun · gateway &amp; scheduler
										</span>
									</div>
								</TableCell>
								<TableCell className="align-middle whitespace-nowrap">
									<Badge tone="info" variant="outline">
										<Gauge aria-hidden="true" />
										Daemon
									</Badge>
								</TableCell>
								<TableCell className="align-middle whitespace-nowrap">
									<Badge tone="success" dot>
										Ready
									</Badge>
								</TableCell>
								<TableCell className="align-middle whitespace-nowrap font-mono text-basalt-xs tabular-nums">
									{vm.controlPlanePid || '—'} · :37070
								</TableCell>
								<TableCell className="align-middle whitespace-nowrap font-mono text-basalt-xs tabular-nums">
									{vm.controlPlaneRssFormatted}{' '}
									<span className="text-basalt-muted-foreground">
										(heap {vm.controlPlaneHeapFormatted})
									</span>
								</TableCell>
								<TableCell
									textAlign="end"
									className="align-middle whitespace-nowrap font-mono text-basalt-xs tabular-nums"
								>
									{vm.controlPlaneCpuFormatted}
								</TableCell>
								<TableCell className="align-middle whitespace-nowrap text-basalt-xs text-basalt-muted-foreground">
									Pinned · Up {vm.controlPlaneUptimeFormatted}
								</TableCell>
								<TableCell
									textAlign="end"
									className="align-middle whitespace-nowrap text-basalt-xs text-basalt-muted-foreground"
								>
									Host
								</TableCell>
							</TableRow>

							{vm.runtimeRows.map((row) => {
								const rt = row.runtime
								return (
									<TableRow
										key={rt.runtimeId}
										onClick={() => setSelectedRuntimeId(rt.runtimeId)}
										className="cursor-pointer"
									>
										<TableCell className="align-middle whitespace-nowrap">
											<div className="flex flex-col gap-1">
												<span className="font-medium">{rt.displayName}</span>
												<span className="font-mono text-basalt-xs text-basalt-muted-foreground">
													{rt.runtimeId} · {formatDriverLabel(rt.driver)}
												</span>
												{rt.loadedModels.length > 0 && (
													<div className="flex flex-wrap gap-1 pt-1">
														{rt.loadedModels.map((m) => (
															<Badge key={m} tone="info" variant="outline">
																{m}
															</Badge>
														))}
													</div>
												)}
											</div>
										</TableCell>
										<TableCell className="align-middle whitespace-nowrap">
											{rt.kind === 'both' ? (
												<Badge tone="info" variant="outline">
													Multi
												</Badge>
											) : (
												<TaskTag task={rt.kind} />
											)}
										</TableCell>
										<TableCell className="align-middle whitespace-nowrap">
											<RuntimeStatusBadge status={rt.status} />
										</TableCell>
										<TableCell className="align-middle whitespace-nowrap font-mono text-basalt-xs tabular-nums">
											{rt.pid ?? '—'} · :{rt.port}
										</TableCell>
										<TableCell className="align-middle min-w-32">
											<div className="space-y-1">
												<div className="flex items-center justify-between gap-2 font-mono text-basalt-xs tabular-nums">
													<span>{row.rssFormatted}</span>
													<span className="text-basalt-muted-foreground">
														/ {row.peakBudgetFormatted}
													</span>
												</div>
												<Progress value={row.budgetPercent} tone={row.budgetTone} />
											</div>
										</TableCell>
										<TableCell
											textAlign="end"
											className="align-middle whitespace-nowrap font-mono text-basalt-xs tabular-nums"
										>
											{row.isActive ? `${rt.cpuPercent.toFixed(1)}%` : '—'}
										</TableCell>
										<TableCell className="align-middle whitespace-nowrap text-basalt-xs text-basalt-muted-foreground">
											{formatResidencyLabel(rt.residency)} · {row.idleCountdownLabel}
										</TableCell>
										<TableCell textAlign="end" className="align-middle whitespace-nowrap">
											<div className="flex items-center justify-end gap-1">
												{row.isActive ? (
													<Button
														size="sm"
														variant="outline"
														loading={busyId === `${rt.runtimeId}:unload`}
														onClick={(e) => {
															e.stopPropagation()
															void onRuntimeAction(rt.runtimeId, 'unload')
														}}
													>
														<Square className="size-3" />
														Unload
													</Button>
												) : (
													<Button
														size="sm"
														variant="outline"
														loading={busyId === `${rt.runtimeId}:start`}
														onClick={(e) => {
															e.stopPropagation()
															void onRuntimeAction(rt.runtimeId, 'start')
														}}
													>
														<Play className="size-3" />
														Warm
													</Button>
												)}
											</div>
										</TableCell>
									</TableRow>
								)
							})}
						</TableBody>
					</Table>
				</div>
			</LayerCard>
		</>
	)
}
