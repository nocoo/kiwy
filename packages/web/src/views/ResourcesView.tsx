import { type SystemTelemetryResponse, formatDurationMs } from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import {
	AXIS_CONFIG,
	ChartFrame,
	GRID_PROPS,
	RESPONSIVE_CONTAINER_PROPS,
	chartTooltipProps,
	getChartColor,
} from '@nocoo/basalt/components/chart'
import { Empty } from '@nocoo/basalt/components/empty'
import { LayerCard } from '@nocoo/basalt/components/layer-card'
import { Progress } from '@nocoo/basalt/components/progress'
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
import { useEffect, useState } from 'react'
import {
	Area,
	Bar,
	CartesianGrid,
	Cell,
	ComposedChart,
	Legend,
	Line,
	Pie,
	PieChart,
	ResponsiveContainer,
	Tooltip,
	XAxis,
	YAxis,
} from 'recharts'
import { CardHeading } from '../components/CardHeading.tsx'
import { RuntimeStatusBadge, TaskTag } from '../components/StatusBadges.tsx'
import { WorkspacePageHeader } from '../components/WorkspacePageHeader.tsx'
import { formatDriverLabel, formatResidencyLabel } from '../viewmodels/badge-format.state.ts'
import { buildResourcesViewModel, formatTimeHms } from '../viewmodels/resources.state.ts'

const LIVE_CHART_ANIMATION = {
	isAnimationActive: true,
	animationDuration: 350,
	animationEasing: 'ease-out' as const,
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

	useEffect(() => {
		void onPollTelemetry()
		if (!livePolling) return
		const timer = window.setInterval(() => {
			void onPollTelemetry()
		}, 2000)
		return () => window.clearInterval(timer)
	}, [livePolling, onPollTelemetry])

	const vm = buildResourcesViewModel(telemetry)
	const inspectedRow =
		vm.runtimeRows.find((r) => r.runtime.runtimeId === selectedRuntimeId) ??
		vm.runtimeRows[0] ??
		null
	const combinedSeries = vm.memorySeries.map((memRow, idx) => ({
		...memRow,
		controlPlaneCpu: vm.cpuSeries[idx]?.controlPlaneCpu ?? 0,
		workersCpu: vm.cpuSeries[idx]?.workersCpu ?? 0,
		activeWorkloads: vm.cpuSeries[idx]?.activeWorkloads ?? 0,
	}))

	return (
		<>
			<WorkspacePageHeader
				title="Local Resources & Telemetry"
				description="Live process footprint for the Kiwy control plane, loaded model workers, active workloads, and unified memory time-series."
				actions={
					<div className="flex items-center gap-2">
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
					</div>
				}
			/>

			<StatGrid columns={4}>
				<StatCard
					title="Kiwy Control Plane"
					value={vm.controlPlaneRssFormatted}
					subtitle={`Heap ${vm.controlPlaneHeapFormatted} · CPU ${vm.controlPlaneCpuFormatted} · PID ${vm.controlPlanePid || '—'}`}
					icon={<Server className="size-4" />}
					iconColor="text-basalt-primary"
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

			<LayerCard>
				<CardHeading
					title="Live Memory & CPU Telemetry Timeline"
					description="Shared time axis correlating stacked RSS memory (left axis, area) with model worker CPU% (right axis, bars) and control plane CPU% (right axis, line)."
				/>
				<LayerCard.Body>
					{combinedSeries.length === 0 ? (
						<Empty size="sm" title="Sampling telemetry…" description="Waiting for first sample." />
					) : (
						<ChartFrame ariaLabel="Live memory and CPU telemetry timeline" size="lg">
							<ResponsiveContainer {...RESPONSIVE_CONTAINER_PROPS}>
								<ComposedChart
									data={combinedSeries}
									margin={{ top: 8, right: 12, left: 4, bottom: 0 }}
								>
									<CartesianGrid {...GRID_PROPS} vertical={false} />
									<XAxis dataKey="time" {...AXIS_CONFIG} />
									<YAxis
										yAxisId="mem"
										{...AXIS_CONFIG}
										width={56}
										tickFormatter={(v) =>
											Number(v) >= 1024 ? `${(Number(v) / 1024).toFixed(1)}G` : `${v}M`
										}
									/>
									<YAxis
										yAxisId="cpu"
										orientation="right"
										{...AXIS_CONFIG}
										width={44}
										tickFormatter={(v) => `${v}%`}
									/>
									<Tooltip
										{...chartTooltipProps({ cursor: 'line' })}
										formatter={(value: unknown, name: unknown) => {
											const label = String(name)
											const num = Number(value ?? 0)
											if (label.includes('CPU')) {
												return [`${num.toFixed(1)}%`, label]
											}
											return [
												num >= 1024 ? `${(num / 1024).toFixed(2)} GiB` : `${num.toFixed(1)} MiB`,
												label,
											]
										}}
									/>
									<Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
									<Area
										yAxisId="mem"
										type="monotone"
										dataKey="controlPlaneMb"
										name="kiwy-control-plane (RSS)"
										stackId="mem"
										stroke={getChartColor(0)}
										fill={getChartColor(0)}
										fillOpacity={0.2}
										strokeWidth={2}
										{...LIVE_CHART_ANIMATION}
									/>
									{vm.activeRuntimeSeriesIds.map((rtId, idx) => {
										const color = getChartColor(idx + 3)
										return (
											<Area
												key={rtId}
												yAxisId="mem"
												type="monotone"
												dataKey={rtId}
												name={`${rtId} (RSS)`}
												stackId="mem"
												stroke={color}
												fill={color}
												fillOpacity={0.24}
												strokeWidth={2}
												{...LIVE_CHART_ANIMATION}
											/>
										)
									})}
									<Bar
										yAxisId="cpu"
										dataKey="workersCpu"
										name="Model Workers CPU%"
										fill={getChartColor(1)}
										fillOpacity={0.55}
										radius={[3, 3, 0, 0]}
										maxBarSize={14}
										{...LIVE_CHART_ANIMATION}
									/>
									<Line
										yAxisId="cpu"
										type="monotone"
										dataKey="controlPlaneCpu"
										name="Control Plane CPU%"
										stroke={getChartColor(2)}
										strokeWidth={2}
										dot={false}
										activeDot={{ r: 4 }}
										{...LIVE_CHART_ANIMATION}
									/>
								</ComposedChart>
							</ResponsiveContainer>
						</ChartFrame>
					)}
				</LayerCard.Body>
			</LayerCard>

			<div className="grid grid-cols-1 gap-basalt-layout-lg xl:grid-cols-3">
				<LayerCard>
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
											{...LIVE_CHART_ANIMATION}
										>
											{vm.memorySlices.map((slice, index) => (
												<Cell key={slice.key} fill={getChartColor(index)} />
											))}
										</Pie>
										<Tooltip
											{...chartTooltipProps()}
											formatter={(value: unknown, name: unknown) => [
												`${Number(value ?? 0).toFixed(2)} GiB`,
												String(name),
											]}
										/>
									</PieChart>
								</ResponsiveContainer>
							</ChartFrame>
						)}
						<dl className="space-y-2 border-t border-basalt-border/60 pt-3 text-basalt-xs">
							{vm.memorySlices.map((slice, index) => (
								<div key={slice.key} className="flex items-center justify-between gap-2">
									<dt className="flex items-center gap-2 text-basalt-muted-foreground">
										<span
											className="size-2.5 shrink-0 rounded-full"
											style={{ backgroundColor: getChartColor(index) }}
										/>
										<span>{slice.label}</span>
									</dt>
									<dd className="font-mono font-medium tabular-nums">
										{slice.formatted}{' '}
										<span className="text-basalt-muted-foreground">({slice.percent}%)</span>
									</dd>
								</div>
							))}
							<div className="flex items-center justify-between gap-2 border-t border-basalt-border/40 pt-2">
								<dt className="text-basalt-muted-foreground">Host Swap Used</dt>
								<dd>
									<Badge tone={vm.hostSwapTone}>{vm.hostSwapFormatted}</Badge>
								</dd>
							</div>
						</dl>
					</LayerCard.Body>
				</LayerCard>

				<LayerCard className="flex flex-col xl:col-span-2">
					<CardHeading
						title="Live Active Workloads & Process Inspector"
						description="Real-time executing requests plus live worker diagnostics and recent console output."
					/>
					<LayerCard.Body className="flex min-h-0 flex-1 flex-col gap-4">
						<div className="shrink-0 space-y-2">
							<div className="flex items-center justify-between">
								<span className="flex items-center gap-1.5 text-basalt-xs font-medium text-basalt-muted-foreground">
									<Zap className="size-3.5 text-basalt-warning" />
									In-Flight Inference &amp; Streaming ({vm.activeWorkloads.length})
								</span>
								<Badge tone={vm.activeWorkloads.length > 0 ? 'warning' : 'success'} dot>
									{vm.activeWorkloads.length > 0 ? 'Processing' : 'Idle · Ready'}
								</Badge>
							</div>
							{vm.activeWorkloads.length === 0 ? (
								<div className="rounded-basalt-md border border-basalt-border/60 bg-basalt-background/40 px-3 py-2.5 text-basalt-xs text-basalt-muted-foreground">
									No inference requests currently executing. Trigger a Playground run, Smoke test,
									or downstream API call to inspect live latency and worker utilization here.
								</div>
							) : (
								<div className="space-y-1.5">
									{vm.activeWorkloads.map((wk) => (
										<div
											key={wk.id}
											className="flex flex-wrap items-center justify-between gap-2 rounded-basalt-md border border-basalt-border/60 bg-basalt-background/50 px-3 py-2 text-basalt-xs"
										>
											<div className="flex items-center gap-2">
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
							<div className="flex min-h-0 flex-1 flex-col gap-2.5 border-t border-basalt-border/60 pt-3">
								<div className="flex shrink-0 flex-wrap items-center justify-between gap-2">
									<span className="flex items-center gap-1.5 text-basalt-xs font-medium text-basalt-muted-foreground">
										<Terminal className="size-3.5" />
										Worker Log Stream ·{' '}
										<span className="font-mono text-basalt-foreground">
											{inspectedRow.runtime.runtimeId}
										</span>
									</span>
									<div className="flex flex-wrap gap-1">
										{vm.runtimeRows.map((row) => (
											<Button
												key={row.runtime.runtimeId}
												size="sm"
												variant={
													row.runtime.runtimeId === inspectedRow.runtime.runtimeId
														? 'default'
														: 'outline'
												}
												onClick={() => setSelectedRuntimeId(row.runtime.runtimeId)}
											>
												{row.runtime.runtimeId}
											</Button>
										))}
									</div>
								</div>
								<div className="relative h-56 xl:h-auto xl:min-h-44 xl:flex-1">
									<div className="h-full overflow-y-auto rounded-basalt-md border border-basalt-border/60 bg-basalt-background/70 p-2.5 font-mono text-[11px] leading-relaxed xl:absolute xl:inset-0">
										{inspectedRow.runtime.recentLogs.length === 0 ? (
											<span className="text-basalt-muted-foreground">
												No recent log output for {inspectedRow.runtime.runtimeId}.
											</span>
										) : (
											inspectedRow.runtime.recentLogs.map((log, i) => (
												<div key={`${log.ts}-${i}`} className="flex gap-2">
													<span className="shrink-0 text-basalt-muted-foreground tabular-nums">
														{formatTimeHms(log.ts)}
													</span>
													<span
														className={
															log.stream === 'stderr'
																? 'text-basalt-danger'
																: log.stream === 'system'
																	? 'text-basalt-info'
																	: 'text-basalt-foreground'
														}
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
				<CardHeading
					title="Process & Model Runtime Resource Matrix"
					description="Live RSS, CPU%, residency policy, loaded models, and peak budget headroom per process."
				/>
				<LayerCard.Body className="p-0 overflow-x-auto">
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
										<Gauge className="mr-1 size-3" />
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
											<div className="flex flex-col gap-0.5">
												<span className="font-medium">{rt.displayName}</span>
												<span className="font-mono text-basalt-xs text-basalt-muted-foreground">
													{rt.runtimeId} · {formatDriverLabel(rt.driver)}
												</span>
												{rt.loadedModels.length > 0 && (
													<div className="flex flex-wrap gap-1 pt-0.5">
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
				</LayerCard.Body>
			</LayerCard>
		</>
	)
}
