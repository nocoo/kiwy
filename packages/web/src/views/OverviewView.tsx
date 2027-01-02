import {
	formatBytes,
	type ModelAlias,
	type PublicModel,
	type PublicRuntime,
	type SystemResources,
	type UsageSummaryResponse,
} from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import {
	AXIS_CONFIG,
	BAR_RADIUS,
	ChartFrame,
	chartTooltipProps,
	GRID_PROPS,
	RESPONSIVE_CONTAINER_PROPS,
} from '@nocoo/basalt/components/chart'
import { Code } from '@nocoo/basalt/components/code'
import { LayerCard } from '@nocoo/basalt/components/layer-card'
import { PageHeader } from '@nocoo/basalt/components/page-header'
import { Progress } from '@nocoo/basalt/components/progress'
import { StatCard, StatGrid } from '@nocoo/basalt/components/stat-card'
import { Activity, ArrowRight, Cpu, HardDrive, RefreshCw, Trash2 } from '@nocoo/basalt/icons'
import {
	Bar,
	BarChart,
	CartesianGrid,
	Cell,
	matchByDataKey,
	ResponsiveContainer,
	Tooltip,
	XAxis,
	YAxis,
} from 'recharts'

import { CardHeading } from '../components/CardHeading.tsx'
import { TaskTag } from '../components/StatusBadges.tsx'
import { getDiskSliceColor } from '../viewmodels/chart-palette.state.ts'
import { buildOverviewViewModel } from '../viewmodels/overview.state.ts'

const MATCH_BY_KEY = matchByDataKey('key')

export function OverviewView({
	resources,
	models,
	aliases,
	runtimes,
	usage,
	loading,
	gcRunning,
	onRefresh,
	onRunGc,
	onGoToModels,
}: {
	resources: SystemResources | null
	models: readonly PublicModel[]
	aliases: readonly ModelAlias[]
	runtimes: readonly PublicRuntime[]
	usage: UsageSummaryResponse | null
	loading: boolean
	gcRunning: boolean
	onRefresh: () => void
	onRunGc: () => void
	onGoToModels: () => void
}) {
	const vm = buildOverviewViewModel(resources, models, runtimes, usage)

	return (
		<>
			<PageHeader
				title="Overview & Storage"
				description="Unified local STT & TTS weight store, memory guard, and OpenAI-compatible loopback gateway."
				actions={
					<>
						<Button variant="outline" size="sm" onClick={onRefresh} loading={loading}>
							<RefreshCw className="size-4" />
							Refresh
						</Button>
						<Button variant="outline" size="sm" onClick={onRunGc} loading={gcRunning}>
							<Trash2 className="size-4" />
							Run GC ({vm.reclaimableBytesFormatted})
						</Button>
					</>
				}
			/>

			<StatGrid columns={4}>
				<StatCard
					title="Managed Storage"
					value={vm.totalStorageFormatted}
					subtitle={`Weights ${vm.weightsBytesFormatted} · inode-deduplicated`}
					icon={<HardDrive className="size-4" />}
					iconColor="text-basalt-link"
					loading={loading && !resources}
				/>
				<StatCard
					title="Models & Runtimes"
					value={vm.installedModelsCount}
					subtitle={`${vm.activeRuntimesCount} of ${vm.totalRuntimesCount} runtimes active`}
					icon={<Cpu className="size-4" />}
					iconColor="text-basalt-info"
					loading={loading && models.length === 0}
				/>
				<StatCard
					title="30-Day Calls"
					value={vm.callsLast30Days}
					subtitle={`${vm.totalCalls} total · ${vm.totalAudioFormatted} audio`}
					icon={<Activity className="size-4" />}
					iconColor="text-basalt-success"
					loading={loading && !usage}
				/>
				<StatCard
					title="Reclaimable"
					value={vm.reclaimableBytesFormatted}
					subtitle={`${vm.coldModels.length} cold models · ${vm.coldReclaimableFormatted}`}
					icon={<Trash2 className="size-4" />}
					iconColor="text-basalt-warning"
					loading={loading && !resources}
				/>
			</StatGrid>

			<div className="grid min-w-0 grid-cols-1 gap-basalt-layout xl:grid-cols-3">
				<LayerCard className="min-w-0 xl:col-span-2">
					<CardHeading
						title="Disk Breakdown (Deduplicated)"
						description="True on-disk usage across weights, isolated runtimes, voices, jobs, and reclaimable space."
					/>
					<LayerCard.Body>
						<ChartFrame
							ariaLabel="Disk breakdown by category"
							size="md"
							summary={`Managed storage totals ${vm.totalStorageFormatted}.`}
						>
							<ResponsiveContainer {...RESPONSIVE_CONTAINER_PROPS}>
								<BarChart data={vm.diskSlices} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
									<CartesianGrid {...GRID_PROPS} />
									<XAxis dataKey="label" {...AXIS_CONFIG} />
									<YAxis {...AXIS_CONFIG} unit=" GiB" width={64} />
									<Tooltip
										{...chartTooltipProps({ cursor: 'bar' })}
										formatter={(value: unknown) => [`${Number(value ?? 0).toFixed(3)} GiB`, 'Size']}
									/>
									<Bar
										dataKey="gb"
										radius={BAR_RADIUS.vertical}
										maxBarSize={56}
										isAnimationActive
										animationDuration={450}
										animationEasing="ease-out"
										animationMatchBy={MATCH_BY_KEY}
									>
										{vm.diskSlices.map((slice) => (
											<Cell key={slice.key} fill={getDiskSliceColor(slice.key)} />
										))}
									</Bar>
								</BarChart>
							</ResponsiveContainer>
						</ChartFrame>
					</LayerCard.Body>
				</LayerCard>

				<LayerCard className="min-w-0">
					<CardHeading
						title="Unified Memory Guard"
						description="Host unified memory and worker footprint."
					/>
					<LayerCard.Body className="space-y-4">
						<div className="space-y-2">
							<div className="flex items-baseline justify-between gap-2 text-basalt-sm">
								<span className="text-basalt-muted-foreground">Host Memory Used</span>
								<span className="font-medium tabular-nums">{vm.memoryUsedPercent}%</span>
							</div>
							<Progress value={vm.memoryUsedPercent} tone={vm.memoryTone} />
							<div className="flex flex-wrap items-center justify-between gap-2 text-basalt-xs text-basalt-muted-foreground tabular-nums">
								<span>{vm.memoryAvailableFormatted} available</span>
								<span>{vm.memoryTotalFormatted} total</span>
							</div>
						</div>
						<dl className="space-y-2 border-t border-basalt-border/60 pt-3 text-basalt-sm">
							<div className="flex items-center justify-between gap-2">
								<dt className="text-basalt-muted-foreground">Active Workers VRAM</dt>
								<dd className="font-medium tabular-nums">{vm.workersVramFormatted}</dd>
							</div>
							<div className="flex items-center justify-between gap-2">
								<dt className="text-basalt-muted-foreground">Host Swap Used</dt>
								<dd className="whitespace-nowrap">
									<Badge tone={vm.swapTone}>{vm.swapUsedFormatted}</Badge>
								</dd>
							</div>
						</dl>
					</LayerCard.Body>
				</LayerCard>
			</div>

			<div className="grid min-w-0 grid-cols-1 gap-basalt-layout xl:grid-cols-3">
				<LayerCard className="min-w-0">
					<CardHeading title="Gateway Endpoint" description="Loopback only · no authentication." />
					<LayerCard.Body className="space-y-3">
						<Code className="block w-full overflow-x-auto px-3 py-2">
							http://127.0.0.1:37070/v1
						</Code>
						<ul className="space-y-2">
							{aliases.map((a) => (
								<li
									key={a.alias}
									className="flex min-w-0 flex-col gap-1 rounded-basalt-md border border-basalt-border/60 bg-basalt-background/40 px-3 py-2"
								>
									<Code className="w-fit">{a.alias}</Code>
									<span className="flex min-w-0 items-center gap-2 text-basalt-xs text-basalt-muted-foreground">
										<ArrowRight className="size-3.5 shrink-0" aria-hidden="true" />
										<span className="truncate font-mono">{a.targetModelId}</span>
									</span>
								</li>
							))}
						</ul>
					</LayerCard.Body>
				</LayerCard>

				<LayerCard className="min-w-0 xl:col-span-2">
					<CardHeading
						title="Cold Models"
						description="Weights unused for 30+ days — candidates for safe cleanup."
						actions={
							<Button variant="outline" size="sm" onClick={onGoToModels}>
								Manage Models
							</Button>
						}
					/>
					{vm.coldModels.length === 0 ? (
						<LayerCard.Empty
							title="No cold models"
							description="Every installed model was used within the last 30 days."
						/>
					) : (
						<LayerCard.Body>
							<ul className="space-y-2">
								{vm.coldModels.map((model) => (
									<li
										key={model.id}
										className="flex items-center justify-between gap-3 rounded-basalt-md border border-basalt-border/60 bg-basalt-background/40 px-3 py-2 text-basalt-sm"
									>
										<div className="flex min-w-0 items-center gap-2">
											<TaskTag task={model.task} />
											<span className="truncate font-medium">{model.displayName}</span>
											<span className="hidden truncate font-mono text-basalt-xs text-basalt-muted-foreground sm:inline">
												{model.id}
											</span>
										</div>
										<div className="flex shrink-0 items-center gap-2">
											<span className="font-mono text-basalt-xs tabular-nums">
												{formatBytes(model.sizeBytes)}
											</span>
											<Badge tone="warning">Cold</Badge>
										</div>
									</li>
								))}
							</ul>
						</LayerCard.Body>
					)}
				</LayerCard>
			</div>
		</>
	)
}
