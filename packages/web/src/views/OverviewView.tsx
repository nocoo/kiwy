import {
	type ModelAlias,
	type PublicModel,
	type PublicRuntime,
	type SystemResources,
	type UsageSummaryResponse,
	formatBytes,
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
import { LayerCard } from '@nocoo/basalt/components/layer-card'
import { PageHeader } from '@nocoo/basalt/components/page-header'
import { Progress } from '@nocoo/basalt/components/progress'
import { StatCard, StatGrid } from '@nocoo/basalt/components/stat-card'
import { Activity, Cpu, HardDrive, RefreshCw, Trash2 } from '@nocoo/basalt/icons'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { buildOverviewViewModel } from '../viewmodels/overview.state.ts'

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
		<div className="flex flex-col gap-6">
			<PageHeader
				title="Overview & Storage"
				description="Unified local STT & TTS weight store, memory guard, and OpenAI-compatible loopback gateway."
				actions={
					<div className="flex items-center gap-2">
						<Button variant="outline" size="sm" onClick={onRefresh} loading={loading}>
							<RefreshCw className="size-4" />
							Refresh
						</Button>
						<Button variant="secondary" size="sm" onClick={onRunGc} loading={gcRunning}>
							<Trash2 className="size-4" />
							Run GC ({vm.reclaimableBytesFormatted})
						</Button>
					</div>
				}
			/>

			<StatGrid columns={4}>
				<StatCard
					title="Managed Storage"
					value={vm.totalStorageFormatted}
					subtitle={`Weights: ${vm.weightsBytesFormatted} (inode-deduplicated)`}
					icon={<HardDrive className="size-4" />}
					loading={loading && !resources}
				/>
				<StatCard
					title="Models & Runtimes"
					value={`${vm.installedModelsCount}`}
					subtitle={`${vm.activeRuntimesCount} / ${vm.totalRuntimesCount} runtimes active`}
					icon={<Cpu className="size-4" />}
					loading={loading && models.length === 0}
				/>
				<StatCard
					title="30-Day Calls"
					value={vm.callsLast30Days}
					subtitle={`Total audio: ${vm.totalAudioFormatted}`}
					icon={<Activity className="size-4" />}
					loading={loading && !usage}
				/>
				<StatCard
					title="Reclaimable"
					value={vm.reclaimableBytesFormatted}
					subtitle={`${vm.coldModels.length} cold models (${vm.coldReclaimableFormatted})`}
					icon={<Trash2 className="size-4" />}
					loading={loading && !resources}
				/>
			</StatGrid>

			<div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
				<LayerCard className="lg:col-span-2">
					<LayerCard.Header divided>
						<div>
							<LayerCard.Title>Disk Breakdown (Deduplicated)</LayerCard.Title>
							<LayerCard.Description>
								True on-disk usage across managed weights, isolated runtimes, voices, jobs, and
								reclaimable space.
							</LayerCard.Description>
						</div>
					</LayerCard.Header>
					<LayerCard.Body>
						<ChartFrame ariaLabel="Disk breakdown by category" size="md">
							<ResponsiveContainer {...RESPONSIVE_CONTAINER_PROPS}>
								<BarChart data={vm.diskSlices} margin={{ top: 8, right: 16, left: 4, bottom: 4 }}>
									<CartesianGrid {...GRID_PROPS} />
									<XAxis dataKey="label" {...AXIS_CONFIG} />
									<YAxis {...AXIS_CONFIG} unit=" GiB" />
									<Tooltip
										formatter={(val: unknown) => [`${Number(val ?? 0).toFixed(3)} GiB`, 'Size']}
									/>
									<Bar
										dataKey="gb"
										fill={chart.primary}
										radius={BAR_RADIUS.vertical}
										{...ANIMATION_PROPS}
									/>
								</BarChart>
							</ResponsiveContainer>
						</ChartFrame>
					</LayerCard.Body>
				</LayerCard>

				<LayerCard>
					<LayerCard.Header divided>
						<div>
							<LayerCard.Title>Unified Memory Guard</LayerCard.Title>
							<LayerCard.Description>
								Host unified memory and worker footprint.
							</LayerCard.Description>
						</div>
					</LayerCard.Header>
					<LayerCard.Body className="flex flex-col gap-4">
						<div className="flex flex-col gap-2">
							<div className="flex items-center justify-between text-sm">
								<span className="text-basalt-muted-foreground">Host Memory Used</span>
								<span className="font-mono font-medium">{vm.memoryUsedPercent}%</span>
							</div>
							<Progress value={vm.memoryUsedPercent} />
							<div className="flex items-center justify-between text-xs text-basalt-muted-foreground">
								<span>Available: {vm.memoryAvailableFormatted}</span>
								<span>Total: {vm.memoryTotalFormatted}</span>
							</div>
						</div>
						<div className="flex items-center justify-between border-t border-basalt-border pt-3 text-sm">
							<span className="text-basalt-muted-foreground">Active Workers VRAM</span>
							<span className="font-mono">{vm.workersVramFormatted}</span>
						</div>
						<div className="flex items-center justify-between text-sm">
							<span className="text-basalt-muted-foreground">Host Swap Used</span>
							<Badge tone={vm.swapWarning ? 'warning' : 'success'}>{vm.swapUsedFormatted}</Badge>
						</div>
						<div className="rounded-basalt-md bg-basalt-muted/60 p-3 text-xs text-basalt-muted-foreground">
							<div className="mb-1 font-medium text-basalt-foreground">OpenAI Gateway Endpoint</div>
							<code className="block font-mono">http://127.0.0.1:37070/v1</code>
							<div className="mt-2 flex flex-wrap gap-1">
								{aliases.map((a) => (
									<Badge key={a.alias} tone="info" variant="outline">
										{a.alias} -&gt; {a.targetModelId}
									</Badge>
								))}
							</div>
						</div>
					</LayerCard.Body>
				</LayerCard>
			</div>

			<LayerCard>
				<LayerCard.Header divided>
					<div className="flex items-center justify-between gap-4">
						<div>
							<LayerCard.Title>Cold Models (&gt;= 30 Days Unused)</LayerCard.Title>
							<LayerCard.Description>
								Identify large weights that have not been invoked recently and reclaim space safely.
							</LayerCard.Description>
						</div>
						<Button variant="outline" size="sm" onClick={onGoToModels}>
							Manage Models
						</Button>
					</div>
				</LayerCard.Header>
				<LayerCard.Body>
					{vm.coldModels.length === 0 ? (
						<p className="text-sm text-basalt-muted-foreground">
							All installed models have been active within the last 30 days.
						</p>
					) : (
						<div className="flex flex-col gap-2">
							{vm.coldModels.map((model) => (
								<div
									key={model.id}
									className="flex items-center justify-between rounded-basalt-md bg-basalt-muted/40 px-3 py-2 text-sm"
								>
									<div className="flex items-center gap-2">
										<span className="font-medium">{model.displayName}</span>
										<Badge tone="neutral">{model.task.toUpperCase()}</Badge>
										<span className="font-mono text-xs text-basalt-muted-foreground">
											{model.id}
										</span>
									</div>
									<div className="flex items-center gap-3">
										<span className="font-mono text-xs">{formatBytes(model.sizeBytes)}</span>
										<Badge tone="warning">Unused</Badge>
									</div>
								</div>
							))}
						</div>
					)}
				</LayerCard.Body>
			</LayerCard>
		</div>
	)
}
