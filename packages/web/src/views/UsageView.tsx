import { formatDurationMs, formatRtfx, type UsageEvent } from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import {
	AXIS_CONFIG,
	ChartFrame,
	chartTooltipProps,
	GRID_PROPS,
	RESPONSIVE_CONTAINER_PROPS,
} from '@nocoo/basalt/components/chart'
import { Input } from '@nocoo/basalt/components/input'
import { LayerCard } from '@nocoo/basalt/components/layer-card'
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
import { RefreshCw } from '@nocoo/basalt/icons'
import { useState } from 'react'
import {
	CartesianGrid,
	Legend,
	Line,
	LineChart,
	matchByDataKey,
	ResponsiveContainer,
	Tooltip,
	XAxis,
	YAxis,
} from 'recharts'

import { CardHeading } from '../components/CardHeading.tsx'
import { TaskTag } from '../components/StatusBadges.tsx'
import { WorkspacePageHeader } from '../components/WorkspacePageHeader.tsx'
import {
	buildUsageTimeSeries,
	filterUsageEvents,
	type UsageFilterState,
} from '../viewmodels/activity.state.ts'
import {
	formatRequestOutcome,
	formatWarningLabel,
	requestOutcomeTone,
} from '../viewmodels/badge-format.state.ts'
import { getSeriesColor } from '../viewmodels/chart-palette.state.ts'

const MATCH_BY_TIME = matchByDataKey('time')

export function UsageView({
	events,
	onRefresh,
}: {
	events: readonly UsageEvent[]
	onRefresh: () => void
}) {
	const [usageFilter, setUsageFilter] = useState<UsageFilterState>({
		modelId: 'all',
		caller: '',
		status: 'all',
	})

	const visibleEvents = filterUsageEvents(events, usageFilter)
	const timeSeries = buildUsageTimeSeries(visibleEvents)

	return (
		<>
			<WorkspacePageHeader
				title="Usage & Audit"
				description="Monitor per-model invocation timelines and audit every local gateway request."
				actions={
					<Button variant="outline" size="sm" onClick={onRefresh}>
						<RefreshCw className="size-4" />
						Refresh
					</Button>
				}
			/>

			<LayerCard>
				<CardHeading
					title="Calls by Model Over Time"
					description="Per-model invocation timeline color-coded by logical model."
				/>
				{timeSeries.points.length === 0 ? (
					<LayerCard.Empty
						title="No usage events yet"
						description="Gateway calls from Playground, CLI, and downstream apps will appear here."
					/>
				) : (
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
											stroke={getSeriesColor(index)}
											strokeWidth={2}
											dot={{ r: 3 }}
											activeDot={{ r: 5 }}
											isAnimationActive
											animationDuration={450}
											animationEasing="ease-out"
											animationMatchBy={MATCH_BY_TIME}
										/>
									))}
								</LineChart>
							</ResponsiveContainer>
						</ChartFrame>
					</LayerCard.Body>
				)}
			</LayerCard>

			<LayerCard>
				<CardHeading
					title={`Request Audit Log (${visibleEvents.length})`}
					description="Every gateway call with caller, latency, RTFx, and capability warnings."
				/>
				<LayerCard.Body>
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
				</LayerCard.Body>
				{visibleEvents.length === 0 ? (
					<LayerCard.Empty
						title="No matching requests"
						description="Adjust the caller or status filter to see more audit events."
						className="border-t border-basalt-border/60"
					/>
				) : (
					<div
						data-basalt-table-container=""
						data-edge="attached"
						className="overflow-x-auto border-t border-basalt-border/60"
					>
						<Table density="compact">
							<TableHeader>
								<TableRow>
									<TableHead className="w-28">Task</TableHead>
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
											<TaskTag task={ev.task} />
										</TableCell>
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
										<TableCell className="align-middle whitespace-nowrap">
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
											<div className="flex flex-wrap items-center gap-1 whitespace-nowrap">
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
					</div>
				)}
			</LayerCard>
		</>
	)
}
