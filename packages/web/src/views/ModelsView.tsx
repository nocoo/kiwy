import {
	formatBytes,
	formatRtfx,
	type ModelAlias,
	type PublicModel,
	type PublicRuntime,
} from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import { Code } from '@nocoo/basalt/components/code'
import { ConfirmDialog } from '@nocoo/basalt/components/confirm-dialog'
import {
	Dialog,
	DialogContent,
	DialogDescription,
	DialogFooter,
	DialogHeader,
	DialogTitle,
} from '@nocoo/basalt/components/dialog'
import { Input } from '@nocoo/basalt/components/input'
import { LayerCard } from '@nocoo/basalt/components/layer-card'
import { PageHeader } from '@nocoo/basalt/components/page-header'
import { SegmentControl } from '@nocoo/basalt/components/segment-control'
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
	TableSortableHeader,
} from '@nocoo/basalt/components/table'
import { Textarea } from '@nocoo/basalt/components/textarea'
import { Tooltip, TooltipContent, TooltipTrigger } from '@nocoo/basalt/components/tooltip'
import {
	ArrowRight,
	ArrowUpCircle,
	Check,
	Copy,
	Play,
	Plus,
	RefreshCw,
	ShieldCheck,
	Square,
	Trash2,
	Zap,
} from '@nocoo/basalt/icons'
import { type ReactNode, useState } from 'react'

import { CardHeading } from '../components/CardHeading.tsx'
import { RuntimeStatusBadge, TaskTag } from '../components/StatusBadges.tsx'
import type { DeletePreviewResponse } from '../services/api-client.ts'
import {
	formatCallCount,
	formatDriverLabel,
	formatResidencyLabel,
	formatShortRevision,
} from '../viewmodels/badge-format.state.ts'
import {
	buildUpgradeAgentPrompt,
	defaultSortDirection,
	filterAndSortModels,
	hasWeightUpdate,
	type ModelFilterState,
	type ModelSortKey,
	summarizeCapabilities,
	toggleModelSort,
} from '../viewmodels/models.state.ts'

function IconAction({
	label,
	loading,
	onClick,
	children,
}: {
	label: string
	loading?: boolean
	onClick: () => void
	children: ReactNode
}) {
	return (
		<Tooltip>
			<TooltipTrigger asChild>
				<Button
					size="icon-sm"
					variant="ghost"
					aria-label={label}
					loading={loading}
					onClick={onClick}
				>
					{loading ? null : children}
				</Button>
			</TooltipTrigger>
			<TooltipContent>{label}</TooltipContent>
		</Tooltip>
	)
}

export function ModelsView({
	models,
	aliases,
	runtimes,
	busyId,
	onRuntimeAction,
	onVerifyWeight,
	onCheckUpdate,
	onUpgradeWeight,
	onCopyPromptSuccess,
	onRequestDeletePreview,
	onConfirmDeleteWeight,
	onSaveAlias,
}: {
	models: readonly PublicModel[]
	aliases: readonly ModelAlias[]
	runtimes: readonly PublicRuntime[]
	busyId: string | null
	onRuntimeAction: (
		runtimeId: string,
		action: 'start' | 'stop' | 'restart' | 'unload' | 'smoke',
	) => Promise<void>
	onVerifyWeight: (assetId: string) => Promise<void>
	onCheckUpdate: (assetId: string) => Promise<void>
	onUpgradeWeight: (assetId: string, newRevision: string, sourceDir: string) => Promise<void>
	onCopyPromptSuccess: () => void
	onRequestDeletePreview: (assetId: string) => Promise<DeletePreviewResponse>
	onConfirmDeleteWeight: (assetId: string) => Promise<void>
	onSaveAlias: (alias: string, targetModelId: string, description: string) => Promise<void>
}) {
	const [filter, setFilter] = useState<ModelFilterState>({
		task: 'all',
		query: '',
		coldOnly: false,
		sortBy: 'type',
		sortDir: 'asc',
	})
	const [deleteTarget, setDeleteTarget] = useState<DeletePreviewResponse | null>(null)
	const [upgradeTarget, setUpgradeTarget] = useState<PublicModel | null>(null)
	const [localSourceDir, setLocalSourceDir] = useState('')
	const [promptCopied, setPromptCopied] = useState(false)
	const [newAliasName, setNewAliasName] = useState('')
	const [newAliasTarget, setNewAliasTarget] = useState('')

	const visibleModels = filterAndSortModels(models, filter)

	const handleHeaderSort = (key: ModelSortKey) => {
		setFilter((prev) => ({ ...prev, ...toggleModelSort(prev, key) }))
	}

	const openUpgrade = (model: PublicModel) => {
		setUpgradeTarget(model)
		setLocalSourceDir(`/tmp/kiwy-upgrade-${model.weightAssetId}`)
		setPromptCopied(false)
	}

	const handleCopyUpgradePrompt = async () => {
		if (!upgradeTarget) return
		await navigator.clipboard.writeText(buildUpgradeAgentPrompt(upgradeTarget))
		setPromptCopied(true)
		onCopyPromptSuccess()
	}

	const handleApplyLocalUpgrade = async () => {
		if (!upgradeTarget || !upgradeTarget.latestRemoteRevision || !localSourceDir.trim()) return
		await onUpgradeWeight(
			upgradeTarget.weightAssetId,
			upgradeTarget.latestRemoteRevision,
			localSourceDir.trim(),
		)
		setUpgradeTarget(null)
	}

	const openDelete = async (assetId: string) => {
		setDeleteTarget(await onRequestDeletePreview(assetId))
	}

	const handleAddAlias = async () => {
		if (!newAliasName.trim() || !newAliasTarget) return
		await onSaveAlias(newAliasName.trim(), newAliasTarget, 'Custom logical alias')
		setNewAliasName('')
	}

	return (
		<>
			<PageHeader
				title="Models, Weights & Runtimes"
				description="Inspect honest model capabilities, verify weight manifests, control isolated workers, and manage logical aliases."
				filters={
					<>
						<Input
							value={filter.query}
							onChange={(e) => setFilter((prev) => ({ ...prev, query: e.target.value }))}
							placeholder="Search model, family, or alias"
							aria-label="Search models"
							className="w-full sm:w-64"
						/>
						<SegmentControl
							aria-label="Task filter"
							value={filter.task}
							onValueChange={(v) =>
								setFilter((prev) => ({ ...prev, task: v as ModelFilterState['task'] }))
							}
							className="max-w-full"
							options={[
								{ value: 'all', label: 'All' },
								{ value: 'stt', label: 'STT' },
								{ value: 'tts', label: 'TTS' },
								{ value: 'alignment', label: 'Alignment' },
								{ value: 'diarization', label: 'Diarization' },
								{ value: 'audio_decision', label: 'Decision' },
								{ value: 'audio_chat', label: 'Chat' },
								{ value: 'turn_detection', label: 'ATD' },
							]}
						/>
						<Select
							value={filter.sortBy}
							onValueChange={(v) => {
								const nextKey = v as ModelSortKey
								setFilter((prev) => ({
									...prev,
									sortBy: nextKey,
									sortDir: defaultSortDirection(nextKey),
								}))
							}}
						>
							<SelectTrigger className="w-full sm:w-48" aria-label="Sort models">
								<SelectValue />
							</SelectTrigger>
							<SelectContent>
								<SelectItem value="type">Sort · Type &amp; Weight</SelectItem>
								<SelectItem value="size">Sort · Disk Size</SelectItem>
								<SelectItem value="calls">Sort · 30-Day Calls</SelectItem>
								<SelectItem value="name">Sort · Name</SelectItem>
							</SelectContent>
						</Select>
						<Button
							variant={filter.coldOnly ? 'default' : 'outline'}
							size="sm"
							aria-pressed={filter.coldOnly}
							onClick={() => setFilter((prev) => ({ ...prev, coldOnly: !prev.coldOnly }))}
						>
							Cold Only
						</Button>
					</>
				}
			/>

			<LayerCard padding="none">
				{visibleModels.length === 0 ? (
					<LayerCard.Empty
						title="No models match"
						description="Adjust the search text or filters."
					/>
				) : (
					<div
						data-basalt-table-container=""
						data-edge="attached"
						className="min-w-0 overflow-x-auto"
					>
						<Table density="compact">
							<TableHeader>
								<TableRow>
									<TableHead className="w-28">
										<TableSortableHeader
											sorted={filter.sortBy === 'type' ? filter.sortDir : undefined}
											onClick={() => handleHeaderSort('type')}
										>
											Type
										</TableSortableHeader>
									</TableHead>
									<TableHead>
										<TableSortableHeader
											sorted={filter.sortBy === 'name' ? filter.sortDir : undefined}
											onClick={() => handleHeaderSort('name')}
										>
											Model
										</TableSortableHeader>
									</TableHead>
									<TableHead>
										<TableSortableHeader
											sorted={filter.sortBy === 'size' ? filter.sortDir : undefined}
											onClick={() => handleHeaderSort('size')}
										>
											Weight
										</TableSortableHeader>
									</TableHead>
									<TableHead>
										<TableSortableHeader
											sorted={filter.sortBy === 'calls' ? filter.sortDir : undefined}
											onClick={() => handleHeaderSort('calls')}
										>
											Runtime
										</TableSortableHeader>
									</TableHead>
									<TableHead textAlign="end">Actions</TableHead>
								</TableRow>
							</TableHeader>
							<TableBody>
								{visibleModels.map((model) => {
									const isRunning =
										model.runtimeStatus === 'ready' || model.runtimeStatus === 'busy'
									return (
										<TableRow key={model.id}>
											<TableCell className="align-middle whitespace-nowrap">
												<TaskTag task={model.task} />
											</TableCell>
											<TableCell className="align-middle">
												<div className="flex min-w-0 flex-col gap-2">
													<div className="flex flex-wrap items-center gap-2">
														<span className="font-medium">{model.displayName}</span>
													</div>
													<div className="flex flex-wrap items-center gap-2 whitespace-nowrap text-basalt-xs text-basalt-muted-foreground">
														<span className="font-mono">{model.id}</span>
														{model.aliases.map((a) => (
															<Badge key={a} tone="info" variant="outline">
																{a}
															</Badge>
														))}
													</div>
													<div className="flex flex-wrap gap-1 whitespace-nowrap">
														{summarizeCapabilities(model).map((cap) => (
															<Badge key={cap.label} tone={cap.tone}>
																{cap.label}
															</Badge>
														))}
													</div>
												</div>
											</TableCell>
											<TableCell className="align-middle">
												<div className="flex flex-col gap-1 whitespace-nowrap text-basalt-xs">
													<span className="font-mono text-basalt-sm font-medium tabular-nums">
														{formatBytes(model.sizeBytes)}
													</span>
													<span className="text-basalt-muted-foreground">
														{model.quantization ?? 'Native'} ·{' '}
														{formatShortRevision(model.activeRevision)}
													</span>
													<span className="text-basalt-muted-foreground">{model.license}</span>
													{hasWeightUpdate(model) && (
														<Button
															size="sm"
															variant="outline"
															className="w-fit"
															onClick={() => openUpgrade(model)}
														>
															<ArrowUpCircle className="text-basalt-warning" />
															Update · {formatShortRevision(model.latestRemoteRevision ?? '')}
														</Button>
													)}
												</div>
											</TableCell>
											<TableCell className="align-middle">
												<div className="flex flex-col items-start gap-1 whitespace-nowrap">
													<RuntimeStatusBadge status={model.runtimeStatus} />
													<span className="font-mono text-basalt-xs text-basalt-muted-foreground">
														{model.runtimeId}
													</span>
													<span className="text-basalt-xs tabular-nums text-basalt-muted-foreground">
														{formatCallCount(model.usage.callsLast30Days)} ·{' '}
														{formatRtfx(model.usage.avgRtfx)}
													</span>
												</div>
											</TableCell>
											<TableCell textAlign="end" className="align-middle">
												<div className="flex items-center justify-end gap-1">
													<IconAction
														label={isRunning ? `Stop ${model.id}` : `Start ${model.id}`}
														loading={
															busyId === `${model.runtimeId}:start` ||
															busyId === `${model.runtimeId}:stop`
														}
														onClick={() =>
															void onRuntimeAction(model.runtimeId, isRunning ? 'stop' : 'start')
														}
													>
														{isRunning ? (
															<Square className="size-4" />
														) : (
															<Play className="size-4" />
														)}
													</IconAction>
													<IconAction
														label={`Smoke ${model.id}`}
														loading={busyId === `${model.runtimeId}:smoke`}
														onClick={() => void onRuntimeAction(model.runtimeId, 'smoke')}
													>
														<Zap className="size-4" />
													</IconAction>
													<IconAction
														label={`Verify ${model.id}`}
														loading={busyId === `verify:${model.weightAssetId}`}
														onClick={() => void onVerifyWeight(model.weightAssetId)}
													>
														<ShieldCheck className="size-4" />
													</IconAction>
													<IconAction
														label={`Check updates for ${model.id}`}
														loading={busyId === `check:${model.weightAssetId}`}
														onClick={() => void onCheckUpdate(model.weightAssetId)}
													>
														<RefreshCw className="size-4" />
													</IconAction>
													{hasWeightUpdate(model) && (
														<IconAction
															label={`Upgrade ${model.id}`}
															loading={busyId === `upgrade:${model.weightAssetId}`}
															onClick={() => openUpgrade(model)}
														>
															<ArrowUpCircle className="size-4 text-basalt-warning" />
														</IconAction>
													)}
													<IconAction
														label={`Delete ${model.id}`}
														onClick={() => void openDelete(model.weightAssetId)}
													>
														<Trash2 className="size-4 text-basalt-danger" />
													</IconAction>
												</div>
											</TableCell>
										</TableRow>
									)
								})}
							</TableBody>
						</Table>
					</div>
				)}
			</LayerCard>

			<div className="grid min-w-0 grid-cols-1 gap-basalt-layout xl:grid-cols-2">
				<LayerCard className="min-w-0">
					<CardHeading
						title="Logical Aliases"
						description="Stable names for downstream apps, e.g. stt/default, tts/default, tts/fast, alignment/default, diarization/default, audio-decision/default, audio-chat/default, and turn-detection/default."
					/>
					<LayerCard.Body className="space-y-2">
						{aliases.map((alias) => (
							<div
								key={alias.alias}
								className="flex flex-col gap-2 rounded-basalt-md border border-basalt-border/60 bg-basalt-background/40 px-3 py-2 sm:flex-row sm:items-center sm:justify-between sm:gap-3"
							>
								<div className="flex min-w-0 items-center gap-2">
									<Code className="truncate">{alias.alias}</Code>
									<ArrowRight
										className="hidden size-3.5 shrink-0 text-basalt-muted-foreground sm:block"
										aria-hidden="true"
									/>
								</div>
								<Select
									value={alias.targetModelId}
									onValueChange={(target) =>
										void onSaveAlias(alias.alias, target, alias.description)
									}
								>
									<SelectTrigger
										className="w-full min-w-0 sm:w-64 [&>span]:truncate"
										aria-label={`Target for ${alias.alias}`}
									>
										<SelectValue />
									</SelectTrigger>
									<SelectContent>
										{models.map((m) => (
											<SelectItem key={m.id} value={m.id}>
												{m.id}
											</SelectItem>
										))}
									</SelectContent>
								</Select>
							</div>
						))}
						<div className="flex flex-col gap-2 border-t border-basalt-border/60 pt-3 sm:flex-row sm:items-center">
							<Input
								value={newAliasName}
								onChange={(e) => setNewAliasName(e.target.value)}
								placeholder="e.g. stt/meeting"
								aria-label="New alias name"
								className="min-w-0 sm:flex-1"
							/>
							<Select value={newAliasTarget} onValueChange={setNewAliasTarget}>
								<SelectTrigger
									className="w-full min-w-0 sm:w-48 [&>span]:truncate"
									aria-label="New alias target"
								>
									<SelectValue placeholder="Target model" />
								</SelectTrigger>
								<SelectContent>
									{models.map((m) => (
										<SelectItem key={m.id} value={m.id}>
											{m.id}
										</SelectItem>
									))}
								</SelectContent>
							</Select>
							<Button
								size="sm"
								className="self-end sm:self-auto"
								onClick={() => void handleAddAlias()}
							>
								<Plus className="size-4" />
								Bind
							</Button>
						</div>
					</LayerCard.Body>
				</LayerCard>

				<LayerCard className="min-w-0">
					<CardHeading
						title="Isolated Runtimes"
						description="One isolated uv environment per engine, bound to loopback ports."
					/>
					<LayerCard.Body className="space-y-2">
						{runtimes.map((rt) => (
							<div
								key={rt.id}
								className="flex items-center justify-between gap-3 rounded-basalt-md border border-basalt-border/60 bg-basalt-background/40 px-3 py-2"
							>
								<div className="min-w-0 flex-1 space-y-1">
									<div className="flex min-w-0 flex-wrap items-center gap-2">
										<span className="truncate text-basalt-sm font-medium">{rt.displayName}</span>
										<RuntimeStatusBadge status={rt.status} />
									</div>
									<div className="truncate font-mono text-basalt-xs text-basalt-muted-foreground">
										{formatDriverLabel(rt.driver)} · {formatResidencyLabel(rt.residency)} · :
										{rt.port}
									</div>
								</div>
								<Button
									size="sm"
									variant="outline"
									loading={busyId === `${rt.id}:unload`}
									disabled={rt.status === 'stopped'}
									onClick={() => void onRuntimeAction(rt.id, 'unload')}
								>
									Unload
								</Button>
							</div>
						))}
					</LayerCard.Body>
				</LayerCard>
			</div>

			<Dialog
				open={upgradeTarget !== null}
				onOpenChange={(open) => {
					if (!open) setUpgradeTarget(null)
				}}
			>
				<DialogContent size="xl">
					<DialogHeader>
						<DialogTitle>Upgrade {upgradeTarget?.displayName ?? ''}</DialogTitle>
						<DialogDescription>
							{upgradeTarget
								? `${upgradeTarget.sourceRepo ?? upgradeTarget.upstreamModelRef} · ${formatShortRevision(upgradeTarget.activeRevision)} → ${formatShortRevision(upgradeTarget.latestRemoteRevision ?? '')}`
								: ''}
						</DialogDescription>
					</DialogHeader>
					{upgradeTarget && (
						<div className="space-y-4">
							<div className="space-y-2">
								<div className="flex flex-wrap items-center justify-between gap-3">
									<span className="text-basalt-xs font-medium text-basalt-muted-foreground">
										Agent Upgrade Prompt (includes repo paths, API &amp; smoke tests)
									</span>
									<Button
										size="sm"
										variant="default"
										onClick={() => void handleCopyUpgradePrompt()}
									>
										{promptCopied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
										{promptCopied ? 'Copied' : 'Copy Agent Prompt'}
									</Button>
								</div>
								<Textarea
									readOnly
									rows={12}
									value={buildUpgradeAgentPrompt(upgradeTarget)}
									className="font-mono text-basalt-xs"
								/>
							</div>
							<div className="space-y-2 border-t border-basalt-border/60 pt-3">
								<span className="text-basalt-xs font-medium text-basalt-muted-foreground">
									Or apply directly from an already-downloaded local snapshot directory:
								</span>
								<div className="flex flex-wrap items-center gap-2">
									<Input
										value={localSourceDir}
										onChange={(e) => setLocalSourceDir(e.target.value)}
										placeholder={`/tmp/kiwy-upgrade-${upgradeTarget.weightAssetId}`}
										aria-label="Local snapshot directory"
										className="min-w-0 flex-1 font-mono text-basalt-xs"
									/>
									<Button
										size="sm"
										variant="outline"
										disabled={!localSourceDir.trim()}
										loading={busyId === `upgrade:${upgradeTarget.weightAssetId}`}
										onClick={() => void handleApplyLocalUpgrade()}
									>
										Apply Local Upgrade
									</Button>
								</div>
							</div>
						</div>
					)}
					<DialogFooter>
						<Button variant="ghost" onClick={() => setUpgradeTarget(null)}>
							Close
						</Button>
					</DialogFooter>
				</DialogContent>
			</Dialog>

			<ConfirmDialog
				open={deleteTarget !== null}
				onOpenChange={(open) => {
					if (!open) setDeleteTarget(null)
				}}
				variant="destructive"
				title={`Delete weight asset ${deleteTarget?.assetId ?? ''}?`}
				description={
					deleteTarget
						? `This stops ${deleteTarget.affectedRuntimeIds.length} runtime(s), removes ${deleteTarget.affectedModelIds.length} model(s) (${deleteTarget.affectedModelIds.join(', ') || 'none'}), clears ${deleteTarget.affectedAliases.length} alias(es), and reclaims ${formatBytes(deleteTarget.sizeBytes)} plus orphan blobs.`
						: ''
				}
				confirmLabel="Delete & Reclaim Disk"
				onConfirm={async () => {
					if (!deleteTarget) return
					const id = deleteTarget.assetId
					setDeleteTarget(null)
					await onConfirmDeleteWeight(id)
				}}
			/>
		</>
	)
}
