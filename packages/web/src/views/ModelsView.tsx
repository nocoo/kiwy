import {
	type ModelAlias,
	type PublicModel,
	type PublicRuntime,
	formatBytes,
	formatRtfx,
} from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import { ConfirmDialog } from '@nocoo/basalt/components/confirm-dialog'
import { Input } from '@nocoo/basalt/components/input'
import { LayerCard } from '@nocoo/basalt/components/layer-card'
import { PageHeader } from '@nocoo/basalt/components/page-header'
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
import {
	CheckCircle2,
	Play,
	RefreshCw,
	ShieldCheck,
	Square,
	Trash2,
	Zap,
} from '@nocoo/basalt/icons'
import { useState } from 'react'
import type { DeletePreviewResponse } from '../services/api-client.ts'
import {
	type ModelFilterState,
	filterAndSortModels,
	runtimeStatusTone,
	summarizeCapabilities,
} from '../viewmodels/models.state.ts'

export function ModelsView({
	models,
	aliases,
	runtimes,
	busyId,
	onRuntimeAction,
	onVerifyWeight,
	onCheckUpdate,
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
	onRequestDeletePreview: (assetId: string) => Promise<DeletePreviewResponse>
	onConfirmDeleteWeight: (assetId: string) => Promise<void>
	onSaveAlias: (alias: string, targetModelId: string, description: string) => Promise<void>
}) {
	const [filter, setFilter] = useState<ModelFilterState>({
		task: 'all',
		query: '',
		coldOnly: false,
		sortBy: 'size',
	})
	const [deleteTarget, setDeleteTarget] = useState<DeletePreviewResponse | null>(null)
	const [newAliasName, setNewAliasName] = useState('')
	const [newAliasTarget, setNewAliasTarget] = useState('')

	const visibleModels = filterAndSortModels(models, filter)

	const openDelete = async (assetId: string) => {
		const preview = await onRequestDeletePreview(assetId)
		setDeleteTarget(preview)
	}

	const handleAddAlias = async () => {
		if (!newAliasName.trim() || !newAliasTarget) return
		await onSaveAlias(newAliasName.trim(), newAliasTarget, 'Custom logical alias')
		setNewAliasName('')
	}

	return (
		<div className="flex flex-col gap-6">
			<PageHeader
				title="Models, Weights & Runtimes"
				description="Inspect honest model capabilities, verify weight SHA-256 manifests, control isolated workers, and manage logical aliases."
			/>

			<LayerCard>
				<LayerCard.Header divided>
					<div className="flex flex-wrap items-center gap-3">
						<Input
							value={filter.query}
							onChange={(e) => setFilter((prev) => ({ ...prev, query: e.target.value }))}
							placeholder="Filter by model, family, or alias..."
							className="w-64"
						/>
						<Select
							value={filter.task}
							onValueChange={(v) =>
								setFilter((prev) => ({ ...prev, task: v as ModelFilterState['task'] }))
							}
						>
							<SelectTrigger className="w-36">
								<SelectValue placeholder="Task" />
							</SelectTrigger>
							<SelectContent>
								<SelectItem value="all">All Tasks</SelectItem>
								<SelectItem value="stt">STT Only</SelectItem>
								<SelectItem value="tts">TTS Only</SelectItem>
							</SelectContent>
						</Select>
						<Select
							value={filter.sortBy}
							onValueChange={(v) =>
								setFilter((prev) => ({ ...prev, sortBy: v as ModelFilterState['sortBy'] }))
							}
						>
							<SelectTrigger className="w-40">
								<SelectValue placeholder="Sort" />
							</SelectTrigger>
							<SelectContent>
								<SelectItem value="size">Sort: Disk Size</SelectItem>
								<SelectItem value="calls">Sort: 30d Calls</SelectItem>
								<SelectItem value="name">Sort: Name</SelectItem>
							</SelectContent>
						</Select>
						<Button
							variant={filter.coldOnly ? 'default' : 'outline'}
							size="sm"
							onClick={() => setFilter((prev) => ({ ...prev, coldOnly: !prev.coldOnly }))}
						>
							Cold Only
						</Button>
					</div>
				</LayerCard.Header>
				<LayerCard.Body>
					<Table>
						<TableHeader>
							<TableRow>
								<TableHead>Model & Capabilities</TableHead>
								<TableHead>Weight & Size</TableHead>
								<TableHead>Runtime</TableHead>
								<TableHead textAlign="end">30d Usage</TableHead>
								<TableHead textAlign="end">Actions</TableHead>
							</TableRow>
						</TableHeader>
						<TableBody>
							{visibleModels.map((model) => {
								const caps = summarizeCapabilities(model)
								const isRunning = model.runtimeStatus === 'ready' || model.runtimeStatus === 'busy'
								return (
									<TableRow key={model.id}>
										<TableCell>
											<div className="flex flex-col gap-1">
												<div className="flex items-center gap-2">
													<span className="font-medium">{model.displayName}</span>
													<Badge tone="neutral">{model.task.toUpperCase()}</Badge>
													{model.aliases.map((a) => (
														<Badge key={a} tone="info" variant="outline">
															{a}
														</Badge>
													))}
												</div>
												<div className="font-mono text-xs text-basalt-muted-foreground">
													{model.id} · {model.family} · {model.license}
												</div>
												<div className="flex flex-wrap gap-1 pt-0.5">
													{caps.map((cap) => (
														<Badge key={cap} tone="neutral" variant="soft">
															{cap}
														</Badge>
													))}
												</div>
											</div>
										</TableCell>
										<TableCell>
											<div className="flex flex-col gap-0.5 text-xs">
												<span className="font-mono font-medium">
													{formatBytes(model.sizeBytes)}
												</span>
												<span className="font-mono text-basalt-muted-foreground">
													{model.quantization ?? 'native'} · {model.activeRevision}
												</span>
												{model.latestRemoteRevision && (
													<Badge tone="info">
														Update: {model.latestRemoteRevision.slice(0, 8)}
													</Badge>
												)}
											</div>
										</TableCell>
										<TableCell>
											<div className="flex flex-col gap-1">
												<Badge tone={runtimeStatusTone(model.runtimeStatus)} dot>
													{model.runtimeStatus}
												</Badge>
												<span className="font-mono text-xs text-basalt-muted-foreground">
													{model.runtimeId}
												</span>
											</div>
										</TableCell>
										<TableCell textAlign="end">
											<div className="flex flex-col items-end gap-0.5 text-xs">
												<span className="font-mono">{model.usage.callsLast30Days} calls</span>
												<span className="font-mono text-basalt-muted-foreground">
													RTFx {formatRtfx(model.usage.avgRtfx)}
												</span>
											</div>
										</TableCell>
										<TableCell textAlign="end">
											<div className="flex flex-wrap justify-end gap-1">
												<Button
													size="sm"
													variant="outline"
													loading={
														busyId === `${model.runtimeId}:start` ||
														busyId === `${model.runtimeId}:stop`
													}
													onClick={() =>
														void onRuntimeAction(model.runtimeId, isRunning ? 'stop' : 'start')
													}
												>
													{isRunning ? (
														<Square className="size-3.5" />
													) : (
														<Play className="size-3.5" />
													)}
													{isRunning ? 'Stop' : 'Start'}
												</Button>
												<Button
													size="sm"
													variant="outline"
													loading={busyId === `${model.runtimeId}:smoke`}
													onClick={() => void onRuntimeAction(model.runtimeId, 'smoke')}
												>
													<Zap className="size-3.5" />
													Smoke
												</Button>
												<Button
													size="sm"
													variant="ghost"
													loading={busyId === `verify:${model.weightAssetId}`}
													onClick={() => void onVerifyWeight(model.weightAssetId)}
													aria-label={`Verify ${model.id}`}
												>
													<ShieldCheck className="size-3.5" />
												</Button>
												<Button
													size="sm"
													variant="ghost"
													loading={busyId === `check:${model.weightAssetId}`}
													onClick={() => void onCheckUpdate(model.weightAssetId)}
													aria-label={`Check updates for ${model.id}`}
												>
													<RefreshCw className="size-3.5" />
												</Button>
												<Button
													size="sm"
													variant="ghost"
													onClick={() => void openDelete(model.weightAssetId)}
													aria-label={`Delete ${model.id}`}
												>
													<Trash2 className="size-3.5 text-basalt-danger" />
												</Button>
											</div>
										</TableCell>
									</TableRow>
								)
							})}
						</TableBody>
					</Table>
				</LayerCard.Body>
			</LayerCard>

			<div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
				<LayerCard>
					<LayerCard.Header divided>
						<div>
							<LayerCard.Title>Logical Aliases</LayerCard.Title>
							<LayerCard.Description>
								Route downstream apps to stable names like stt/default or tts/default.
							</LayerCard.Description>
						</div>
					</LayerCard.Header>
					<LayerCard.Body className="flex flex-col gap-3">
						{aliases.map((alias) => (
							<div
								key={alias.alias}
								className="flex items-center justify-between gap-2 rounded-basalt-md bg-basalt-muted/40 px-3 py-2 text-sm"
							>
								<span className="font-mono font-medium">{alias.alias}</span>
								<Select
									value={alias.targetModelId}
									onValueChange={(target) =>
										void onSaveAlias(alias.alias, target, alias.description)
									}
								>
									<SelectTrigger className="w-56">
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
						<div className="flex items-center gap-2 border-t border-basalt-border pt-3">
							<Input
								value={newAliasName}
								onChange={(e) => setNewAliasName(e.target.value)}
								placeholder="e.g. stt/meeting"
								className="flex-1"
							/>
							<Select value={newAliasTarget} onValueChange={setNewAliasTarget}>
								<SelectTrigger className="w-48">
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
							<Button size="sm" onClick={() => void handleAddAlias()}>
								<CheckCircle2 className="size-4" />
								Bind
							</Button>
						</div>
					</LayerCard.Body>
				</LayerCard>

				<LayerCard>
					<LayerCard.Header divided>
						<div>
							<LayerCard.Title>Isolated Runtimes</LayerCard.Title>
							<LayerCard.Description>
								Each engine runs in its own isolated uv environment on loopback ports.
							</LayerCard.Description>
						</div>
					</LayerCard.Header>
					<LayerCard.Body className="flex flex-col gap-2">
						{runtimes.map((rt) => (
							<div
								key={rt.id}
								className="flex items-center justify-between rounded-basalt-md bg-basalt-muted/40 px-3 py-2 text-sm"
							>
								<div className="flex flex-col">
									<div className="flex items-center gap-2">
										<span className="font-medium">{rt.displayName}</span>
										<Badge tone={runtimeStatusTone(rt.status)} dot>
											{rt.status}
										</Badge>
									</div>
									<span className="font-mono text-xs text-basalt-muted-foreground">
										{rt.driver} · {rt.residency} · :{rt.port}
									</span>
								</div>
								<Button
									size="sm"
									variant="outline"
									loading={busyId === `${rt.id}:unload`}
									onClick={() => void onRuntimeAction(rt.id, 'unload')}
								>
									Unload
								</Button>
							</div>
						))}
					</LayerCard.Body>
				</LayerCard>
			</div>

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
		</div>
	)
}
