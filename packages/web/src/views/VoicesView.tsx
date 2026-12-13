import { type PublicVoiceProfile, formatBytes, formatDurationMs } from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import { Input } from '@nocoo/basalt/components/input'
import { Label } from '@nocoo/basalt/components/label'
import { LayerCard } from '@nocoo/basalt/components/layer-card'
import { PageHeader } from '@nocoo/basalt/components/page-header'
import { Textarea } from '@nocoo/basalt/components/textarea'
import { CheckCircle2, Sparkles, Trash2, Upload } from '@nocoo/basalt/icons'
import { useState } from 'react'
import { createBrowserTestWav } from '../viewmodels/playground.state.ts'

export function VoicesView({
	voices,
	busyId,
	onUploadVoice,
	onTranscribeVoice,
	onSaveTranscript,
	onDeleteVoice,
}: {
	voices: readonly PublicVoiceProfile[]
	busyId: string | null
	onUploadVoice: (params: {
		id: string
		displayName: string
		language: string
		gender: string
		referenceText: string
		file: Blob
		filename: string
	}) => Promise<void>
	onTranscribeVoice: (voiceId: string) => Promise<void>
	onSaveTranscript: (voiceId: string, referenceText: string, verified: boolean) => Promise<void>
	onDeleteVoice: (voiceId: string) => Promise<void>
}) {
	const [id, setId] = useState('')
	const [displayName, setDisplayName] = useState('')
	const [referenceText, setReferenceText] = useState('')
	const [file, setFile] = useState<File | null>(null)
	const [drafts, setDrafts] = useState<Record<string, string>>({})

	const handleUpload = async () => {
		if (!id.trim()) return
		const audioBlob =
			file ?? new Blob([new Uint8Array(createBrowserTestWav(1000, 24000))], { type: 'audio/wav' })
		await onUploadVoice({
			id: id.trim(),
			displayName: displayName.trim() || id.trim(),
			language: 'zh',
			gender: 'unknown',
			referenceText,
			file: audioBlob,
			filename: file?.name ?? `${id.trim()}.wav`,
		})
		setId('')
		setDisplayName('')
		setReferenceText('')
		setFile(null)
	}

	return (
		<div className="flex flex-col gap-6">
			<PageHeader
				title="Reference Voice Library"
				description="Managed WAV voice profiles verified by SHA-256 on every synthesis request. Draft transcripts with local STT in one click."
			/>

			<LayerCard>
				<LayerCard.Header divided>
					<div>
						<LayerCard.Title>Register Reference Voice</LayerCard.Title>
						<LayerCard.Description>
							Upload a clean WAV reference clip (or leave empty to create a synthetic test profile).
						</LayerCard.Description>
					</div>
				</LayerCard.Header>
				<LayerCard.Body className="flex flex-col gap-4">
					<div className="grid grid-cols-1 gap-4 md:grid-cols-3">
						<div className="flex flex-col gap-1.5">
							<Label>Voice ID</Label>
							<Input
								value={id}
								onChange={(e) => setId(e.target.value)}
								placeholder="e.g. podcast-host-2"
							/>
						</div>
						<div className="flex flex-col gap-1.5">
							<Label>Display Name</Label>
							<Input
								value={displayName}
								onChange={(e) => setDisplayName(e.target.value)}
								placeholder="e.g. Podcast Host 2"
							/>
						</div>
						<div className="flex flex-col gap-1.5">
							<Label>WAV Reference File</Label>
							<Input
								type="file"
								accept="audio/wav,.wav"
								onChange={(e) => setFile(e.target.files?.[0] ?? null)}
							/>
						</div>
					</div>
					<div className="flex flex-col gap-1.5">
						<Label>Reference Transcript (optional — can be auto-drafted by local STT)</Label>
						<Textarea
							rows={2}
							value={referenceText}
							onChange={(e) => setReferenceText(e.target.value)}
							placeholder="Exact transcript of the reference audio..."
						/>
					</div>
					<div className="flex justify-end">
						<Button
							onClick={() => void handleUpload()}
							disabled={!id.trim()}
							loading={busyId === 'voice:upload'}
						>
							<Upload className="size-4" />
							Save Voice Profile
						</Button>
					</div>
				</LayerCard.Body>
			</LayerCard>

			<div className="grid grid-cols-1 gap-4 md:grid-cols-2">
				{voices.map((voice) => {
					const textValue = drafts[voice.id] ?? voice.referenceText
					return (
						<LayerCard key={voice.id} data-testid={`voice-card-${voice.id}`}>
							<LayerCard.Header divided>
								<div className="flex items-center justify-between gap-2">
									<div>
										<LayerCard.Title>{voice.displayName}</LayerCard.Title>
										<LayerCard.Description>
											<span className="font-mono">
												{voice.id} · {voice.sampleRate} Hz · {formatDurationMs(voice.durationMs)} ·{' '}
												{formatBytes(voice.sizeBytes)}
											</span>
										</LayerCard.Description>
									</div>
									<Badge tone={voice.transcriptVerified ? 'success' : 'warning'}>
										{voice.transcriptVerified ? 'Verified' : 'Draft'}
									</Badge>
								</div>
							</LayerCard.Header>
							<LayerCard.Body className="flex flex-col gap-3">
								<audio
									controls
									preload="none"
									src={`/api/voices/${encodeURIComponent(voice.id)}/audio`}
									className="w-full"
								>
									<track kind="captions" />
								</audio>
								<div className="font-mono text-xs text-basalt-muted-foreground">
									SHA-256: {voice.audioSha256.slice(0, 16)}...
								</div>
								<Textarea
									rows={2}
									value={textValue}
									onChange={(e) => setDrafts((prev) => ({ ...prev, [voice.id]: e.target.value }))}
								/>
								<div className="flex flex-wrap items-center justify-between gap-2">
									<Button
										size="sm"
										variant="outline"
										loading={busyId === `transcribe:${voice.id}`}
										onClick={async () => {
											await onTranscribeVoice(voice.id)
											setDrafts((prev) => {
												const copy = { ...prev }
												delete copy[voice.id]
												return copy
											})
										}}
									>
										<Sparkles className="size-3.5" />
										Auto-Draft via Local STT
									</Button>
									<div className="flex items-center gap-2">
										<Button
											size="sm"
											variant="secondary"
											loading={busyId === `save:${voice.id}`}
											onClick={() => void onSaveTranscript(voice.id, textValue, true)}
										>
											<CheckCircle2 className="size-3.5" />
											Verify
										</Button>
										<Button
											size="sm"
											variant="ghost"
											loading={busyId === `delete:${voice.id}`}
											onClick={() => void onDeleteVoice(voice.id)}
											aria-label={`Delete voice ${voice.id}`}
										>
											<Trash2 className="size-3.5 text-basalt-danger" />
										</Button>
									</div>
								</div>
							</LayerCard.Body>
						</LayerCard>
					)
				})}
			</div>
		</div>
	)
}
