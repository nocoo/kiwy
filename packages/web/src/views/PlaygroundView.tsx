import type { PublicModel, PublicVoiceProfile, TtsCapabilities } from '@kiwy/shared'
import { Badge } from '@nocoo/basalt/components/badge'
import { Button } from '@nocoo/basalt/components/button'
import { Input } from '@nocoo/basalt/components/input'
import { Label } from '@nocoo/basalt/components/label'
import { LayerCard } from '@nocoo/basalt/components/layer-card'
import { PageHeader } from '@nocoo/basalt/components/page-header'
import {
	Select,
	SelectContent,
	SelectItem,
	SelectTrigger,
	SelectValue,
} from '@nocoo/basalt/components/select'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@nocoo/basalt/components/tabs'
import { Textarea } from '@nocoo/basalt/components/textarea'
import { Play, Volume2, Waves } from '@nocoo/basalt/icons'
import { useState } from 'react'

import { CardHeading } from '../components/CardHeading.tsx'
import type { SttPlaygroundResult, TtsPlaygroundResult } from '../services/api-client.ts'
import { formatWarningLabel } from '../viewmodels/badge-format.state.ts'
import { createBrowserTestWav, evaluateSyncTtsGuard } from '../viewmodels/playground.state.ts'

export function PlaygroundView({
	models,
	voices,
	onRunStt,
	onRunTts,
	onSubmitLongform,
}: {
	models: readonly PublicModel[]
	voices: readonly PublicVoiceProfile[]
	onRunStt: (params: {
		model: string
		audioBlob: Blob
		filename: string
		language: string
		prompt: string
	}) => Promise<SttPlaygroundResult>
	onRunTts: (params: {
		model: string
		input: string
		voice: string
		speed: number
		instructions: string
	}) => Promise<TtsPlaygroundResult>
	onSubmitLongform: (params: { model: string; voice: string; input: string }) => Promise<void>
}) {
	const sttModels = models.filter((m) => m.task === 'stt')
	const ttsModels = models.filter((m) => m.task === 'tts')

	const [sttModel, setSttModel] = useState(sttModels[0]?.id ?? 'stt/default')
	const [sttLang, setSttLang] = useState('auto')
	const [sttPrompt, setSttPrompt] = useState('')
	const [sttFile, setSttFile] = useState<File | null>(null)
	const [sttBusy, setSttBusy] = useState(false)
	const [sttResult, setSttResult] = useState<SttPlaygroundResult | null>(null)

	const [ttsModel, setTtsModel] = useState(ttsModels[0]?.id ?? 'tts/default')
	const [ttsVoice, setTtsVoice] = useState(voices[0]?.id ?? '')
	const [ttsText, setTtsText] = useState('欢迎使用 Kiwy 本地语音模型网关进行语音合成测试。')
	const [ttsInstructions, setTtsInstructions] = useState('')
	const [ttsBusy, setTtsBusy] = useState(false)
	const [ttsResult, setTtsResult] = useState<TtsPlaygroundResult | null>(null)

	const selectedTtsObj = ttsModels.find((m) => m.id === ttsModel)
	const maxSyncTokens =
		selectedTtsObj?.capabilities.task === 'tts'
			? (selectedTtsObj.capabilities as TtsCapabilities).maxSyncTokens
			: undefined
	const ttsGuard = evaluateSyncTtsGuard(ttsText, maxSyncTokens)

	const handleSttRun = async () => {
		setSttBusy(true)
		try {
			const blob =
				sttFile ??
				new Blob([new Uint8Array(createBrowserTestWav(800, 16000))], { type: 'audio/wav' })
			const filename = sttFile?.name ?? 'synthetic-sample.wav'
			const result = await onRunStt({
				model: sttModel || sttModels[0]?.id || 'stt/default',
				audioBlob: blob,
				filename,
				language: sttLang,
				prompt: sttPrompt,
			})
			setSttResult(result)
		} finally {
			setSttBusy(false)
		}
	}

	const handleTtsRun = async () => {
		setTtsBusy(true)
		try {
			const result = await onRunTts({
				model: ttsModel || ttsModels[0]?.id || 'tts/default',
				input: ttsText,
				voice: ttsVoice,
				speed: 1.0,
				instructions: ttsInstructions,
			})
			setTtsResult(result)
		} finally {
			setTtsBusy(false)
		}
	}

	return (
		<>
			<PageHeader
				title="STT & TTS Playground"
				description="Run live speech recognition and voice synthesis through the loopback /v1/* gateway."
			/>

			<Tabs defaultValue="stt">
				<TabsList>
					<TabsTrigger value="stt">
						<Waves className="size-4" />
						Speech-to-Text (STT)
					</TabsTrigger>
					<TabsTrigger value="tts">
						<Volume2 className="size-4" />
						Text-to-Speech (TTS)
					</TabsTrigger>
				</TabsList>

				<TabsContent value="stt">
					<LayerCard>
						<CardHeading
							title="Speech-to-Text"
							description="Upload audio or run a synthetic sample; unsupported options return honest warnings."
						/>
						<LayerCard.Body className="space-y-4">
							<div className="grid min-w-0 grid-cols-1 gap-4 md:grid-cols-3">
								<div className="flex min-w-0 flex-col gap-2">
									<Label>STT Model / Alias</Label>
									<Select value={sttModel} onValueChange={setSttModel}>
										<SelectTrigger className="min-w-0 [&>span]:truncate">
											<SelectValue placeholder="Select STT model" />
										</SelectTrigger>
										<SelectContent>
											<SelectItem value="stt/default">stt/default</SelectItem>
											{sttModels.map((m) => (
												<SelectItem key={m.id} value={m.id}>
													{m.displayName}
												</SelectItem>
											))}
										</SelectContent>
									</Select>
								</div>
								<div className="flex min-w-0 flex-col gap-2">
									<Label>Language</Label>
									<Select value={sttLang} onValueChange={setSttLang}>
										<SelectTrigger className="min-w-0 [&>span]:truncate">
											<SelectValue />
										</SelectTrigger>
										<SelectContent>
											<SelectItem value="auto">Auto-detect</SelectItem>
											<SelectItem value="zh">Chinese (zh)</SelectItem>
											<SelectItem value="en">English (en)</SelectItem>
											<SelectItem value="ja">Japanese (ja)</SelectItem>
										</SelectContent>
									</Select>
								</div>
								<div className="flex min-w-0 flex-col gap-2">
									<Label>Audio File (optional)</Label>
									<Input
										type="file"
										className="file:mr-3"
										accept="audio/*"
										onChange={(e) => setSttFile(e.target.files?.[0] ?? null)}
									/>
								</div>
							</div>

							<div className="flex flex-col gap-2">
								<Label>Hotwords / Prompt</Label>
								<Input
									value={sttPrompt}
									onChange={(e) => setSttPrompt(e.target.value)}
									placeholder="Optional domain terms or context prompt"
								/>
							</div>

							<div className="flex justify-end">
								<Button onClick={() => void handleSttRun()} loading={sttBusy}>
									<Play className="size-4" />
									Transcribe Audio
								</Button>
							</div>
						</LayerCard.Body>
						{sttResult && (
							<LayerCard.Well className="space-y-3">
								<div className="flex flex-wrap items-center gap-2">
									<Badge tone="success">{sttResult.resolvedModel}</Badge>
									<Badge tone="neutral">Decode {sttResult.decodeMs.toFixed(1)} ms</Badge>
									<Badge tone="neutral">Queue {sttResult.queueMs.toFixed(1)} ms</Badge>
									{sttResult.warnings.map((w) => (
										<Badge key={w} tone="warning">
											{formatWarningLabel(w)}
										</Badge>
									))}
								</div>
								<p className="text-basalt-base font-medium" data-testid="stt-transcript-output">
									{sttResult.response.text}
								</p>
								{sttResult.response.words && sttResult.response.words.length > 0 && (
									<div className="flex flex-wrap gap-1">
										{sttResult.response.words.map((w, idx) => (
											<Badge key={`${w.word}-${idx}`} tone="neutral" variant="outline">
												{w.word} · {w.start.toFixed(2)}s
											</Badge>
										))}
									</div>
								)}
							</LayerCard.Well>
						)}
					</LayerCard>
				</TabsContent>

				<TabsContent value="tts">
					<LayerCard>
						<CardHeading
							title="Text-to-Speech"
							description="Synthesis keeps the model's native sample rate; long scripts route to async jobs."
						/>
						<LayerCard.Body className="space-y-4">
							<div className="grid min-w-0 grid-cols-1 gap-4 md:grid-cols-3">
								<div className="flex min-w-0 flex-col gap-2">
									<Label>TTS Model / Alias</Label>
									<Select value={ttsModel} onValueChange={setTtsModel}>
										<SelectTrigger className="min-w-0 [&>span]:truncate">
											<SelectValue placeholder="Select TTS model" />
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
								<div className="flex min-w-0 flex-col gap-2">
									<Label>Reference Voice</Label>
									<Select value={ttsVoice} onValueChange={setTtsVoice}>
										<SelectTrigger className="min-w-0 [&>span]:truncate">
											<SelectValue placeholder="Select voice" />
										</SelectTrigger>
										<SelectContent>
											{voices.map((v) => (
												<SelectItem key={v.id} value={v.id}>
													{v.displayName} ({v.id})
												</SelectItem>
											))}
										</SelectContent>
									</Select>
								</div>
								<div className="flex min-w-0 flex-col gap-2">
									<Label>Style Instructions (optional)</Label>
									<Input
										value={ttsInstructions}
										onChange={(e) => setTtsInstructions(e.target.value)}
										placeholder="e.g. calm podcast host"
									/>
								</div>
							</div>

							<div className="flex flex-col gap-2">
								<div className="flex flex-wrap items-center justify-between gap-2">
									<Label>Input Text</Label>
									<span className="font-mono text-basalt-xs tabular-nums text-basalt-muted-foreground">
										~{ttsGuard.estimatedTokens} tokens
										{maxSyncTokens ? ` / sync limit ${maxSyncTokens}` : ''}
									</span>
								</div>
								<Textarea
									rows={4}
									value={ttsText}
									onChange={(e) => setTtsText(e.target.value)}
									placeholder="Enter speech text..."
								/>
							</div>

							<div className="flex flex-wrap items-center justify-end gap-2">
								{ttsGuard.exceedsSyncLimit && (
									<Button
										variant="secondary"
										onClick={() =>
											void onSubmitLongform({
												model: ttsModel,
												voice: ttsVoice,
												input: ttsText,
											})
										}
									>
										Queue as Longform Job
									</Button>
								)}
								<Button
									onClick={() => void handleTtsRun()}
									loading={ttsBusy}
									disabled={!ttsText.trim() || ttsGuard.exceedsSyncLimit}
								>
									<Volume2 className="size-4" />
									Synthesize Speech
								</Button>
							</div>
						</LayerCard.Body>
						{ttsResult && (
							<LayerCard.Well className="space-y-3" data-testid="tts-audio-output">
								<div className="flex flex-wrap items-center gap-2">
									<Badge tone="success">{ttsResult.resolvedModel}</Badge>
									<Badge tone="info">{ttsResult.sampleRate} Hz Native</Badge>
									<Badge tone="neutral">{ttsResult.durationMs} ms</Badge>
									<Badge tone="neutral">Decode {ttsResult.decodeMs.toFixed(1)} ms</Badge>
								</div>
								<audio controls src={ttsResult.audioBlobUrl} className="w-full">
									<track kind="captions" />
								</audio>
							</LayerCard.Well>
						)}
					</LayerCard>
				</TabsContent>
			</Tabs>
		</>
	)
}
