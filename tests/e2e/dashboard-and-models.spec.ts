import { expect, test } from '@playwright/test'

test.describe('Kiwy Overview & Models Dashboard', () => {
	test('loads overview with synced version, storage KPIs, and GC action without console errors', async ({
		page,
	}) => {
		const errors: string[] = []
		page.on('console', (msg) => {
			if (msg.type() === 'error') errors.push(msg.text())
		})
		page.on('pageerror', (err) => errors.push(err.message))

		const liveRes = await page.request.get('/api/live')
		expect(liveRes.ok()).toBe(true)
		const live = (await liveRes.json()) as { version: string; mockWorkers: boolean }

		await page.goto('/')
		await expect(page.getByRole('heading', { name: 'Overview & Storage' })).toBeVisible()
		await expect(page.getByText(`v${live.version}`)).toBeVisible()
		await expect(page.getByText('Managed Storage', { exact: true })).toBeVisible()
		await expect(page.getByText('Disk Breakdown (Deduplicated)')).toBeVisible()

		await page.getByRole('button', { name: /Run GC/ }).click()
		await expect(page.getByText(/GC reclaimed/)).toBeVisible()
		expect(errors).toEqual([])
	})

	test('navigates to Models & Weights, runs smoke and verify, and previews safe deletion', async ({
		page,
	}) => {
		const errors: string[] = []
		page.on('pageerror', (err) => errors.push(err.message))

		await page.goto('/models')
		await expect(page.getByRole('heading', { name: 'Models, Weights & Runtimes' })).toBeVisible()
		await expect(page.getByText('Whisper Large v3 Turbo')).toBeVisible()
		await expect(page.getByText('Fish Audio Drama 3')).toBeVisible()
		await expect(page.getByText('Fish Audio S2 Pro (8-bit MLX)')).toBeVisible()
		await expect(page.getByText('Fish Realtime1-Mini Thinker (4-bit MLX)')).toBeVisible()
		await expect(page.getByText('Fish Realtime1-Mini ATD (8-bit MLX)')).toBeVisible()
		await expect(page.getByText('Qwen3-ForcedAligner 0.6B (bf16 MLX)')).toBeVisible()
		await expect(page.getByText('44.1 kHz Native').first()).toBeVisible()
		await expect(page.getByText('80 ms Grid')).toBeVisible()
		await expect(page.getByText('Pretokenized Units')).toBeVisible()

		await page.getByRole('radio', { name: 'Alignment' }).click()
		await expect(page.getByText('Qwen3-ForcedAligner 0.6B (bf16 MLX)')).toBeVisible()
		await expect(page.getByText('Whisper Large v3 Turbo')).not.toBeVisible()
		await page.getByRole('radio', { name: 'Diarization' }).click()
		await expect(page.getByText('Nemotron-3 Diarization (8-bit MLX)')).toBeVisible()
		await page.getByRole('radio', { name: 'Decision' }).click()
		await expect(page.getByText('Qwen-Audio-3.1-Jev (4-bit MLX)')).toBeVisible()
		await page.getByRole('radio', { name: 'Chat' }).click()
		await expect(page.getByText('Fish Realtime1-Mini Thinker (4-bit MLX)')).toBeVisible()
		await page.getByRole('radio', { name: 'ATD' }).click()
		await expect(page.getByText('Fish Realtime1-Mini ATD (8-bit MLX)')).toBeVisible()
		await page.getByRole('radio', { name: 'All' }).click()

		await page.getByRole('button', { name: 'Smoke' }).first().click()
		await expect(page.getByText(/smoke succeeded/)).toBeVisible()

		await page.getByRole('button', { name: 'Verify whisper-large-v3-turbo' }).click()
		await expect(page.getByText(/verified intact/)).toBeVisible()

		// Open safe deletion confirmation dialog and cancel without deleting
		await page.getByRole('button', { name: 'Delete cohere-transcribe-2.0' }).click()
		await expect(page.getByText(/Delete weight asset mock-cohere-transcribe/)).toBeVisible()
		await page.getByRole('button', { name: 'Cancel' }).click()

		// Out-of-band runtime start & unload must reflect automatically without manual refresh
		const diarRow = page.getByText('Mock MLX Diarization Runtime').locator('..')
		await expect(diarRow.getByText('Stopped')).toBeVisible()
		expect((await page.request.post('/api/runtimes/mock-diar-rt/start')).ok()).toBe(true)
		await expect(diarRow.getByText('Ready')).toBeVisible({ timeout: 8000 })
		expect((await page.request.post('/api/runtimes/mock-diar-rt/unload')).ok()).toBe(true)
		await expect(diarRow.getByText('Stopped')).toBeVisible({ timeout: 8000 })

		await page.goto('/resources')
		await expect(page.getByRole('heading', { name: 'Local Resources & Telemetry' })).toBeVisible()
		await expect(page.getByText('Kiwy Control Plane').first()).toBeVisible()
		await expect(page.getByText('Process & Model Runtime Resource Matrix')).toBeVisible()
		expect(errors).toEqual([])
	})
})
