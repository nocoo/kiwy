import { expect, test } from '@playwright/test'

test.describe('Kiwy Playground, Voices, and Longform Jobs', () => {
	test('runs STT and TTS through Playground and verifies native 44100 Hz output', async ({
		page,
	}) => {
		const errors: string[] = []
		page.on('pageerror', (err) => errors.push(err.message))

		await page.goto('/playground')
		await expect(page.getByRole('heading', { name: 'STT & TTS Playground' })).toBeVisible()

		await page.getByRole('button', { name: 'Transcribe Audio' }).click()
		await expect(page.getByTestId('stt-transcript-output')).toBeVisible()

		await page.getByRole('tab', { name: /Text-to-Speech/ }).click()
		await page.getByRole('button', { name: 'Synthesize Speech' }).click()
		await expect(page.getByTestId('tts-audio-output')).toBeVisible()
		await expect(page.getByText('44100 Hz Native')).toBeVisible()
		expect(errors).toEqual([])
	})

	test('registers a reference voice, auto-drafts transcript via local STT, and deletes it', async ({
		page,
	}) => {
		const errors: string[] = []
		page.on('pageerror', (err) => errors.push(err.message))

		await page.goto('/voices')
		await expect(page.getByRole('heading', { name: 'Reference Voice Library' })).toBeVisible()
		await expect(page.getByTestId('voice-card-lizheng')).toBeVisible()

		await page.getByPlaceholder('e.g. podcast-host-2').fill('e2e-speaker')
		await page.getByPlaceholder('e.g. Podcast Host 2').fill('E2E Speaker')
		await page.getByRole('button', { name: 'Save Voice Profile' }).click()

		const card = page.getByTestId('voice-card-e2e-speaker')
		await expect(card).toBeVisible()

		await card.getByRole('button', { name: 'Auto-Draft via Local STT' }).click()
		await expect(page.getByText(/Drafted transcript for e2e-speaker/)).toBeVisible()

		await card.getByRole('button', { name: 'Delete voice e2e-speaker' }).click()
		await expect(card).not.toBeVisible()
		expect(errors).toEqual([])
	})

	test('submits a longform TTS job with STT verification and displays artifacts + usage audit', async ({
		page,
	}) => {
		const errors: string[] = []
		page.on('pageerror', (err) => errors.push(err.message))

		await page.goto('/jobs')
		await expect(page.getByRole('heading', { name: 'Async Jobs' })).toBeVisible()

		await page.getByRole('button', { name: 'Submit Longform Job' }).click()
		await expect(page.getByText(/Submitted longform job job-/)).toBeVisible()

		// Refresh until job finishes (mock workers finish in milliseconds)
		await page.waitForTimeout(300)
		await page.getByRole('button', { name: 'Refresh' }).click()

		await expect(page.getByRole('link', { name: 'master.wav' }).first()).toBeVisible()
		await expect(page.getByRole('link', { name: 'verify.json' }).first()).toBeVisible()

		await page.goto('/usage')
		await expect(page.getByRole('heading', { name: 'Usage & Audit' })).toBeVisible()
		await expect(page.getByText('Calls by Model Over Time')).toBeVisible()
		expect(errors).toEqual([])
	})
})
