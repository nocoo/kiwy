import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

import { startKiwyServer } from '../packages/core/src/server/server.ts'

const distDir = resolve('packages/web/dist')
if (!existsSync(join(distDir, 'index.html'))) {
	console.error(
		'ERROR: packages/web/dist/index.html is missing. Run `bun run build` before `bun run test:e2e`.',
	)
	process.exit(1)
}

const port = Number.parseInt(process.env.KIWY_E2E_PORT ?? '17070', 10)
const tempHome = mkdtempSync(join(tmpdir(), 'kiwy-e2e-home-'))

const running = startKiwyServer({
	homeDir: tempHome,
	host: '127.0.0.1',
	port,
	mockWorkers: true,
	seedMock: true,
	staticDir: distDir,
})

console.log(`Kiwy E2E server listening on ${running.baseUrl} (temp home isolated)`)

const cleanup = async () => {
	await running.stop()
	rmSync(tempHome, { recursive: true, force: true })
	process.exit(0)
}

process.once('SIGINT', () => void cleanup())
process.once('SIGTERM', () => void cleanup())
