import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

import { containsHostPathLeak } from '@kiwy/shared'

import { runCli } from '../packages/core/src/cli/runner.ts'
import { getForbiddenHostRoots } from '../packages/core/src/home.ts'
import { startKiwyServer } from '../packages/core/src/server/server.ts'

function assert(condition: unknown, message: string): asserts condition {
	if (!condition) {
		throw new Error(`P1 verify-package failed: ${message}`)
	}
}

const pkg = JSON.parse(readFileSync(resolve('package.json'), 'utf8')) as { version: string }
const expectedVersion = pkg.version
assert(/^\d+\.\d+\.\d+$/.test(expectedVersion), `invalid semver version: ${expectedVersion}`)

const distDir = resolve('packages/web/dist')
const indexHtmlPath = join(distDir, 'index.html')
assert(existsSync(indexHtmlPath), 'packages/web/dist/index.html not found; run bun run build first')

const cliVer = await runCli(['--version'])
assert(
	cliVer.exitCode === 0 && cliVer.stdout.trim() === expectedVersion,
	`CLI --version (${cliVer.stdout}) !== package.json (${expectedVersion})`,
)

const tempHome = mkdtempSync(join(tmpdir(), 'kiwy-p1-smoke-'))
const running = startKiwyServer({
	homeDir: tempHome,
	host: '127.0.0.1',
	port: 0,
	mockWorkers: true,
	seedMock: true,
	staticDir: distDir,
})

try {
	const liveRes = await fetch(`${running.baseUrl}/api/live`)
	assert(liveRes.status === 200, `/api/live returned ${liveRes.status}`)
	const live = (await liveRes.json()) as { ok: boolean; version: string }
	assert(live.ok === true, '/api/live ok !== true')
	assert(
		live.version === expectedVersion,
		`/api/live version (${live.version}) !== package.json (${expectedVersion})`,
	)

	const htmlRes = await fetch(`${running.baseUrl}/`)
	assert(htmlRes.status === 200, `GET / returned ${htmlRes.status}`)
	const html = await htmlRes.text()
	assert(html.includes('<div id="root">'), 'prebuilt index.html missing root mount')

	const modelsRes = await fetch(`${running.baseUrl}/v1/models`)
	assert(modelsRes.status === 200, `/v1/models returned ${modelsRes.status}`)
	const modelsBody = await modelsRes.json()
	assert(
		!containsHostPathLeak(modelsBody, getForbiddenHostRoots(running.app.paths)),
		'/v1/models leaked host path',
	)

	const smokeRes = await runCli(['smoke', '--all'], { homeDir: tempHome, mockWorkers: true })
	assert(smokeRes.exitCode === 0, `CLI smoke --all failed: ${smokeRes.stderr}`)

	console.log(`P1 package verification passed (v${expectedVersion}, dist + CLI + gateway smoke)`)
} finally {
	await running.stop()
	rmSync(tempHome, { recursive: true, force: true })
}
