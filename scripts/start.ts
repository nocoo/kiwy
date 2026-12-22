import { resolve } from 'node:path'

import { startKiwyServer } from '../packages/core/src/server/server.ts'

const daemonPort = Number(process.env.KIWY_DAEMON_PORT ?? 37070)
const webPort = Number(process.env.KIWY_WEB_PORT ?? 7070)
const distDir = resolve(import.meta.dir, '../packages/web/dist')

const running = startKiwyServer({
	host: '127.0.0.1',
	port: daemonPort,
	staticDir: distDir,
})

const webServer =
	webPort !== daemonPort
		? Bun.serve({
				hostname: '127.0.0.1',
				port: webPort,
				fetch: (req) => running.app.handleRequest(req),
			})
		: null

let stopping = false
const shutdown = async () => {
	if (stopping) return
	stopping = true
	webServer?.stop(true)
	await running.stop()
	process.exit(0)
}

process.once('SIGINT', () => {
	void shutdown()
})
process.once('SIGTERM', () => {
	void shutdown()
})

console.log(
	`Kiwy v${running.app.version} started (low-memory) -> UI: https://kiwy.dev.hexly.ai (:${webPort}) | Daemon: ${running.baseUrl}`,
)
