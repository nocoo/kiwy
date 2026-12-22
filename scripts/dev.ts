const daemonPort = process.env.KIWY_DAEMON_PORT ?? '37070'
const webPort = process.env.KIWY_WEB_PORT ?? '7070'

const daemon = Bun.spawn(
	['bun', '--smol', '--watch', 'packages/core/src/cli/index.ts', 'serve', '--port', daemonPort],
	{
		stdout: 'inherit',
		stderr: 'inherit',
		env: { ...process.env },
	},
)

const web = Bun.spawn(['bun', 'run', '--cwd', 'packages/web', 'dev', '--port', webPort], {
	stdout: 'inherit',
	stderr: 'inherit',
	env: { ...process.env },
})

const shutdown = () => {
	try {
		daemon.kill('SIGTERM')
	} catch {
		// ignore
	}
	try {
		web.kill('SIGTERM')
	} catch {
		// ignore
	}
	process.exit(0)
}

process.once('SIGINT', shutdown)
process.once('SIGTERM', shutdown)

console.log(
	`Kiwy dev started -> UI: https://kiwy.dev.hexly.ai (:${webPort}) | Daemon: http://127.0.0.1:${daemonPort}`,
)

await Promise.race([daemon.exited, web.exited])
shutdown()

export {}
