#!/usr/bin/env bun
import { runCli } from './runner.ts'

const result = await runCli(process.argv.slice(2), {
	waitForShutdown: (stop) =>
		new Promise<void>((resolve) => {
			const shutdown = () => {
				void stop().finally(resolve)
			}
			process.once('SIGINT', shutdown)
			process.once('SIGTERM', shutdown)
		}),
})
if (result.stdout) {
	console.log(result.stdout)
}
if (result.stderr) {
	console.error(result.stderr)
}
process.exit(result.exitCode)
