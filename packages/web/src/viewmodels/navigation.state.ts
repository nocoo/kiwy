export type KiwyRoute =
	| 'overview'
	| 'playground'
	| 'jobs'
	| 'usage'
	| 'models'
	| 'voices'
	| 'resources'

export interface RouteMeta {
	route: KiwyRoute
	path: string
	label: string
	title: string
	description: string
	group: 'workspace' | 'assets'
}

export const KIWY_ROUTES: readonly RouteMeta[] = [
	{
		route: 'overview',
		path: '/',
		label: 'Overview',
		title: 'Overview & Storage',
		description:
			'Unified local STT & TTS gateway telemetry, disk accounting, and cold-model cleanup.',
		group: 'workspace',
	},
	{
		route: 'playground',
		path: '/playground',
		label: 'Playground',
		title: 'STT & TTS Playground',
		description:
			'Exercise local speech recognition and synthesis through the unified /v1/* gateway.',
		group: 'workspace',
	},
	{
		route: 'jobs',
		path: '/jobs',
		label: 'Async Jobs',
		title: 'Async Jobs',
		description:
			'Queue multi-segment longform TTS jobs, inspect checkpoints, and download verified artifacts.',
		group: 'workspace',
	},
	{
		route: 'usage',
		path: '/usage',
		label: 'Usage & Audit',
		title: 'Usage & Audit',
		description: 'Monitor per-model invocation timelines and audit every local gateway request.',
		group: 'workspace',
	},
	{
		route: 'models',
		path: '/models',
		label: 'Models & Weights',
		title: 'Models, Weights & Runtimes',
		description:
			'Manage local weights, verify integrity, control isolated runtimes, and route logical aliases.',
		group: 'assets',
	},
	{
		route: 'voices',
		path: '/voices',
		label: 'Voices',
		title: 'Reference Voice Library',
		description:
			'Manage SHA-256 verified reference audio clips and auto-draft transcripts with local STT.',
		group: 'assets',
	},
	{
		route: 'resources',
		path: '/resources',
		label: 'Resources',
		title: 'Local Resources & Telemetry',
		description:
			'Monitor live process footprints, active model workloads, and unified memory time-series.',
		group: 'assets',
	},
]

export function parseRoute(pathname: string): KiwyRoute {
	const cleaned = pathname.replace(/\/+$/, '') || '/'
	const matched = KIWY_ROUTES.find((r) => r.path === cleaned)
	return matched ? matched.route : 'overview'
}

export function routeToPath(route: KiwyRoute): string {
	return KIWY_ROUTES.find((r) => r.route === route)?.path ?? '/'
}

export function getRouteMeta(route: KiwyRoute): RouteMeta {
	const found = KIWY_ROUTES.find((r) => r.route === route)
	return found ?? (KIWY_ROUTES[0] as RouteMeta)
}
