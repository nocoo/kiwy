import type { ReactNode } from 'react'

export function WorkspacePageHeader({
	title,
	description,
	actions,
	filters,
}: {
	title: ReactNode
	description: ReactNode
	actions?: ReactNode
	filters?: ReactNode
}) {
	return (
		<header data-slot="page-header" className="min-w-0 shrink-0 space-y-basalt-layout">
			<div className="space-y-basalt-space-lg">
				<div className="flex flex-col gap-basalt-layout md:flex-row md:items-center md:justify-between">
					<h1 className="min-w-0 flex-1 font-basalt-display text-basalt-3xl font-semibold leading-basalt-tight text-basalt-foreground [overflow-wrap:anywhere]">
						{title}
					</h1>
					{actions ? (
						<div className="flex shrink-0 flex-wrap items-center justify-end gap-2">{actions}</div>
					) : null}
				</div>
				<p className="w-full max-w-none text-basalt-base leading-basalt-relaxed text-basalt-muted-foreground [overflow-wrap:anywhere]">
					{description}
				</p>
			</div>
			{filters ? <div className="flex flex-wrap items-center gap-2.5">{filters}</div> : null}
		</header>
	)
}
