import { AppHeader, ProjectLinks } from '@nocoo/basalt/components/app-header'
import { AppMain, AppShell, AppSkipLink } from '@nocoo/basalt/components/app-shell'
import { Badge } from '@nocoo/basalt/components/badge'
import {
	ContentIsland,
	Sidebar,
	SidebarBrand,
	SidebarFooter,
	SidebarGroup,
	SidebarHeader,
	SidebarIconItem,
	SidebarItem,
	SidebarNav,
	SidebarProvider,
	SidebarToggle,
} from '@nocoo/basalt/components/sidebar'
import { ThemeToggle } from '@nocoo/basalt/components/theme-toggle'
import { Tooltip, TooltipContent, TooltipTrigger } from '@nocoo/basalt/components/tooltip'
import { Activity, Cpu, FlaskConical, Gauge, HardDrive, ListChecks, Mic } from '@nocoo/basalt/icons'
import type { ReactNode } from 'react'

import { getRouteMeta, KIWY_ROUTES, type KiwyRoute } from '../viewmodels/navigation.state.ts'

const ROUTE_ICONS: Record<KiwyRoute, typeof HardDrive> = {
	overview: HardDrive,
	playground: FlaskConical,
	jobs: ListChecks,
	usage: Activity,
	models: Cpu,
	voices: Mic,
	resources: Gauge,
}

export function AppFrame({
	activeRoute,
	version,
	mockWorkers,
	collapsed,
	onCollapsedChange,
	onNavigate,
	children,
}: {
	activeRoute: KiwyRoute
	version: string
	mockWorkers: boolean
	collapsed: boolean
	onCollapsedChange: (next: boolean) => void
	onNavigate: (route: KiwyRoute) => void
	children: ReactNode
}) {
	const meta = getRouteMeta(activeRoute)

	const renderGroup = (group: 'workspace' | 'assets', label: string) => {
		const items = KIWY_ROUTES.filter((item) => item.group === group)
		if (collapsed) {
			return items.map((item) => {
				const Icon = ROUTE_ICONS[item.route]
				return (
					<Tooltip key={item.route} delayDuration={0}>
						<TooltipTrigger asChild>
							<SidebarIconItem
								active={activeRoute === item.route}
								aria-label={item.label}
								onClick={() => onNavigate(item.route)}
							>
								<Icon className="size-basalt-icon-lg shrink-0" />
							</SidebarIconItem>
						</TooltipTrigger>
						<TooltipContent side="right" sideOffset={8}>
							{item.label}
						</TooltipContent>
					</Tooltip>
				)
			})
		}

		return (
			<SidebarGroup key={group} label={label} defaultOpen>
				<div className="flex flex-col gap-basalt-nav-gap">
					{items.map((item) => {
						const Icon = ROUTE_ICONS[item.route]
						return (
							<SidebarItem
								key={item.route}
								active={activeRoute === item.route}
								onClick={() => onNavigate(item.route)}
							>
								<Icon className="size-basalt-icon-lg shrink-0" />
								<span className="flex-1 truncate text-left">{item.label}</span>
							</SidebarItem>
						)
					})}
				</div>
			</SidebarGroup>
		)
	}

	return (
		<SidebarProvider collapsed={collapsed} onCollapsedChange={onCollapsedChange}>
			<AppShell layout="workspace" className="relative">
				<AppSkipLink>Skip to main content</AppSkipLink>
				<Sidebar collapsed={collapsed}>
					<SidebarHeader>
						<SidebarBrand
							logo={
								<img
									src="/logo-64.png"
									srcSet="/logo-64.png 1x, /logo-128.png 2x"
									alt=""
									width={24}
									height={24}
									data-testid="sidebar-logo"
									className="size-6 shrink-0 object-contain"
								/>
							}
							name="Kiwy"
							version={`v${version}`}
							action={<SidebarToggle />}
						/>
					</SidebarHeader>
					<SidebarNav>
						{renderGroup('workspace', 'Gateway')}
						{renderGroup('assets', 'Local Assets')}
					</SidebarNav>
					{!collapsed && (
						<SidebarFooter className="px-2 pt-1 pb-2.5">
							<div className="flex flex-col items-start gap-1.5 rounded-basalt-md border border-basalt-border/60 bg-basalt-background/60 px-2.5 py-2 text-basalt-xs text-basalt-muted-foreground">
								<span className="font-mono tabular-nums">127.0.0.1:37070</span>
								<Badge tone={mockWorkers ? 'warning' : 'success'} dot className="whitespace-nowrap">
									{mockWorkers ? 'Mock Workers' : 'Local MLX'}
								</Badge>
							</div>
						</SidebarFooter>
					)}
				</Sidebar>
				<AppMain>
					<AppHeader
						breadcrumbs={[{ label: 'Kiwy' }, { label: meta.label }]}
						actions={
							<div className="flex items-center gap-1">
								<ProjectLinks github="nocoo/kiwy" hexly="kiwy" name="Kiwy" />
								<ThemeToggle />
							</div>
						}
					/>
					<div className="flex min-h-0 min-w-0 flex-1 flex-col px-basalt-space-lg pb-basalt-space-lg md:px-basalt-layout-sm md:pb-basalt-layout-sm">
						<ContentIsland>
							<div className="flex min-w-0 flex-col gap-basalt-layout-lg">{children}</div>
						</ContentIsland>
					</div>
				</AppMain>
			</AppShell>
		</SidebarProvider>
	)
}
