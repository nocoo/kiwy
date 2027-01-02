import { AppHeader, AppHeaderMenuButton, ProjectLinks } from '@nocoo/basalt/components/app-header'
import { AppMain, AppShell, AppSkipLink } from '@nocoo/basalt/components/app-shell'
import { Badge } from '@nocoo/basalt/components/badge'
import {
	ContentIsland,
	Sidebar,
	SidebarBrand,
	SidebarCard,
	SidebarDrawer,
	SidebarFooter,
	SidebarGroup,
	SidebarHeader,
	SidebarItem,
	SidebarNav,
	SidebarProvider,
	SidebarToggle,
} from '@nocoo/basalt/components/sidebar'
import { ThemeToggle } from '@nocoo/basalt/components/theme-toggle'
import { Activity, Cpu, FlaskConical, Gauge, HardDrive, ListChecks, Mic } from '@nocoo/basalt/icons'
import { type ReactNode, useEffect, useId, useRef, useState } from 'react'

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
	const [mobileOpen, setMobileOpen] = useState(false)
	const mobileTriggerRef = useRef<HTMLButtonElement>(null)
	const mobileNavId = useId()

	useEffect(() => {
		setMobileOpen(false)
	}, [activeRoute])

	const renderGroup = (group: 'workspace' | 'assets', label: string, isDrawer: boolean) => {
		const items = KIWY_ROUTES.filter((item) => item.group === group)
		return (
			<SidebarGroup key={group} label={label} defaultOpen>
				{items.map((item) => {
					const Icon = ROUTE_ICONS[item.route]
					return (
						<SidebarItem
							key={item.route}
							icon={<Icon aria-hidden="true" />}
							label={item.label}
							active={activeRoute === item.route}
							onClick={() => {
								onNavigate(item.route)
								if (isDrawer) setMobileOpen(false)
							}}
						/>
					)
				})}
			</SidebarGroup>
		)
	}

	const renderSidebar = (isDrawer: boolean) => (
		<Sidebar resizable={!isDrawer}>
			<SidebarHeader>
				<SidebarBrand
					logo={
						<img
							src="/logo-64.png"
							srcSet="/logo-64.png 1x, /logo-128.png 2x"
							alt=""
							width={24}
							height={24}
							data-testid={isDrawer ? undefined : 'sidebar-logo'}
						/>
					}
					name="Kiwy"
					version={`v${version}`}
					action={
						isDrawer ? (
							<SidebarToggle mode="dismiss" onDismiss={() => setMobileOpen(false)} />
						) : (
							<SidebarToggle />
						)
					}
				/>
			</SidebarHeader>
			<SidebarNav>
				{renderGroup('workspace', 'Gateway', isDrawer)}
				{renderGroup('assets', 'Local Assets', isDrawer)}
			</SidebarNav>
			{(isDrawer || !collapsed) && (
				<SidebarFooter>
					<SidebarCard className="flex flex-col items-start gap-2 text-basalt-xs text-basalt-muted-foreground">
						<span className="font-mono tabular-nums">127.0.0.1:37070</span>
						<Badge tone={mockWorkers ? 'warning' : 'success'} dot>
							{mockWorkers ? 'Mock Workers' : 'Local MLX'}
						</Badge>
					</SidebarCard>
				</SidebarFooter>
			)}
		</Sidebar>
	)

	return (
		<SidebarProvider collapsed={collapsed} onCollapsedChange={onCollapsedChange}>
			<AppShell className="relative">
				<AppSkipLink>Skip to main content</AppSkipLink>
				<div className="hidden shrink-0 md:flex">{renderSidebar(false)}</div>
				<SidebarDrawer
					id={mobileNavId}
					open={mobileOpen}
					onOpenChange={setMobileOpen}
					returnFocusRef={mobileTriggerRef}
					title="Navigation"
				>
					{renderSidebar(true)}
				</SidebarDrawer>
				<AppMain>
					<AppHeader
						leading={
							<AppHeaderMenuButton
								ref={mobileTriggerRef}
								className="md:hidden"
								aria-expanded={mobileOpen}
								aria-controls={mobileNavId}
								onClick={() => setMobileOpen(true)}
							/>
						}
						breadcrumbs={[{ label: 'Kiwy' }, { label: meta.label }]}
						titleAs="span"
						actions={
							<>
								<ProjectLinks github="nocoo/kiwy" hexly="kiwy" name="Kiwy" />
								<ThemeToggle />
							</>
						}
					/>
					<ContentIsland>
						<div className="flex min-w-0 flex-col gap-basalt-layout md:gap-basalt-layout-lg">
							{children}
						</div>
					</ContentIsland>
				</AppMain>
			</AppShell>
		</SidebarProvider>
	)
}
