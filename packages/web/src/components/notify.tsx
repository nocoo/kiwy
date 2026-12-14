import { toast } from '@nocoo/basalt/components/toast'
import { AlertCircle, AlertTriangle, CheckCircle2, Info } from '@nocoo/basalt/icons'
import type { ComponentType } from 'react'

type ToastTone = 'success' | 'warning' | 'danger' | 'info'
type IconComponent = ComponentType<{ className?: string; 'aria-hidden'?: boolean }>

const TONE_STYLES: Record<ToastTone, string> = {
	success: 'bg-basalt-success-tint text-basalt-success',
	warning: 'bg-basalt-warning-tint text-basalt-warning',
	danger: 'bg-basalt-danger-tint text-basalt-danger',
	info: 'bg-basalt-info-tint text-basalt-info',
}

const DEFAULT_ICONS: Record<ToastTone, IconComponent> = {
	success: CheckCircle2,
	warning: AlertTriangle,
	danger: AlertCircle,
	info: Info,
}

interface NotifyOptions {
	description?: string
	icon?: IconComponent
}

function renderBadgeIcon(tone: ToastTone, CustomIcon?: IconComponent) {
	const Icon = CustomIcon ?? DEFAULT_ICONS[tone]
	return (
		<span
			className={`inline-flex size-6 shrink-0 items-center justify-center rounded-full ${TONE_STYLES[tone]}`}
		>
			<Icon className="size-3.5" aria-hidden />
		</span>
	)
}

function emit(tone: ToastTone, title: string, options: NotifyOptions = {}) {
	const icon = renderBadgeIcon(tone, options.icon)
	const payload = { description: options.description, icon }
	switch (tone) {
		case 'success':
			return toast.success(title, payload)
		case 'warning':
			return toast.warning(title, payload)
		case 'danger':
			return toast.danger(title, payload)
		case 'info':
			return toast.info(title, payload)
	}
}

export const notify = {
	success: (title: string, options?: NotifyOptions) => emit('success', title, options),
	warning: (title: string, options?: NotifyOptions) => emit('warning', title, options),
	danger: (title: string, options?: NotifyOptions) => emit('danger', title, options),
	info: (title: string, options?: NotifyOptions) => emit('info', title, options),
}
