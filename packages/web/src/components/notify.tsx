import { toast } from '@nocoo/basalt/components/toast'
import type { ComponentType } from 'react'

type ToastTone = 'success' | 'warning' | 'danger' | 'info'
type IconComponent = ComponentType<{ className?: string; 'aria-hidden'?: boolean }>

interface NotifyOptions {
	description?: string
	icon?: IconComponent
}

function emit(tone: ToastTone, title: string, options: NotifyOptions = {}) {
	const Icon = options.icon
	const payload = {
		description: options.description,
		...(Icon ? { icon: <Icon className="size-basalt-icon-lg" aria-hidden /> } : {}),
	}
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
