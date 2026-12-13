import { LayerCard } from '@nocoo/basalt/components/layer-card'
import type { ReactNode } from 'react'

export function CardHeading({
	title,
	description,
	actions,
	divided = true,
}: {
	title: ReactNode
	description?: ReactNode
	actions?: ReactNode
	divided?: boolean
}) {
	return (
		<LayerCard.Header divided={divided} className="flex-nowrap justify-between gap-basalt-space-lg">
			<div className="min-w-0 space-y-0.5">
				<LayerCard.Title>{title}</LayerCard.Title>
				{description ? (
					<LayerCard.Description className="font-normal">{description}</LayerCard.Description>
				) : null}
			</div>
			{actions ? <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div> : null}
		</LayerCard.Header>
	)
}
