import { chart, chartMuted } from '@nocoo/basalt/components/chart'

// Chromatic Basalt chart tokens only; gray/muted are reserved for other/free/disabled semantics.
export const CHROMATIC_CHART_PALETTE: readonly string[] = [
	chart.primary,
	chart.teal,
	chart.green,
	chart.amber,
	chart.purple,
	chart.rose,
	chart.orange,
	chart.indigo,
	chart.sky,
	chart.jade,
	chart.magenta,
	chart.vermilion,
]

export const NEUTRAL_OTHER_COLOR = chart.gray
export const NEUTRAL_FREE_COLOR = chartMuted

export function getSeriesColor(index: number): string {
	const len = CHROMATIC_CHART_PALETTE.length
	const safeIndex = ((Math.trunc(index) % len) + len) % len
	return CHROMATIC_CHART_PALETTE[safeIndex] ?? chart.primary
}

export function getMemorySliceColor(
	key: 'control_plane' | 'workers' | 'other_host' | 'available',
): string {
	switch (key) {
		case 'workers':
			return chart.teal
		case 'control_plane':
			return chart.primary
		case 'other_host':
			return NEUTRAL_OTHER_COLOR
		case 'available':
			return NEUTRAL_FREE_COLOR
	}
}

export function getDiskSliceColor(
	key: 'weights' | 'runtimes' | 'voices' | 'jobs' | 'reclaimable',
): string {
	switch (key) {
		case 'weights':
			return chart.primary
		case 'runtimes':
			return chart.teal
		case 'voices':
			return chart.green
		case 'jobs':
			return chart.purple
		case 'reclaimable':
			return chart.amber
	}
}
