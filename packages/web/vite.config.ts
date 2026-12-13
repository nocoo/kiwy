import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
	plugins: [tailwindcss(), react()],
	server: {
		host: '127.0.0.1',
		port: 7070,
		strictPort: true,
		allowedHosts: ['kiwy.dev.hexly.ai'],
		proxy: {
			'/api': {
				target: 'http://127.0.0.1:37070',
				changeOrigin: true,
			},
			'/v1': {
				target: 'http://127.0.0.1:37070',
				changeOrigin: true,
			},
		},
	},
	build: {
		outDir: 'dist',
		emptyOutDir: true,
	},
})
