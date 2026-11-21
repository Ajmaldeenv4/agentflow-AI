import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // The API runs on :8000 in development; proxy its paths so the app can use relative URLs.
    proxy: {
      ...Object.fromEntries(
        ['/runs', '/documents', '/health'].map((path) => [path, 'http://localhost:8000']),
      ),
      '/ws': { target: 'ws://localhost:8000', ws: true },
    },
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
  },
})
