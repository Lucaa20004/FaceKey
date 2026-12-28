import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Backend (FastAPI) runs on localhost:8000. The dev server proxies API and
// WebSocket paths so the browser talks to a single origin.
const BACKEND = 'http://127.0.0.1:8000'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    // The backend only accepts pages from this port (FACEKEY_CORS_ORIGINS), so fail
    // clearly if it is taken instead of silently using the next one.
    strictPort: true,
    proxy: {
      '/health': BACKEND,
      '/api': BACKEND,
      '/ws': { target: BACKEND, ws: true },
    },
  },
})
