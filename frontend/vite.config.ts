import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const apiPort = process.env.CDM_API_PORT ?? '8000';

// En desarrollo, /api se reenvía al backend FastAPI: el navegador solo habla con Vite.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': `http://127.0.0.1:${apiPort}` },
  },
});
