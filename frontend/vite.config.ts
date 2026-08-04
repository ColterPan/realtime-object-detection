import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// COOP/COEP enable cross-origin isolation, which is what unlocks
// SharedArrayBuffer and therefore multi-threaded WASM in onnxruntime-web
// (Phase 2's in-browser webcam inference). Without these headers ORT silently
// falls back to single-threaded WASM -- no error, just several times slower.
// Set here now so the Phase 2 work does not begin by debugging a silent
// perf regression. They must be mirrored in the production nginx config.
const crossOriginIsolationHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    headers: crossOriginIsolationHeaders,
    proxy: {
      // Same-origin in dev, so no CORS preflight and no hardcoded API host in
      // the client bundle. Production serves both behind one nginx.
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
  preview: {
    port: 4173,
    headers: crossOriginIsolationHeaders,
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
    rollupOptions: {
      output: {
        // Split React out of the app bundle: it changes far less often, so
        // returning users keep it cached across deploys.
        manualChunks: {
          react: ['react', 'react-dom'],
        },
      },
    },
  },
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: ['./tests/setup.ts'],
    css: false,
  },
});
