/// <reference types="vite/client" />

// Declared explicitly so `import.meta.env.VITE_API_BASE` is typed rather than
// `any`. Optional: unset in dev (the Vite proxy handles /api) and in the
// production image (nginx serves both from one origin).
interface ImportMetaEnv {
  readonly VITE_API_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
