// Vite's ?url imports return a string URL. Declared so the ORT asset imports in
// browserDetector.ts type-check without falling back to `any`.
declare module '*?url' {
  const url: string;
  export default url;
}
