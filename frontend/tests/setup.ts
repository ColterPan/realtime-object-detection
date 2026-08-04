import '@testing-library/jest-dom/vitest';

// jsdom implements neither of these, and both are used by DetectionCanvas.
// Without the stubs every canvas test throws before reaching its assertion.
globalThis.ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
} as unknown as typeof ResizeObserver;

if (!globalThis.URL.createObjectURL) {
  globalThis.URL.createObjectURL = () => 'blob:mock';
  globalThis.URL.revokeObjectURL = () => {};
}
