import { defineConfig, devices } from '@playwright/test';

/**
 * Two projects, testing two different things:
 *
 *   `docker` — the real production build behind nginx (port 3000). Proves the
 *              shipped image works: headers, caching, SPA fallback, API proxy.
 *              Requires `docker compose up -d`.
 *   `dev`    — the Vite dev server (port 5173). Needed only where a test must
 *              import TypeScript source to drive a module directly; the
 *              production bundle exposes no importable source.
 *
 * Both exercise the same code. The split is about what a test can reach, not
 * about testing different behaviour.
 */
export default defineConfig({
  testDir: './tests/e2e',
  fullyParallel: false,
  forbidOnly: !!process.env['CI'],
  retries: process.env['CI'] ? 1 : 0,
  workers: 1,
  reporter: [['list']],
  use: {
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },

  // reuseExistingServer keeps a manually-started dev server from being killed
  // and respawned on every run.
  webServer: {
    command: 'npm run dev',
    url: 'http://localhost:5173',
    reuseExistingServer: !process.env['CI'],
    timeout: 120_000,
    stdout: 'ignore',
    stderr: 'pipe',
  },

  projects: [
    {
      name: 'docker',
      testMatch: /smoke\.spec\.ts/,
      use: {
        ...devices['Desktop Chrome'],
        baseURL: 'http://localhost:3000',
        launchOptions: {
          // Synthetic camera, so the webcam path can be driven in the built
          // image without hardware and without a permission prompt.
          args: [
            '--use-fake-ui-for-media-stream',
            '--use-fake-device-for-media-stream',
          ],
        },
      },
    },
    {
      name: 'dev',
      testMatch: /browser-inference\.spec\.ts/,
      use: {
        ...devices['Desktop Chrome'],
        baseURL: 'http://localhost:5173',
        launchOptions: {
          // Lets webcam paths be driven without physical hardware.
          args: [
            '--use-fake-ui-for-media-stream',
            '--use-fake-device-for-media-stream',
          ],
        },
      },
    },
  ],
});
