/**
 * End-to-end smoke test against the running Docker stack.
 *
 * Unit tests and a clean `tsc` prove the code compiles; they do not prove the
 * app mounts. A React app can typecheck, build, and still throw on first render
 * -- and the failure mode is a blank white page with the error only in the
 * browser console, invisible to curl.
 *
 * Prerequisite: `docker compose up -d`, then
 *     npx playwright test tests/e2e
 */

import { expect, test } from '@playwright/test';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const BASE_URL = process.env['E2E_BASE_URL'] ?? 'http://localhost:3000';
const FIXTURE = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../../../backend/tests/fixtures/golden/bus.jpg',
);

test.describe('detection UI', () => {
  test('mounts without console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text());
    });
    page.on('pageerror', (err) => errors.push(err.message));

    await page.goto(BASE_URL);
    await expect(page.getByRole('heading', { name: 'Object Detection' })).toBeVisible();
    await expect(page.getByText('Upload an image to see detections')).toBeVisible();

    expect(errors, `console errors: ${errors.join(' | ')}`).toHaveLength(0);
  });

  test('reports API health in the badge', async ({ page }) => {
    await page.goto(BASE_URL);
    // Proves the browser can actually reach /api through the nginx proxy --
    // something curl confirms for curl, not for the bundled client code.
    await expect(page.getByText(/yolov8n/)).toBeVisible({ timeout: 15_000 });
  });

  test('uploads an image and renders detections', async ({ page }) => {
    await page.goto(BASE_URL);

    await page.setInputFiles('input[type="file"]', FIXTURE);

    // Ground truth for this fixture: 4 people and 1 bus.
    await expect(page.getByText('Objects')).toBeVisible({ timeout: 30_000 });
    await expect(page.locator('.stat__value').first()).toHaveText('5');

    const items = page.locator('.detection-item');
    await expect(items).toHaveCount(5);
    await expect(items.filter({ hasText: 'bus' })).toHaveCount(1);
    await expect(items.filter({ hasText: 'person' })).toHaveCount(4);

    // The canvas overlay must be sized, not collapsed -- a zero-size canvas
    // renders nothing while every other assertion still passes.
    const canvas = page.locator('.canvas-stack canvas');
    await expect(canvas).toBeVisible();
    const box = await canvas.boundingBox();
    expect(box?.width ?? 0).toBeGreaterThan(100);
    expect(box?.height ?? 0).toBeGreaterThan(100);
  });

  test('is cross-origin isolated', async ({ page }) => {
    await page.goto(BASE_URL);
    // Gates multi-threaded WASM for onnxruntime-web in Phase 2. Asserting it
    // now means a header regression fails here rather than surfacing later as
    // an unexplained slowdown with nothing in the logs.
    const isolated = await page.evaluate(() => window.crossOriginIsolated);
    expect(isolated).toBe(true);
  });
});

test.describe('in-browser webcam inference (production build)', () => {
  // First run downloads ~13MB of WASM plus the 12MB model.
  test.setTimeout(180_000);

  test('runs the model on a live camera feed entirely client-side', async ({ page }) => {
    const consoleErrors: string[] = [];
    page.on('pageerror', (e) => consoleErrors.push(e.message));

    await page.goto('/');
    await page.getByRole('tab', { name: /Live webcam/ }).click();
    await page.getByRole('button', { name: /Start camera/ }).click();

    // The FPS counter only appears once the render loop has completed a frame,
    // which means the model loaded, WASM initialised, and inference ran --
    // in the SHIPPED bundle, not the dev server.
    const stats = page.locator('.webcam__stats');
    await expect(stats).toBeVisible({ timeout: 120_000 });

    await expect(page.getByRole('button', { name: /Stop camera/ })).toBeVisible();

    // Let a few frames accumulate so the smoothed FPS is meaningful.
    await page.waitForTimeout(4000);
    const readout = (await stats.textContent()) ?? '';
    const fps = Number.parseFloat(readout);
    expect(fps, `stats read "${readout}"`).toBeGreaterThan(0);

    // Threading depends on cross-origin isolation; anything less means the
    // COOP/COEP headers regressed and inference is silently several times slower.
    await expect(stats).toContainText(/thread/);

    await page.getByRole('button', { name: /Stop camera/ }).click();
    await expect(page.getByRole('button', { name: /Start camera/ })).toBeVisible();

    expect(consoleErrors).toHaveLength(0);
  });
});
