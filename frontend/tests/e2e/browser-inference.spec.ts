/**
 * In-browser inference E2E.
 *
 * The parity test proves the TypeScript pipeline agrees with Python given the
 * same tensor. It cannot prove onnxruntime-web actually loads, finds its WASM,
 * and produces that tensor in a real browser -- which is a completely separate
 * set of failure modes (404 on a .wasm reads as "no available backend found",
 * a missing COOP header silently halves throughput).
 *
 * This runs the real detector against the real model in Chromium and asserts
 * the browser reaches the same conclusion the server does about the same image:
 * one bus and four people.
 */

import { expect, test } from '@playwright/test';

// URLs are relative so the project's baseURL applies. Hardcoding a host here
// silently sent the module import to the wrong server on the first run.
test.setTimeout(180_000);

test.describe('in-browser inference', () => {
  test('serves the model and the ORT runtime', async ({ request }) => {
    const model = await request.get('/models/yolov8n.onnx');
    expect(model.status()).toBe(200);
    expect(Number(model.headers()['content-length'])).toBeGreaterThan(10_000_000);

    const wasm = await request.get('/ort/ort-wasm-simd-threaded.wasm');
    expect(wasm.status()).toBe(200);
  });

  test('is cross-origin isolated, so WASM can use threads', async ({ page }) => {
    await page.goto('/');
    // Without this ORT falls back to single-threaded silently -- correct
    // results, several times slower, nothing in the console.
    expect(await page.evaluate(() => globalThis.crossOriginIsolated)).toBe(true);
    expect(await page.evaluate(() => typeof SharedArrayBuffer)).toBe('function');
  });

  test('detects the same objects the server does', async ({ page }) => {
    const consoleErrors: string[] = [];
    page.on('console', (m) => m.type() === 'error' && consoleErrors.push(m.text()));
    page.on('pageerror', (e) => consoleErrors.push(e.message));

    await page.goto('/');

    // Drive the app's own detector rather than reimplementing the pipeline in
    // the test, so this exercises the shipped code path.
    const result = await page.evaluate(async () => {
      // The path is held in a variable so TypeScript does not try to resolve
      // this browser-runtime URL at compile time; the `as typeof import(...)`
      // cast restores full types from the real module, so a change to the
      // Detection shape still breaks this test at compile time.
      const modulePath = '/src/ml/browserDetector.ts';
      const { BrowserDetector } = (await import(
        /* @vite-ignore */ modulePath
      )) as typeof import('../../src/ml/browserDetector');

      const detector = new BrowserDetector();
      await detector.load();

      const image = new Image();
      image.crossOrigin = 'anonymous';
      image.src = '/fixtures/bus.jpg';
      await image.decode();

      const inference = await detector.detect(
        image, image.naturalWidth, image.naturalHeight, 0.25, 0.45,
      );

      return {
        threads: detector.threadCount,
        loadMs: detector.loadTimeMs,
        width: image.naturalWidth,
        height: image.naturalHeight,
        inferenceMs: inference.inferenceMs,
        totalMs: inference.totalMs,
        detections: inference.detections.map((d) => ({
          className: d.className,
          confidence: d.confidence,
          bbox: d.bbox,
        })),
      };
    });

    console.log(
      `[browser] ${result.threads} thread(s), model load ${result.loadMs.toFixed(0)}ms, ` +
        `inference ${result.inferenceMs.toFixed(0)}ms, total ${result.totalMs.toFixed(0)}ms`,
    );
    for (const d of result.detections) {
      console.log(`[browser]   ${d.className} ${d.confidence.toFixed(4)}`);
    }

    expect(result.width).toBe(810);
    expect(result.height).toBe(1080);

    // The same ground truth the Python golden test asserts.
    const names = result.detections.map((d) => d.className);
    expect(names.filter((n) => n === 'bus')).toHaveLength(1);
    expect(names.filter((n) => n === 'person')).toHaveLength(4);
    expect(result.detections).toHaveLength(5);

    // Top confidences must match the server's ~0.89. A phantom objectness
    // multiply would land them near 0.79 instead.
    expect(result.detections[0]!.confidence).toBeGreaterThan(0.85);

    // Boxes in original image coordinates, not letterboxed 640x640 space.
    const bus = result.detections.find((d) => d.className === 'bus')!;
    expect(bus.bbox.x2 - bus.bbox.x1).toBeGreaterThan(700);

    expect(consoleErrors.filter((e) => !e.includes('favicon'))).toHaveLength(0);
  });

  test('webcam tab loads the model without a camera present', async ({ page }) => {
    await page.goto('/');
    await page.getByRole('tab', { name: /Live webcam/ }).click();

    await expect(page.getByText(/runs in your browser/)).toBeVisible();
    await expect(page.getByText(/No video frames are uploaded/)).toBeVisible();
    await expect(page.getByRole('button', { name: /Start camera/ })).toBeEnabled();
  });
});
