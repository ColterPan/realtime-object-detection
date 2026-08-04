/**
 * Tests for the canvas coordinate math.
 *
 * This is the frontend equivalent of the backend's letterbox tests, and it
 * guards the same class of bug: boxes that render in the wrong place because a
 * scale factor was applied inconsistently. Such bugs produce output that looks
 * almost right, which is far harder to spot than a crash.
 */

import { describe, expect, it } from 'vitest';
import {
  colorForClass,
  computeScale,
  detectionAtPoint,
} from '../src/utils/canvasRenderer';
import type { Detection } from '../src/types/detection';

function detection(
  classId: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
): Detection {
  return {
    class_id: classId,
    class_name: `class_${classId}`,
    confidence: 0.9,
    bbox: { x1, y1, x2, y2 },
  };
}

describe('computeScale', () => {
  it('scales down to fit the container width', () => {
    const { scale, displayWidth } = computeScale(1000, 500, 500, 1000);
    expect(scale).toBe(0.5);
    expect(displayWidth).toBe(500);
  });

  it('scales down to fit the max height', () => {
    const { scale, displayHeight } = computeScale(500, 1000, 1000, 500);
    expect(scale).toBe(0.5);
    expect(displayHeight).toBe(500);
  });

  it('uses the more restrictive of the two constraints', () => {
    // Width allows 0.5, height allows 0.25; the image must satisfy both.
    expect(computeScale(1000, 1000, 500, 250).scale).toBe(0.25);
  });

  it('never upscales beyond 1', () => {
    // Upscaling a small image only makes it blurry.
    expect(computeScale(100, 100, 1000, 1000).scale).toBe(1);
  });

  it('preserves aspect ratio', () => {
    const { displayWidth, displayHeight } = computeScale(1600, 900, 800, 2000);
    expect(displayWidth / displayHeight).toBeCloseTo(1600 / 900, 2);
  });

  it('handles a zero-sized image without dividing by zero', () => {
    expect(computeScale(0, 0, 500, 500)).toEqual({
      scale: 1,
      displayWidth: 0,
      displayHeight: 0,
    });
  });
});

describe('colorForClass', () => {
  it('is stable for the same class', () => {
    // Colours must not flicker between frames once video lands in Phase 2.
    expect(colorForClass(5)).toBe(colorForClass(5));
  });

  it('distinguishes adjacent class ids', () => {
    expect(colorForClass(0)).not.toBe(colorForClass(1));
  });

  it('wraps around beyond the palette length without returning undefined', () => {
    expect(colorForClass(79)).toMatch(/^#[0-9a-f]{6}$/i);
    expect(colorForClass(1000)).toMatch(/^#[0-9a-f]{6}$/i);
  });

  it('handles a negative class id defensively', () => {
    expect(colorForClass(-3)).toMatch(/^#[0-9a-f]{6}$/i);
  });
});

describe('detectionAtPoint', () => {
  const detections = [
    detection(0, 0, 0, 100, 100),
    detection(1, 200, 200, 260, 260),
  ];

  it('finds the box under the cursor', () => {
    expect(detectionAtPoint(detections, 50, 50, 1)).toBe(0);
    expect(detectionAtPoint(detections, 230, 230, 1)).toBe(1);
  });

  it('returns null when the point is outside every box', () => {
    expect(detectionAtPoint(detections, 150, 150, 1)).toBeNull();
  });

  it('applies the scale factor to hit testing', () => {
    // At 0.5 scale a box at 0..100 in image space occupies 0..50 on canvas.
    expect(detectionAtPoint(detections, 40, 40, 0.5)).toBe(0);
    expect(detectionAtPoint(detections, 60, 60, 0.5)).toBeNull();
  });

  it('prefers the smallest box when boxes overlap', () => {
    // The real case: a person standing in front of a bus. Without this, the
    // large box swallows every hover and the person is unselectable.
    const overlapping = [
      detection(5, 0, 0, 500, 500), // bus
      detection(0, 100, 100, 200, 200), // person, inside the bus box
    ];
    expect(detectionAtPoint(overlapping, 150, 150, 1)).toBe(1);
    expect(detectionAtPoint(overlapping, 400, 400, 1)).toBe(0);
  });

  it('treats box edges as inside', () => {
    expect(detectionAtPoint(detections, 0, 0, 1)).toBe(0);
    expect(detectionAtPoint(detections, 100, 100, 1)).toBe(0);
  });

  it('returns null for an empty detection list', () => {
    expect(detectionAtPoint([], 10, 10, 1)).toBeNull();
  });
});
