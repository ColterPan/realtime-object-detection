/**
 * Canvas overlay rendering for detection boxes.
 *
 * The coordinate problem this solves: the API returns boxes in ORIGINAL image
 * pixels (e.g. 810x1080), but the canvas displays the image scaled to fit its
 * container (e.g. 600x800). Drawing API coordinates directly onto the scaled
 * canvas puts every box in the wrong place -- the classic symptom being boxes
 * that look plausible but sit consistently off toward one corner.
 *
 * Everything here is a pure function of (detections, dimensions), so it is
 * testable without a real canvas and reusable for the Phase 2 webcam overlay.
 */

import type { Detection } from '../types/detection';

/**
 * Palette chosen for distinguishability at small sizes and adequate contrast
 * against arbitrary photo content. Assigned by class_id so a given class keeps
 * the same colour across frames -- important once video lands in Phase 2, where
 * a colour that flickers between frames reads as a tracking failure.
 */
const CLASS_COLORS = [
  '#ef4444', '#3b82f6', '#22c55e', '#f59e0b', '#a855f7',
  '#ec4899', '#14b8a6', '#f97316', '#8b5cf6', '#06b6d4',
] as const;

export function colorForClass(classId: number): string {
  const index = Math.abs(classId) % CLASS_COLORS.length;
  return CLASS_COLORS[index] ?? CLASS_COLORS[0];
}

export interface RenderScale {
  /** Multiply original-image coordinates by this to get canvas coordinates. */
  scale: number;
  displayWidth: number;
  displayHeight: number;
}

/**
 * Fit an image inside a container without distorting it.
 * Never scales above 1: upscaling a small image just makes it blurry.
 */
export function computeScale(
  imageWidth: number,
  imageHeight: number,
  containerWidth: number,
  maxHeight: number,
): RenderScale {
  if (imageWidth <= 0 || imageHeight <= 0) {
    return { scale: 1, displayWidth: 0, displayHeight: 0 };
  }
  const scale = Math.min(
    containerWidth / imageWidth,
    maxHeight / imageHeight,
    1,
  );
  return {
    scale,
    displayWidth: Math.round(imageWidth * scale),
    displayHeight: Math.round(imageHeight * scale),
  };
}

export interface DrawOptions {
  detections: Detection[];
  scale: number;
  /** Dim non-hovered boxes to make one detection readable in a crowded frame. */
  highlightIndex?: number | null;
  showLabels?: boolean;
}

export function drawDetections(
  ctx: CanvasRenderingContext2D,
  options: DrawOptions,
): void {
  const { detections, scale, highlightIndex = null, showLabels = true } = options;

  ctx.save();
  ctx.lineJoin = 'round';
  ctx.textBaseline = 'top';

  detections.forEach((detection, index) => {
    const dimmed = highlightIndex !== null && highlightIndex !== index;
    const color = colorForClass(detection.class_id);

    const x = detection.bbox.x1 * scale;
    const y = detection.bbox.y1 * scale;
    const width = (detection.bbox.x2 - detection.bbox.x1) * scale;
    const height = (detection.bbox.y2 - detection.bbox.y1) * scale;

    ctx.globalAlpha = dimmed ? 0.25 : 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = dimmed ? 1.5 : 2.5;
    ctx.strokeRect(x, y, width, height);

    if (!showLabels) return;

    const label = `${detection.class_name} ${Math.round(detection.confidence * 100)}%`;
    ctx.font = '600 13px ui-sans-serif, system-ui, -apple-system, sans-serif';
    const textWidth = ctx.measureText(label).width;
    const padding = 5;
    const labelHeight = 20;

    // Flip the label inside the box when the object touches the top edge,
    // otherwise it renders off-canvas and is invisible.
    const labelY = y - labelHeight < 0 ? y : y - labelHeight;

    ctx.fillStyle = color;
    ctx.fillRect(x - 1, labelY, textWidth + padding * 2, labelHeight);

    ctx.fillStyle = '#ffffff';
    ctx.fillText(label, x + padding - 1, labelY + 4);
  });

  ctx.restore();
}

/** Hit-test in canvas space. Smallest matching box wins, so a person standing
 *  in front of a bus is selectable rather than being swallowed by it. */
export function detectionAtPoint(
  detections: Detection[],
  canvasX: number,
  canvasY: number,
  scale: number,
): number | null {
  let best: { index: number; area: number } | null = null;

  detections.forEach((detection, index) => {
    const x1 = detection.bbox.x1 * scale;
    const y1 = detection.bbox.y1 * scale;
    const x2 = detection.bbox.x2 * scale;
    const y2 = detection.bbox.y2 * scale;

    if (canvasX >= x1 && canvasX <= x2 && canvasY >= y1 && canvasY <= y2) {
      const area = (x2 - x1) * (y2 - y1);
      if (best === null || area < best.area) {
        best = { index, area };
      }
    }
  });

  return best === null ? null : (best as { index: number; area: number }).index;
}
