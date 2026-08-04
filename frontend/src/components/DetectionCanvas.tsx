/**
 * Image + detection overlay.
 *
 * Two stacked layers rather than drawing the image into the canvas: an <img>
 * for the photo and a transparent <canvas> on top for boxes. This means
 * redrawing the overlay (on hover, or when toggling labels) never re-rasterises
 * the image, and the browser handles image decoding and colour management.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import type { Detection } from '../types/detection';
import {
  computeScale,
  detectionAtPoint,
  drawDetections,
} from '../utils/canvasRenderer';

interface Props {
  imageUrl: string;
  imageWidth: number;
  imageHeight: number;
  detections: Detection[];
  showLabels: boolean;
  highlightIndex: number | null;
  onHighlightChange: (index: number | null) => void;
}

const MAX_DISPLAY_HEIGHT = 620;

export function DetectionCanvas({
  imageUrl,
  imageWidth,
  imageHeight,
  detections,
  showLabels,
  highlightIndex,
  onHighlightChange,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [containerWidth, setContainerWidth] = useState(0);

  // Track the container's real width so the canvas matches the <img> exactly.
  // ResizeObserver rather than a window resize listener: the container can
  // change size without the window doing so (sidebar toggles, layout shifts).
  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;

    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) setContainerWidth(entry.contentRect.width);
    });
    observer.observe(element);
    setContainerWidth(element.clientWidth);

    return () => observer.disconnect();
  }, []);

  const { scale, displayWidth, displayHeight } = computeScale(
    imageWidth,
    imageHeight,
    containerWidth || imageWidth,
    MAX_DISPLAY_HEIGHT,
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || displayWidth === 0) return;

    // Render at device pixel ratio so boxes and text are crisp on HiDPI
    // displays. Without this everything looks soft on a retina screen.
    const dpr = window.devicePixelRatio || 1;
    canvas.width = displayWidth * dpr;
    canvas.height = displayHeight * dpr;
    canvas.style.width = `${displayWidth}px`;
    canvas.style.height = `${displayHeight}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, displayWidth, displayHeight);
    drawDetections(ctx, { detections, scale, highlightIndex, showLabels });
  }, [detections, scale, displayWidth, displayHeight, highlightIndex, showLabels]);

  const handlePointerMove = useCallback(
    (event: React.PointerEvent<HTMLCanvasElement>) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const index = detectionAtPoint(
        detections,
        event.clientX - rect.left,
        event.clientY - rect.top,
        scale,
      );
      onHighlightChange(index);
    },
    [detections, scale, onHighlightChange],
  );

  return (
    <div className="canvas-stage" ref={containerRef}>
      <div
        className="canvas-stack"
        style={{ width: displayWidth || undefined, height: displayHeight || undefined }}
      >
        <img
          src={imageUrl}
          alt="Uploaded image with object detection overlay"
          width={displayWidth}
          height={displayHeight}
          draggable={false}
        />
        <canvas
          ref={canvasRef}
          onPointerMove={handlePointerMove}
          onPointerLeave={() => onHighlightChange(null)}
        />
      </div>
    </div>
  );
}
