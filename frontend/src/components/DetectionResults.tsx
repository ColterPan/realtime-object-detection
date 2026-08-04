/**
 * Results panel: summary, per-object list, and the latency breakdown.
 *
 * The timing panel deliberately shows queue wait separately from inference.
 * They have different remedies -- high inference time means pick a smaller
 * model, high queue wait means add capacity -- and a single blended number
 * hides which one you are actually looking at.
 */

import type { ImageDetectionResponse } from '../types/detection';
import { colorForClass } from '../utils/canvasRenderer';

interface Props {
  result: ImageDetectionResponse;
  highlightIndex: number | null;
  onHighlightChange: (index: number | null) => void;
}

export function DetectionResults({
  result,
  highlightIndex,
  onHighlightChange,
}: Props) {
  const { detections, summary, timing } = result;

  return (
    <section className="results" aria-label="Detection results">
      <div className="stat-row">
        <Stat label="Objects" value={String(summary.total_objects)} />
        <Stat label="Classes" value={String(summary.unique_classes)} />
        <Stat label="Total" value={`${timing.total_ms.toFixed(0)} ms`} />
      </div>

      {detections.length === 0 ? (
        <p className="empty">
          No objects detected above the confidence threshold. Try lowering it.
        </p>
      ) : (
        <ul className="detection-list">
          {detections.map((detection, index) => {
            const width = Math.round(detection.bbox.x2 - detection.bbox.x1);
            const height = Math.round(detection.bbox.y2 - detection.bbox.y1);
            return (
              <li
                key={`${detection.class_id}-${index}`}
                className={`detection-item${highlightIndex === index ? ' detection-item--active' : ''}`}
                onMouseEnter={() => onHighlightChange(index)}
                onMouseLeave={() => onHighlightChange(null)}
              >
                <span
                  className="swatch"
                  style={{ background: colorForClass(detection.class_id) }}
                  aria-hidden="true"
                />
                <span className="detection-item__name">{detection.class_name}</span>
                <span className="detection-item__dims">
                  {width}×{height}
                </span>
                <span className="detection-item__confidence">
                  {(detection.confidence * 100).toFixed(1)}%
                </span>
                <span
                  className="confidence-bar"
                  style={{
                    width: `${detection.confidence * 100}%`,
                    background: colorForClass(detection.class_id),
                  }}
                  aria-hidden="true"
                />
              </li>
            );
          })}
        </ul>
      )}

      <details className="timing">
        <summary>Latency breakdown</summary>
        <dl>
          <TimingRow label="Preprocess" value={timing.preprocess_ms} />
          <TimingRow label="Inference" value={timing.inference_ms} />
          <TimingRow label="Postprocess" value={timing.postprocess_ms} />
          <TimingRow
            label="Queue wait"
            value={timing.queue_wait_ms}
            hint="Time spent waiting for an admission slot, not compute"
          />
        </dl>
        <p className="timing__model">
          Model <code>{result.model_name}</code> · {result.image_width}×
          {result.image_height}
        </p>
      </details>
    </section>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat">
      <span className="stat__value">{value}</span>
      <span className="stat__label">{label}</span>
    </div>
  );
}

function TimingRow({
  label,
  value,
  hint,
}: {
  label: string;
  value: number;
  hint?: string;
}) {
  return (
    <div className="timing__row">
      <dt title={hint}>{label}</dt>
      <dd>{value.toFixed(1)} ms</dd>
    </div>
  );
}
