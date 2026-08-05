import { useCallback, useEffect, useState } from 'react';
import { DetectionCanvas } from './components/DetectionCanvas';
import { DetectionResults } from './components/DetectionResults';
import { ImageUploader } from './components/ImageUploader';
import { WebcamDetector } from './components/WebcamDetector';
import { ApiError, detectImage, fetchHealth } from './services/api';
import type { HealthResponse, ImageDetectionResponse } from './types/detection';

type Mode = 'upload' | 'webcam';

export default function App() {
  const [mode, setMode] = useState<Mode>('upload');
  const [file, setFile] = useState<File | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [result, setResult] = useState<ImageDetectionResponse | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [isDetecting, setIsDetecting] = useState(false);
  const [confidence, setConfidence] = useState(0.25);
  const [showLabels, setShowLabels] = useState(true);
  const [highlightIndex, setHighlightIndex] = useState<number | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then(setHealth)
      // A failed health check is informational only; it must not break the app.
      .catch(() => setHealth(null));
    return () => controller.abort();
  }, []);

  // Object URLs are a manual allocation. Without the revoke, every upload leaks
  // the previous image for the lifetime of the tab.
  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setImageUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const runDetection = useCallback(
    async (target: File, threshold: number) => {
      setIsDetecting(true);
      setError(null);
      setHighlightIndex(null);
      try {
        setResult(await detectImage(target, { confidenceThreshold: threshold }));
      } catch (caught) {
        setError(caught instanceof Error ? caught : new Error('Detection failed'));
        setResult(null);
      } finally {
        setIsDetecting(false);
      }
    },
    [],
  );

  const handleFileSelected = useCallback(
    (selected: File) => {
      setFile(selected);
      setResult(null);
      void runDetection(selected, confidence);
    },
    [confidence, runDetection],
  );

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>Object Detection</h1>
          <p className="header__subtitle">
            YOLOv8n via ONNX Runtime · CPU inference with bounded concurrency
          </p>
        </div>
        <HealthBadge health={health} />
      </header>

      <nav className="tabs" role="tablist" aria-label="Detection mode">
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'upload'}
          className={`tab${mode === 'upload' ? ' tab--active' : ''}`}
          onClick={() => setMode('upload')}
        >
          Upload image
          <span className="tab__hint">server inference</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'webcam'}
          className={`tab${mode === 'webcam' ? ' tab--active' : ''}`}
          onClick={() => setMode('webcam')}
        >
          Live webcam
          <span className="tab__hint">runs in your browser</span>
        </button>
      </nav>

      <main className="layout">
        <section className="panel">
          {mode === 'upload' && (
            <ImageUploader onFileSelected={handleFileSelected} disabled={isDetecting} />
          )}

          <div className="control">
            <label htmlFor="confidence">
              Confidence threshold
              <output htmlFor="confidence">{confidence.toFixed(2)}</output>
            </label>
            <input
              id="confidence"
              type="range"
              min="0.05"
              max="0.95"
              step="0.05"
              value={confidence}
              disabled={isDetecting}
              onChange={(e) => setConfidence(Number(e.target.value))}
              // Re-run on release rather than on every drag tick: each change is
              // a full inference, and firing one per pixel would saturate the
              // 2-slot admission limit and trigger 503s the user never caused.
              onMouseUp={() => file && void runDetection(file, confidence)}
              onTouchEnd={() => file && void runDetection(file, confidence)}
            />
          </div>

          <label className="checkbox">
            <input
              type="checkbox"
              checked={showLabels}
              onChange={(e) => setShowLabels(e.target.checked)}
            />
            Show labels on boxes
          </label>

          {mode === 'upload' && error && <ErrorPanel error={error} />}

          {mode === 'upload' && result && (
            <DetectionResults
              result={result}
              highlightIndex={highlightIndex}
              onHighlightChange={setHighlightIndex}
            />
          )}

          {mode === 'webcam' && (
            <p className="mode-note">
              The same <code>yolov8n.onnx</code> the server uses, executed here via
              onnxruntime-web. Frames never leave your device, and the server&rsquo;s
              inference capacity is untouched no matter how many people are watching.
            </p>
          )}
        </section>

        <section className="panel panel--canvas">
          {mode === 'webcam' ? (
            <WebcamDetector
              confidenceThreshold={confidence}
              showLabels={showLabels}
            />
          ) : imageUrl && result ? (
            <DetectionCanvas
              imageUrl={imageUrl}
              imageWidth={result.image_width}
              imageHeight={result.image_height}
              detections={result.detections}
              showLabels={showLabels}
              highlightIndex={highlightIndex}
              onHighlightChange={setHighlightIndex}
            />
          ) : (
            <div className="placeholder">
              {isDetecting ? (
                <>
                  <span className="spinner" aria-hidden="true" />
                  <p>Running inference…</p>
                </>
              ) : (
                <p>Upload an image to see detections</p>
              )}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

function HealthBadge({ health }: { health: HealthResponse | null }) {
  if (!health) {
    return <span className="badge badge--unknown">API offline</span>;
  }
  const { in_flight, capacity, model_name } = health.inference;
  return (
    <span className={`badge badge--${health.status}`}>
      <span className="badge__dot" aria-hidden="true" />
      {model_name} · {in_flight}/{capacity} slots
    </span>
  );
}

function ErrorPanel({ error }: { error: ApiError | Error }) {
  const isApi = error instanceof ApiError;

  // A 503 from admission control is expected behaviour under load, not a
  // defect. Presenting it as a hard failure would be misleading.
  if (isApi && error.isCapacityError) {
    return (
      <div className="alert alert--warning" role="status">
        <strong>Server at capacity.</strong> Inference is limited to a small
        number of concurrent requests by design. Try again in a moment.
      </div>
    );
  }

  return (
    <div className="alert alert--error" role="alert">
      <strong>{isApi ? error.code : 'Error'}</strong>
      <p>{error.message}</p>
      {isApi && error.fieldErrors.length > 0 && (
        <ul>
          {error.fieldErrors.map((fieldError) => (
            <li key={fieldError.field}>
              <code>{fieldError.field}</code>: {fieldError.message}
            </li>
          ))}
        </ul>
      )}
      {isApi && error.requestId && (
        <p className="alert__meta">
          Request ID <code>{error.requestId}</code> — quote this when reporting.
        </p>
      )}
    </div>
  );
}
