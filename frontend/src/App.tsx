import { useCallback, useEffect, useState } from 'react';
import { DetectionCanvas } from './components/DetectionCanvas';
import { DetectionResults } from './components/DetectionResults';
import { ImageUploader } from './components/ImageUploader';
import { WebcamDetector } from './components/WebcamDetector';
import { ApiError, detectImage, fetchHealth, fetchModels } from './services/api';
import type {
  HealthResponse,
  ImageDetectionResponse,
  ModelInfo,
} from './types/detection';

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
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [model, setModel] = useState<string>('yolov8n');
  const [classAgnostic, setClassAgnostic] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then(setHealth)
      // A failed health check is informational only; it must not break the app.
      .catch(() => setHealth(null));
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    fetchModels(controller.signal)
      .then((available) => {
        setModels(available);
        const preferred = available.find((m) => m.is_default) ?? available[0];
        if (preferred) setModel(preferred.name);
      })
      // A failed model list is informational; the server still has a default.
      .catch(() => setModels([]));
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
    async (
      target: File,
      threshold: number,
      selectedModel: string,
      agnostic: boolean,
    ) => {
      setIsDetecting(true);
      setError(null);
      setHighlightIndex(null);
      try {
        setResult(
          await detectImage(target, {
            confidenceThreshold: threshold,
            model: selectedModel,
            classAgnostic: agnostic,
          }),
        );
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
      void runDetection(selected, confidence, model, classAgnostic);
    },
    [confidence, model, classAgnostic, runDetection],
  );

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>Object Detection</h1>
          <p className="header__subtitle">
            YOLOv8 via ONNX Runtime · 80 COCO classes · CPU inference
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

          {mode === 'upload' && models.length > 1 && (
            <div className="control">
              <label htmlFor="model">Model</label>
              <select
                id="model"
                className="select"
                value={model}
                disabled={isDetecting}
                onChange={(e) => {
                  const next = e.target.value;
                  setModel(next);
                  if (file) void runDetection(file, confidence, next, classAgnostic);
                }}
              >
                {models.map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.display_name} — {m.relative_speed}
                  </option>
                ))}
              </select>
              <p className="control__hint">
                {models.find((m) => m.name === model)?.description}
              </p>
            </div>
          )}

          <div className="control">
            <label htmlFor="confidence">
              Confidence threshold
              <output htmlFor="confidence">{confidence.toFixed(2)}</output>
            </label>
            <input
              id="confidence"
              type="range"
              // Floor is 0.10, not 0.05. Below roughly 0.20 YOLO emits mostly
              // noise -- dozens of 9-15% boxes that are the model saying
              // "probably nothing, but here's a guess". Allowing 0.05 made the
              // app look broken when it was faithfully showing garbage.
              min="0.10"
              max="0.95"
              step="0.05"
              value={confidence}
              disabled={isDetecting}
              onChange={(e) => setConfidence(Number(e.target.value))}
              // Re-run on release rather than on every drag tick: each change is
              // a full inference, and firing one per pixel would saturate the
              // 2-slot admission limit and trigger 503s the user never caused.
              onMouseUp={() =>
                file && void runDetection(file, confidence, model, classAgnostic)
              }
              onTouchEnd={() =>
                file && void runDetection(file, confidence, model, classAgnostic)
              }
            />
            {confidence < 0.2 && (
              <p className="control__warn">
                Below 0.20 the model returns mostly low-confidence guesses. Expect
                clutter and wrong labels.
              </p>
            )}
          </div>

          <label className="checkbox">
            <input
              type="checkbox"
              checked={showLabels}
              onChange={(e) => setShowLabels(e.target.checked)}
            />
            Show labels on boxes
          </label>

          {mode === 'upload' && (
            <label className="checkbox">
              <input
                type="checkbox"
                checked={classAgnostic}
                disabled={isDetecting}
                onChange={(e) => {
                  const next = e.target.checked;
                  setClassAgnostic(next);
                  if (file) void runDetection(file, confidence, model, next);
                }}
              />
              One label per object
              <span
                className="checkbox__hint"
                title="Suppresses overlapping boxes across classes, so an object the model is unsure about gets a single best guess instead of several conflicting ones."
              >
                ?
              </span>
            </label>
          )}

          {mode === 'upload' && error && <ErrorPanel error={error} />}

          {mode === 'upload' && result && (
            <DetectionResults
              result={result}
              highlightIndex={highlightIndex}
              onHighlightChange={setHighlightIndex}
            />
          )}

          {mode === 'upload' && !result && !isDetecting && (
            <p className="mode-note">
              The model recognises <strong>80 COCO classes</strong> — people,
              vehicles, animals, food, common household and office objects.
              Anything outside that set cannot be labelled correctly: it will be
              matched to the nearest class it knows, with low confidence.
            </p>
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
