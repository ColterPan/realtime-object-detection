/**
 * Live webcam detection, running entirely in the browser.
 *
 * No frames ever leave the device: inference runs on the same .onnx the server
 * uses, via onnxruntime-web. That is both a privacy property worth stating
 * plainly to the user and the reason this scales -- the server's measured ~12
 * FPS total capacity is untouched by any number of webcam viewers.
 *
 * The loop is self-pacing rather than fixed-rate. Inference takes as long as it
 * takes on the viewer's hardware, so scheduling the next frame only after the
 * previous one finishes keeps the UI responsive instead of building an
 * unbounded backlog of pending frames.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { BrowserDetector } from '../ml/browserDetector';
import type { Detection } from '../ml/postprocessing';
import { colorForClass } from '../utils/canvasRenderer';

type Status = 'idle' | 'loading-model' | 'requesting-camera' | 'running' | 'error';

interface Props {
  confidenceThreshold: number;
  showLabels: boolean;
}

// Exponential moving average smooths the FPS readout. A raw per-frame figure
// jitters so much it is unreadable.
const FPS_SMOOTHING = 0.15;

export function WebcamDetector({ confidenceThreshold, showLabels }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const detectorRef = useRef<BrowserDetector | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const runningRef = useRef(false);

  // Held in refs, not state: the render loop reads them every frame, and
  // re-creating the loop on every settings change would restart the camera.
  const confidenceRef = useRef(confidenceThreshold);
  const labelsRef = useRef(showLabels);
  confidenceRef.current = confidenceThreshold;
  labelsRef.current = showLabels;

  const [status, setStatus] = useState<Status>('idle');
  const [error, setError] = useState<string | null>(null);
  const [fps, setFps] = useState(0);
  const [inferenceMs, setInferenceMs] = useState(0);
  const [objectCount, setObjectCount] = useState(0);
  const [threads, setThreads] = useState(1);

  const drawOverlay = useCallback((detections: Detection[]) => {
    const video = videoRef.current;
    const canvas = overlayRef.current;
    if (!video || !canvas) return;

    const width = video.videoWidth;
    const height = video.videoHeight;
    if (width === 0 || height === 0) return;

    // Match the canvas backing store to the video's intrinsic size, so boxes in
    // source coordinates need no rescaling. CSS then scales both together.
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, width, height);
    ctx.lineWidth = Math.max(2, width / 320);
    ctx.textBaseline = 'top';
    ctx.font = `600 ${Math.max(13, width / 50)}px ui-sans-serif, system-ui, sans-serif`;

    for (const detection of detections) {
      const color = colorForClass(detection.classId);
      const { x1, y1, x2, y2 } = detection.bbox;

      ctx.strokeStyle = color;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      if (!labelsRef.current) continue;

      const label = `${detection.className} ${Math.round(detection.confidence * 100)}%`;
      const metrics = ctx.measureText(label);
      const labelHeight = Number.parseInt(ctx.font, 10) + 8;
      // Flip inside the box when the object touches the top edge, or the label
      // renders off-canvas and is simply invisible.
      const labelY = y1 - labelHeight < 0 ? y1 : y1 - labelHeight;

      ctx.fillStyle = color;
      ctx.fillRect(x1, labelY, metrics.width + 10, labelHeight);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(label, x1 + 5, labelY + 4);
    }
  }, []);

  const stop = useCallback(() => {
    runningRef.current = false;
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    // Every track must be stopped explicitly, or the camera indicator light
    // stays on after the component unmounts. Users notice.
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setStatus('idle');
    setFps(0);
    setObjectCount(0);
  }, []);

  const start = useCallback(async () => {
    setError(null);
    try {
      setStatus('loading-model');
      if (!detectorRef.current) {
        detectorRef.current = new BrowserDetector();
      }
      await detectorRef.current.load();
      setThreads(detectorRef.current.threadCount);

      setStatus('requesting-camera');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;

      const video = videoRef.current;
      if (!video) throw new Error('video element unavailable');
      video.srcObject = stream;
      await video.play();

      setStatus('running');
      runningRef.current = true;

      let smoothedFps = 0;
      let lastFrameAt = performance.now();

      const loop = async () => {
        if (!runningRef.current) return;
        const detector = detectorRef.current;
        const element = videoRef.current;

        if (detector?.isReady && element && element.videoWidth > 0) {
          try {
            const result = await detector.detect(
              element,
              element.videoWidth,
              element.videoHeight,
              confidenceRef.current,
            );
            drawOverlay(result.detections);
            setObjectCount(result.detections.length);
            setInferenceMs(result.inferenceMs);

            const now = performance.now();
            const instantFps = 1000 / Math.max(1, now - lastFrameAt);
            lastFrameAt = now;
            smoothedFps = smoothedFps === 0
              ? instantFps
              : smoothedFps * (1 - FPS_SMOOTHING) + instantFps * FPS_SMOOTHING;
            setFps(smoothedFps);
          } catch (caught) {
            console.error('[webcam] frame failed', caught);
          }
        }

        // Scheduled only after the frame completes -- self-pacing, so a slow
        // device degrades to a lower frame rate instead of queueing work.
        if (runningRef.current) {
          rafRef.current = requestAnimationFrame(() => void loop());
        }
      };

      void loop();
    } catch (caught) {
      setStatus('error');
      setError(describeCameraError(caught));
      stop();
    }
  }, [drawOverlay, stop]);

  // Release the camera on unmount. Without this the stream outlives the
  // component and the indicator light stays on.
  useEffect(() => () => stop(), [stop]);

  const isBusy = status === 'loading-model' || status === 'requesting-camera';

  return (
    <div className="webcam">
      <div className="webcam__stage">
        <video ref={videoRef} playsInline muted />
        <canvas ref={overlayRef} />
        {status !== 'running' && (
          <div className="webcam__overlay">
            {isBusy ? (
              <>
                <span className="spinner" aria-hidden="true" />
                <p>
                  {status === 'loading-model'
                    ? 'Loading model (12 MB, cached after first run)…'
                    : 'Waiting for camera permission…'}
                </p>
              </>
            ) : (
              <p>Camera is off</p>
            )}
          </div>
        )}
      </div>

      <div className="webcam__controls">
        {status === 'running' ? (
          <button type="button" onClick={stop} className="btn btn--stop">
            Stop camera
          </button>
        ) : (
          <button type="button" onClick={() => void start()} disabled={isBusy} className="btn">
            {isBusy ? 'Starting…' : 'Start camera'}
          </button>
        )}

        {status === 'running' && (
          <div className="webcam__stats" aria-live="polite">
            <span><strong>{fps.toFixed(1)}</strong> fps</span>
            <span><strong>{inferenceMs.toFixed(0)}</strong> ms</span>
            <span><strong>{objectCount}</strong> objects</span>
            <span className="webcam__threads">
              {threads} thread{threads === 1 ? '' : 's'}
            </span>
          </div>
        )}
      </div>

      <p className="webcam__privacy">
        Inference runs entirely in your browser. No video frames are uploaded.
      </p>

      {error && (
        <p className="alert alert--error" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}

/**
 * getUserMedia rejections are notoriously opaque -- "NotAllowedError" tells a
 * user nothing about what to do next.
 */
function describeCameraError(caught: unknown): string {
  if (!(caught instanceof Error)) return 'Could not start the camera.';

  switch (caught.name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return 'Camera permission was denied. Allow camera access in your browser settings, then try again.';
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'No camera was found on this device.';
    case 'NotReadableError':
    case 'TrackStartError':
      return 'The camera is already in use by another application.';
    case 'OverconstrainedError':
      return 'No camera matches the requested resolution.';
    default:
      // getUserMedia requires a secure context; over plain HTTP on a non-
      // localhost host, mediaDevices is simply undefined.
      if (!globalThis.isSecureContext) {
        return 'Camera access requires HTTPS (or localhost).';
      }
      return caught.message || 'Could not start the camera.';
  }
}
