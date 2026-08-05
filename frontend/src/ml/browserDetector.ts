/**
 * In-browser inference via onnxruntime-web.
 *
 * This is why the webcam path exists at all. The measured server capacity is
 * ~12 FPS TOTAL for one stream (see README), so a second viewer roughly halves
 * it. Running the same .onnx client-side moves that cost onto the viewer's own
 * CPU, which makes live detection scale to unlimited concurrent users at zero
 * server cost. The server is then reserved for uploads, batch video, and history.
 *
 * The model file is the SAME artifact the Python backend loads, served by nginx
 * from the shared ./models mount. One file, two runtimes -- which is what the
 * parity test in tests/parity.test.ts verifies.
 */

// 'onnxruntime-web/wasm', not the default 'onnxruntime-web'. The default entry
// is the WebGPU-capable "jsep" build, which loads a 25.6MB .wasm and refuses to
// start without ort-wasm-simd-threaded.jsep.mjs. Only the WASM execution
// provider is used here, so the wasm-only build is both correct and half the
// download at 12.9MB. Getting this wrong surfaces as ORT's famously unhelpful
// "no available backend found".
import * as ort from 'onnxruntime-web/wasm';

// Resolved from node_modules by Vite, which emits them as hashed assets and
// hands back the URL. This works identically in dev and in the production
// build.
//
// The obvious alternative -- copying the files into public/ and pointing
// wasmPaths at a fixed prefix -- does NOT work: Vite refuses to let source code
// import anything from public/ ("should not be imported from source code"), and
// ORT loads its .mjs via dynamic import. The failure surfaces as ORT's
// "no available backend found", which sounds like a config problem rather than
// a missing file.
// Specifiers come from the package's `exports` map, which publishes these at
// the package root -- NOT under dist/, despite that being where they live on
// disk. Using the on-disk path fails with "Missing specifier in package".
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import ortMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import { COCO_CLASSES } from './cocoClasses';
import { postprocess, type Detection } from './postprocessing';
import { preprocess, DEFAULT_INPUT_SIZE } from './preprocessing';

export interface BrowserDetectorOptions {
  modelUrl?: string;
  inputSize?: number;
  classNames?: readonly string[];
}

export interface BrowserInferenceResult {
  detections: Detection[];
  preprocessMs: number;
  inferenceMs: number;
  postprocessMs: number;
  totalMs: number;
}

export class BrowserDetector {
  private session: ort.InferenceSession | null = null;
  private inputName = '';
  private outputName = '';
  private readonly inputSize: number;
  private readonly classNames: readonly string[];
  private readonly modelUrl: string;

  // Reused across frames. Allocating a 640x640 canvas per frame would thrash
  // GC at 30fps and show up as periodic stutter rather than as a steady cost.
  private readonly scratchCanvas: HTMLCanvasElement;

  loadTimeMs = 0;
  threadCount = 1;

  constructor(options: BrowserDetectorOptions = {}) {
    this.modelUrl = options.modelUrl ?? '/models/yolov8n.onnx';
    this.inputSize = options.inputSize ?? DEFAULT_INPUT_SIZE;
    this.classNames = options.classNames ?? COCO_CLASSES;
    this.scratchCanvas = document.createElement('canvas');
  }

  get isReady(): boolean {
    return this.session !== null;
  }

  async load(): Promise<void> {
    if (this.session) return;
    const started = performance.now();

    // Explicit per-file overrides rather than a prefix, so the bundler's hashed
    // filenames are used directly.
    ort.env.wasm.wasmPaths = { wasm: ortWasmUrl, mjs: ortMjsUrl };

    // Multi-threading needs SharedArrayBuffer, which needs cross-origin
    // isolation (the COOP/COEP headers nginx sets). When that is missing ORT
    // silently runs single-threaded -- correct, several times slower, and with
    // nothing in the console. Reading crossOriginIsolated makes the degraded
    // mode observable instead of mysterious.
    const isolated = globalThis.crossOriginIsolated === true;
    const cores = navigator.hardwareConcurrency || 4;
    this.threadCount = isolated ? Math.min(4, Math.max(1, cores - 1)) : 1;
    ort.env.wasm.numThreads = this.threadCount;

    if (!isolated) {
      console.warn(
        '[detector] not cross-origin isolated: WASM is single-threaded. ' +
          'Check the COOP/COEP response headers.',
      );
    }

    try {
      this.session = await ort.InferenceSession.create(this.modelUrl, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
    } catch (cause) {
      // Include the underlying message. ORT's failures are already cryptic
      // ("no available backend found"), and wrapping without the cause turns a
      // diagnosable error into a dead end.
      const detail = cause instanceof Error ? cause.message : String(cause);
      throw new Error(
        `Failed to load the model from ${this.modelUrl}: ${detail}. ` +
          'Check that /models/ and the /ort/ WASM assets are reachable.',
        { cause },
      );
    }

    this.inputName = this.session.inputNames[0] ?? 'images';
    this.outputName = this.session.outputNames[0] ?? 'output0';
    this.loadTimeMs = performance.now() - started;
  }

  /**
   * Detect objects in a video frame, image, or canvas.
   *
   * `sourceWidth`/`sourceHeight` are passed explicitly rather than read off the
   * element: for a <video> the intrinsic size is videoWidth/videoHeight, not
   * width/height, and reading the wrong pair silently scales every box.
   */
  async detect(
    source: CanvasImageSource,
    sourceWidth: number,
    sourceHeight: number,
    confidenceThreshold = 0.25,
    iouThreshold = 0.45,
  ): Promise<BrowserInferenceResult> {
    if (!this.session) {
      throw new Error('detector not loaded; await load() first');
    }

    const t0 = performance.now();
    const { tensor, transform } = preprocess(
      source, sourceWidth, sourceHeight, this.scratchCanvas, this.inputSize,
    );

    const t1 = performance.now();
    const feeds = {
      [this.inputName]: new ort.Tensor('float32', tensor, [
        1, 3, this.inputSize, this.inputSize,
      ]),
    };
    const outputs = await this.session.run(feeds);

    const t2 = performance.now();
    const output = outputs[this.outputName];
    if (!output) {
      throw new Error(`model produced no output named ${this.outputName}`);
    }

    // dims are [1, channels, anchors] -- e.g. [1, 84, 8400].
    const [, channels, anchors] = output.dims as readonly number[];
    const detections = postprocess(
      output.data as Float32Array,
      channels ?? 84,
      anchors ?? 8400,
      transform,
      this.classNames,
      confidenceThreshold,
      iouThreshold,
    );

    const t3 = performance.now();
    return {
      detections,
      preprocessMs: t1 - t0,
      inferenceMs: t2 - t1,
      postprocessMs: t3 - t2,
      totalMs: t3 - t0,
    };
  }

  async dispose(): Promise<void> {
    await this.session?.release();
    this.session = null;
  }
}
