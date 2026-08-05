/**
 * Image preprocessing for in-browser inference.
 *
 * MIRRORS backend/app/ml/preprocessing.py. Any change here needs the same
 * change there, or the parity test fails -- which is the entire point of having
 * one. Divergence between the two pipelines would mean the webcam and the
 * upload path disagree about what is in the same image, which is the kind of
 * bug that gets blamed on the model for weeks.
 *
 * Constants below are load-bearing and must match the Python side exactly:
 *   - fill colour 114 (the YOLO convention)
 *   - `Math.round` for the resize target, not truncation
 *   - the asymmetric pad split (round(pad - 0.1) on the top/left side)
 */

export const LETTERBOX_FILL = 114;
export const DEFAULT_INPUT_SIZE = 640;

export interface LetterboxTransform {
  /** Uniform scale applied before padding. */
  ratio: number;
  /** Padding added to the left edge (not the total horizontal padding). */
  padX: number;
  /** Padding added to the top edge. */
  padY: number;
  originalWidth: number;
  originalHeight: number;
}

export interface PreprocessResult {
  /** NCHW float32, normalised to [0,1], RGB order. */
  tensor: Float32Array;
  transform: LetterboxTransform;
}

/**
 * Compute the letterbox geometry for a source image.
 *
 * Split out from the pixel work so it is testable without a canvas, and so the
 * parity test can compare geometry independently of rasterisation.
 */
export function computeLetterbox(
  sourceWidth: number,
  sourceHeight: number,
  size: number = DEFAULT_INPUT_SIZE,
): LetterboxTransform & { unpaddedWidth: number; unpaddedHeight: number } {
  if (sourceWidth <= 0 || sourceHeight <= 0) {
    throw new Error(`invalid source dimensions ${sourceWidth}x${sourceHeight}`);
  }

  const ratio = Math.min(size / sourceHeight, size / sourceWidth);

  // Math.round, matching Python's round(). Truncating biases every resize
  // slightly small and shifts boxes by up to a pixel after the inverse.
  const unpaddedWidth = Math.round(sourceWidth * ratio);
  const unpaddedHeight = Math.round(sourceHeight * ratio);

  const totalPadX = size - unpaddedWidth;
  const totalPadY = size - unpaddedHeight;

  // Asymmetric split when the total padding is odd, so the halves still sum to
  // exactly `size`. Mirrors round(pad - 0.1) on the Python side.
  //
  // Math.max(0, ...) is not cosmetic. When there is no padding on an axis,
  // Math.round(-0.1) returns -0 in JavaScript, whereas Python's round(-0.1)
  // returns 0. The two are arithmetically identical but NOT Object.is-equal,
  // which the parity test correctly flagged. Padding is never negative, so
  // clamping is the honest fix rather than loosening the assertion.
  const padX = Math.max(0, Math.round(totalPadX / 2 - 0.1));
  const padY = Math.max(0, Math.round(totalPadY / 2 - 0.1));

  return {
    ratio,
    padX,
    padY,
    originalWidth: sourceWidth,
    originalHeight: sourceHeight,
    unpaddedWidth,
    unpaddedHeight,
  };
}

/**
 * Draw a source image letterboxed onto a canvas and extract the input tensor.
 *
 * The canvas is reused across frames by the caller: allocating a 640x640 canvas
 * per frame would thrash GC at 30fps.
 */
export function preprocess(
  source: CanvasImageSource,
  sourceWidth: number,
  sourceHeight: number,
  canvas: HTMLCanvasElement | OffscreenCanvas,
  size: number = DEFAULT_INPUT_SIZE,
): PreprocessResult {
  const geometry = computeLetterbox(sourceWidth, sourceHeight, size);

  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d', {
    willReadFrequently: true,
  }) as CanvasRenderingContext2D | null;
  if (!ctx) throw new Error('could not acquire a 2D canvas context');

  // Fill first, then draw the scaled image into the centre. Equivalent to
  // cv2.copyMakeBorder with a constant border.
  ctx.fillStyle = `rgb(${LETTERBOX_FILL},${LETTERBOX_FILL},${LETTERBOX_FILL})`;
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(
    source,
    0, 0, sourceWidth, sourceHeight,
    geometry.padX, geometry.padY,
    geometry.unpaddedWidth, geometry.unpaddedHeight,
  );

  const { data } = ctx.getImageData(0, 0, size, size);
  return { tensor: rgbaToNchw(data, size), transform: geometry };
}

/**
 * Canvas RGBA (interleaved, 0-255) -> NCHW float32 (planar, 0-1).
 *
 * Written as an explicit loop rather than something more elegant because it
 * runs on every webcam frame; 640*640 = 409,600 iterations per plane, so the
 * allocation pattern matters more than the aesthetics.
 */
export function rgbaToNchw(rgba: Uint8ClampedArray, size: number): Float32Array {
  const pixels = size * size;
  const tensor = new Float32Array(pixels * 3);
  const greenOffset = pixels;
  const blueOffset = pixels * 2;

  for (let i = 0; i < pixels; i += 1) {
    const p = i * 4;
    // Canvas is already RGBA. The Python side converts BGR->RGB to reach the
    // same ordering, so no channel swap is needed here.
    tensor[i] = rgba[p]! / 255;
    tensor[greenOffset + i] = rgba[p + 1]! / 255;
    tensor[blueOffset + i] = rgba[p + 2]! / 255;
    // Alpha is discarded: the model takes 3 channels.
  }

  return tensor;
}
