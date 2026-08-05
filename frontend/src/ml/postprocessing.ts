/**
 * YOLOv8 output decoding for in-browser inference.
 *
 * MIRRORS backend/app/ml/postprocessing.py.
 *
 * Output layout, which is where ports of this code usually go wrong:
 *   (1, 4 + numClasses, numAnchors) -- e.g. (1, 84, 8400) at 640px.
 *   Rows 0..3 are cx, cy, w, h in letterboxed pixels.
 *   Rows 4.. are per-class scores. There is NO objectness row; that was
 *   YOLOv5. Multiplying by a non-existent objectness silently drags every
 *   confidence down and looks like a bad model rather than a bad port.
 *
 * The backend gets class-aware NMS from cv2.dnn.NMSBoxes plus a coordinate
 * offset trick. There is no OpenCV here, so NMS is implemented directly -- but
 * it must produce the same result, which the parity test checks.
 */

import type { LetterboxTransform } from './preprocessing';

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  classId: number;
  className: string;
  confidence: number;
  bbox: BoundingBox;
}

interface Candidate {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  classId: number;
}

/**
 * Decode raw model output into candidate boxes above the confidence threshold.
 * Boxes are in letterboxed coordinates; call `scaleBoxes` to map them back.
 */
export function decodePredictions(
  output: Float32Array,
  numChannels: number,
  numAnchors: number,
  confidenceThreshold: number,
): Candidate[] {
  const numClasses = numChannels - 4;
  if (numClasses < 1) {
    throw new Error(
      `model output has ${numChannels} channels; expected 4 box coords plus ` +
        'at least one class score',
    );
  }

  const candidates: Candidate[] = [];

  // The tensor is channel-major: all cx values, then all cy, and so on. So
  // anchor `a` of channel `c` lives at [c * numAnchors + a] -- NOT at
  // [a * numChannels + c], which is the natural-looking indexing and is wrong.
  for (let a = 0; a < numAnchors; a += 1) {
    let bestScore = 0;
    let bestClass = -1;

    for (let c = 0; c < numClasses; c += 1) {
      const score = output[(4 + c) * numAnchors + a]!;
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }

    if (bestClass < 0 || bestScore < confidenceThreshold) continue;

    const cx = output[a]!;
    const cy = output[numAnchors + a]!;
    const w = output[2 * numAnchors + a]!;
    const h = output[3 * numAnchors + a]!;

    candidates.push({
      x1: cx - w / 2,
      y1: cy - h / 2,
      x2: cx + w / 2,
      y2: cy + h / 2,
      score: bestScore,
      classId: bestClass,
    });
  }

  return candidates;
}

function intersectionOverUnion(a: Candidate, b: Candidate): number {
  const interX1 = Math.max(a.x1, b.x1);
  const interY1 = Math.max(a.y1, b.y1);
  const interX2 = Math.min(a.x2, b.x2);
  const interY2 = Math.min(a.y2, b.y2);

  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const intersection = interW * interH;
  if (intersection === 0) return 0;

  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  const union = areaA + areaB - intersection;
  return union > 0 ? intersection / union : 0;
}

/**
 * Class-aware non-maximum suppression.
 *
 * Class-aware matters: a person standing in front of a bus produces heavily
 * overlapping boxes, and a class-agnostic pass would delete one of them. Here
 * that is achieved by only comparing candidates of the same class, which is
 * equivalent to the backend's coordinate-offset trick but more direct.
 */
export function nonMaxSuppression(
  candidates: Candidate[],
  iouThreshold: number,
): Candidate[] {
  // Descending by score: NMS keeps the highest-scoring box of each cluster.
  const sorted = [...candidates].sort((a, b) => b.score - a.score);
  const kept: Candidate[] = [];
  const suppressed = new Uint8Array(sorted.length);

  for (let i = 0; i < sorted.length; i += 1) {
    if (suppressed[i]) continue;
    const current = sorted[i]!;
    kept.push(current);

    for (let j = i + 1; j < sorted.length; j += 1) {
      if (suppressed[j]) continue;
      const other = sorted[j]!;
      if (other.classId !== current.classId) continue;
      if (intersectionOverUnion(current, other) > iouThreshold) {
        suppressed[j] = 1;
      }
    }
  }

  return kept;
}

/**
 * Map boxes from letterboxed space back to original image pixels, and clip.
 *
 * Clipping matters because objects touching a frame edge routinely produce
 * boxes extending a few pixels outside it.
 */
export function scaleBoxes(
  candidates: Candidate[],
  transform: LetterboxTransform,
): Candidate[] {
  const { ratio, padX, padY, originalWidth, originalHeight } = transform;

  return candidates.map((c) => ({
    ...c,
    x1: Math.min(Math.max((c.x1 - padX) / ratio, 0), originalWidth),
    y1: Math.min(Math.max((c.y1 - padY) / ratio, 0), originalHeight),
    x2: Math.min(Math.max((c.x2 - padX) / ratio, 0), originalWidth),
    y2: Math.min(Math.max((c.y2 - padY) / ratio, 0), originalHeight),
  }));
}

/** Full postprocessing pass, sorted by descending confidence. */
export function postprocess(
  output: Float32Array,
  numChannels: number,
  numAnchors: number,
  transform: LetterboxTransform,
  classNames: readonly string[],
  confidenceThreshold: number,
  iouThreshold: number,
): Detection[] {
  const candidates = decodePredictions(
    output,
    numChannels,
    numAnchors,
    confidenceThreshold,
  );
  const kept = nonMaxSuppression(candidates, iouThreshold);
  const scaled = scaleBoxes(kept, transform);

  return scaled
    .map((c) => ({
      classId: c.classId,
      className: classNames[c.classId] ?? `class_${c.classId}`,
      confidence: c.score,
      bbox: { x1: c.x1, y1: c.y1, x2: c.x2, y2: c.y2 },
    }))
    .sort((a, b) => b.confidence - a.confidence);
}
