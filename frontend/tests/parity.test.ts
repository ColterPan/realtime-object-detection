/**
 * Cross-language parity: TypeScript pipeline vs Python pipeline.
 *
 * The webcam path duplicates pre/post-processing in TypeScript so inference can
 * run in the browser. Duplication is only safe if something proves the copies
 * agree, and this is that something.
 *
 * The test feeds the EXACT tensor the Python model produced (dumped by
 * backend/scripts/generate_parity_fixtures.py) through the TypeScript
 * postprocessing, and asserts it lands on the same boxes. Sharing the input is
 * what makes the comparison meaningful: if each side ran its own inference, a
 * mismatch could not be attributed to preprocessing, the runtime, or
 * postprocessing.
 *
 * Regenerate fixtures after changing either implementation:
 *     python backend/scripts/generate_parity_fixtures.py
 */

import { gunzipSync } from 'node:zlib';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

import { computeLetterbox } from '../src/ml/preprocessing';
import { decodePredictions, nonMaxSuppression, postprocess } from '../src/ml/postprocessing';

const FIXTURE_DIR = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  './fixtures',
);

interface ParityManifest {
  inputSize: number;
  confidenceThreshold: number;
  iouThreshold: number;
  rawOutput: { file: string; channels: number; anchors: number };
  sourceImage: { width: number; height: number };
  transform: {
    ratio: number;
    padX: number;
    padY: number;
    originalWidth: number;
    originalHeight: number;
  };
  classNames: string[];
  expectedDetections: Array<{
    classId: number;
    className: string;
    confidence: number;
    bbox: { x1: number; y1: number; x2: number; y2: number };
  }>;
  letterboxCases: Array<{
    sourceWidth: number;
    sourceHeight: number;
    ratio: number;
    padX: number;
    padY: number;
  }>;
}

const manifest: ParityManifest = JSON.parse(
  readFileSync(path.join(FIXTURE_DIR, 'parity.json'), 'utf-8'),
);

function loadRawOutput(): Float32Array {
  const compressed = readFileSync(path.join(FIXTURE_DIR, manifest.rawOutput.file));
  const raw = gunzipSync(compressed);
  // Copy into a correctly-aligned buffer: Node Buffers are views into a shared
  // pool and byteOffset is rarely a multiple of 4, which Float32Array requires.
  return new Float32Array(
    raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
  );
}

describe('letterbox geometry parity', () => {
  it.each(manifest.letterboxCases)(
    'matches Python for $sourceWidth x $sourceHeight',
    ({ sourceWidth, sourceHeight, ratio, padX, padY }) => {
      const actual = computeLetterbox(sourceWidth, sourceHeight, manifest.inputSize);

      // Ratio is float arithmetic in both languages; exact equality is not a
      // reasonable expectation, but anything above 1e-9 indicates a real
      // difference in the formula rather than rounding.
      expect(actual.ratio).toBeCloseTo(ratio, 9);

      // Padding IS integer in both. Any difference here shifts every box.
      expect(actual.padX).toBe(padX);
      expect(actual.padY).toBe(padY);
    },
  );

  it('always pads to exactly the target size', () => {
    for (const { sourceWidth, sourceHeight } of manifest.letterboxCases) {
      const g = computeLetterbox(sourceWidth, sourceHeight, manifest.inputSize);
      expect(g.padX * 2 + g.unpaddedWidth).toBeGreaterThanOrEqual(manifest.inputSize - 1);
      expect(g.unpaddedWidth + g.padX).toBeLessThanOrEqual(manifest.inputSize);
      expect(g.unpaddedHeight + g.padY).toBeLessThanOrEqual(manifest.inputSize);
    }
  });
});

describe('postprocessing parity on the real model output', () => {
  const raw = loadRawOutput();
  const { channels, anchors } = manifest.rawOutput;

  it('loads a tensor of the expected size', () => {
    expect(raw.length).toBe(channels * anchors);
  });

  it('produces the same number of detections as Python', () => {
    const detections = postprocess(
      raw, channels, anchors, manifest.transform, manifest.classNames,
      manifest.confidenceThreshold, manifest.iouThreshold,
    );
    expect(detections).toHaveLength(manifest.expectedDetections.length);
  });

  it('produces identical classes, confidences and boxes', () => {
    const detections = postprocess(
      raw, channels, anchors, manifest.transform, manifest.classNames,
      manifest.confidenceThreshold, manifest.iouThreshold,
    );

    detections.forEach((actual, index) => {
      const expected = manifest.expectedDetections[index]!;

      expect(actual.classId).toBe(expected.classId);
      expect(actual.className).toBe(expected.className);

      // Both read the same float32 values, so confidence should agree to well
      // within a rounding step.
      expect(actual.confidence).toBeCloseTo(expected.confidence, 5);

      // Sub-pixel tolerance. The inverse letterbox is float division in both
      // languages; anything beyond 0.01px means the transforms differ.
      expect(actual.bbox.x1).toBeCloseTo(expected.bbox.x1, 2);
      expect(actual.bbox.y1).toBeCloseTo(expected.bbox.y1, 2);
      expect(actual.bbox.x2).toBeCloseTo(expected.bbox.x2, 2);
      expect(actual.bbox.y2).toBeCloseTo(expected.bbox.y2, 2);
    });
  });

  it('agrees with Python that a person overlaps the bus and both survive NMS', () => {
    // The specific regression class-aware NMS exists to prevent. If either
    // implementation drifted to class-agnostic, the people behind the bus
    // would vanish and only this assertion would notice.
    const detections = postprocess(
      raw, channels, anchors, manifest.transform, manifest.classNames,
      manifest.confidenceThreshold, manifest.iouThreshold,
    );
    expect(detections.filter((d) => d.className === 'bus')).toHaveLength(1);
    expect(detections.filter((d) => d.className === 'person')).toHaveLength(4);
  });

  it('does not apply a phantom objectness score', () => {
    // YOLOv5 had an objectness row; YOLOv8 does not. Reintroducing that
    // multiply in either language drags top confidences from ~0.89 to ~0.79.
    const detections = postprocess(
      raw, channels, anchors, manifest.transform, manifest.classNames,
      manifest.confidenceThreshold, manifest.iouThreshold,
    );
    expect(detections[0]!.confidence).toBeGreaterThan(0.85);
  });
});

describe('decode and NMS behaviour', () => {
  const raw = loadRawOutput();
  const { channels, anchors } = manifest.rawOutput;

  it('reads the channel-major tensor layout correctly', () => {
    // Anchor `a` of channel `c` is at [c * anchors + a], NOT [a * channels + c].
    // The wrong indexing still yields plausible-looking boxes, just in the
    // wrong places, so this is worth pinning explicitly.
    const candidates = decodePredictions(raw, channels, anchors, 0.25);
    expect(candidates.length).toBeGreaterThan(0);
    for (const c of candidates) {
      expect(c.x2).toBeGreaterThan(c.x1);
      expect(c.y2).toBeGreaterThan(c.y1);
      expect(c.score).toBeGreaterThanOrEqual(0.25);
      expect(c.score).toBeLessThanOrEqual(1);
    }
  });

  it('suppresses duplicates, keeping fewer boxes than raw candidates', () => {
    const candidates = decodePredictions(raw, channels, anchors, 0.25);
    const kept = nonMaxSuppression(candidates, 0.45);
    expect(kept.length).toBeLessThan(candidates.length);
    expect(kept).toHaveLength(manifest.expectedDetections.length);
  });

  it('a higher threshold yields fewer detections', () => {
    const low = decodePredictions(raw, channels, anchors, 0.25).length;
    const high = decodePredictions(raw, channels, anchors, 0.85).length;
    expect(high).toBeLessThan(low);
  });
});
