/**
 * Copy onnxruntime-web's WASM runtime into public/ort/.
 *
 * ORT loads its .wasm/.mjs files at runtime by URL, not through the bundler, so
 * Vite never sees them as imports and will not emit them. Without this they
 * 404 at session creation and the failure reads as "no available backend found"
 * -- which sounds like a configuration problem rather than a missing file.
 *
 * public/ is served at the site root in dev and copied verbatim into dist on
 * build, so one copy step covers both. Runs from `predev` and `prebuild`.
 *
 * Self-hosted rather than CDN-loaded deliberately: the app must work offline,
 * and a strict CSP should not need a third-party script origin.
 */

import { copyFileSync, mkdirSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const source = path.resolve(here, '../node_modules/onnxruntime-web/dist');
const destination = path.resolve(here, '../public/ort');

// Only the threaded SIMD build is shipped. ORT picks it when the page is
// cross-origin isolated (COOP/COEP, which nginx sets) and falls back to the
// same file single-threaded otherwise. The jsep/asyncify/jspi variants are for
// WebGPU and are dead weight here -- ~30MB of them.
const REQUIRED = [
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
];

mkdirSync(destination, { recursive: true });

let copied = 0;
let bytes = 0;

for (const name of REQUIRED) {
  const from = path.join(source, name);
  try {
    statSync(from);
  } catch {
    console.error(
      `[ort] MISSING ${name} in onnxruntime-web/dist.\n` +
        `      The package layout changed. Available files:\n      ` +
        readdirSync(source).filter((f) => f.endsWith('.wasm')).join('\n      '),
    );
    process.exit(1);
  }
  const to = path.join(destination, name);
  copyFileSync(from, to);
  bytes += statSync(to).size;
  copied += 1;
}

console.log(
  `[ort] copied ${copied} runtime file(s) to public/ort (${(bytes / 1048576).toFixed(1)} MB)`,
);
