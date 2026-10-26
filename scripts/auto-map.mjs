// Prints what Auto picks per power state (and for an integrated GPU plugged in), source size, fps and scale (from src/content/aimath.ts), for reviewing the table and LAMBDA in autotable.ts.
// Usage: node scripts/auto-map.mjs
import { build } from 'esbuild';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const dir = mkdtempSync(join(tmpdir(), 'auto-map-'));
const out = join(dir, 'aimath.mjs');
try {
  await build({
    entryPoints: ['src/content/aimath.ts'],
    bundle: true,
    format: 'esm',
    outfile: out,
    loader: { '.json': 'json' },
    logLevel: 'error',
  });
  const { resolvePreset } = await import(out);
  const sources = {
    '480p': [854, 480],
    '720p': [1280, 720],
    '1080p': [1920, 1080],
    '1440p': [2560, 1440],
    '4K': [3840, 2160],
  };
  const scales = [1.4, 2, 3];
  for (const [label, power, integratedGpu] of [
    ['plugged', 'plugged', false],
    ['plugged, integrated GPU', 'plugged', true],
    ['battery', 'battery', false],
    ['unknown', 'unknown', false],
  ]) {
    console.log(`\n${label} (each cell: 30 fps / 60 fps)`);
    console.log('source  ' + scales.map((s) => `${s}x`.padEnd(16)).join(''));
    for (const [name, [w, h]] of Object.entries(sources)) {
      const cells = scales.map((s) => {
        if (h * s > 2161) return 'n/a'.padEnd(16);
        const pick = (fps) =>
          resolvePreset('auto', {
            vsr: true,
            srcW: w,
            srcH: h,
            dstW: Math.round(w * s),
            dstH: Math.round(h * s),
            fps,
            power,
            integratedGpu,
          }).tier;
        return `${pick(30)} / ${pick(60)}`.padEnd(16);
      });
      console.log(name.padEnd(8) + cells.join(''));
    }
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}
