// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The NPU / Neural Engine gate (docs/power.md): runs one of our upscaling networks on several backends, paced at video rate, while sampling the
// machine's power, and reports each backend's power over an idle machine, its speed and its quality. An offload is only worth building if a
// dedicated unit clearly beats the GPU backend in TOTAL power at equal quality.
//
// Usage: node tools/npu-check/run.mjs --gpu intel|mac|0 --labels idle,ov:GPU,ov:NPU [--model c2f12] [--rounds 3] [--seconds 30] [--fps 30]
//        [--size 1080x1920] [--ref ov:GPU] [--python python3] [--bench path/to/bench.py] [--bench-args "--no-resize"] [--csv out.csv]
// --gpu: the power sampler of tools/power-lib.mjs: `intel` (Windows Energy Meter: package power, which includes the NPU), `mac` (macOS powermetrics:
//        CPU + GPU + Neural Engine, needs `sudo -n`), or an nvidia-smi index (GPU only: it does not see CPU or NPU work, so use a wall meter as well).
// --labels: `idle` (no work, the baseline) and backends of tools/npu-check/bench.py. The first label is the baseline of the paired deltas.
// --ref: the backend the others are compared with (default: the first backend); the verdict says whether each one uses less total power than it.
// --python / --bench: the interpreter and the bench.py to run. On Windows with the NPU, run this from WSL with --python <venv>\\Scripts\\python.exe and --bench pointing
//        at a Windows copy of tools/npu-check (with shared/ai next to it as ../../shared/ai), since the NPU is not reachable from WSL.
// --bench-args: extra bench.py arguments, e.g. `--no-resize` to run only the convolution network (the residual bicubic is a slow op on the NPU
//        and would be done by the existing GPU resample, so leaving it out is the realistic comparison).
// Each round runs the labels in order (reversed on odd rounds). Run it on a quiet machine, on AC power, with the display at a fixed brightness; for
// a laptop also repeat on battery with the discharge rate (or powermetrics) as the second opinion.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { collect, printRepeatTable, sleep, stopSamplers, summarize, writeCsv } from '../power-lib.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : dflt;
};
const gpu = arg('gpu', '0');
const labels = arg('labels', 'idle')
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);
const model = arg('model', 'c2f12');
const rounds = Number(arg('rounds', 3));
const seconds = Number(arg('seconds', 30));
const fps = Number(arg('fps', 30));
const size = arg('size', '1080x1920');
const python = arg('python', process.env.PYTHON || 'python3');
const bench = arg('bench', path.join(here, 'bench.py'));
const benchArgs = arg('bench-args', '').split(' ').filter(Boolean);
const csvPath = arg('csv', '');
const backends = labels.filter((l) => l !== 'idle');
const ref = arg('ref', backends[0]);
if (!labels.length || labels[0] !== 'idle' || !(rounds >= 1) || !(seconds > 0))
  throw new Error('usage: --labels idle,<backend>,... (idle first), --rounds N, --seconds N');

/** Runs bench.py for one backend; resolves with the samples taken while it ran at steady state and its result line. */
function runBackend(backend) {
  return new Promise((resolve, reject) => {
    const child = spawn(
      python,
      [
        bench,
        '--model',
        model,
        '--backend',
        backend,
        '--size',
        size,
        '--fps',
        String(fps),
        '--seconds',
        String(seconds),
        ...benchArgs,
      ],
      { stdio: ['ignore', 'pipe', 'pipe'] },
    );
    let buf = '';
    let err = '';
    let sampling = null;
    let result = null;
    child.stderr.on('data', (d) => {
      err += d;
    });
    child.stdout.on('data', (d) => {
      buf += d;
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (line === 'READY')
          sampling = collect(seconds - 2, gpu); // the last 2 s are left out: the run is winding down
        else if (line.startsWith('RESULT ')) result = JSON.parse(line.slice(7));
      }
    });
    child.on('error', reject);
    child.on('close', async (code) => {
      if (code !== 0 || !sampling || !result)
        return reject(new Error(`${backend} failed (exit ${code}): ${err.trim().split('\n').slice(-3).join(' | ')}`));
      resolve({ rows: await sampling, result });
    });
  });
}

const all = [];
const results = new Map(); // label -> [bench result per round]
const perRound = [];
try {
  for (let round = 0; round < rounds; round++) {
    const order = round % 2 ? [labels[0], ...labels.slice(1).reverse()] : labels;
    const summaries = [];
    for (const label of order) {
      console.log(`round ${round + 1}/${rounds} "${label}": ${label === 'idle' ? 'idle' : 'running'} ${seconds}s`);
      let rows;
      if (label === 'idle') {
        await sleep(3000);
        rows = await collect(seconds - 2, gpu);
      } else {
        const r = await runBackend(label);
        rows = r.rows;
        (results.get(label) ?? results.set(label, []).get(label)).push(r.result);
      }
      for (const r of rows) all.push({ label, round, ...r });
      summaries.push(summarize(label, rows));
      await sleep(5000); // let the machine settle between runs
    }
    perRound.push(labels.map((l) => summaries.find((s) => s.label === l)));
  }
  printRepeatTable(perRound);

  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  console.log(`\n${model} ${size} at ${fps} fps`);
  console.log(
    'backend'.padEnd(18) +
      'fps'.padEnd(8) +
      'p50 ms'.padEnd(9) +
      'p99 ms'.padEnd(9) +
      'late'.padEnd(7) +
      'PSNR dB vs fp32'.padEnd(17) +
      'mJ per frame over idle',
  );
  for (const b of backends) {
    const rs = results.get(b);
    const dW = mean(perRound.map((r) => r[labels.indexOf(b)].watts - r[0].watts));
    console.log(
      b.padEnd(18) +
        mean(rs.map((r) => r.fps))
          .toFixed(1)
          .padEnd(8) +
        mean(rs.map((r) => r.p50_ms))
          .toFixed(1)
          .padEnd(9) +
        mean(rs.map((r) => r.p99_ms))
          .toFixed(1)
          .padEnd(9) +
        String(rs.reduce((t, r) => t + r.late, 0)).padEnd(7) +
        mean(rs.map((r) => r.psnr_db))
          .toFixed(1)
          .padEnd(17) +
        ((1000 * dW) / mean(rs.map((r) => r.fps))).toFixed(0),
    );
  }

  // The gate: total power of each backend against the reference backend, paired per round.
  if (ref && backends.length > 1 && rounds >= 3) {
    const idx = (l) => labels.indexOf(l);
    console.log(`\nTotal power against ${ref} (paired per round; negative = saves power):`);
    for (const b of backends.filter((x) => x !== ref)) {
      const d = perRound.map((r) => r[idx(b)].watts - r[idx(ref)].watts);
      const m = mean(d);
      const sd = Math.sqrt(d.reduce((t, x) => t + (x - m) ** 2, 0) / (d.length - 1));
      const real = Math.abs(m) > (2 * sd) / Math.sqrt(d.length);
      const q = mean(results.get(b).map((r) => r.psnr_db)) - mean(results.get(ref).map((r) => r.psnr_db));
      const late = results.get(b).reduce((t, r) => t + r.late, 0);
      const refLate = results.get(ref).reduce((t, r) => t + r.late, 0);
      console.log(
        `  ${b}: ${m >= 0 ? '+' : ''}${m.toFixed(2)} W (sd ${sd.toFixed(2)}), ${real ? 'above noise' : 'within noise'}, PSNR ${q >= 0 ? '+' : ''}${q.toFixed(1)} dB, ${late} late frames (${ref}: ${refLate})` +
          (real && m < 0 && late <= refLate ? '  -> beats the reference' : '  -> not shown to beat the reference'),
      );
    }
  }
  if (csvPath) writeCsv(csvPath, all);
} finally {
  stopSamplers();
}
process.exit(0);
