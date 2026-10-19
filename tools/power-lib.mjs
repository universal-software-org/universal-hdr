// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Shared by tools/power-test.mjs and tools/power-auto/run.mjs: nvidia-smi sampling and the result table.
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';

const FIELDS = 'power.draw,clocks.sm,clocks.mem,utilization.gpu,pstate';

export function sampleOnce(gpu = '0') {
  const r = spawnSync('nvidia-smi', [`--id=${gpu}`, `--query-gpu=${FIELDS}`, '--format=csv,noheader,nounits'], { encoding: 'utf8' });
  if (r.error || r.status !== 0) throw new Error(`nvidia-smi failed: ${r.error ? r.error.message : r.stderr}`);
  const [w, sm, mem, util, pstate] = r.stdout.trim().split(',').map((s) => s.trim());
  return { t: Date.now(), watts: Number(w), sm: Number(sm), mem: Number(mem), util: Number(util), pstate };
}

export const sleep = (ms) => new Promise((res) => setTimeout(res, ms));

/** One sample a second for `sec` seconds. */
export async function collect(sec, gpu = '0') {
  const rows = [];
  const end = Date.now() + sec * 1000;
  while (Date.now() < end) {
    const t0 = Date.now();
    rows.push(sampleOnce(gpu));
    await sleep(Math.max(0, 1000 - (Date.now() - t0)));
  }
  return rows;
}

const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const stdev = (a) => Math.sqrt(mean(a.map((x) => (x - mean(a)) ** 2)));

export function summarize(label, rows) {
  return {
    label,
    n: rows.length,
    watts: mean(rows.map((r) => r.watts)),
    sd: stdev(rows.map((r) => r.watts)),
    sm: mean(rows.map((r) => r.sm)),
    smMax: Math.max(...rows.map((r) => r.sm)),
    util: mean(rows.map((r) => r.util)),
  };
}

/** Prints the table (delta over the first result) and the noise / "nothing changed" warnings. */
export function printTable(results) {
  const base = results[0];
  const pad = (s, n) => String(s).padEnd(n);
  console.log(`\n${pad('preset', 10)}${pad('mean W', 9)}${pad('sd', 7)}${pad('vs ' + base.label, Math.max(10, base.label.length + 5))}${pad('mean MHz', 10)}${pad('max MHz', 9)}util %`);
  for (const r of results) {
    const d = r.watts - base.watts;
    console.log(`${pad(r.label, 10)}${pad(r.watts.toFixed(1), 9)}${pad(r.sd.toFixed(1), 7)}${pad((r === base ? '-' : (d >= 0 ? '+' : '') + d.toFixed(1)), Math.max(10, base.label.length + 5))}${pad(r.sm.toFixed(0), 10)}${pad(r.smMax, 9)}${r.util.toFixed(0)}`);
  }
  const noisy = results.filter((r) => r.sd > 3).map((r) => r.label);
  if (noisy.length) console.log(`\nNote: ${noisy.join(', ')} varied by more than 3 W (sd); other GPU load or a seek/scene change can do that, so repeat those.`);
}

export function writeCsv(path, all) {
  fs.writeFileSync(path, 'label,time,watts,sm_mhz,mem_mhz,util,pstate\n' + all.map((r) => [r.label, new Date(r.t).toISOString(), r.watts, r.sm, r.mem, r.util, r.pstate].join(',')).join('\n') + '\n');
  console.log(`samples written to ${path}`);
}
