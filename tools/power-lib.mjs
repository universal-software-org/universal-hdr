// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Shared by tools/power-test.mjs and tools/power-auto/run.mjs: nvidia-smi sampling (or, with gpu = 'intel', the Windows Energy Meter
// counters of an Intel SoC: package, CPU cores, graphics, DRAM) and the result table.
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';

const FIELDS = 'power.draw,clocks.sm,clocks.mem,utilization.gpu,pstate';

/** Intel: one `typeperf` process streaming the RAPL counters (milliwatts) once a second; `watts` is the whole package, `gfx` the graphics part. */
let intel = null;
function intelSampler() {
  if (intel) return intel;
  const cols = ['DRAM', 'PKG', 'PP0', 'PP1'];
  const proc = spawn('typeperf.exe', [...cols.map((c) => `\\Energy Meter(RAPL_Package0_${c})\\Power`), '-si', '1'], { stdio: ['ignore', 'pipe', 'ignore'] });
  intel = { proc, rows: [], buf: '' };
  proc.stdout.on('data', (d) => {
    intel.buf += d;
    let i;
    while ((i = intel.buf.indexOf('\n')) >= 0) {
      const m = /^"[^"]*","([\d.]+)","([\d.]+)","([\d.]+)","([\d.]+)"$/.exec(intel.buf.slice(0, i).trim());
      intel.buf = intel.buf.slice(i + 1);
      if (m) intel.rows.push({ t: Date.now(), dram: m[1] / 1000, watts: m[2] / 1000, cpu: m[3] / 1000, gfx: m[4] / 1000, sm: 0, util: 0 });
    }
  });
  return intel;
}

/** Stops background samplers (the Intel typeperf process). */
export function stopSamplers() {
  if (intel) intel.proc.kill();
  intel = null;
}

export function sampleOnce(gpu = '0') {
  if (gpu === 'intel') {
    const s = intelSampler();
    return s.rows.length ? s.rows[s.rows.length - 1] : { t: Date.now(), watts: 0, gfx: 0, cpu: 0, dram: 0, sm: 0, util: 0 };
  }
  const r = spawnSync('nvidia-smi', [`--id=${gpu}`, `--query-gpu=${FIELDS}`, '--format=csv,noheader,nounits'], { encoding: 'utf8' });
  if (r.error || r.status !== 0) throw new Error(`nvidia-smi failed: ${r.error ? r.error.message : r.stderr}`);
  const [w, sm, mem, util, pstate] = r.stdout.trim().split(',').map((s) => s.trim());
  return { t: Date.now(), watts: Number(w), sm: Number(sm), mem: Number(mem), util: Number(util), pstate };
}

export const sleep = (ms) => new Promise((res) => setTimeout(res, ms));

/** One sample a second for `sec` seconds. */
export async function collect(sec, gpu = '0') {
  if (gpu === 'intel') {
    const s = intelSampler();
    const from = s.rows.length;
    await sleep(sec * 1000);
    return s.rows.slice(from);
  }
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
    ...(rows[0].gfx === undefined ? {} : { gfx: mean(rows.map((r) => r.gfx)), cpu: mean(rows.map((r) => r.cpu)) }),
  };
}

/** Prints the table (delta over the first result) and the noise / "nothing changed" warnings. */
export function printTable(results) {
  const base = results[0];
  const pad = (s, n) => String(s).padEnd(n);
  const intelCols = base.gfx !== undefined; // Intel: package W (the main figure) with its graphics and CPU parts instead of clocks
  console.log(`\n${pad('preset', 10)}${pad(intelCols ? 'pkg W' : 'mean W', 9)}${pad('sd', 7)}${pad('vs ' + base.label, Math.max(10, base.label.length + 5))}${intelCols ? pad('gfx W', 9) + 'cpu W' : pad('mean MHz', 10) + pad('max MHz', 9) + 'util %'}`);
  for (const r of results) {
    const d = r.watts - base.watts;
    console.log(`${pad(r.label, 10)}${pad(r.watts.toFixed(1), 9)}${pad(r.sd.toFixed(1), 7)}${pad((r === base ? '-' : (d >= 0 ? '+' : '') + d.toFixed(1)), Math.max(10, base.label.length + 5))}${intelCols ? pad(r.gfx.toFixed(1), 9) + r.cpu.toFixed(1) : pad(r.sm.toFixed(0), 10) + pad(r.smMax, 9) + r.util.toFixed(0)}`);
  }
  const noisy = results.filter((r) => r.sd > 3).map((r) => r.label);
  if (noisy.length) console.log(`\nNote: ${noisy.join(', ')} varied by more than 3 W (sd); other GPU load or a seek/scene change can do that, so repeat those.`);
}

export function writeCsv(path, all) {
  fs.writeFileSync(path, 'label,time,watts,sm_mhz,mem_mhz,util,pstate\n' + all.map((r) => [r.label, new Date(r.t).toISOString(), r.watts, r.sm, r.mem, r.util, r.pstate].join(',')).join('\n') + '\n');
  console.log(`samples written to ${path}`);
}
