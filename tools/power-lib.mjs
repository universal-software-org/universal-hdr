// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Shared by tools/power-test.mjs and tools/power-auto/run.mjs: nvidia-smi sampling (or, with gpu = 'intel', the Windows Energy Meter
// counters of an Intel SoC: package, CPU cores, graphics, DRAM; with gpu = 'mac', macOS powermetrics: combined CPU + GPU + ANE) and the
// result tables (single run, or repeated alternated rounds with a noise check).
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const FIELDS = 'power.draw,clocks.sm,clocks.mem,utilization.gpu,pstate';

/** typeperf.exe from PATH, else from System32 (WSL can be set up without the Windows PATH). */
const typeperf = () =>
  (process.env.PATH || '').split(path.delimiter).some((d) => d && fs.existsSync(path.join(d, 'typeperf.exe')))
    ? 'typeperf.exe'
    : '/mnt/c/Windows/System32/typeperf.exe';

/** Intel: one `typeperf` process streaming the RAPL counters (milliwatts) once a second; `watts` is the whole package, `gfx` the graphics part. */
let intel = null;
function intelSampler() {
  if (intel) return intel;
  const cols = ['DRAM', 'PKG', 'PP0', 'PP1'];
  const proc = spawn(typeperf(), [...cols.map((c) => `\\Energy Meter(RAPL_Package0_${c})\\Power`), '-si', '1'], {
    stdio: ['ignore', 'pipe', 'ignore'],
  });
  intel = { proc, rows: [], buf: '' };
  proc.stdout.on('data', (d) => {
    intel.buf += d;
    let i;
    while ((i = intel.buf.indexOf('\n')) >= 0) {
      const m = /^"[^"]*","([\d.]+)","([\d.]+)","([\d.]+)","([\d.]+)"$/.exec(intel.buf.slice(0, i).trim());
      intel.buf = intel.buf.slice(i + 1);
      if (m)
        intel.rows.push({
          t: Date.now(),
          dram: m[1] / 1000,
          watts: m[2] / 1000,
          cpu: m[3] / 1000,
          gfx: m[4] / 1000,
          sm: 0,
          util: 0,
        });
    }
  });
  return intel;
}

/** macOS: one `powermetrics` process (needs sudo) printing a sample a second; `watts` is the combined CPU + GPU + ANE power, so work moved to the Neural Engine still counts. */
let mac = null;
function macSampler() {
  if (mac) return mac;
  const proc = spawn('sudo', ['-n', 'powermetrics', '--samplers', 'cpu_power,gpu_power,ane_power', '-i', '1000'], {
    stdio: ['ignore', 'pipe', 'ignore'],
  });
  mac = { proc, rows: [], buf: '', cur: {} };
  proc.stdout.on('data', (d) => {
    mac.buf += d;
    let i;
    while ((i = mac.buf.indexOf('\n')) >= 0) {
      const line = mac.buf.slice(0, i).trim();
      mac.buf = mac.buf.slice(i + 1);
      const m = /^(Combined Power \(CPU \+ GPU \+ ANE\)|CPU Power|GPU Power|ANE Power): ([\d.]+) mW$/.exec(line);
      if (!m) continue;
      const key = { 'CPU Power': 'cpu', 'GPU Power': 'gfx', 'ANE Power': 'ane' }[m[1]] ?? 'watts';
      mac.cur[key] = m[2] / 1000;
      if (key === 'watts') {
        // the combined line ends a sample
        mac.rows.push({
          t: Date.now(),
          watts: mac.cur.watts,
          cpu: mac.cur.cpu ?? 0,
          gfx: mac.cur.gfx ?? 0,
          ane: mac.cur.ane ?? 0,
          sm: 0,
          util: 0,
        });
        mac.cur = {};
      }
    }
  });
  return mac;
}

/** Stops background samplers (the Intel typeperf and macOS powermetrics processes). */
export function stopSamplers() {
  if (intel) intel.proc.kill();
  intel = null;
  if (mac) mac.proc.kill();
  mac = null;
}

export function sampleOnce(gpu = '0') {
  if (gpu === 'intel') {
    const s = intelSampler();
    return s.rows.length
      ? s.rows[s.rows.length - 1]
      : { t: Date.now(), watts: 0, gfx: 0, cpu: 0, dram: 0, sm: 0, util: 0 };
  }
  if (gpu === 'mac') {
    const s = macSampler();
    return s.rows.length
      ? s.rows[s.rows.length - 1]
      : { t: Date.now(), watts: 0, gfx: 0, cpu: 0, ane: 0, sm: 0, util: 0 };
  }
  const r = spawnSync('nvidia-smi', [`--id=${gpu}`, `--query-gpu=${FIELDS}`, '--format=csv,noheader,nounits'], {
    encoding: 'utf8',
  });
  if (r.error || r.status !== 0) throw new Error(`nvidia-smi failed: ${r.error ? r.error.message : r.stderr}`);
  const [w, sm, mem, util, pstate] = r.stdout
    .trim()
    .split(',')
    .map((s) => s.trim());
  return { t: Date.now(), watts: Number(w), sm: Number(sm), mem: Number(mem), util: Number(util), pstate };
}

export const sleep = (ms) => new Promise((res) => setTimeout(res, ms));

/** One sample a second for `sec` seconds. */
export async function collect(sec, gpu = '0') {
  if (gpu === 'intel' || gpu === 'mac') {
    const s = gpu === 'intel' ? intelSampler() : macSampler();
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
    ...(rows[0].ane === undefined ? {} : { ane: mean(rows.map((r) => r.ane)) }),
  };
}

/** Prints the table (delta over the first result) and the noise / "nothing changed" warnings. */
export function printTable(results) {
  const base = results[0];
  const pad = (s, n) => String(s).padEnd(n);
  const intelCols = base.gfx !== undefined; // Intel: package W (the main figure) with its graphics and CPU parts instead of clocks
  const aneCol = base.ane !== undefined;
  console.log(
    `\n${pad('preset', 10)}${pad(intelCols ? (aneCol ? 'total W' : 'pkg W') : 'mean W', 9)}${pad('sd', 7)}${pad('vs ' + base.label, Math.max(10, base.label.length + 5))}${intelCols ? pad('gfx W', 9) + pad('cpu W', 9) + (aneCol ? 'ane W' : '') : pad('mean MHz', 10) + pad('max MHz', 9) + 'util %'}`,
  );
  for (const r of results) {
    const d = r.watts - base.watts;
    console.log(
      `${pad(r.label, 10)}${pad(r.watts.toFixed(1), 9)}${pad(r.sd.toFixed(1), 7)}${pad(r === base ? '-' : (d >= 0 ? '+' : '') + d.toFixed(1), Math.max(10, base.label.length + 5))}${intelCols ? pad(r.gfx.toFixed(1), 9) + pad(r.cpu.toFixed(1), 9) + (aneCol ? r.ane.toFixed(1) : '') : pad(r.sm.toFixed(0), 10) + pad(r.smMax, 9) + r.util.toFixed(0)}`,
    );
  }
  const noisy = results.filter((r) => r.sd > 3).map((r) => r.label);
  if (noisy.length)
    console.log(
      `\nNote: ${noisy.join(', ')} varied by more than 3 W (sd); other GPU load or a seek/scene change can do that, so repeat those.`,
    );
}

/** Mean and sample standard deviation. */
const stats = (a) => ({
  mean: mean(a),
  sd: a.length > 1 ? Math.sqrt(a.reduce((x, y) => x + (y - mean(a)) ** 2, 0) / (a.length - 1)) : 0,
});

/**
 * Repeated alternated rounds: `rounds[r]` is the list of summaries of round r in the order the labels were run (the first label is the baseline).
 * The advantage of a label is its paired delta over the baseline of the same round, so baseline drift between rounds cancels. A delta counts only
 * when it is more than twice its standard error (and there are at least 3 rounds); otherwise it is reported as within noise.
 * `dbGain` maps a label to its quality gain in dB over the baseline: the table then adds W per dB.
 */
export function printRepeatTable(rounds, dbGain = {}) {
  const labels = rounds[0].map((r) => r.label);
  const n = rounds.length;
  const pad = (s, k) => String(s).padEnd(k);
  const at = (r, label) => rounds[r].find((x) => x.label === label);
  const hasGfx = at(0, labels[0]).gfx !== undefined;
  const base = stats(rounds.map((_, r) => at(r, labels[0]).watts));
  const baseGfx = hasGfx ? stats(rounds.map((_, r) => at(r, labels[0]).gfx)) : null;
  console.log(
    `\n${n} rounds, order alternated. Baseline "${labels[0]}": ${base.mean.toFixed(1)} W pkg (sd ${base.sd.toFixed(1)} W)${baseGfx ? `, ${baseGfx.mean.toFixed(2)} W gfx (sd ${baseGfx.sd.toFixed(2)} W)` : ''} between rounds.`,
  );
  console.log(
    `${pad('label', 10)}${pad('pkg W', 8)}${pad('dPkg', 8)}${pad('+-sd', 6)}${pad('pkg verdict', 14)}${hasGfx ? pad('gfx W', 8) + pad('dGfx', 8) + pad('+-sd', 7) + pad('gfx verdict', 14) : ''}${hasGfx ? 'gfx W/dB' : 'W/dB'}`,
  );
  for (const label of labels) {
    const w = stats(rounds.map((_, r) => at(r, label).watts));
    const g = hasGfx ? stats(rounds.map((_, r) => at(r, label).gfx)) : null;
    if (label === labels[0]) {
      console.log(
        `${pad(label, 10)}${pad(w.mean.toFixed(1), 8)}${pad('-', 8)}${pad('', 6)}${pad('', 14)}${g ? pad(g.mean.toFixed(2), 8) + pad('-', 8) : ''}`,
      );
      continue;
    }
    const d = stats(rounds.map((_, r) => at(r, label).watts - at(r, labels[0]).watts));
    const real = n >= 3 && Math.abs(d.mean) > (2 * d.sd) / Math.sqrt(n);
    const dg = hasGfx ? stats(rounds.map((_, r) => at(r, label).gfx - at(r, labels[0]).gfx)) : null;
    const realG = dg ? n >= 3 && Math.abs(dg.mean) > (2 * dg.sd) / Math.sqrt(n) : false;
    const perDb = dbGain[label] > 0 ? ((dg ? dg.mean : d.mean) / dbGain[label]).toFixed(2) : '';
    console.log(
      `${pad(label, 10)}${pad(w.mean.toFixed(1), 8)}${pad((d.mean >= 0 ? '+' : '') + d.mean.toFixed(1), 8)}${pad(d.sd.toFixed(1), 6)}${pad(n < 3 ? 'n < 3' : real ? 'above noise' : 'within noise', 14)}${dg ? pad(g.mean.toFixed(2), 8) + pad((dg.mean >= 0 ? '+' : '') + dg.mean.toFixed(2), 8) + pad(dg.sd.toFixed(2), 7) + pad(n < 3 ? 'n < 3' : realG ? 'above noise' : 'within noise', 14) : ''}${perDb}`,
    );
  }
}

export function writeCsv(path, all) {
  fs.writeFileSync(
    path,
    'label,time,watts,sm_mhz,mem_mhz,util,pstate\n' +
      all
        .map((r) => [r.label, new Date(r.t).toISOString(), r.watts, r.sm, r.mem, r.util, r.pstate].join(','))
        .join('\n') +
      '\n',
  );
  console.log(`samples written to ${path}`);
}
