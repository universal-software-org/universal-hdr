// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// GPU power per VSR preset: samples nvidia-smi once a second while you play the same clip with each preset, then prints a table
// (mean / stdev watts, delta over the first label, mean and max core clock). It does not start a browser or touch the extension.
//
// Usage: node tools/power-test.mjs [--seconds 30] [--warmup 5] [--labels off,low,medium,high,max] [--csv out.csv] [--gpu 0] [--yes]
// For each label it asks you to set that preset in the popup (the first label should be VSR off) with the video playing, press Enter, then
// samples. Use one clip, one window size and one display for the whole run. --yes skips the prompts (the labels then only name the phases).
import readline from 'node:readline';
import { collect, printTable, sampleOnce, summarize, writeCsv } from './power-lib.mjs';

const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : dflt;
};
const seconds = Number(arg('seconds', 30));
const warmup = Number(arg('warmup', 5));
const labels = arg('labels', 'off,low,medium,high,max')
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);
const csvPath = arg('csv', '');
const gpu = arg('gpu', '0');
const yes = process.argv.includes('--yes');
if (!(seconds > 0) || !(warmup >= 0) || !labels.length)
  throw new Error('usage: --seconds N (> 0) --warmup N (>= 0) --labels a,b,c');

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
const ask = (q) => new Promise((res) => rl.question(q, res));
sampleOnce(gpu); // fail early if nvidia-smi is missing
const results = [];
const all = [];
for (const label of labels) {
  if (!yes) await ask(`\nSet the preset to "${label}" with the video playing, then press Enter... `);
  console.log(`"${label}": warming up ${warmup}s, sampling ${seconds}s`);
  await collect(warmup, gpu);
  const rows = await collect(seconds, gpu);
  for (const r of rows) all.push({ label, ...r });
  results.push(summarize(label, rows));
}
rl.close();
printTable(results);
if (csvPath) writeCsv(csvPath, all);
