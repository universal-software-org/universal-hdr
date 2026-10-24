// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Offline harness: runs a CPU port of the adaptive tone-curve (luma only) over frames sampled from clips.
// Usage: node tools/curve-harness.mjs clip1.mp4 [clip2 ...]   (needs ffmpeg on PATH)
import { spawnSync } from 'node:child_process';
import path from 'node:path';

const W = 64,
  H = 36,
  FPS = 10;
const S = { paperWhite: 203, peakNits: 1000, strength: 0.75, shadowGamma: 1, blackFloor: 0 };
const sstep = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const mix = (a, b, t) => a + (b - a) * t;

function frames(file) {
  const r = spawnSync(
    'ffmpeg',
    [
      '-v',
      'error',
      '-i',
      file,
      '-vf',
      `fps=${FPS},scale=${W}:${H}:flags=area`,
      '-f',
      'rawvideo',
      '-pix_fmt',
      'rgb24',
      '-',
    ],
    { maxBuffer: 1 << 28 },
  );
  if (r.status !== 0) throw new Error(String(r.stderr));
  const n = Math.floor(r.stdout.length / (W * H * 3));
  return Array.from({ length: n }, (_, i) => r.stdout.subarray(i * W * H * 3, (i + 1) * W * H * 3));
}

// Mirrors cs_hist + cs_stats (64 bins of gamma luma, percentiles interpolated within a bin).
function frameStats(buf) {
  const counts = new Array(64).fill(0);
  let total = 0;
  const lumas = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const y = clamp((0.2126 * buf[i * 3] + 0.7152 * buf[i * 3 + 1] + 0.0722 * buf[i * 3 + 2]) / 255, 0, 1);
    lumas[i] = y;
    counts[Math.min(Math.floor(y * 64), 63)]++;
    total++;
  }
  let avg = 0,
    cum = 0,
    p50 = -1,
    p95 = -1,
    p995 = -1,
    hi = 0;
  counts.forEach((n, i) => {
    const nxt = cum + n;
    avg += n * ((i + 0.5) / 64);
    if (i >= 58) hi += n;
    if (n > 0) {
      if (p50 < 0 && nxt >= 0.5 * total) p50 = (i + (0.5 * total - cum) / n) / 64;
      if (p95 < 0 && nxt >= 0.95 * total) p95 = (i + (0.95 * total - cum) / n) / 64;
      if (p995 < 0 && nxt >= 0.995 * total) p995 = (i + (0.995 * total - cum) / n) / 64;
    }
    cum = nxt;
  });
  return { cur: [avg / total, Math.max(p50, 0), Math.max(p95, 0), Math.max(p995, 0), hi / total], lumas };
}

// Curve parameters exactly as grade_and_tonemap computes them (spec boost excluded: needs full-res pixels).
function params(st, ad) {
  const [avg, p50, p95, p995, hiFrac] = st;
  const maxHead = Math.max(S.peakNits / Math.max(S.paperWhite, 80), 1);
  let knee = ad > 0 ? mix(0.55, clamp(p50 + 0.15, 0.45, 0.7), ad) : 0.55;
  let p1 = mix(1, maxHead, S.strength);
  if (ad > 0) {
    const bright = sstep(0.35, 0.75, avg);
    const peaky = sstep(0.7, 0.95, p995) * (1 - sstep(0.5, 0.85, p95));
    const area = sstep(0.03, 0.25, hiFrac);
    const gain = clamp((1 - 0.45 * bright + 0.4 * peaky * (1 - bright)) * (1 - 0.4 * area), 0.3, 1.4);
    p1 = mix(p1, mix(1, maxHead, clamp(S.strength * gain, 0, 1)), ad);
  }
  return { knee, p1 };
}
function curve(ys, { knee, p1 }) {
  if (ys <= knee) return ys;
  const tt = clamp((ys - knee) / (1 - knee), 0, 1),
    t2 = tt * tt,
    t3 = t2 * tt;
  const m0 = 1 - knee,
    m1 = p1 - knee;
  return (2 * t3 - 3 * t2 + 1) * knee + (t3 - 2 * t2 + tt) * m0 + (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * m1;
}
const lin = (g) => (g <= 0.04045 ? g / 12.92 : ((g + 0.055) / 1.055) ** 2.4);

function run(file, ad) {
  const fr = frames(file);
  let prev = null,
    last = null;
  const rows = [];
  for (const buf of fr) {
    const { cur, lumas } = frameStats(buf);
    let sm = cur,
      cut = false;
    if (prev) {
      cut = Math.abs(cur[0] - prev[0]) > 0.25 || Math.abs(cur[2] - prev[2]) > 0.3;
      sm = cut ? cur : cur.map((c, i) => mix(prev[i], c, 0.08));
    }
    prev = sm;
    const pr = params(sm, ad);
    let sIn = 0,
      sOut = 0,
      mxOut = 0;
    for (const g of lumas) {
      // The shader's curve runs on linear luma (stats are gamma-space; the curve is not).
      const y = lin(g);
      const o = curve(Math.pow(Math.max(y, 0), S.shadowGamma), pr);
      sIn += y;
      sOut += o;
      mxOut = Math.max(mxOut, o);
    }
    const jit = last && !cut ? Math.abs(pr.p1 - last.p1) + Math.abs(pr.knee - last.knee) : 0;
    last = pr;
    rows.push({ ...pr, cut, jit, aplGain: sOut / Math.max(sIn, 1e-9), p995: sm[3], avg: sm[0] });
  }
  return rows;
}
const mean = (a) => a.reduce((s, x) => s + x, 0) / Math.max(a.length, 1);
const sd = (a) => {
  const m = mean(a);
  return Math.sqrt(mean(a.map((x) => (x - m) ** 2)));
};

console.log(
  'clip'.padEnd(30),
  'frm cuts | avgLuma | knee mean±sd | p1 mean±sd [min..max] | APLgain(fixed→adapt) | jitter/frm',
);
for (const file of process.argv.slice(2)) {
  const a = run(file, 0.6),
    f = run(file, 0);
  const p1 = a.map((r) => r.p1),
    kn = a.map((r) => r.knee);
  console.log(
    path.basename(file).slice(0, 29).padEnd(30),
    String(a.length).padStart(3),
    String(a.filter((r) => r.cut).length).padStart(4),
    '|',
    mean(a.map((r) => r.avg))
      .toFixed(2)
      .padStart(7),
    '|',
    `${mean(kn).toFixed(2)}±${sd(kn).toFixed(2)}`.padStart(12),
    '|',
    `${mean(p1).toFixed(2)}±${sd(p1).toFixed(2)} [${Math.min(...p1).toFixed(2)}..${Math.max(...p1).toFixed(2)}]`.padStart(
      26,
    ),
    '|',
    `${mean(f.map((r) => r.aplGain)).toFixed(2)}→${mean(a.map((r) => r.aplGain)).toFixed(2)}`.padStart(12),
    '|',
    mean(a.map((r) => r.jit)).toFixed(4),
  );
}
