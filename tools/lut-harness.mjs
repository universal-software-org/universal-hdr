// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Offline harness for the tone-map LUT: a CPU port of the tail of fs_final (black floor -> linearise -> grade_and_tonemap -> sRGB encode) and of
// the LUT formulation used on the web host, and the error between them in 8-bit output codes.
// Usage: node tools/lut-harness.mjs [--size 33] [--samples 200000]
// Why a LUT can replace the tail exactly in structure: with k^3 = ratio, grade_and_tonemap(lin) = ratio(y) * F(lin), where F is the chroma
// adjusted, gamut fitted colour before the luma gain. F depends only on the colour, saturation, strength and HDR flag (not on the adaptive
// easing, headroom or shadow gamma, which only enter ratio), so a 3D table of F is rebuilt only when those settings change.
const arg = (n, d) => {
  const i = process.argv.indexOf(`--${n}`);
  return i >= 0 ? process.argv[i + 1] : d;
};
const SIZE = Number(arg('size', 33));
const SAMPLES = Number(arg('samples', 200000));

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const sstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const s2l = (c) => c.map((v) => Math.pow(Math.max(v, 0), 2.2));
const l2s = (c) =>
  c.map((v) => {
    v = Math.max(v, 0);
    return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
  });
const luma = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
const cbrt = (x) => Math.pow(Math.max(x, 0), 1 / 3);
function toOklab([r, g, b]) {
  const q = [
    0.4122214708442 * r + 0.5363325363 * g + 0.0514459929 * b,
    0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
    0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b,
  ].map(cbrt);
  return [
    0.2104542553995 * q[0] + 0.793617785 * q[1] - 0.0040720468 * q[2],
    1.9779984951912 * q[0] - 2.428592205 * q[1] + 0.4505937099 * q[2],
    0.0259040371 * q[0] + 0.7827717662 * q[1] - 0.808675766 * q[2],
  ];
}
function fromOklab([L, a, b]) {
  const l = (L + 0.3963377774642 * a + 0.2158037573 * b) ** 3,
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3,
    s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    4.0767416621156 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046652 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ];
}
function gamutFit(lab) {
  const rgb = fromOklab(lab);
  if (Math.min(...rgb) >= 0) return rgb;
  let lo = 0,
    hi = 1;
  for (let i = 0; i < 8; i++) {
    const mid = 0.5 * (lo + hi);
    if (Math.min(...fromOklab([lab[0], lab[1] * mid, lab[2] * mid])) >= 0) lo = mid;
    else hi = mid;
  }
  return fromOklab([lab[0], lab[1] * lo, lab[2] * lo]).map((v) => Math.max(v, 0));
}

// Tone settings as the shader sees them.
export function settings(over = {}) {
  return { sat: 1.1, strength: 0.75, gradeY: 1, bf: 0, hdr: true, peak: 1000, paper: 203, easing: 1, ...over };
}
const chromaOf = (S, y) => S.sat + (S.hdr ? 0.18 * sstep(0.4, 1.0, y) * S.strength : 0);
function ratioOf(S, y) {
  const ys = Math.pow(Math.max(y, 0), S.gradeY);
  let yo = ys;
  if (S.hdr) {
    const head = Math.max(S.peak / Math.max(S.paper, 80), 1);
    const a1 = Math.min(2.3, head - 1);
    const yc = Math.max(ys, 1e-6);
    yo = ys * (1 + S.strength * S.easing * (a1 * Math.pow(yc, 2.8) + (head - 1 - a1) * Math.pow(yc, 12)));
  }
  return Math.max(yo / Math.max(y, 1e-5), 1e-5);
}

/** The current tail: gamma col (after the black floor) -> linear output. */
export function exact(S, col) {
  const lin = s2l(col);
  const y = luma(lin);
  const ratio = ratioOf(S, y);
  const k = Math.pow(ratio, 1 / 3);
  const c = chromaOf(S, y);
  const lab = toOklab(lin);
  const out = gamutFit([lab[0] * k, lab[1] * k * c, lab[2] * k * c]);
  return S.hdr ? out : out.map((v) => Math.min(v, 1));
}

/** F(col): what the LUT stores per node (alpha: y, unused by the lookup). */
export function node(S, col) {
  const lin = s2l(col);
  const y = luma(lin);
  const c = chromaOf(S, y);
  const lab = toOklab(lin);
  return [...gamutFit([lab[0], lab[1] * c, lab[2] * c]), y];
}

export function buildLut(S, n = SIZE) {
  const t = new Float32Array(n * n * n * 4);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++)
        t.set(
          node(
            S,
            [x, y, z].map((v) => v / (n - 1)),
          ),
          ((z * n + y) * n + x) * 4,
        );
  return t;
}

/** Trilinear lookup with the half-texel mapping of a texture sampler. */
export function lookup(t, n, col) {
  const p = col.map((v) => clamp(v, 0, 1) * (n - 1));
  const i0 = p.map((v) => Math.min(Math.floor(v), n - 2)),
    f = p.map((v, i) => v - i0[i]);
  const out = [0, 0, 0, 0];
  for (let dz = 0; dz < 2; dz++)
    for (let dy = 0; dy < 2; dy++)
      for (let dx = 0; dx < 2; dx++) {
        const w = (dx ? f[0] : 1 - f[0]) * (dy ? f[1] : 1 - f[1]) * (dz ? f[2] : 1 - f[2]);
        const o = (((i0[2] + dz) * n + i0[1] + dy) * n + i0[0] + dx) * 4;
        for (let k = 0; k < 4; k++) out[k] += w * t[o + k];
      }
  return out;
}

/** The LUT formulation: ratio(y) * F, with F interpolated and y exact (ratio is steep near white, so an interpolated y would be amplified ~12x). */
export function viaLut(S, t, n, col) {
  const [r, g, b] = lookup(t, n, col);
  const ratio = ratioOf(S, luma(s2l(col)));
  const out = [r, g, b].map((v) => v * ratio);
  return S.hdr ? out : out.map((v) => Math.min(v, 1));
}

// ---- report -------------------------------------------------------------------------------------------------------------------------
if (import.meta.url === `file://${process.argv[1]}`) {
  let seed = 12345;
  const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
  const cases = [
    ['default', settings()],
    ['peak 400', settings({ peak: 400 })],
    ['adaptive eased', settings({ easing: 0.5 })],
    ['sdr (no hdr)', settings({ hdr: false })],
    ['sat 1.4, gamma 1.1', settings({ sat: 1.4, gradeY: 1.1 })],
  ];
  const pcts = (a, p) => a.sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(p * a.length))];
  const code = (lin) => l2s(lin.map((v) => v / Math.max(1, 1))).map((v) => v * 255); // extended sRGB code (may exceed 255 in HDR)
  console.log(
    `LUT ${SIZE}^3 (${((SIZE ** 3 * 8) / 1024).toFixed(0)} KB as rgba16float), ${SAMPLES} random colours + 3 ramps per case; error in 8-bit sRGB codes of the output\n`,
  );
  console.log('case                      random mean  p99    max   |  grey ramp max  |  p-white..white max');
  for (const [name, S] of cases) {
    const lut = buildLut(S);
    const errs = [];
    for (let i = 0; i < SAMPLES; i++) {
      const col = [rnd(), rnd(), rnd()];
      const a = code(exact(S, col)),
        b = code(viaLut(S, lut, SIZE, col));
      errs.push(Math.max(...a.map((v, k) => Math.abs(v - b[k]))));
    }
    let grey = 0,
      near = 0;
    for (let i = 0; i <= 1023; i++) {
      const v = i / 1023,
        a = code(exact(S, [v, v, v])),
        b = code(viaLut(S, lut, SIZE, [v, v, v]));
      const e = Math.max(...a.map((x, k) => Math.abs(x - b[k])));
      grey = Math.max(grey, e);
      if (v > 0.9) near = Math.max(near, e);
    }
    console.log(
      `${name.padEnd(25)} ${(errs.reduce((x, y) => x + y, 0) / errs.length).toFixed(3).padStart(8)} ${pcts(errs, 0.99).toFixed(2).padStart(6)} ${Math.max(
        ...errs,
      )
        .toFixed(2)
        .padStart(6)}   |  ${grey.toFixed(2).padStart(10)}     |  ${near.toFixed(2).padStart(8)}`,
    );
  }
}
