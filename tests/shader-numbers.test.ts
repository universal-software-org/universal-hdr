// The arithmetic of two shader functions redone in 32-bit floats, every operation rounded as f32: the highlight curve over all 8-bit
// codes and the RCAS sharpener over any 5-pixel neighbourhood. It is a transcription, pinned to the WGSL below, not the GPU itself: a
// real GPU's pow() is less exact than this.
import { readFileSync } from 'node:fs';
import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { RANGES } from '../src/shared/settings';

const wgsl = readFileSync(new URL('../shared/shaders.wgsl', import.meta.url), 'utf8');

const f = Math.fround;
const add = (a: number, b: number) => f(a + b);
const sub = (a: number, b: number) => f(a - b);
const mul = (a: number, b: number) => f(a * b);
const div = (a: number, b: number) => f(a / b);
const pow = (a: number, b: number) => f(Math.pow(a, b));
const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);
const smoothstep = (lo: number, hi: number, x: number) => {
  const t = clamp(div(sub(x, lo), sub(hi, lo)), 0, 1);
  return mul(mul(t, t), sub(3, mul(2, t)));
};

/** A slider's value, evenly spread over its range, ends included often. */
const within = (min: number, max: number) =>
  fc.oneof(
    fc.constantFrom(min, max),
    fc.integer({ min: 0, max: 1000 }).map((i) => min + ((max - min) * i) / 1000),
  );
const slider = (key: keyof typeof RANGES) => within(RANGES[key].min, RANGES[key].max).map(f);

/** The body of the WGSL function `name`, comments and layout removed. */
const body = (name: string): string => {
  const start = wgsl.indexOf(`fn ${name}(`);
  return wgsl
    .slice(start, wgsl.indexOf('\n}', start))
    .replace(/\/\/.*$/gm, '')
    .replace(/\s+/g, ' ');
};

describe('tone_ratio in f32', () => {
  it('is what the shader computes', () => {
    for (const line of [
      'let ys = pow(max(y, 0.0), P.grade.y);',
      'let maxHeadroom = max(P.tone.y / max(P.tone.x, 80.0), 1.0);',
      'let ad = P.adapt.x * stats[1].x;',
      'let easing = 1.0 - 0.5 * ad * smoothstep(0.15, 0.5, stats[1].y);',
      'let a1 = min(2.3, maxHeadroom - 1.0);',
      'let yc = max(ys, 1e-6);',
      'yo = ys * (1.0 + strength * easing * (a1 * pow(yc, 2.8000000000235) + (maxHeadroom - 1.0 - a1) * pow(yc, 12.0000000000403)));',
      'return yo / max(y, 1e-5);',
    ])
      expect(body('tone_ratio')).toContain(line);
  });

  interface Tone {
    paperWhite: number;
    peak: number;
    strength: number;
    gamma: number;
    adaptive: number;
    /** Share of flat near-white cells (stats[1].y). */
    share: number;
  }

  function toneRatio(y: number, p: Tone): number {
    const ys = pow(Math.max(y, 0), p.gamma);
    const headroom = Math.max(div(p.peak, Math.max(p.paperWhite, 80)), 1);
    const easing = sub(1, mul(mul(0.5, p.adaptive), smoothstep(f(0.15), 0.5, p.share)));
    const a1 = Math.min(f(2.3), sub(headroom, 1));
    const yc = Math.max(ys, f(1e-6));
    const gain = add(mul(a1, pow(yc, f(2.8))), mul(sub(sub(headroom, 1), a1), pow(yc, 12)));
    return div(mul(ys, add(1, mul(mul(p.strength, easing), gain))), Math.max(y, f(1e-5)));
  }

  /** Linear luma of every 8-bit gray, as srgb_to_linear decodes it. */
  const CODES = Array.from({ length: 256 }, (_, i) => pow(div(i, 255), f(2.2)));

  it('gives every gray a finite brightness that never drops with the code and stays within the headroom', () => {
    fc.assert(
      fc.property(
        fc.record({
          paperWhite: slider('paperWhite'),
          peak: slider('peakNits'),
          strength: slider('hdrStrength'),
          gamma: slider('shadowGamma'),
          adaptive: slider('adaptive'),
          share: within(0, 1).map(f),
        }),
        (p) => {
          const top = Math.max(p.peak / p.paperWhite, 1) * (1 + 1e-6);
          let last = 0;
          for (const y of CODES) {
            const out = mul(toneRatio(y, p), y); // what grade_and_tonemap's gain does to a gray
            // expect() only on a failure: called for every code of every run, it would take most of the test's time.
            if (!(out >= last && out <= top)) expect({ y, out, last, top }).toBeUndefined(); // NaN fails both
            last = out;
          }
          expect(last).toBeGreaterThanOrEqual(1 - 1e-6); // white is never dimmed
        },
      ),
      { numRuns: 500 },
    );
  });
});

describe('rcas in f32', () => {
  it('is what the shader computes', () => {
    for (const line of [
      'var nz = 0.25 * bL + 0.25 * dL + 0.25 * fL + 0.25 * hL - eL;',
      'nz = clamp(abs(nz) / max(mxL - mnL, 1e-5), 0.0, 1.0);',
      'nz = -0.5 * nz + 1.0;',
      'let hitMin = min(mn4, e) / (4.0 * max(mx4, vec3<f32>(1e-5)));',
      'let hitMax = (vec3<f32>(1.0) - max(mx4, e)) / min(4.0 * mn4 - vec3<f32>(4.0), vec3<f32>(-1e-5));',
      'let lobeV = max(-hitMin, hitMax);',
      'var lobe = max(-0.1875, min(max(max(lobeV.r, lobeV.g), lobeV.b), 0.0)) * amount;',
      'lobe = lobe * nz;',
      'let rcpL = 1.0 / (4.0 * lobe + 1.0);',
      'return (lobe * (b + d + f + h) + e) * rcpL;',
    ])
      expect(body('rcas')).toContain(line);
    expect(body('fs_final')).toContain('let amount = exp2(-(1.0 - sharp) * 2.0) * min(1.0, sharp * 20.0);');
  });

  type Rgb = [number, number, number];
  const CHANNELS = [0, 1, 2] as const;
  const luma = (c: Rgb) => add(mul(c[2], 0.5), add(mul(c[0], 0.5), c[1]));

  function rcas(b: Rgb, d: Rgb, e: Rgb, fr: Rgb, h: Rgb, amount: number): number[] {
    const lumas = [b, d, fr, h].map(luma);
    const eL = luma(e);
    const mxL = Math.max(eL, ...lumas);
    const mnL = Math.min(eL, ...lumas);
    let nz = sub(
      lumas.reduce((sum, l) => add(sum, mul(0.25, l)), 0),
      eL,
    );
    nz = clamp(div(Math.abs(nz), Math.max(sub(mxL, mnL), f(1e-5))), 0, 1);
    nz = add(mul(-0.5, nz), 1);
    const lobes = CHANNELS.map((i) => {
      const mn4 = Math.min(b[i], d[i], fr[i], h[i]);
      const mx4 = Math.max(b[i], d[i], fr[i], h[i]);
      const hitMin = div(Math.min(mn4, e[i]), mul(4, Math.max(mx4, f(1e-5))));
      const hitMax = div(sub(1, Math.max(mx4, e[i])), Math.min(sub(mul(4, mn4), 4), f(-1e-5)));
      return Math.max(-hitMin, hitMax);
    });
    const lobe = mul(mul(Math.max(-0.1875, Math.min(Math.max(...lobes), 0)), amount), nz);
    const rcp = div(1, add(mul(4, lobe), 1));
    return CHANNELS.map((i) => mul(add(mul(lobe, add(add(add(b[i], d[i]), fr[i]), h[i])), e[i]), rcp));
  }

  // Black, white and their neighbours often: that is where the limiters divide by next to nothing.
  const channel = fc.oneof(
    fc.constantFrom(0, 1, f(1 / 255), f(254 / 255), f(1e-7), f(1 - 6e-8)),
    fc.integer({ min: 0, max: 255 }).map((i) => div(i, 255)),
  );
  const rgb = fc.tuple(channel, channel, channel);
  // b, d, e, f, h: unrelated pixels, or only two colours among them (flat areas and edges).
  const pixels = fc.oneof(
    fc.tuple(rgb, rgb, rgb, rgb, rgb),
    fc
      .tuple(rgb, rgb, fc.tuple(fc.boolean(), fc.boolean(), fc.boolean(), fc.boolean(), fc.boolean()))
      .map(([one, two, picks]) => picks.map((p) => (p ? one : two)) as [Rgb, Rgb, Rgb, Rgb, Rgb]),
  );

  it('never leaves 0..1 or produces NaN, at any sharpness', () => {
    fc.assert(
      fc.property(pixels, within(0, 1), within(0, 1), ([b, d, e, fr, h], sharp, backOff) => {
        const amount = mul(pow(2, mul(-sub(1, f(sharp)), 2)), Math.min(1, mul(f(sharp), 20)));
        for (const out of rcas(b, d, e, fr, h, mul(amount, f(backOff)))) {
          expect(out).toBeGreaterThanOrEqual(-1e-6);
          expect(out).toBeLessThanOrEqual(1 + 1e-6);
        }
      }),
      { numRuns: 20_000 },
    );
  });
});
