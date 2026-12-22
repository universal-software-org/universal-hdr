// f32 property checks for tone_ratio (complements Lean real-number proof) and RCAS sharpener, pinned to shaders.wgsl.
import { readFileSync } from 'node:fs';
import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { RANGES } from '../src/shared/settings';

const wgsl = readFileSync(new URL('../shared/shaders.wgsl', import.meta.url), 'utf8');
const body = (name: string): string => {
  const start = wgsl.indexOf(`fn ${name}(`);
  return wgsl
    .slice(start, wgsl.indexOf('\n}', start))
    .replace(/\/\/.*$/gm, '')
    .replace(/\s+/g, ' ');
};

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
const within = (min: number, max: number) =>
  fc.oneof(
    fc.constantFrom(min, max),
    fc.integer({ min: 0, max: 1000 }).map((i) => min + ((max - min) * i) / 1000),
  );
const slider = (key: keyof typeof RANGES) => within(RANGES[key].min, RANGES[key].max).map(f);

describe('shader f32 arithmetic', () => {
  it('pins tone_ratio, rcas, sharpen, and scene-analysis thresholds to shaders.wgsl', () => {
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
    expect(body('sharpen')).toContain('let amount = exp2(-(1.0 - sharp) * 2.0) * min(1.0, sharp * 20.0);');
    expect(wgsl).toContain('if (ymin >= 0.93 && ymax - ymin <= 0.02 && spread <= 0.3) {');
  });

  const CODES = Array.from({ length: 256 }, (_, i) => pow(div(i, 255), f(2.2)));

  it('tone_ratio in f32 is finite, monotonic across all 256 gray codes, and bounded by headroom', () => {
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
          const headroom = Math.max(div(p.peak, Math.max(p.paperWhite, 80)), 1);
          const easing = sub(1, mul(mul(0.5, p.adaptive), smoothstep(f(0.15), 0.5, p.share)));
          const a1 = Math.min(f(2.3), sub(headroom, 1));
          let last = 0;
          for (const y of CODES) {
            const ys = pow(Math.max(y, 0), p.gamma);
            const yc = Math.max(ys, f(1e-6));
            const gain = add(mul(a1, pow(yc, f(2.8))), mul(sub(sub(headroom, 1), a1), pow(yc, 12)));
            const out = mul(div(mul(ys, add(1, mul(mul(p.strength, easing), gain))), Math.max(y, f(1e-5))), y);
            if (!(out >= last && out <= top)) expect({ y, out, last, top }).toBeUndefined();
            last = out;
          }
          expect(last).toBeGreaterThanOrEqual(1 - 1e-6);
        },
      ),
      { numRuns: 150 },
    );
  });

  it('rcas in f32 never leaves 0..1 or produces NaN near 0/1 divisors', () => {
    type Rgb = [number, number, number];
    const luma = (c: Rgb) => add(mul(c[2], 0.5), add(mul(c[0], 0.5), c[1]));
    const ch = fc.oneof(
      fc.constantFrom(0, 1, f(1 / 255), f(254 / 255), f(1e-7), f(1 - 6e-8)),
      fc.integer({ min: 0, max: 255 }).map((i) => div(i, 255)),
    );
    const rgb = fc.tuple(ch, ch, ch);
    const pixels = fc.tuple(rgb, rgb, rgb, rgb, rgb);

    fc.assert(
      fc.property(pixels, within(0, 1), within(0, 1), ([b, d, e, fr, h], sharp, backOff) => {
        const lumas = [b, d, fr, h].map(luma);
        const eL = luma(e);
        const mxL = Math.max(eL, ...lumas);
        const mnL = Math.min(eL, ...lumas);
        let nz = sub(
          lumas.reduce((s, l) => add(s, mul(0.25, l)), 0),
          eL,
        );
        nz = add(mul(-0.5, clamp(div(Math.abs(nz), Math.max(sub(mxL, mnL), f(1e-5))), 0, 1)), 1);
        const lobes = [0, 1, 2].map((i) => {
          const mn4 = Math.min(b[i]!, d[i]!, fr[i]!, h[i]!);
          const mx4 = Math.max(b[i]!, d[i]!, fr[i]!, h[i]!);
          return Math.max(
            -div(Math.min(mn4, e[i]!), mul(4, Math.max(mx4, f(1e-5)))),
            div(sub(1, Math.max(mx4, e[i]!)), Math.min(sub(mul(4, mn4), 4), f(-1e-5))),
          );
        });
        const amount = mul(mul(pow(2, mul(-sub(1, f(sharp)), 2)), Math.min(1, mul(f(sharp), 20))), f(backOff));
        const lobe = mul(mul(Math.max(-0.1875, Math.min(Math.max(...lobes), 0)), amount), nz);
        const rcp = div(1, add(mul(4, lobe), 1));
        for (const i of [0, 1, 2]) {
          const out = mul(add(mul(lobe, add(add(add(b[i]!, d[i]!), fr[i]!), h[i]!)), e[i]!), rcp);
          expect(out).toBeGreaterThanOrEqual(-1e-6);
          expect(out).toBeLessThanOrEqual(1 + 1e-6);
        }
      }),
      { numRuns: 1000 },
    );
  });
});
