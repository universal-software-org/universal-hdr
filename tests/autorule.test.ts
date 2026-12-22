// Properties of the Auto preset rule over random sizes, frame rates and power states (the examples are in autotable.test.ts).
import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { AI_MIN_SCALE } from '../src/content/aimodels';
import { aiWanted, resolvePreset, type PresetInputs, type Tier } from '../src/content/aimath';
import { AUTO_TIERS } from '../src/content/autotable';
import type { PowerState } from '../src/shared/power';

const rank = (tier: Tier): number => AUTO_TIERS.findIndex((r) => r.tier === tier);

/** Evenly spread values (fc.double spreads over bit patterns instead, so most draws are close to `min`). */
const range = (min: number, max: number) =>
  fc.integer({ min: 0, max: 1000 }).map((i) => min + ((max - min) * i) / 1000);
const tier = fc.constantFrom<Tier>(...AUTO_TIERS.map((r) => r.tier));

/** A video and the box it is shown in: the box is derived from a scale, so both sides of the threshold come up often. */
const inputs: fc.Arbitrary<PresetInputs> = fc
  .record({
    vsr: fc.boolean(),
    srcW: fc.integer({ min: 16, max: 3840 }),
    srcH: fc.integer({ min: 16, max: 2160 }),
    cropU: range(0.5, 1),
    cropV: range(0.5, 1),
    scaleW: fc.oneof(range(0.5, 6), fc.constant(AI_MIN_SCALE)),
    scaleH: fc.oneof(range(0.5, 6), fc.constant(AI_MIN_SCALE)),
    fps: fc.oneof(fc.constant(0), range(10, 120)),
    power: fc.constantFrom<PowerState>('battery', 'plugged', 'unknown'),
    integratedGpu: fc.boolean(),
    fastF16: fc.boolean(),
  })
  .map(({ scaleW, scaleH, ...i }) => ({
    ...i,
    dstW: Math.round(i.srcW * i.cropU * scaleW),
    dstH: Math.round(i.srcH * i.cropV * scaleH),
  }));

const auto = (i: PresetInputs) => resolvePreset('auto', i);

describe('Auto preset rule, for any input', () => {
  it('never picks Max, whatever ran before', () => {
    fc.assert(
      fc.property(inputs, tier, range(0.5, 6), (i, prev, prevScale) => {
        expect(auto({ ...i, prev, prevScale }).tier).not.toBe('max');
      }),
      { numRuns: 1000 },
    );
  });

  it('never picks a heavier tier on battery or unknown power than plugged in', () => {
    fc.assert(
      fc.property(inputs, fc.constantFrom<PowerState>('battery', 'unknown'), (i, power) => {
        expect(rank(auto({ ...i, power }).tier)).toBeLessThanOrEqual(rank(auto({ ...i, power: 'plugged' }).tier));
      }),
      { numRuns: 1000 },
    );
  });

  it('runs an upscaler only when the overlay will run it too (upscaling on, scaled up enough)', () => {
    // Exactly 1.3x of a cropped source, where dividing and multiplying round differently.
    const boundary: PresetInputs = {
      vsr: true,
      srcW: 2600,
      srcH: 16,
      cropU: 0.7,
      cropV: 0.5,
      fps: 10,
      power: 'battery',
      dstW: 2366,
      dstH: 11,
    };
    fc.assert(
      fc.property(inputs, (i) => {
        const { upscaler } = auto(i);
        if (upscaler !== 'easu') {
          expect(aiWanted(upscaler, i.vsr, i.dstW, i.dstH, i.srcW, i.srcH, i.cropU, i.cropV)).toBe(true);
        }
      }),
      { numRuns: 2000, examples: [[boundary]] },
    );
  });

  it('settles by the second frame when nothing changes, whatever ran before', () => {
    fc.assert(
      fc.property(inputs, tier, range(0.5, 6), (i, prev, prevScale) => {
        const scale = Math.min(i.dstW / (i.srcW * i.cropU!), i.dstH / (i.srcH * i.cropV!));
        const first = auto({ ...i, prev, prevScale }).tier;
        const second = auto({ ...i, prev: first, prevScale: scale }).tier;
        expect(auto({ ...i, prev: second, prevScale: scale }).tier).toBe(second);
      }),
      { numRuns: 2000 },
    );
  });
});
