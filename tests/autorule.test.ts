// Properties and table integrity for the Auto preset rule.
import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import modelList from '../shared/ai/models.json';
import { AI_MIN_SCALE } from '../src/content/aimodels';
import { aiWanted, resolvePreset, type PresetInputs, type Tier } from '../src/content/aimath';
import { AUTO_TIERS, POWER_GATES, costPerSourcePx, gainAt, integratedGpu, pickTier } from '../src/content/autotable';
import type { PowerState } from '../src/shared/power';

const rank = (tier: Tier): number => AUTO_TIERS.findIndex((r) => r.tier === tier);
const range = (min: number, max: number) =>
  fc.integer({ min: 0, max: 1000 }).map((i) => min + ((max - min) * i) / 1000);
const tierArb = fc.constantFrom<Tier>(...AUTO_TIERS.map((r) => r.tier));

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

describe('AUTO_TIERS table & helpers', () => {
  it('rows are cost-ordered, reference real models, and gates are valid', () => {
    const ids = new Set([...modelList.models.map((m) => m.id), ...modelList.micro.map((m) => m.id)]);
    for (const r of AUTO_TIERS) {
      if (r.kind !== 'none') expect(ids.has(r.model), r.tier).toBe(true);
      for (let i = 1; i < r.gains.length; i++) expect(r.gains[i]![0]).toBeGreaterThan(r.gains[i - 1]![0]);
    }
    for (let i = 1; i < AUTO_TIERS.length; i++)
      expect(costPerSourcePx(AUTO_TIERS[i]!, 1.4)).toBeGreaterThan(costPerSourcePx(AUTO_TIERS[i - 1]!, 1.4));
    const tiers = AUTO_TIERS.map((r) => r.tier);
    for (const g of Object.values(POWER_GATES)) {
      expect(tiers.indexOf(g.min)).toBeGreaterThanOrEqual(0);
      expect(tiers.indexOf(g.min)).toBeLessThanOrEqual(tiers.indexOf(g.max));
    }
    const lite = AUTO_TIERS.find((r) => r.tier === 'lite')!;
    expect(gainAt(lite, Math.sqrt(1.4 * 2))).toBeCloseTo((0.69 + 0.45) / 2);
  });

  it('classifies integrated vs discrete GPUs', () => {
    const g = (vendor: string, architecture = '') => ({ vendor, architecture, device: '', description: '' });
    for (const x of [g('apple', 'metal-3'), g('intel', 'xe-lpg'), g('qualcomm'), g('arm')])
      expect(integratedGpu(x)).toBe(true);
    for (const x of [g('nvidia', 'ampere'), g('amd', 'rdna-3'), g('intel', 'xe-hpg'), g(''), null])
      expect(integratedGpu(x)).toBe(false);
  });
});

describe('Auto preset rule, for any input', () => {
  it('never picks Max, is monotonic in pixel rate & fastF16, and caps battery/unknown/iGPU', () => {
    fc.assert(
      fc.property(inputs, tierArb, range(0.5, 6), (i, prev, prevScale) => {
        expect(auto({ ...i, prev, prevScale }).tier).not.toBe('max');
        const bat = auto({ ...i, power: 'battery' }).tier;
        const unk = auto({ ...i, power: 'unknown' }).tier;
        const plug = auto({ ...i, power: 'plugged' }).tier;
        expect(unk).toBe(bat);
        expect(rank(bat)).toBeLessThanOrEqual(rank('lite'));
        expect(rank(bat)).toBeLessThanOrEqual(rank(plug));
        // More pixel work never picks a heavier tier; fastF16 never picks a lighter tier
        const scale = Math.max(1.4, Math.min(3, i.dstW / Math.max(1, i.srcW)));
        const lo = pickTier(AUTO_TIERS, { scale, srcPixelsPerSec: 30e6, power: i.power, fastF16: false }).row.tier;
        const hi = pickTier(AUTO_TIERS, { scale, srcPixelsPerSec: 120e6, power: i.power, fastF16: false }).row.tier;
        const f16 = pickTier(AUTO_TIERS, { scale, srcPixelsPerSec: 120e6, power: i.power, fastF16: true }).row.tier;
        expect(rank(hi)).toBeLessThanOrEqual(rank(lo));
        expect(rank(f16)).toBeGreaterThanOrEqual(rank(hi));
      }),
      { numRuns: 250 },
    );
  });

  it('runs an upscaler only when aiWanted agrees, and settles by frame 2', () => {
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
      fc.property(inputs, tierArb, range(0.5, 6), (i, prev, prevScale) => {
        const { upscaler } = auto(i);
        if (upscaler !== 'easu') {
          expect(aiWanted(upscaler, i.vsr, i.dstW, i.dstH, i.srcW, i.srcH, i.cropU, i.cropV)).toBe(true);
        }
        const scale = Math.min(i.dstW / (i.srcW * i.cropU!), i.dstH / (i.srcH * i.cropV!));
        const first = auto({ ...i, prev, prevScale }).tier;
        const second = auto({ ...i, prev: first, prevScale: scale }).tier;
        expect(auto({ ...i, prev: second, prevScale: scale }).tier).toBe(second);
      }),
      { numRuns: 1000, examples: [[boundary, 'low', 1]] },
    );
    const run = (mps: number, prev?: 'high') =>
      pickTier(AUTO_TIERS, { scale: 2, srcPixelsPerSec: mps * 1e6, power: 'plugged', prev, prevScale: 2 }).row.tier;
    expect(run(46)).toBe('medium');
    expect(run(46, 'high')).toBe('high');
  });
});
