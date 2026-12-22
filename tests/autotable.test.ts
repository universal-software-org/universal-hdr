import { describe, expect, it } from 'vitest';
import modelList from '../shared/ai/models.json';
import {
  AUTO_TIERS,
  POWER_GATES,
  costPerSourcePx,
  gainAt,
  integratedGpu,
  pickTier,
  type TierRow,
} from '../src/content/autotable';
import type { PowerState } from '../src/shared/power';

describe('auto table', () => {
  it('rows are ordered by cost, reference real models, and the gates name real rows', () => {
    const ids = new Set([...modelList.models.map((m) => m.id), ...modelList.micro.map((m) => m.id)]);
    for (const r of AUTO_TIERS) {
      if (r.kind !== 'none') expect(ids.has(r.model), r.tier).toBe(true);
      for (let i = 1; i < r.gains.length; i++) expect(r.gains[i]![0]).toBeGreaterThan(r.gains[i - 1]![0]);
      if (r.auto) expect(r.gains.length, r.tier).toBeGreaterThanOrEqual(2);
    }
    for (let i = 1; i < AUTO_TIERS.length; i++)
      expect(costPerSourcePx(AUTO_TIERS[i]!, 1.4)).toBeGreaterThan(costPerSourcePx(AUTO_TIERS[i - 1]!, 1.4));
    const tiers = AUTO_TIERS.map((r) => r.tier);
    for (const g of Object.values(POWER_GATES)) {
      expect(tiers).toContain(g.min);
      expect(tiers).toContain(g.max);
      expect(tiers.indexOf(g.min)).toBeLessThanOrEqual(tiers.indexOf(g.max));
    }
    expect(AUTO_TIERS.find((r) => r.tier === 'max')!.auto).toBe(false);
  });

  it('cost follows the model shape: C1F8 1512, C2F12 4428 (no EASU), MicroSR-12 568 per output pixel', () => {
    const row = (t: string) => AUTO_TIERS.find((r) => r.tier === t)!;
    expect(costPerSourcePx(row('medium'), 1)).toBe(1512);
    expect(costPerSourcePx(row('medium'), 2)).toBe(1512);
    expect(costPerSourcePx(row('lite'), 2)).toBe(568 * 4);
    expect(costPerSourcePx(row('high'), 1)).toBe(4428);
  });

  it('gain interpolates in log(scale) and clamps outside the listed range', () => {
    const lite = AUTO_TIERS.find((r) => r.tier === 'lite')!;
    expect(gainAt(lite, 1.4)).toBeCloseTo(0.69);
    expect(gainAt(lite, 2)).toBeCloseTo(0.45);
    expect(gainAt(lite, 1.1)).toBeCloseTo(0.69);
    expect(gainAt(lite, 6)).toBeCloseTo(0.31);
    const mid = gainAt(lite, Math.sqrt(1.4 * 2));
    expect(mid).toBeCloseTo((0.69 + 0.45) / 2);
  });
});

describe('pickTier', () => {
  const powers: PowerState[] = ['plugged', 'battery', 'unknown'];
  const order = AUTO_TIERS.map((r) => r.tier);
  const at = (power: PowerState, scale: number, mps: number) =>
    pickTier(AUTO_TIERS, { scale, srcPixelsPerSec: mps * 1e6, power }).row.tier;

  it('more work never picks a bigger tier', () => {
    for (const power of powers) {
      for (const scale of [1.4, 1.7, 2, 2.5, 3]) {
        let prev = Infinity;
        for (const mps of [1, 5, 15, 30, 60, 120, 250, 500, 1000]) {
          const i = order.indexOf(at(power, scale, mps));
          expect(i, `${power} ${scale}x ${mps} MP/s`).toBeLessThanOrEqual(prev);
          prev = i;
        }
      }
    }
  });

  it('the gates cap the tier and a tighter power state never picks more', () => {
    for (const scale of [1.4, 2, 3]) {
      for (const mps of [1, 28, 62, 124]) {
        const b = order.indexOf(at('battery', scale, mps));
        const u = order.indexOf(at('unknown', scale, mps));
        const p = order.indexOf(at('plugged', scale, mps));
        expect(b).toBeLessThanOrEqual(order.indexOf('lite'));
        expect(u).toBeLessThanOrEqual(order.indexOf('lite')); // unknown is treated like battery
        expect(p).toBeLessThanOrEqual(order.indexOf('high'));
        expect(u).toBe(b);
        expect(u).toBeLessThanOrEqual(p);
      }
    }
  });

  it('never picks a row that another allowed row beats on gain and cost (Lite at 3x with Medium allowed)', () => {
    expect(at('plugged', 3, 1)).not.toBe('lite');
    expect(at('plugged', 3, 1)).toBe('high');
  });

  it('ignores rows that are not auto or have no gains', () => {
    const t: TierRow[] = [
      ...AUTO_TIERS.slice(0, 2),
      {
        tier: 'medium',
        kind: 'ai',
        model: 'c1f8',
        auto: false,
        gains: [
          [1.4, 5],
          [3, 5],
        ],
      },
      { tier: 'high', kind: 'ai', model: 'c2f12', auto: true, gains: [] },
    ];
    expect(pickTier(t, { scale: 1.4, srcPixelsPerSec: 1e6, power: 'plugged' }).row.tier).toBe('lite');
  });

  it('a new model is just a row: a cheap high-gain tier is picked without code changes', () => {
    const t: TierRow[] = [
      AUTO_TIERS[0]!,
      {
        tier: 'lite',
        kind: 'micro',
        model: 'micro12',
        auto: true,
        gains: [
          [1.4, 3],
          [3, 3],
        ],
      },
    ];
    expect(pickTier(t, { scale: 2, srcPixelsPerSec: 62e6, power: 'battery' }).row.tier).toBe('lite');
  });

  it('fastF16 scales LAMBDA down to match the faster compute/luma paths', () => {
    const base = pickTier(AUTO_TIERS, { scale: 1.4, srcPixelsPerSec: 124e6, power: 'plugged', fastF16: false }).row
      .tier;
    const fast = pickTier(AUTO_TIERS, { scale: 1.4, srcPixelsPerSec: 124e6, power: 'plugged', fastF16: true }).row.tier;
    expect(order.indexOf(fast)).toBeGreaterThanOrEqual(order.indexOf(base));
    expect(fast).toBe('high');
  });

  it('hysteresis keeps the running tier slightly past its limit', () => {
    const run = (mps: number, prev?: 'high', prevScale = 2) =>
      pickTier(AUTO_TIERS, { scale: 2, srcPixelsPerSec: mps * 1e6, power: 'plugged', prev, prevScale }).row.tier;
    expect(run(46)).toBe('medium');
    expect(run(46, 'high')).toBe('high');
    expect(run(55, 'high')).toBe('medium');
    expect(run(46, 'high', 1.42)).toBe('medium'); // the scale changed (resize / fullscreen): starts fresh
    expect(run(46, 'high', 2.05)).toBe('high'); // about the same scale: kept
  });
});

describe('integratedGpu', () => {
  const gpu = (vendor: string, architecture = '') => ({ vendor, architecture, device: '', description: '' });
  it('counts Apple, Intel integrated, Qualcomm and Arm as integrated', () => {
    for (const g of [
      gpu('apple', 'metal-3'),
      gpu('intel', 'gen-12lp'),
      gpu('intel', 'xe-lpg'),
      gpu('intel', 'xe-2lpg'),
      gpu('qualcomm'),
      gpu('arm'),
    ])
      expect(integratedGpu(g), `${g.vendor} ${g.architecture}`).toBe(true);
  });
  it('counts NVIDIA, AMD, Intel Arc discrete and an unknown adapter as discrete', () => {
    for (const g of [
      gpu('nvidia', 'ampere'),
      gpu('amd', 'rdna-3'),
      gpu('intel', 'gen-12hp'),
      gpu('intel', 'xe-hpg'),
      gpu('intel', 'xe-2hpg'),
      gpu(''),
    ])
      expect(integratedGpu(g), `${g.vendor} ${g.architecture}`).toBe(false);
    expect(integratedGpu(null)).toBe(false);
  });
});
