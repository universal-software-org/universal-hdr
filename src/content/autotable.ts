// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// What Auto knows about each upscaler tier, in one table, and the rule that picks one (quality per watt). Pure, so it is unit-testable.
// Adding a model: see "Adding a model" in shared/ai/README.md; the gains come from tiny-video-sr's run_open_bench.sh.
import modelList from '../../shared/ai/models.json';
import type { PowerState } from '../shared/power';
import type { GpuInfo } from '../shared/types';

export type Tier = 'low' | 'lite' | 'medium' | 'high' | 'max';

export interface TierRow {
  tier: Tier;
  /** 'none' = plain EASU, 'micro' = one-pass MicroSR (shared/ai/models.json "micro"), 'ai' = a doubling network. */
  kind: 'none' | 'micro' | 'ai';
  /** Model id in shared/ai/models.json (empty for 'none'); its shape gives the cost. */
  model: string;
  /** Whether Auto may pick it (Max is a manual choice). */
  auto: boolean;
  /** Mean PSNR gain in dB over EASU on compressed video, at these scale factors (ascending). Interpolated in log(scale), clamped outside. */
  gains: ReadonlyArray<readonly [number, number]>;
}

/**
 * Cheapest to dearest. Gains: tiny-video-sr run_open_bench.sh (19 openly licensed held-out clips plus text pages, mean over content types, compressed),
 * see shared/ai/TRAINING_DATA.md for the clips.
 */
export const AUTO_TIERS: readonly TierRow[] = [
  {
    tier: 'low',
    kind: 'none',
    model: '',
    auto: true,
    gains: [
      [1.4, 0],
      [3, 0],
    ],
  },
  {
    tier: 'lite',
    kind: 'micro',
    model: 'micro12',
    auto: true,
    gains: [
      [1.4, 0.69],
      [2, 0.45],
      [3, 0.31],
    ],
  },
  {
    tier: 'medium',
    kind: 'ai',
    model: 'c1f8',
    auto: true,
    gains: [
      [1.4, 0.91],
      [2, 0.59],
      [3, 0.41],
    ],
  },
  {
    tier: 'high',
    kind: 'ai',
    model: 'c2f12',
    auto: true,
    gains: [
      [1.4, 1.15],
      [2, 0.74],
      [3, 0.53],
    ],
  },
  {
    tier: 'max',
    kind: 'ai',
    model: 'c4f16',
    auto: false,
    gains: [
      [1.4, 1.29],
      [2, 0.79],
      [3, 0.63],
    ],
  },
];

/**
 * The lowest and highest tier Auto may pick per power state. An unknown state (no Battery API, no companion app, no manual choice) is treated
 * like battery: a laptop that cannot be told apart from a desktop should not run the heavy networks, and a desktop user can pick Plugged in.
 */
export const POWER_GATES: Readonly<Record<PowerState, { min: Tier; max: Tier }>> = {
  battery: { min: 'low', max: 'lite' },
  plugged: { min: 'low', max: 'high' },
  unknown: { min: 'low', max: 'lite' },
};

/**
 * Whether the WebGPU adapter is an integrated GPU (Apple silicon, Intel graphics other than Arc's HPG parts, Qualcomm, Arm). Auto treats one as on battery even
 * when plugged in: such a GPU shares the laptop's heat budget, and a fanless MacBook gets as hot on AC as on battery. AMD APUs report the same architectures as
 * AMD's discrete cards, so AMD counts as discrete; an empty adapter info (Firefox, older Chrome) does too.
 */
export function integratedGpu(info: GpuInfo | null): boolean {
  if (!info) return false;
  const vendor = info.vendor.toLowerCase();
  if (vendor === 'apple' || vendor === 'qualcomm' || vendor === 'arm') return true;
  return vendor === 'intel' && !/hp/.test(info.architecture.toLowerCase()); // Arc discrete: gen-12hp, xe-hpg, xe-2hpg
}

/**
 * The least dB gained per extra GMAC/s (over the next tier down) that is worth taking. Measured power on the fragment path is about 28 GMAC/s
 * per W on an RTX 3090 and about 90 on an Arc (docs/power.md), so 0.0012 is about 0.03 dB per W extra, and the battery value asks five times that.
 */
export const LAMBDA: Readonly<Record<PowerState, number>> = { plugged: 0.0012, unknown: 0.006, battery: 0.006 };

/**
 * Multiplier on LAMBDA when the device runs the `shader-f16` compute / luma paths (~2.5-3x more GMAC/s per W on Intel Arc B390, docs/power.md),
 * preserving the same dB-per-watt threshold.
 */
export const FAST_F16_FACTOR = 0.4;

/** Hysteresis: the tier that ran last time is kept until its step is this much less efficient than LAMBDA. */
export const KEEP_FACTOR = 1.15;

/** Hysteresis only applies while the scale changed by less than this factor: a resize or fullscreen starts fresh, only fps jitter keeps the running tier. */
export const SAME_SCALE = 1.05;

/** Plain EASU (Low tier) multiply-adds per output pixel. A rough figure; AI doublers no longer run EASU (they use `fs_final_ai` directly). */
export const EASU_MACS_PER_OUTPUT_PX = 300;

/** Multiply-adds per source pixel for the row at upscale factor s (the networks run on the source grid; MicroSR and EASU on the output grid). */
export function costPerSourcePx(row: TierRow, s: number): number {
  const s2 = s * s;
  if (row.kind === 'none') return EASU_MACS_PER_OUTPUT_PX * s2;
  if (row.kind === 'micro') {
    const hid = modelList.micro.find((m) => m.id === row.model)?.hid;
    if (!hid) throw new Error(`autotable: unknown MicroSR model ${row.model}`);
    // 18 inputs -> hid -> hid -> 16 kernel corrections, per output pixel
    return (18 * hid + hid * hid + 16 * hid + 16) * s2;
  }
  const m = modelList.models.find((x) => x.id === row.model);
  if (!m) throw new Error(`autotable: unknown model ${row.model}`);
  // L0 9C, (mid + 1) hidden 9C^2, last 36C, per source pixel (fused final pass replaces EASU)
  return 9 * m.ch + (m.mid + 1) * 9 * m.ch * m.ch + 36 * m.ch;
}

/** dB gain over EASU at upscale factor s. */
export function gainAt(row: TierRow, s: number): number {
  const g = row.gains;
  if (g.length === 0) return 0;
  const first = g[0]!;
  const last = g[g.length - 1]!;
  if (s <= first[0]) return first[1];
  if (s >= last[0]) return last[1];
  for (let i = 1; i < g.length; i++) {
    const [s1, g1] = g[i]!;
    if (s <= s1) {
      const [s0, g0] = g[i - 1]!;
      return g0 + ((Math.log(s) - Math.log(s0)) / (Math.log(s1) - Math.log(s0))) * (g1 - g0);
    }
  }
  return last[1];
}

export interface PickInput {
  /** Upscale factor, display size over the visible source size. */
  scale: number;
  /** Source pixels per second (width x height x fps). */
  srcPixelsPerSec: number;
  power: PowerState;
  /** The device runs the fast `shader-f16` compute / luma paths (~2.5-3x more GMAC/s per W). */
  fastF16?: boolean;
  /** Optional ceiling override (e.g. plugged-in `shader-f16` integrated GPUs use the battery LAMBDA but allow up to `high`). */
  maxTier?: Tier;
  /** The tier chosen last time (hysteresis) and the scale it was chosen at: it is only kept while the scale is about the same (see SAME_SCALE). */
  prev?: Tier;
  prevScale?: number;
}

export interface Pick {
  row: TierRow;
  /** Extra GPU work over plain EASU, GMAC/s. */
  extraGmacs: number;
  /** dB over EASU. */
  gain: number;
}

/**
 * The tier with the best quality per watt: start at the cheapest allowed row and step up while each step gains at least LAMBDA dB per extra GMAC/s over the pick so far.
 * Rows that another allowed row beats on both gain and cost are skipped. Always returns a row (the first allowed one at least).
 */
export function pickTier(table: readonly TierRow[], inp: PickInput, gates = POWER_GATES, lambda = LAMBDA): Pick {
  const gate = gates[inp.power];
  const lo = table.findIndex((r) => r.tier === gate.min);
  const hi = table.findIndex((r) => r.tier === (inp.maxTier ?? gate.max));
  const s = inp.scale;
  const cand = table.slice(Math.max(lo, 0), hi < 0 ? table.length : hi + 1).filter((r) => r.auto && r.gains.length > 0);
  const cost = (r: TierRow): number => costPerSourcePx(r, s);
  const gain = (r: TierRow): number => gainAt(r, s);
  const live = cand.filter(
    (r) =>
      !cand.some(
        (o) => o !== r && gain(o) >= gain(r) && cost(o) <= cost(r) && (gain(o) > gain(r) || cost(o) < cost(r)),
      ),
  );
  const keep =
    inp.prev !== undefined &&
    inp.prevScale !== undefined &&
    Math.max(s, inp.prevScale) / Math.min(s, inp.prevScale) < SAME_SCALE
      ? inp.prev
      : undefined;
  const effLambda = lambda[inp.power] * (inp.fastF16 ? FAST_F16_FACTOR : 1);
  let cur = live[0] ?? table[0]!;
  for (const r of live.slice(1)) {
    const dg = gain(r) - gain(cur);
    const dc = ((cost(r) - cost(cur)) * inp.srcPixelsPerSec) / 1e9;
    const need = effLambda / (keep === r.tier ? KEEP_FACTOR : 1);
    if (dg > 0 && dg >= need * dc) cur = r;
    else break;
  }
  const base = table[0]!;
  return { row: cur, extraGmacs: ((cost(cur) - cost(base)) * inp.srcPixelsPerSec) / 1e9, gain: gain(cur) - gain(base) };
}
