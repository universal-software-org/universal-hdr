// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Which upscaler a preset resolves to (the Auto rule and the tier table are in autotable.ts): pure, so unit-testable.
import type { Preset } from '../shared/types';
import type { PowerState } from '../shared/power';
import { AUTO_TIERS, pickTier, type Tier } from './autotable';
import { AI_MIN_SCALE, DEFAULT_AI_MODEL, MICRO_MODEL, PRESET_MODELS } from './aimodels';

export type { Tier };

// Tiers: Low = plain EASU (no AI), Lite = TVSR-Lite (MicroSR-1Pass) in the upscale pass, Medium = TVSR-Medium (R-C1F8, 4 passes), High = TVSR-High (R-C2F12, 5 passes),
// Max = TVSR-Max (R-C4F16, 7 passes).
// Auto never picks Max. Which one it picks is decided by the table and the rule in autotable.ts (quality per watt, gated by power state).

export interface PresetInputs {
  vsr: boolean;
  dstW: number;
  dstH: number;
  srcW: number;
  srcH: number;
  /** Visible part of the source, 0..1 (crop). */
  cropU?: number;
  cropV?: number;
  /** Frame rate used for the pixel rate; 30 when unknown (paused). */
  fps: number;
  power: PowerState;
  /** The page runs on an integrated GPU (`integratedGpu` in autotable.ts): Auto then uses the stricter battery LAMBDA even when plugged in. */
  integratedGpu?: boolean;
  /** The device supports `shader-f16` (compute SIMD32 / fast Lite luma paths), ~2.5-3x more GMAC/s per W. */
  fastF16?: boolean;
  /** The tier Auto picked last time (hysteresis). */
  prev?: Tier;
  /** The upscale factor `prev` was chosen at; Auto only keeps `prev` while the scale is about the same. */
  prevScale?: number;
}

export interface Resolved {
  /** 'micro' = the one-pass MicroSR upscaler (Lite) instead of EASU; 'ai' = a doubling network followed by the resample. */
  upscaler: 'easu' | 'micro' | 'ai';
  tier: Tier;
  /** Model id when upscaler is 'ai'. */
  model: string;
  /** Why Auto picked this (empty for fixed presets), shown in the status. */
  reason: string;
}

const LOW = (reason: string): Resolved => ({ upscaler: 'easu', tier: 'low', model: DEFAULT_AI_MODEL, reason });
const MICRO = (reason: string): Resolved => ({ upscaler: 'micro', tier: 'lite', model: MICRO_MODEL.id, reason });
const AI = (tier: 'medium' | 'high' | 'max', reason: string): Resolved => ({
  upscaler: 'ai',
  tier,
  model: PRESET_MODELS[tier],
  reason,
});

/** Source pixels per second in MP/s (fps 0 = unknown, counts as 30). */
export const pixelRate = (srcW: number, srcH: number, fps: number): number =>
  (srcW * srcH * (fps > 0 ? fps : 30)) / 1e6;

/**
 * Whether a visible source of vw x vh pixels is shown more than AI_MIN_SCALE times its size in both directions. The preset rule and
 * `aiWanted` both ask here: multiplying and dividing round differently right at the threshold.
 */
const scaledUpEnough = (dstW: number, dstH: number, vw: number, vh: number): boolean =>
  dstW > AI_MIN_SCALE * vw && dstH > AI_MIN_SCALE * vh;

/**
 * What the preset setting means right now. Fixed presets are fixed ('lite' / 'medium' / 'high' / 'max' still only run when the picture is scaled up by more than
 * AI_MIN_SCALE, see `aiWanted`; 'low' is plain EASU). 'auto' is plain EASU unless upscaling clearly, then `pickTier` (autotable.ts) chooses the tier with the best
 * dB per watt that the power state allows (never Max); an integrated GPU gets the battery limits even when plugged in.
 */
export function resolvePreset(preset: Preset | string, i: PresetInputs): Resolved {
  if (preset === 'lite') return MICRO('');
  if (preset === 'medium' || preset === 'high' || preset === 'max') return AI(preset, '');
  if (preset !== 'auto') return LOW('');
  const vw = i.srcW * (i.cropU ?? 1);
  const vh = i.srcH * (i.cropV ?? 1);
  if (!(vw > 0 && vh > 0)) return LOW('no video size yet');
  if (!i.vsr) return LOW('upscaling is off');
  if (!scaledUpEnough(i.dstW, i.dstH, vw, vh)) return LOW('not upscaled enough');
  const scale = Math.min(i.dstW / vw, i.dstH / vh);
  const mps = pixelRate(i.srcW, i.srcH, i.fps);
  const igpu = i.power === 'plugged' && i.integratedGpu === true;
  const { row } = pickTier(AUTO_TIERS, {
    scale,
    srcPixelsPerSec: mps * 1e6,
    power: igpu ? 'battery' : i.power,
    fastF16: i.fastF16,
    // On `shader-f16` integrated GPUs (e.g. Intel Arc B390, Apple Silicon), plugged-in Medium/High sit at 0.6-2.3 W, so lift the Lite cap
    // while keeping the stricter battery LAMBDA (and keeping actual battery capped at Lite).
    ...(igpu && i.fastF16 ? { maxTier: 'high' as const } : {}),
    prev: i.prev,
    prevScale: i.prevScale,
  });
  const power =
    i.power === 'battery'
      ? 'on battery, '
      : igpu
        ? 'plugged in, integrated GPU, '
        : i.power === 'plugged'
          ? 'plugged in, '
          : 'power unknown, ';
  const detail = `${power}${scale.toFixed(1)}x, ${Math.round(mps)} MP/s`;
  if (row.kind === 'none') return LOW(`${detail}: AI not worth the power`);
  if (row.kind === 'micro') return MICRO(detail);
  return AI(row.tier as 'medium' | 'high' | 'max', detail);
}

/**
 * Whether the AI pass (or the MicroSR pass) should run: the resolved upscaler is 'ai' or 'micro', upscaling is on, and the visible part of the video
 * (srcW * cropU x srcH * cropV pixels) is shown at more than AI_MIN_SCALE times its size in both directions.
 */
export function aiWanted(
  upscaler: 'easu' | 'micro' | 'ai' | string,
  vsr: boolean,
  dstW: number,
  dstH: number,
  srcW: number,
  srcH: number,
  cropU = 1,
  cropV = 1,
): boolean {
  if ((upscaler !== 'ai' && upscaler !== 'micro') || !vsr) return false;
  const vw = srcW * cropU;
  const vh = srcH * cropV;
  return vw > 0 && vh > 0 && scaledUpEnough(dstW, dstH, vw, vh);
}
