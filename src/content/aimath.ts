// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Pure helpers for the AI upscaler (no GPU, no virtual modules, so they are unit-testable).
import modelList from '../../shared/ai/models.json';
import type { Preset } from '../shared/types';

export interface AiModel {
  id: string;
  /** The network's architecture name. */
  name: string;
  /** Weight blob in shared/ai. */
  file: string;
  /** Feature channels (8 or 16). */
  ch: number;
  /** ReLU layers; the network has mid + 3 layers. */
  mid: number;
  /** Adds its output to a bicubic 2x of the source luma. */
  residual: boolean;
  /** ReLU after L0 and every hidden layer, no long skip (same layers and cost). */
  allRelu?: boolean;
}

/** The networks in shared/ai/models.json. */
export const AI_MODELS: readonly AiModel[] = modelList.models;
export const DEFAULT_AI_MODEL: string = modelList.default;
/** Model per AI preset (shared/ai/models.json); Low is plain EASU and has none. */
export const PRESET_MODELS: Readonly<Record<'medium' | 'high' | 'max', string>> = modelList.presets;
/** Size of the weights uniform array in the shader (the largest blob); smaller blobs are padded. Must match shared/shaders.wgsl. */
export const AI_MAX_VEC4S = 3085;
/** The fp16 weights buffer has two blob vec4s per 16-byte uniform element: `AI_HALF_U32S` words. */
export const AI_HALF_U32S = Math.ceil(AI_MAX_VEC4S / 2) * 4;
/** The network doubles the luma, so it only runs when the picture is scaled up clearly (same 1.3x as mpv's ArtCNN shaders). */
export const AI_MIN_SCALE = 1.3;
/** Auto skips the network from this visible source height up: 1440p and above only needs the plain upscale (the work grows with the source pixels). */
export const AUTO_MAX_SRC_HEIGHT = 1440;

/** The model with this id, or the default one for an unknown id (e.g. a setting saved by a newer version). */
export function aiModel(id: string): AiModel {
  return AI_MODELS.find((m) => m.id === id) ?? AI_MODELS.find((m) => m.id === DEFAULT_AI_MODEL)!;
}

/** Vec4 groups per feature map = textures per map. */
export const aiGroups = (m: AiModel): number => m.ch / 4;
/** Network passes (L0, mid ReLU layers, one linear layer, the last). */
export const aiPasses = (m: AiModel): number => m.mid + 3;
/** Blob size in vec4s: L0 10g, mid + 1 hidden layers of 36g^2 + g, last 36g + 1. */
export const aiVec4s = (m: AiModel): number => {
  const g = aiGroups(m);
  return 10 * g + (m.mid + 1) * (36 * g * g + g) + 36 * g + 1;
};
/** Shader entry point suffix: fs_ai_<shape>_l<k>. Models of one shape share their pipelines. */
export const aiShape = (m: AiModel): string => `c${m.ch}m${m.mid}${m.residual ? 'r' : ''}${m.allRelu ? 'a' : ''}`;

/** Decodes the base64 blob (little-endian float32) of `model` into the array uploaded as the weights uniform buffer (padded to AI_MAX_VEC4S). */
export function decodeWeights(b64: string, model: AiModel): Float32Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  if (bytes.length !== aiVec4s(model) * 16) throw new Error(`AI weights ${model.id}: ${bytes.length} bytes, expected ${aiVec4s(model) * 16}`);
  const dv = new DataView(bytes.buffer);
  const out = new Float32Array(AI_MAX_VEC4S * 4);
  for (let i = 0; i < bytes.length / 4; i++) out[i] = dv.getFloat32(i * 4, true);
  return out;
}

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

/** IEEE half-precision bits of `x` (round to nearest even; overflow gives infinity). */
export function toHalfBits(x: number): number {
  f32Scratch[0] = x;
  const b = u32Scratch[0]!;
  const sign = (b >>> 16) & 0x8000;
  let exp = (b >>> 23) & 0xff;
  let man = b & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (man ? 0x200 : 0);
  exp = exp - 127 + 15;
  if (exp >= 0x1f) return sign | 0x7c00;
  if (exp <= 0) { // subnormal half, or zero
    if (exp < -10) return sign;
    man |= 0x800000;
    const shift = 14 - exp;
    let h = man >>> shift;
    const rem = man & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    if (rem > halfway || (rem === halfway && (h & 1))) h += 1;
    return sign | h;
  }
  let h = (exp << 10) | (man >>> 13);
  const rem = man & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h += 1; // a carry into the exponent is the right result
  return sign | h;
}

/** The weights as the fp16 shader reads them (shaders_ai_f16.wgsl `aiv`): two halves per u32, low half first. */
export function packHalfWeights(w: Float32Array): Uint32Array {
  const out = new Uint32Array(AI_HALF_U32S);
  for (let k = 0; k < out.length; k++) out[k] = ((toHalfBits(w[2 * k] ?? 0) | (toHalfBits(w[2 * k + 1] ?? 0) << 16)) >>> 0);
  return out;
}

// --- Auto preset ----------------------------------------------------------------------------------------------------------------
// Judgement calls from the 1080p -> 4K timings in Chrome; power was not measured. Tune here. Tiers: Low = plain EASU (no AI), Medium = R-C1F8 (12% of
// ArtCNN's work, 4 passes), High = R-C2F12 (36%, 5 passes), Max = ArtCNN (100%, 7 passes). Auto never picks Max: that is a manual choice.
/** Plugged in: High up to this source pixel rate in MP/s (= width x height x fps / 1e6; 720p30 = 28, 1080p30 = 62). Above it, Medium: High costs about twice Medium's power (see docs/power.md). */
export const AUTO_HIGH_MPS = 30;
/** On battery, at this upscale factor or more, Auto uses Low (plain EASU): the scale test found the light AI adds about nothing at 2x and above (gains are largest at 1.3-1.5x). */
export const AUTO_BATTERY_LOW_SCALE = 2;
/** Hysteresis on the pixel rate only (fps jitters): a running tier is kept until its rate limit is exceeded by this factor. The scale has none: it
 * only changes with a resize or fullscreen, in big jumps, and leaving fullscreen must not keep the tier it earned there. */
export const AUTO_KEEP_RATE = 1.15;

export type PowerState = 'unknown' | 'plugged' | 'battery';
export type Tier = 'low' | 'medium' | 'high' | 'max';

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
  /** The tier Auto picked last time (hysteresis). */
  prev?: Tier;
}

export interface Resolved {
  upscaler: 'easu' | 'ai';
  tier: Tier;
  /** Model id when upscaler is 'ai'. */
  model: string;
  /** Why Auto picked this (empty for fixed presets), shown in the status. */
  reason: string;
}

const LOW = (reason: string): Resolved => ({ upscaler: 'easu', tier: 'low', model: DEFAULT_AI_MODEL, reason });
const AI = (tier: 'medium' | 'high' | 'max', reason: string): Resolved => ({ upscaler: 'ai', tier, model: PRESET_MODELS[tier], reason });

/**
 * The status line for the upscaler: the preset that runs (Low / Medium / High / Max; plain EASU is called Low, like the dropdown), and for Auto why.
 * AI wanted but not running yet shows "(loading, EASU for now)" for Auto; a failed load or a fixed preset below the scale limit shows plain EASU (the note explains).
 */
export function upscalerStatus(r: Resolved | null, preset: Preset | string, aiRan: boolean, aiError: boolean): string {
  const tier = r ? r.tier[0]!.toUpperCase() + r.tier.slice(1) : '';
  let what = 'EASU';
  if (aiRan && r) what = tier;
  else if (r?.upscaler === 'easu') what = 'Low (EASU)';
  else if (r && preset === 'auto' && !aiError) what = `${tier} (loading, EASU for now)`;
  return preset === 'auto' && r?.reason ? `${what} - Auto: ${r.reason}` : what;
}

/** Source pixels per second in MP/s (fps 0 = unknown, counts as 30). */
export const pixelRate = (srcW: number, srcH: number, fps: number): number => (srcW * srcH * (fps > 0 ? fps : 30)) / 1e6;

/**
 * What the preset setting means right now. Fixed presets are fixed ('medium' / 'high' / 'max' still only run when the picture is scaled up by more than
 * AI_MIN_SCALE, see `aiWanted`; 'low' is plain EASU). 'auto' picks Low, Medium or High (never Max): plain EASU unless upscaling clearly; Medium when unplugged
 * or when the power state is unknown, except plain EASU on battery from AUTO_BATTERY_LOW_SCALE up; when plugged in, High or Medium by source pixel rate.
 */
export function resolvePreset(preset: Preset | string, i: PresetInputs): Resolved {
  if (preset === 'medium' || preset === 'high' || preset === 'max') return AI(preset, '');
  if (preset !== 'auto') return LOW('');
  const vw = i.srcW * (i.cropU ?? 1);
  const vh = i.srcH * (i.cropV ?? 1);
  if (!(vw > 0 && vh > 0)) return LOW('no video size yet');
  if (!i.vsr) return LOW('upscaling is off');
  const scale = Math.min(i.dstW / vw, i.dstH / vh);
  if (!(scale > AI_MIN_SCALE)) return LOW('not upscaled enough');
  if (vh >= AUTO_MAX_SRC_HEIGHT) return LOW(`source already ${Math.round(vh)}p, skipping AI to save power`);
  if (i.power === 'unknown') return AI('medium', 'power state unknown');
  if (i.power === 'battery') {
    return scale >= AUTO_BATTERY_LOW_SCALE ? LOW(`on battery at ${scale.toFixed(1)}x, skipping AI to save power`) : AI('medium', 'on battery');
  }
  const mps = pixelRate(i.srcW, i.srcH, i.fps);
  const detail = `plugged in, ${scale.toFixed(1)}x, ${Math.round(mps)} MP/s`;
  const limit = AUTO_HIGH_MPS * (i.prev === 'high' ? AUTO_KEEP_RATE : 1);
  return mps < limit ? AI('high', detail) : AI('medium', detail);
}

/**
 * Whether the AI pass should run: the resolved upscaler is 'ai', upscaling is on, and the visible part of the video
 * (srcW * cropU x srcH * cropV pixels) is shown at more than AI_MIN_SCALE times its size in both directions.
 */
export function aiWanted(
  upscaler: 'easu' | 'ai' | string,
  vsr: boolean,
  dstW: number,
  dstH: number,
  srcW: number,
  srcH: number,
  cropU = 1,
  cropV = 1,
): boolean {
  if (upscaler !== 'ai' || !vsr) return false;
  const vw = srcW * cropU;
  const vh = srcH * cropV;
  return vw > 0 && vh > 0 && dstW > AI_MIN_SCALE * vw && dstH > AI_MIN_SCALE * vh;
}
