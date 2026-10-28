// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Pure helpers for the AI upscaler (no GPU, no virtual modules, so they are unit-testable).
import modelList from '../../shared/ai/models.json';
import type { Preset } from '../shared/types';
import { AUTO_TIERS, pickTier, type Tier } from './autotable';
import type { PowerState } from '../shared/power';

export type { Tier };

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

/** A MicroSR-1Pass kernel predictor (shared/ai/models.json "micro"): one fragment pass in place of EASU, see scripts/gen-ai-wgsl.py. */
export interface MicroModel {
  id: string;
  name: string;
  /** Weight blob in shared/ai. */
  file: string;
  /** Hidden width (a multiple of 4); the shader entry point is fs_easu_micro_<hid>. */
  hid: number;
}

/** The networks in shared/ai/models.json. */
export const AI_MODELS: readonly AiModel[] = modelList.models;
export const DEFAULT_AI_MODEL: string = modelList.default;
/** Model per AI preset (shared/ai/models.json); Low is plain EASU and has none. */
export const PRESET_MODELS: Readonly<Record<'medium' | 'high' | 'max', string>> = modelList.presets;
/** The MicroSR net the Lite preset runs. */
export const MICRO_MODEL: MicroModel = modelList.micro[0]!;
/** Size of the weights uniform array in the shader (the largest blob); smaller blobs are padded. Must match shared/shaders.wgsl. */
export const AI_MAX_VEC4S = 3085;
/** The network doubles the luma, so it only runs when the picture is scaled up clearly (the same 1.3x mpv's upscaler shaders use). */
export const AI_MIN_SCALE = 1.3;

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

/** Blob size of a MicroSR net in vec4s (g = hid / 4): L1 20g + g, L2 4g^2 + g, L3 16g + 4. */
export const microVec4s = (m: MicroModel): number => {
  const g = m.hid / 4;
  return 4 * g * g + 38 * g + 4;
};

/** Decodes the base64 blob of a MicroSR net into the array uploaded as the weights uniform buffer (padded to AI_MAX_VEC4S, like the networks). */
export const decodeMicroWeights = (b64: string, model: MicroModel): Float32Array =>
  decodeFloats(b64, microVec4s(model), `MicroSR weights ${model.id}`);

/** Decodes the base64 blob of `model` into the array uploaded as the weights uniform buffer (padded to AI_MAX_VEC4S). */
export const decodeWeights = (b64: string, model: AiModel): Float32Array =>
  decodeFloats(b64, aiVec4s(model), `AI weights ${model.id}`);

/** A base64 blob of exactly `vec4s` little-endian float32 vec4s, padded to AI_MAX_VEC4S. */
function decodeFloats(b64: string, vec4s: number, what: string): Float32Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  if (bytes.length !== vec4s * 16) throw new Error(`${what}: ${bytes.length} bytes, expected ${vec4s * 16}`);
  const dv = new DataView(bytes.buffer);
  const out = new Float32Array(AI_MAX_VEC4S * 4);
  for (let i = 0; i < bytes.length / 4; i++) out[i] = dv.getFloat32(i * 4, true);
  return out;
}

// --- Auto preset ----------------------------------------------------------------------------------------------------------------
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
  /** The page runs on an integrated GPU (`integratedGpu` in autotable.ts): Auto then keeps to the battery limits when plugged in. */
  integratedGpu?: boolean;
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

/**
 * Why a fixed upscaler preset is selected but not running, or why Auto's AI pick is not (its build failed); null when it runs or plain EASU
 * is what was asked for. `ran`: the AI or Lite pass ran last frame; `buildError`: why the wanted upscaler's pipelines could not be built.
 */
export function upscalerNote(
  r: Resolved | null,
  preset: Preset | string,
  vsr: boolean,
  ran: boolean,
  buildError: string | null,
): string | null {
  const auto = preset === 'auto';
  if (ran || !r || (r.upscaler === 'easu' && (auto || preset === 'low'))) return null;
  if (buildError) return `AI unavailable, using EASU: ${buildError}`;
  if (auto) return null;
  if (!vsr) return 'AI needs upscaling turned on';
  return `AI only runs when the video is upscaled by more than ${AI_MIN_SCALE}x (using EASU now)`;
}

/** Source pixels per second in MP/s (fps 0 = unknown, counts as 30). */
export const pixelRate = (srcW: number, srcH: number, fps: number): number =>
  (srcW * srcH * (fps > 0 ? fps : 30)) / 1e6;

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
  const scale = Math.min(i.dstW / vw, i.dstH / vh);
  if (!(scale > AI_MIN_SCALE)) return LOW('not upscaled enough');
  const mps = pixelRate(i.srcW, i.srcH, i.fps);
  const igpu = i.power === 'plugged' && i.integratedGpu === true;
  const { row } = pickTier(AUTO_TIERS, {
    scale,
    srcPixelsPerSec: mps * 1e6,
    power: igpu ? 'battery' : i.power,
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
  return vw > 0 && vh > 0 && dstW > AI_MIN_SCALE * vw && dstH > AI_MIN_SCALE * vh;
}
