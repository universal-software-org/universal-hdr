// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { DEFAULTS } from '../shared/settings';
import type { Settings } from '../shared/types';

export const UNIFORM_FLOATS = 28;

/** Headroom cap (peak / SDR white) used by headroomMode 'auto' on macOS: a heuristic, since pages cannot read the live EDR headroom. */
export const AUTO_HEADROOM_MAC = 2;

/** Peak nits to use: in 'auto' mode on macOS the peak slider is replaced by AUTO_HEADROOM_MAC x SDR white. */
export function effectivePeak(st: Pick<Settings, 'peakNits' | 'paperWhite' | 'headroomMode'>, platform: string | undefined): number {
  if (st.headroomMode === 'auto' && platform === 'mac') return st.paperWhite * AUTO_HEADROOM_MAC;
  return st.peakNits;
}

/** Float offsets into the uniform buffer (vec4 group bases plus individual fields). */
export const U = {
  SRC_RECT: 0, DST_RECT: 4, TONE: 8, FLAGS: 12, MISC: 16, GRADE: 20, ADAPT: 24,
  PAPER_WHITE: 8, PEAK_NITS: 9, HDR_STRENGTH: 10, SATURATION: 11,
  VSR: 12, HDR: 13, HDR_AVAILABLE: 14, SHARPNESS: 15,
  ENCODE_SRGB: 16, LANCZOS: 17,
  BLACK_FLOOR: 20, SHADOW_GAMMA: 21,
  ADAPTIVE: 24, CLEANUP: 25, RESET_PREV: 26, RESET_STATS: 27,
} as const;

export interface Layout { x: number; y: number; w: number; h: number; u0: number; v0: number; u1: number; v1: number }

export type UniformSettings = Pick<Settings,
  'paperWhite' | 'peakNits' | 'headroomMode' | 'hdrStrength' | 'saturation' | 'vsr' | 'hdr' | 'sharpness' |
  'encoding' | 'upscaler' | 'blackFloor' | 'shadowGamma' | 'adaptive' | 'cleanup'>;

export interface UniformInputs {
  layout: Layout;
  settings: UniformSettings;
  sourceHdr: boolean;
  hdrAvailable: boolean;
  /** True when the canvas had to fall back to the 'srgb' color space (shader must sRGB-encode). */
  canvasSrgbFallback: boolean;
  resetPrev: boolean;
  resetStats: boolean;
  /** Detected platform (see shared/platform.ts); only affects headroomMode 'auto'. */
  platform?: string;
}

/** 'srgb' / 'linear' force the output transfer; anything else ('auto') follows the canvas color-space fallback. */
export function resolveSrgbEncoding(encoding: string, canvasSrgbFallback: boolean): boolean {
  if (encoding === 'srgb') return true;
  if (encoding === 'linear') return false;
  return canvasSrgbFallback;
}

function clampOrDefault(v: unknown, lo: number, hi: number, fallback: number): number {
  const n = Number(v);
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : fallback;
}

/**
 * Packs the shader uniforms. Writes into `out` when given (slots 18, 19, 22, 23 are never written).
 *
 * Layout (Float32Array, 28 floats = 112 bytes, seven vec4<f32>):
 *   [ 0.. 3] srcRect : u0, v0, u1, v1
 *   [ 4.. 7] dstRect : x, y, w, h   (canvas pixels)
 *   [ 8..11] tone    : paperWhite, peakNits, hdrStrength, saturation
 *   [12..15] flags   : vsr, hdr, hdrAvailable, sharpness
 *   [16..19] misc    : encodeSrgb, lanczos, 0, 0
 *   [20..23] grade   : blackFloor, shadowGamma, 0, 0
 *   [24..27] adapt   : adaptive, cleanup (0 when off), resetPrev, resetStats
 */
export function packUniforms(inputs: UniformInputs, out: Float32Array = new Float32Array(UNIFORM_FLOATS)): Float32Array {
  const { layout: L, settings: st } = inputs;
  const u = out;
  u[U.SRC_RECT] = L.u0; u[U.SRC_RECT + 1] = L.v0; u[U.SRC_RECT + 2] = L.u1; u[U.SRC_RECT + 3] = L.v1;
  u[U.DST_RECT] = L.x; u[U.DST_RECT + 1] = L.y; u[U.DST_RECT + 2] = L.w; u[U.DST_RECT + 3] = L.h;
  u[U.PAPER_WHITE] = st.paperWhite;
  u[U.PEAK_NITS] = effectivePeak(st, inputs.platform);
  u[U.HDR_STRENGTH] = st.hdrStrength;
  u[U.SATURATION] = st.saturation;
  u[U.VSR] = st.vsr ? 1 : 0;
  // Native HDR sources (PQ/HLG) are already HDR: skip the inverse tone map (and the adaptive curve that rides on it).
  u[U.HDR] = st.hdr && !inputs.sourceHdr ? 1 : 0;
  u[U.HDR_AVAILABLE] = inputs.hdrAvailable ? 1 : 0;
  u[U.SHARPNESS] = st.sharpness;
  u[U.ENCODE_SRGB] = resolveSrgbEncoding(st.encoding, inputs.canvasSrgbFallback) ? 1 : 0;
  u[U.LANCZOS] = st.upscaler === 'lanczos' ? 1 : 0;
  // Clamped: the shader divides by (1 - blackFloor) and needs shadowGamma > 0 for pow().
  u[U.BLACK_FLOOR] = clampOrDefault(st.blackFloor, 0, 0.2, DEFAULTS.blackFloor);
  u[U.SHADOW_GAMMA] = clampOrDefault(st.shadowGamma, 0.5, 2, DEFAULTS.shadowGamma);
  u[U.ADAPTIVE] = clampOrDefault(st.adaptive, 0, 1, DEFAULTS.adaptive);
  let c = clampOrDefault(st.cleanup, 0, 1, DEFAULTS.cleanup);
  if (c <= 0.001) c = 0; // matches the shader's use_clean() threshold: pass 0 is skipped iff 0
  u[U.CLEANUP] = c;
  u[U.RESET_PREV] = inputs.resetPrev ? 1 : 0;
  u[U.RESET_STATS] = inputs.resetStats ? 1 : 0;
  return u;
}
