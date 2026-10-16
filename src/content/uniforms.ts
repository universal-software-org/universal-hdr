// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import type { Settings } from '../shared/types';

export const UNIFORM_FLOATS = 28;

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
  'paperWhite' | 'peakNits' | 'hdrStrength' | 'saturation' | 'vsr' | 'hdr' | 'sharpness' |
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
}

export function resolveSrgbEncoding(_encoding: string, _canvasSrgbFallback: boolean): boolean { throw new Error('not implemented'); }

/** Packs the shader uniforms. Writes into `out` when given (untouched slots keep their value). */
export function packUniforms(_inputs: UniformInputs, _out?: Float32Array): Float32Array { throw new Error('not implemented'); }
