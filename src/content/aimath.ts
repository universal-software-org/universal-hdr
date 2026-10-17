// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Pure helpers for the AI upscaler (no GPU, no virtual modules, so they are unit-testable).
import type { Upscaler } from '../shared/types';

/** Size of the weight blob in vec4s; must match the AI_* constants in shared/shaders.wgsl. */
export const AI_WEIGHT_VEC4S = 3085;
/** The network doubles the luma, so it only runs when the picture is scaled up clearly (same 1.3x as mpv's ArtCNN shaders). */
export const AI_MIN_SCALE = 1.3;

/** Decodes the base64 blob (little-endian float32) into the array uploaded as the weights uniform buffer. */
export function decodeWeights(b64: string): Float32Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  if (bytes.length !== AI_WEIGHT_VEC4S * 16) throw new Error(`AI weights: ${bytes.length} bytes, expected ${AI_WEIGHT_VEC4S * 16}`);
  const dv = new DataView(bytes.buffer);
  const out = new Float32Array(bytes.length / 4);
  for (let i = 0; i < out.length; i++) out[i] = dv.getFloat32(i * 4, true);
  return out;
}

/**
 * Whether the AI pass should run: the AI upscaler is selected, upscaling is on, and the visible part of the video
 * (srcW * cropU x srcH * cropV pixels) is shown at more than AI_MIN_SCALE times its size in both directions.
 */
export function aiWanted(
  upscaler: Upscaler | string,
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
