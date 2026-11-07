// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The AI upscaler's networks (shared/ai/models.json) and the decoding of their weight blobs: pure, no GPU, so unit-testable.
import modelList from '../../shared/ai/models.json';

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
/** Size of the weights uniform array in the shader (the largest blob); smaller blobs are padded. Must match shared/shaders_ai.wgsl. */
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
