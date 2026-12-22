// The generated f16 luma pass of MicroSR (src/content/micro.ts). Only a real driver can compile and run it (tools/ai-browser-check compares
// its pixels with the golden values); here: what it binds, and that the weights are in the code instead of a buffer.
import { describe, expect, it } from 'vitest';
import WEIGHTS from 'virtual:ai-weights';
import { parseWgsl } from './wgsl';
import { f16Literal } from '../src/content/aicompute';
import { MICRO_MODEL, decodeMicroWeights, microVec4s } from '../src/content/aimodels';
import { microLumaWgsl } from '../src/content/micro';
import { B } from '../src/content/bindings';

const weights = decodeMicroWeights(WEIGHTS[MICRO_MODEL.id]!, MICRO_MODEL);
const code = microLumaWgsl(MICRO_MODEL, weights);
const ENTRY = `fs_micro_luma_${MICRO_MODEL.hid}`;

describe('microLumaWgsl', () => {
  it('reads only the crop, the sampler and the prepass: no video texture and no weights buffer', () => {
    expect(code.startsWith('enable f16;\n')).toBe(true);
    const used = parseWgsl(code)
      .uses(ENTRY)
      .map((b) => b.binding)
      .sort((a, b) => a - b);
    expect(used).toEqual([B.UNIFORMS, B.SAMPLER, B.PREPASS]);
  });

  it('takes the 16 luma taps in 4 gathers', () => {
    expect(code.match(/textureGather\(0, prepassTex, samp,/g)).toHaveLength(4);
    expect(code).not.toContain('textureLoad(');
  });

  it('bakes every weight of the blob in as f16 literals', () => {
    for (let i = 0; i < microVec4s(MICRO_MODEL); i++) {
      const vec = [0, 1, 2, 3].map((k) => f16Literal(weights[i * 4 + k]!)).join(', ');
      expect(code, `vec4 ${i}`).toContain(`vec4<f16>(${vec})`);
    }
  });
});
