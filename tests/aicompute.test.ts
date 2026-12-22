// WGSL codegen contracts for the compute + f16 AI path (src/content/aicompute.ts).
import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import WEIGHTS from 'virtual:ai-weights';
import WGSL from 'virtual:wgsl';
import { parseWgsl } from './wgsl';
import {
  AI_TILE,
  aiComputeEntries,
  aiComputeWgsl,
  aiDispatch,
  aiHaloRadius,
  aiSparseWgsl,
  f16Literal,
} from '../src/content/aicompute';
import { AI_MODELS, aiGroups, decodeWeights, type AiModel } from '../src/content/aimodels';

const weightsOf = (m: AiModel) => decodeWeights(WEIGHTS[m.id]!, m);

function layerRanges(m: AiModel): [number, number][] {
  const g = aiGroups(m);
  const hidden = 36 * g * g + g;
  const ranges: [number, number][] = [[0, 10 * g]];
  for (let k = 0; k <= m.mid; k++) ranges.push([10 * g + k * hidden, 10 * g + (k + 1) * hidden]);
  const last = 10 * g + (m.mid + 1) * hidden;
  ranges.push([last, last + 36 * g + 1]);
  return ranges;
}

describe('f16Literal', () => {
  it('writes exact f16-rounded literals for any finite f16-range float and rejects overflow/NaN', () => {
    fc.assert(
      fc.property(fc.float({ min: -65504, max: 65504, noNaN: true }), (v) => {
        const lit = f16Literal(v);
        expect(lit).toMatch(/^-?(\d+(\.\d+)?)(e[+-]?\d+)?h$/);
        expect(Number(lit.slice(0, -1))).toBe(Math.f16round(v) + 0);
      }),
      { numRuns: 400 },
    );
    for (const bad of [NaN, Infinity, -Infinity, 65520, -1e9])
      expect(() => f16Literal(bad)).toThrow('does not fit f16');
  });
});

describe('aiComputeWgsl & aiSparseWgsl', () => {
  it('generates valid entry points, exact baked f16 weights, bindings, and <= 16 KiB workgroup storage', () => {
    const bytes: Record<string, number> = { f16: 2, f32: 4, 'vec4<f16>': 8 };
    const vec4Re =
      /vec4<f16>\((-?[\d.]+(?:e[+-]?\d+)?)h, (-?[\d.]+(?:e[+-]?\d+)?)h, (-?[\d.]+(?:e[+-]?\d+)?)h, (-?[\d.]+(?:e[+-]?\d+)?)h\)/g;

    for (const model of AI_MODELS) {
      const weights = weightsOf(model);
      for (const sg of [false, true]) {
        const code = aiComputeWgsl(model, weights, sg);
        expect(code.startsWith('enable f16;\n')).toBe(true);
        expect(code.includes('enable subgroups;\nenable subgroup_size_control;\n')).toBe(sg);
        if (!sg) expect(code).not.toContain('subgroup');
        expect(code).not.toMatch(/NaN|Infinity|undefined/);

        const wgsl = parseWgsl(code);
        const bodies = wgsl.code.split(/@compute/).slice(1);
        expect(bodies).toHaveLength(aiComputeEntries(model).length);

        const shared = [...wgsl.code.matchAll(/var<workgroup> (\w+): array<([\w<>]+), (\d+)>;/g)].map((m) => ({
          name: m[1]!,
          size: Math.ceil((bytes[m[2]!]! * Number(m[3])) / 16) * 16,
        }));
        for (const body of bodies) {
          const used = shared.filter((v) => new RegExp(`\\b${v.name}\\[`).test(body));
          expect(used.reduce((n, v) => n + v.size, 0)).toBeLessThanOrEqual(16384);
        }
        if (!sg) {
          layerRanges(model).forEach(([from, to], layer) => {
            const baked = [...bodies[layer]!.matchAll(vec4Re)].map((m) => m.slice(1, 5).map(Number).join());
            const blob = Array.from({ length: to - from }, (_, i) =>
              Array.from(weights.slice((from + i) * 4, (from + i) * 4 + 4), (v) => Math.f16round(v) + 0).join(),
            );
            expect(baked.sort(), `${model.id} l${layer}`).toEqual(blob.sort());
          });
        }
      }
      expect(aiHaloRadius(model), model.id).toBeLessThanOrEqual(Math.min(AI_TILE.w, AI_TILE.h));
    }
  });

  it('matches fragment bicubic coefficients, enforces uniform tileFlags guard, r16 storage, and scheduler bindings', () => {
    const coeffs = (s: string) => Array.from(s.matchAll(/-?\d+\.\d+(?![\dhe])/g), (m) => Number(m[0]));
    const frag = /fn ai_bicubic[^]*?\n\}/.exec(WGSL)![0].replace(/\/\/.*$/gm, '');
    const code = aiComputeWgsl(AI_MODELS[0]!, weightsOf(AI_MODELS[0]!), false);
    expect(coeffs(code.slice(code.indexOf('fn cs_ai_last'), code.indexOf('fn cs_ai_bicubic_flat')))).toEqual(
      coeffs(frag),
    );
    expect(coeffs(code.slice(code.indexOf('fn cs_ai_bicubic_flat')))).toEqual(coeffs(frag));

    const r16 = parseWgsl(aiComputeWgsl(AI_MODELS[1]!, weightsOf(AI_MODELS[1]!), false, true));
    expect(r16.bindings.find((b) => b.name === 'tileFlags')!.space).toBe('storage, read');
    expect(r16.uses('cs_ai_last').find((b) => b.type.startsWith('texture_storage'))!.type).toBe(
      'texture_storage_2d<r16float, write>',
    );
    r16.code
      .split(/@compute/)
      .slice(1)
      .forEach((b, i) =>
        expect(b).toMatch(
          new RegExp(`if \\(\\(tileFlags\\[wg\\.y \\* nw\\.x \\+ wg\\.x\\] & ${[2, 2, 2, 2, 4, 1][i]}u\\) == 0u\\)`),
        ),
      );

    const sparse = parseWgsl(aiSparseWgsl());
    expect(sparse.uses('cs_ai_classify').map((b) => b.name)).toEqual(['sp', 'prepassTex', 'prevTex', 'summary']);
    expect(sparse.uses('cs_ai_dilate').map((b) => b.name)).toEqual(['sp', 'summary', 'tileClass']);
    expect(sparse.uses('cs_ai_ring').map((b) => b.name)).toEqual(['sp', 'tileClass', 'tileFlags']);
    expect(aiDispatch(1920, 1080)).toEqual([60, 135]);
    expect(aiDispatch(33, 9)).toEqual([2, 2]);
  });
});
