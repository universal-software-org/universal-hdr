// The compute + f16 AI path's WGSL generator (src/content/aicompute.ts). The shaders themselves can only be compiled by a real driver;
// here: the weight literals against JavaScript's own f16 rounding, the bindings and workgroup memory against the layer shapes, and
// the bicubic constants against the generated fragment shader.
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
import { AI_MODELS, aiGroups, decodeWeights } from '../src/content/aimodels';
import type { AiModel } from '../src/content/aimodels';

/** The value a `...h` literal stands for after the compiler rounds it to f16. */
const valueOf = (literal: string): number => {
  expect(literal).toMatch(/^-?(\d+(\.\d+)?)(e[+-]?\d+)?h$/);
  return Math.f16round(Number(literal.slice(0, -1)));
};

describe('f16Literal', () => {
  it('writes exactly the f16 value nearest to the float32 weight', () => {
    const samples = [
      0,
      1,
      -1,
      0.1,
      -0.1,
      0.18,
      1 / 3,
      -2.6457,
      1e-4,
      6.0975552e-5,
      5.9604645e-8,
      3e-8,
      1e-12,
      65504,
      -65504,
      1 + 2 ** -11,
      1 + 3 * 2 ** -11,
    ];
    for (let i = 0; i < 4000; i++) samples.push(Math.fround(Math.sin(i * 12.9898) * 2 ** ((i % 30) - 20)));
    for (const v of samples) {
      const literal = f16Literal(Math.fround(v));
      expect(valueOf(literal), String(v)).toBe(Math.f16round(Math.fround(v)) + 0);
      // the printed decimal is the f16 value itself, not merely something that rounds to it
      expect(Number(literal.slice(0, -1)), String(v)).toBe(Math.f16round(Math.fround(v)) + 0);
    }
  });

  it('refuses what f16 cannot hold, so no NaN or Infinity can reach the shader', () => {
    for (const v of [NaN, Infinity, -Infinity, 65520, -1e9])
      expect(() => f16Literal(v), String(v)).toThrow('does not fit f16');
  });
});

const CASES = AI_MODELS.flatMap((m) => [
  [`${m.id} with SIMD32`, m, true] as const,
  [`${m.id} without SIMD32`, m, false] as const,
]);
const weightsOf = (m: AiModel) => decodeWeights(WEIGHTS[m.id]!, m);
const count = (code: string, what: RegExp): number => [...code.matchAll(what)].length;

/** The vec4 ranges of the blob that each layer reads (layout: scripts/gen-ai-wgsl.py). */
function layerRanges(m: AiModel): [number, number][] {
  const g = aiGroups(m);
  const hidden = 36 * g * g + g;
  const ranges: [number, number][] = [[0, 10 * g]];
  for (let k = 0; k <= m.mid; k++) ranges.push([10 * g + k * hidden, 10 * g + (k + 1) * hidden]);
  const last = 10 * g + (m.mid + 1) * hidden;
  ranges.push([last, last + 36 * g + 1]);
  return ranges;
}

describe('aiComputeWgsl', () => {
  it.each(CASES)(
    '%s: one 32x8 compute entry point per layer, subgroup features only when asked',
    (_name, model, sg) => {
      const code = aiComputeWgsl(model, weightsOf(model), sg);
      const entries = aiComputeEntries(model);
      expect(entries).toEqual([
        'cs_ai_l0',
        ...Array.from({ length: model.mid + 1 }, (_, i) => `cs_ai_l${i + 1}`),
        'cs_ai_last',
        'cs_ai_bicubic_flat',
      ]);
      expect(code.startsWith('enable f16;\n')).toBe(true);
      expect(code.includes('enable subgroups;\nenable subgroup_size_control;\n')).toBe(sg);
      const attributes = sg
        ? /@compute @workgroup_size\(32, 8\) @subgroup_size\(32\)\nfn (\w+)/g
        : /@compute @workgroup_size\(32, 8\)\nfn (\w+)/g;
      expect([...code.matchAll(attributes)].map((m) => m[1])).toEqual(entries);
      if (!sg) expect(code).not.toContain('subgroup');
      expect(code).not.toMatch(/NaN|Infinity|undefined|\[object/);
      for (const [open, close] of ['()', '{}', '[]'])
        expect(count(code, new RegExp(`\\${open}`, 'g')), open).toBe(count(code, new RegExp(`\\${close}`, 'g')));
    },
  );

  it.each(CASES)('%s: every layer bakes in exactly its own weights, rounded to f16', (_name, model, sg) => {
    const weights = weightsOf(model);
    const { code } = parseWgsl(aiComputeWgsl(model, weights, sg));
    const bodies = code.split(/@compute/).slice(1);
    const lit = '(-?[\\d.]+(?:e[+-]?\\d+)?)h';
    const vec4 = new RegExp(`vec4<f16>\\(${lit}, ${lit}, ${lit}, ${lit}\\)`, 'g');
    layerRanges(model).forEach(([from, to], layer) => {
      const baked = [...bodies[layer]!.matchAll(vec4)].map((m) => m.slice(1, 5).map(Number).join());
      const blob = Array.from({ length: to - from }, (_, i) =>
        Array.from(weights.slice((from + i) * 4, (from + i) * 4 + 4), (v) => Math.f16round(v) + 0).join(),
      );
      expect([...baked].sort(), `layer ${layer}`).toEqual([...blob].sort());
    });
  });

  it.each(CASES)(
    '%s: each layer binds its inputs and outputs, within the default workgroup storage',
    (_name, model, sg) => {
      const wgsl = parseWgsl(aiComputeWgsl(model, weightsOf(model), sg));
      const g = aiGroups(model);
      const names = (prefix: string, n = g) => Array.from({ length: n }, (_, i) => `${prefix}${i}`);
      const uses = (entry: string) => wgsl.uses(entry).map((b) => b.name);
      const entries = aiComputeEntries(model);
      expect(uses('cs_ai_l0')).toEqual(['prepassTex', ...names('out'), 'tileFlags']);
      for (const e of entries.slice(1, -2)) expect(uses(e)).toEqual([...names('aiIn'), ...names('out'), 'tileFlags']);
      expect(uses('cs_ai_last')).toEqual(['prepassTex', ...names('aiIn'), 'out0', 'tileFlags']);
      expect(uses('cs_ai_bicubic_flat')).toEqual(['prepassTex', 'out0', 'tileFlags']);
      // 16 KiB is the default maxComputeWorkgroupStorageSize; the extension asks for no higher limit.
      const bytes: Record<string, number> = { f16: 2, f32: 4, 'vec4<f16>': 8 };
      const shared = [...wgsl.code.matchAll(/var<workgroup> (\w+): array<([\w<>]+), (\d+)>;/g)].map((m) => ({
        name: m[1]!,
        size: Math.ceil((bytes[m[2]!]! * Number(m[3])) / 16) * 16,
      }));
      for (const body of wgsl.code.split(/@compute/).slice(1)) {
        const used = shared.filter((v) => new RegExp(`\\b${v.name}\\[`).test(body));
        expect(used.length).toBeGreaterThan(0);
        expect(used.reduce((n, v) => n + v.size, 0)).toBeLessThanOrEqual(16384);
      }
    },
  );

  it('upsamples the bicubic base with the same coefficients, in the same order, as the fragment shader', () => {
    const coefficients = (s: string) => Array.from(s.matchAll(/-?\d+\.\d+(?![\dhe])/g), (m) => Number(m[0]));
    const fragment = /fn ai_bicubic[^]*?\n\}/.exec(WGSL)![0].replace(/\/\/.*$/gm, '');
    const model = AI_MODELS[0]!;
    const code = aiComputeWgsl(model, weightsOf(model), false);
    const last = code.slice(code.indexOf('fn cs_ai_last'), code.indexOf('fn cs_ai_bicubic_flat'));
    const flat = code.slice(code.indexOf('fn cs_ai_bicubic_flat'));
    expect(coefficients(fragment)).toHaveLength(56);
    expect(coefficients(last)).toEqual(coefficients(fragment));
    expect(coefficients(flat)).toEqual(coefficients(fragment)); // a FLAT tile is that base alone
  });

  it.each([false, true])('first leaves a tile that is not flagged for the layer, uniformly (r16 %s)', (r16) => {
    const model = AI_MODELS[1]!; // l0, three hidden layers, last
    const wgsl = parseWgsl(aiComputeWgsl(model, weightsOf(model), false, r16));
    // only a read-only buffer keeps the branch uniform, which the barrier after it needs
    expect(wgsl.bindings.find((b) => b.name === 'tileFlags')!.space).toBe('storage, read');
    const bodies = wgsl.code.split(/@compute/).slice(1);
    // bit 1: the layers before the last (NET tiles and their neighbours), bit 2: the last (NET), bit 0: bicubic (FLAT)
    [2, 2, 2, 2, 4, 1].forEach((bit, i) => {
      const first = `\\{\\s*if \\(\\(tileFlags\\[wg\\.y \\* nw\\.x \\+ wg\\.x\\] & ${bit}u\\) == 0u\\) \\{\\s*return;\\s*\\}`;
      expect(bodies[i], `entry ${i}`).toMatch(new RegExp(`\\) ${first}`));
    });
    expect(bodies).toHaveLength(6);
  });

  it('with r16, the last and the flat layer write the 2x luma, clamped, one texel per sample', () => {
    const model = AI_MODELS[0]!;
    const wgsl = parseWgsl(aiComputeWgsl(model, weightsOf(model), false, true));
    for (const entry of ['cs_ai_last', 'cs_ai_bicubic_flat']) {
      const out = wgsl.uses(entry).find((b) => b.type.startsWith('texture_storage'))!;
      expect(out.type).toBe('texture_storage_2d<r16float, write>');
    }
    const last = wgsl.code.slice(wgsl.code.indexOf('fn cs_ai_last'));
    expect(last).toContain('clamp(');
    expect(count(last, /textureStore\(outTex, /g)).toBe(8); // 4 samples, in each of the two entry points
  });

  it('adds the long skip and leaves out the bicubic base for a network shaped that way', () => {
    const model: AiModel = { ...AI_MODELS[0]!, allRelu: false, residual: false };
    const wgsl = parseWgsl(aiComputeWgsl(model, weightsOf(model), false));
    const last = ['aiIn0', 'aiIn1', 'aiSkip0', 'aiSkip1', 'out0', 'tileFlags'];
    expect(wgsl.uses('cs_ai_last').map((b) => b.name)).toEqual(last);
    const [l0, l1, l2] = wgsl.code.split(/@compute/).slice(1);
    // without all-ReLU: no ReLU after L0 nor after the last hidden layer
    const relus = (body: string) => count(body, /= max\(/g);
    expect([relus(l0!), relus(l1!), relus(l2!)]).toEqual([0, 2, 0]);
  });

  it('the tile scheduler: a summary per 32x8 tile, its class from the 3x3 tiles around it, then the NET ring', () => {
    const wgsl = parseWgsl(aiSparseWgsl());
    const uses = (entry: string) => wgsl.uses(entry).map((b) => b.name);
    expect(uses('cs_ai_classify')).toEqual(['sp', 'prepassTex', 'prevTex', 'summary']);
    expect(uses('cs_ai_dilate')).toEqual(['sp', 'summary', 'tileClass']);
    expect(uses('cs_ai_ring')).toEqual(['sp', 'tileClass', 'tileFlags']);
    const sizes = [...wgsl.code.matchAll(/@workgroup_size\(([\d, ]+)\)\nfn (\w+)/g)].map((m) => `${m[2]} ${m[1]}`);
    expect(sizes).toEqual(['cs_ai_classify 32, 8', 'cs_ai_dilate 64', 'cs_ai_ring 64']);
    expect(wgsl.code).not.toContain('subgroup'); // runs on any device that has the compute path
  });

  it('keeps every receptive field within one tile, which the 3x3 neighbourhood of the scheduler relies on', () => {
    for (const m of AI_MODELS) expect(aiHaloRadius(m), m.id).toBeLessThanOrEqual(Math.min(AI_TILE.w, AI_TILE.h));
  });

  it('dispatches enough 32x8 tiles to cover the video', () => {
    expect(AI_TILE).toEqual({ w: 32, h: 8 });
    expect(aiDispatch(1920, 1080)).toEqual([60, 135]);
    expect(aiDispatch(33, 9)).toEqual([2, 2]);
    expect(aiDispatch(1, 1)).toEqual([1, 1]);
  });
});
