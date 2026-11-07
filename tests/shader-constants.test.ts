import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { AI_MAX_VEC4S } from '../src/content/aimodels';
import { UNIFORM_FLOATS } from '../src/content/uniforms';

// TypeScript keeps copies of numbers the shader declares; a mismatch uploads wrongly sized buffers without an error.
const read = (name: string) => readFileSync(new URL(`../shared/${name}`, import.meta.url), 'utf8');
const wgsl = read('shaders.wgsl');

describe('constants that must match shaders.wgsl', () => {
  it('UNIFORM_FLOATS is the size of the Params struct', () => {
    const body = /struct Params \{([^}]*)\}/.exec(wgsl)?.[1] ?? '';
    const fields = body
      .split('\n')
      .map((l) => l.replace(/\/\/.*$/, '').trim())
      .filter((l) => l.length > 0);
    // Each field is a vec4<f32>: four floats.
    for (const f of fields) expect(f, f).toMatch(/: vec4<f32>,?$/);
    expect(fields.length * 4).toBe(UNIFORM_FLOATS);
  });

  it('AI_MAX_VEC4S is the length of the weights array', () => {
    const n = /var<uniform> aiw: array<vec4<f32>, (\d+)>/.exec(read('shaders_ai.wgsl'))?.[1];
    expect(Number(n)).toBe(AI_MAX_VEC4S);
  });
});
