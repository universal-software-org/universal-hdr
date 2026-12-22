// @vitest-environment happy-dom
// The layouts, buffer sizes and uniform offsets declared in TypeScript against what the WGSL declares and uses: a mismatch only shows
// on a real WebGPU driver, or (a swapped uniform) as a wrong picture.
import { beforeAll, describe, expect, it, vi } from 'vitest';
import WGSL from 'virtual:wgsl';
import WEIGHTS from 'virtual:ai-weights';
import { fakeDevice } from './fakegpu';
import type { FakeDevice } from './fakegpu';
import { parseWgsl, type Binding } from './wgsl';
import { AI_MAX_VEC4S, AI_MODELS, MICRO_MODEL } from '../src/content/aimodels';
import { packUniforms, U, UNIFORM_FLOATS } from '../src/content/uniforms';
import { DEFAULTS } from '../src/shared/settings';

const wgsl = parseWgsl(WGSL);
let fd: FakeDevice;

/** The source a pipeline was built from: the shared WGSL, or a model's generated compute module. */
const modules = new Map([[WGSL, wgsl]]);
const moduleOf = (p: FakeDevice['pipelines'][number]) => {
  const code = p.code ?? WGSL;
  const parsed = modules.get(code) ?? parseWgsl(code);
  modules.set(code, parsed);
  return parsed;
};

/** Every pipeline the extension can build, made by the code that builds it. */
beforeAll(async () => {
  fd = fakeDevice();
  (await import('../src/content/assets')).provideAssets({ wgsl: WGSL, weights: WEIGHTS });
  Object.defineProperty(navigator, 'gpu', {
    configurable: true,
    value: {
      requestAdapter: () =>
        Promise.resolve({
          info: {},
          limits: { maxTextureDimension2D: 8192 },
          features: new Set(),
          requestDevice: () => Promise.resolve(fd.device),
        }),
      getPreferredCanvasFormat: () => 'bgra8unorm',
    },
  });
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation((() => ({
    configure: () => {},
    unconfigure: () => {},
  })) as never);
  const { getGPU, ensureAi, ensureMicro } = await import('../src/content/gpu');
  const g = await getGPU();
  for (const model of AI_MODELS) await ensureAi(g, model);
  // and the AI networks again, as a device with shader-f16 builds them
  const { createAiGpu } = await import('../src/content/ai');
  for (const hasFormatsTier1 of [false, true])
    for (const model of AI_MODELS)
      await createAiGpu({ ...g, hasF16: true, hasSubgroupSize32: true, hasFormatsTier1 }, model);
  await ensureMicro(g, MICRO_MODEL); // the fragment pass
  const { createMicroGpu } = await import('../src/content/micro');
  await createMicroGpu({ ...g, hasF16: true }, MICRO_MODEL);
});

/** What a layout entry has to look like for the shader's declaration. */
function expected(b: Binding): object {
  if (b.space === 'uniform') return { buffer: { type: 'uniform' } };
  if (b.space === 'storage, read') return { buffer: { type: 'read-only-storage' } };
  if (b.space === 'storage, read_write') return { buffer: { type: 'storage' } };
  if (b.type === 'sampler') return { sampler: { type: 'filtering' } };
  if (b.type === 'texture_external') return { externalTexture: {} };
  const storage = /^texture_storage_(\w+)<(\w+), write>$/.exec(b.type);
  if (storage) return { storageTexture: { access: 'write-only', format: storage[2], viewDimension: storage[1] } };
  const dim = /^texture_(\w+)<f32>$/.exec(b.type)?.[1];
  if (!dim) throw new Error(`unexpected declaration ${b.name}: ${b.type}`);
  const sampleType = wgsl.sampled(b.name) ? 'float' : expect.stringMatching(/^(unfilterable-)?float$/);
  return { texture: { sampleType, viewDimension: dim } };
}

describe('pipelines match the WGSL', () => {
  it('every global an entry point uses is in its layout, with the matching kind and visibility', () => {
    expect(fd.pipelines.length).toBeGreaterThan(20);
    expect(fd.pipelines.filter((p) => p.entryPoints.includes('cs_ai_last'))).toHaveLength(2 * AI_MODELS.length);
    expect(fd.pipelines.map((p) => p.entryPoints.at(-1))).toEqual(
      expect.arrayContaining([
        `fs_micro_luma_${MICRO_MODEL.hid}`,
        'fs_final_micro',
        `fs_easu_micro_${MICRO_MODEL.hid}`,
      ]),
    );
    for (const p of fd.pipelines) {
      for (const entry of p.entryPoints) {
        const stage = entry.startsWith('cs_') ? 4 : entry.startsWith('vs_') ? 1 : 2;
        for (const b of moduleOf(p).uses(entry)) {
          const got = p.entries.find((e) => e.binding === b.binding);
          expect(got, `${p.label} ${entry}: ${b.name} (binding ${b.binding})`).toMatchObject(expected(b));
          expect(got!.visibility & stage, `${p.label}: visibility of ${b.name}`).toBe(stage);
        }
      }
    }
  });

  it('every layout entry is used by a pipeline sharing that layout', () => {
    expect.hasAssertions();
    const layouts = new Map<string, { entries: Set<number>; used: Set<number> }>();
    for (const p of fd.pipelines) {
      const key = JSON.stringify(p.entries);
      const l = layouts.get(key) ?? { entries: new Set(p.entries.map((e) => e.binding)), used: new Set<number>() };
      for (const e of p.entryPoints) for (const b of moduleOf(p).uses(e)) l.used.add(b.binding);
      layouts.set(key, l);
    }
    // Uniforms aside (a pass may get the group of the passes it stands in for), an unused entry is stale.
    for (const { entries, used } of layouts.values())
      for (const binding of entries) if (binding !== 0) expect(used, `binding ${binding}`).toContain(binding);
  });

  it('each fragment pipeline has as many color targets as its shader writes', () => {
    expect.hasAssertions();
    for (const p of fd.pipelines) {
      const fragment = p.entryPoints.find((e) => e.startsWith('fs_'));
      if (fragment) expect(p.targets, `${p.label} ${fragment}`).toBe(moduleOf(p).outputs(fragment));
    }
  });

  it('the fixed buffers have the sizes of the shader declarations', async () => {
    const { FrameResources } = await import('../src/content/resources');
    const { getGPU } = await import('../src/content/gpu');
    const res = new FrameResources(await getGPU());
    const size = (label: string): number => fd.objects.find((o) => o.label === label)!.width;
    const declared = (name: string): number => {
      const type = wgsl.bindings.find((b) => b.name === name)!.type;
      const [, element, n] = /^array<(vec4<f32>|atomic<u32>), (\d+)>$/.exec(type)!;
      return Number(n) * (element === 'vec4<f32>' ? 16 : 4);
    };
    expect(size('uhdr-uniforms')).toBe(wgsl.structBody('Params').match(/vec4<f32>/g)!.length * 16);
    expect(size('uhdr-hist')).toBe(declared('hist'));
    expect(size('uhdr-stats')).toBe(declared('statsRW'));
    expect(declared('stats')).toBe(declared('statsRW'));
    expect(size('uhdr-ai-weights')).toBe(declared('aiw'));
    expect(size('uhdr-micro-weights')).toBe(declared('aiw'));
    res.destroy();
  });
});

describe('uniforms match the Params struct', () => {
  const fields = [...wgsl.structBody('Params').matchAll(/(\w+)\s*:\s*vec4<f32>/g)].map((m) => m[1]!);
  const slot = (path: string): number => {
    const [field, component] = path.split('.') as [string, string];
    return fields.indexOf(field) * 4 + 'xyzw'.indexOf(component);
  };
  /** Which component of which field holds each named offset (the struct's comments in shaders.wgsl). */
  const PATHS: Record<keyof typeof U, string> = {
    SRC_RECT: 'srcRect.x',
    DST_RECT: 'dstRect.x',
    TONE: 'tone.x',
    FLAGS: 'flags.x',
    MISC: 'misc.x',
    GRADE: 'grade.x',
    ADAPT: 'adapt.x',
    PAPER_WHITE: 'tone.x',
    PEAK_NITS: 'tone.y',
    HDR_STRENGTH: 'tone.z',
    SATURATION: 'tone.w',
    VSR: 'flags.x',
    HDR: 'flags.y',
    HDR_AVAILABLE: 'flags.z',
    SHARPNESS: 'flags.w',
    ENCODE_SRGB: 'misc.x',
    BLACK_FLOOR: 'grade.x',
    SHADOW_GAMMA: 'grade.y',
    STATS_DT: 'grade.z',
    ADAPTIVE: 'adapt.x',
    RESET_STATS: 'adapt.w',
  };

  it('every named offset is the float of its struct component', () => {
    expect(fields.length * 4).toBe(UNIFORM_FLOATS);
    expect(Number(/var<uniform> aiw: array<vec4<f32>, (\d+)>/.exec(WGSL)?.[1])).toBe(AI_MAX_VEC4S);
    for (const [name, path] of Object.entries(PATHS)) expect(U[name as keyof typeof U], name).toBe(slot(path));
  });

  it('every component the web shaders read is written by packUniforms', () => {
    expect.hasAssertions();
    const u = new Float32Array(UNIFORM_FLOATS).fill(Number.NaN);
    packUniforms(
      {
        layout: { x: 0, y: 0, w: 1, h: 1, u0: 0, v0: 0, u1: 1, v1: 1 },
        settings: DEFAULTS,
        sourceHdr: false,
        hdrAvailable: true,
        canvasSrgbFallback: false,
        resetStats: false,
      },
      u,
    );
    const read = new Set<string>();
    for (const [, field, swizzle] of wgsl.code.matchAll(/\bP\.(\w+)(?:\.([xyzw]+))?/g))
      for (const c of swizzle ?? 'xyzw') read.add(`${field}.${c}`);
    // Only other hosts set these; the web host leaves them at the buffer's initial 0.
    const zero = new Set(['misc.z', 'misc.w']);
    for (const path of read) if (!zero.has(path)) expect(Number.isNaN(u[slot(path)]), path).toBe(false);
  });
});
