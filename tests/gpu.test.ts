// @vitest-environment happy-dom
// The shared GPU device and pipelines (gpu.ts) and the lazily built AI and MicroSR pipelines (ai.ts, micro.ts), against a fake device
// that checks every entry point against the real WGSL (tests/fakegpu.ts).
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import WGSL from 'virtual:wgsl';
import WEIGHTS from 'virtual:ai-weights';
import { fakeDevice } from './fakegpu';
import type { EncodedPass, FakeDevice } from './fakegpu';
import { aiComputeEntries } from '../src/content/aicompute';
import { AI_MAX_VEC4S, AI_MODELS, MICRO_MODEL, aiGroups, aiShape } from '../src/content/aimodels';
import type { AiModel } from '../src/content/aimodels';
import { B } from '../src/content/bindings';

type GpuModule = typeof import('../src/content/gpu');
type StateModule = typeof import('../src/content/state');

let fd: FakeDevice;
let adapterOptions: GPURequestAdapterOptions[];
let deviceOptions: (GPUDeviceDescriptor | undefined)[];
let adapter: {
  info: Partial<GPUAdapterInfo>;
  limits: Partial<GPUSupportedLimits>;
  features: Set<string>;
  requestDevice: ReturnType<typeof vi.fn>;
} | null;
/** Whether the scratch canvas refuses rgba16float, as Firefox does. */
let noFloatCanvas: boolean;
/** Makes the next device be lost as soon as it is handed out (while the pipelines are still being built). */
let loseOnRequest: boolean;

/** gpu.ts and state.ts afresh (the device is a module-level singleton). */
async function load(): Promise<{ gpu: GpuModule; state: StateModule }> {
  vi.resetModules();
  (await import('../src/content/assets')).provideAssets({ wgsl: WGSL, weights: WEIGHTS }); // what the background sends
  return { gpu: await import('../src/content/gpu'), state: await import('../src/content/state') };
}

beforeEach(() => {
  fd = fakeDevice();
  adapterOptions = [];
  deviceOptions = [];
  noFloatCanvas = false;
  loseOnRequest = false;
  adapter = {
    info: { vendor: 'acme', architecture: 'rdna', device: '', description: 'Acme GPU' },
    limits: { maxTextureDimension2D: 8192 },
    features: new Set(),
    requestDevice: vi.fn((d?: GPUDeviceDescriptor) => {
      deviceOptions.push(d);
      if (loseOnRequest) {
        loseOnRequest = false;
        fd.lose('driver reset');
      }
      return Promise.resolve(fd.device);
    }),
  };
  Object.defineProperty(navigator, 'gpu', {
    configurable: true,
    value: {
      requestAdapter: (o: GPURequestAdapterOptions) => {
        adapterOptions.push(o);
        return Promise.resolve(adapter);
      },
      getPreferredCanvasFormat: () => 'bgra8unorm',
    },
  });
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation((() => ({
    configure: (c: GPUCanvasConfiguration) => {
      if (noFloatCanvas && c.format === 'rgba16float') throw new TypeError('unsupported format');
    },
    unconfigure: () => {},
  })) as never);
  vi.spyOn(console, 'warn').mockImplementation(() => {});
});

afterEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
});

describe('releaseGPU', () => {
  it('destroys the device without telling the overlays, and the next getGPU makes a new one', async () => {
    const { gpu } = await load();
    const g = await gpu.getGPU();
    const first = fd;
    fd = fakeDevice();
    gpu.releaseGPU();
    expect(gpu.holdsGPU()).toBe(false);
    expect(first.device.destroy).toHaveBeenCalledOnce();
    const next = await gpu.getGPU();
    expect(next).not.toBe(g);
    expect(gpu.holdsGPU()).toBe(true);
  });

  it('a setup made stale by a release leaves the newer one in place', async () => {
    const { gpu } = await load();
    const stale = gpu.getGPU();
    gpu.releaseGPU();
    let grant!: () => void; // the newer setup waits for its device until the stale one has failed
    adapter!.requestDevice
      .mockReturnValueOnce(Promise.resolve(fd.device)) // the stale setup's
      .mockReturnValueOnce(new Promise((r) => (grant = () => r(fd.device))));
    const current = gpu.getGPU();
    await expect(stale).rejects.toThrow('GPU released during setup');
    const again = gpu.getGPU();
    expect(again).toBe(current); // not a third setup, whose device nothing would ever destroy
    await vi.waitFor(() => expect(grant).toBeDefined());
    grant();
    await again;
    expect(gpu.gpuStatus.error).toBeNull();
  });

  it('a device still being set up when released is destroyed, not kept', async () => {
    const { gpu } = await load();
    const pending = gpu.getGPU();
    gpu.releaseGPU();
    await expect(pending).rejects.toThrow('GPU released during setup');
    expect(fd.device.destroy).toHaveBeenCalledOnce();
    expect(gpu.holdsGPU()).toBe(false);
  });
});

describe('getGPU', () => {
  it('creates the device and every pipeline once, with entry points that exist in the WGSL', async () => {
    const { gpu, state } = await load();
    state.state.power = 'plugged';
    const [a, b] = await Promise.all([gpu.getGPU(), gpu.getGPU()]);
    expect(a).toBe(b);
    expect(await gpu.getGPU()).toBe(a);
    expect(adapter!.requestDevice).toHaveBeenCalledOnce();
    expect(fd.pipelines.map((p) => p.label).sort()).toEqual(
      ['uhdr-easu', 'uhdr-final', 'uhdr-final-direct', 'uhdr-hist', 'uhdr-stats', 'uhdr-thumb', 'uhdr-tonelut'].sort(),
    );
    expect(a.canvasFormat).toBe('rgba16float');
    expect(a.timer).toBeNull();
    expect(gpu.gpuStatus.adapterInfo).toEqual({
      vendor: 'acme',
      architecture: 'rdna',
      device: '',
      description: 'Acme GPU',
    });
    expect(gpu.gpuStatus.error).toBeNull();
    expect(adapterOptions).toEqual([{ powerPreference: 'high-performance' }]);
  });

  it('asks for the low-power GPU on battery, and when the power state is unknown', async () => {
    for (const power of ['battery', 'unknown'] as const) {
      const { gpu, state } = await load();
      state.state.power = power;
      adapterOptions.length = 0;
      await gpu.getGPU();
      expect(adapterOptions).toEqual([{ powerPreference: 'low-power' }]);
    }
  });

  it('falls back to the preferred 8-bit format where float canvases are refused (Firefox)', async () => {
    noFloatCanvas = true;
    const { gpu } = await load();
    expect((await gpu.getGPU()).canvasFormat).toBe('bgra8unorm');
  });

  it('asks for timestamp queries only when timing is requested and the adapter has them', async () => {
    localStorage.setItem('uhdr-timing', '1');
    adapter!.features.add('timestamp-query');
    const { gpu } = await load();
    expect((await gpu.getGPU()).timer).not.toBeNull();
    expect(deviceOptions).toEqual([{ requiredFeatures: ['timestamp-query'] }]);
  });

  it('asks for f16 and subgroups where the adapter has them, and records what the device can then do', async () => {
    adapter!.features = new Set(['shader-f16', 'subgroups', 'subgroup-size-control']);
    adapter!.info = { ...adapter!.info, subgroupMinSize: 8, subgroupMaxSize: 32 };
    const { gpu } = await load();
    const g = await gpu.getGPU();
    expect(deviceOptions).toEqual([{ requiredFeatures: ['shader-f16', 'subgroups', 'subgroup-size-control'] }]);
    expect([g.hasF16, g.hasSubgroupSize32]).toEqual([true, true]);
  });

  it('asks for texture-formats-tier1 (r16float storage) where the adapter has it', async () => {
    adapter!.features = new Set(['shader-f16', 'texture-formats-tier1']);
    const { gpu } = await load();
    expect((await gpu.getGPU()).hasFormatsTier1).toBe(true);
    expect(deviceOptions).toEqual([{ requiredFeatures: ['shader-f16', 'texture-formats-tier1'] }]);
    fd = fakeDevice();
    adapter!.features = new Set(['shader-f16']);
    expect((await (await load()).gpu.getGPU()).hasFormatsTier1).toBe(false);
  });

  it.each([
    ['nothing', [], 32, [false, false]],
    ['f16 only', ['shader-f16'], 32, [true, false]],
    ['no size control', ['shader-f16', 'subgroups'], 32, [true, false]],
    ['subgroups of at most 16', ['shader-f16', 'subgroups', 'subgroup-size-control'], 16, [true, false]],
    ['an unreported subgroup size', ['shader-f16', 'subgroups', 'subgroup-size-control'], undefined, [true, true]],
  ])('an adapter with %s', async (_, features, subgroupMaxSize, expected) => {
    adapter!.features = new Set(features);
    adapter!.info = { ...adapter!.info, ...(subgroupMaxSize ? { subgroupMaxSize } : {}) };
    const { gpu } = await load();
    const g = await gpu.getGPU();
    expect([g.hasF16, g.hasSubgroupSize32]).toEqual(expected);
    expect(deviceOptions).toEqual([features.length ? { requiredFeatures: features } : undefined]);
  });

  it('does not ask for SIMD32 where the smallest subgroup is larger', async () => {
    adapter!.features = new Set(['shader-f16', 'subgroups', 'subgroup-size-control']);
    adapter!.info = { ...adapter!.info, subgroupMinSize: 64, subgroupMaxSize: 64 };
    const { gpu } = await load();
    expect((await gpu.getGPU()).hasSubgroupSize32).toBe(false);
  });

  it('asks for textures as large as the adapter allows', async () => {
    adapter!.limits = { maxTextureDimension2D: 16384 };
    const { gpu } = await load();
    await gpu.getGPU();
    expect(deviceOptions).toEqual([{ requiredLimits: { maxTextureDimension2D: 16384 } }]);
  });

  it('reports a missing adapter and tries again on the next call', async () => {
    const real = adapter;
    adapter = null;
    const { gpu } = await load();
    await expect(gpu.getGPU()).rejects.toThrow('No WebGPU adapter available');
    expect(gpu.gpuStatus.error).toBe('No WebGPU adapter available');
    adapter = real;
    await expect(gpu.getGPU()).resolves.toBeTruthy();
    expect(gpu.gpuStatus.error).toBeNull();
  });

  it('destroys the device when the setup fails after it was handed out', async () => {
    const { gpu } = await load();
    fd.failNext.pipeline = new Error('no pipeline');
    await expect(gpu.getGPU()).rejects.toThrow('no pipeline');
    expect(fd.device.destroy).toHaveBeenCalledOnce();
    fd.compileMessages = [{ type: 'error', message: 'bad', lineNum: 1, linePos: 1 }];
    const first = fd;
    fd = fakeDevice();
    fd.compileMessages = first.compileMessages;
    await expect(gpu.getGPU()).rejects.toThrow('WGSL compile error');
    expect(fd.device.destroy).toHaveBeenCalledOnce();
  });

  it('turns WGSL compile errors into one message', async () => {
    fd.compileMessages = [
      { type: 'warning', message: 'unused', lineNum: 1, linePos: 1 },
      { type: 'error', message: 'unknown type', lineNum: 12, linePos: 5 },
    ];
    const { gpu } = await load();
    await expect(gpu.getGPU()).rejects.toThrow('WGSL compile error: 12:5 unknown type');
  });

  it('logs uncaptured WebGPU errors, but only the first few', async () => {
    const { gpu, state } = await load();
    await gpu.getGPU();
    for (let i = 0; i < state.MAX_GPU_ERROR_LOGS + 5; i++) fd.uncaptured(`validation ${i}`);
    expect(vi.mocked(console.warn)).toHaveBeenCalledTimes(state.MAX_GPU_ERROR_LOGS);
    expect(vi.mocked(console.warn)).toHaveBeenCalledWith('[Universal HDR] WebGPU error:', 'validation 0');
  });

  it('does not keep a device that is lost while the pipelines are built, and tries again on the next call', async () => {
    loseOnRequest = true;
    const { gpu } = await load();
    await expect(gpu.getGPU()).rejects.toThrow('GPU device lost during setup');
    expect(gpu.gpuStatus.error).toBe('GPU device lost during setup');
    fd = fakeDevice();
    const g = await gpu.getGPU();
    expect(g.device).toBe(fd.device);
    expect(gpu.gpuStatus.error).toBeNull();
  });

  it('tells every overlay about a lost device and creates a new one on the next call', async () => {
    const { gpu, state } = await load();
    const first = await gpu.getGPU();
    const ov = { onDeviceLost: vi.fn() };
    state.overlays.add(ov as never);
    const lostFd = fd;
    fd = fakeDevice();
    lostFd.lose('driver reset');
    await new Promise((r) => setTimeout(r, 0));
    expect(ov.onDeviceLost).toHaveBeenCalledOnce();
    expect(await gpu.getGPU()).not.toBe(first);
  });
});

describe('ensureAi and createAiGpu', () => {
  /** A device with `shader-f16`, and SIMD32 when `subgroups`. */
  const f16 = (subgroups = true) => {
    adapter!.features = new Set(['shader-f16', ...(subgroups ? ['subgroups', 'subgroup-size-control'] : [])]);
  };
  const EACH_MODEL = AI_MODELS.map((m) => [m.id, m] as const);
  const entries = () => fd.pipelines.map((p) => p.entryPoints.at(-1)!);
  const layerPipelines = () => fd.pipelines.filter((p) => /^(fs|cs)_ai_(l|bicubic|c\d)/.test(p.entryPoints.at(-1)!));

  async function build(model = AI_MODELS[0]!) {
    const { gpu } = await load();
    const g = await gpu.getGPU();
    fd.pipelines.length = 0;
    await gpu.ensureAi(g, model);
    return { gpu, g, ai: g.ai.get(model.id)! };
  }

  it.each(EACH_MODEL)('%s without shader-f16: the fragment pipelines, with the weights uploaded', async (_, model) => {
    const { ai } = await build(model);
    expect(ai.compute).toBeNull();
    expect(ai.fragment!.hidden).toHaveLength(model.mid + 1);
    expect(fd.pipelines).toHaveLength(model.mid + 5); // prepass, l0, the hidden layers, last, final
    expect(entries()).toContain(`fs_ai_${aiShape(model)}_l${model.mid + 2}`);
    const upload = fd.writes.find((w) => w.buffer === ai.fragment!.weights)!;
    expect(upload.data.byteLength).toBeLessThanOrEqual(AI_MAX_VEC4S * 16);
  });

  it.each(EACH_MODEL)('%s with shader-f16: SIMD32 compute pipelines and no weights buffer', async (_, model) => {
    f16();
    const { ai } = await build(model);
    expect(ai.fragment).toBeNull();
    expect(ai.compute!.hidden).toHaveLength(model.mid + 1);
    const scheduler = ['cs_ai_classify', 'cs_ai_dilate', 'cs_ai_ring'];
    expect(entries().sort()).toEqual(
      ['fs_ycc_prepass', 'fs_final_ai', ...scheduler, ...aiComputeEntries(model)].sort(),
    );
    for (const p of layerPipelines()) expect(p.code).toContain('@subgroup_size(32)');
    expect(fd.objects.map((o) => o.label)).not.toContain('uhdr-ai-weights');
  });

  it('leaves the subgroup size to the driver where the device cannot ask for 32', async () => {
    f16(false);
    await build();
    expect(layerPipelines()).toHaveLength(5); // l0, the hidden layers, last, the flat tiles
    for (const p of layerPipelines()) expect(p.code).not.toContain('subgroup');
  });

  it('builds without @subgroup_size(32) when the compiler rejects it', async () => {
    f16();
    fd.refuse = (code) => (code.includes('@subgroup_size(32)') ? 'subgroup_size out of range' : undefined);
    const { ai } = await build();
    expect(ai.compute).toBeTruthy();
    for (const p of layerPipelines()) expect(p.code).not.toContain('subgroup');
    expect(vi.mocked(console.warn)).not.toHaveBeenCalled();
  });

  it('keeps the compute passes, four samples per texel, where the r16float output cannot be built', async () => {
    f16();
    adapter!.features.add('texture-formats-tier1');
    fd.refuse = (code) => (code.includes('texture_storage_2d<r16float') ? 'no r16float storage' : undefined);
    const { ai } = await build();
    expect(ai.fragment).toBeNull();
    expect(ai.compute!.r16).toBe(false);
    expect(entries()).toContain('fs_final_ai');
  });

  it('destroys the weights buffer when the fragment pipelines fail to build', async () => {
    fd.refuse = (_, entry) => (entry.startsWith('fs_ai_') ? 'no pipeline' : undefined);
    const { gpu } = await load();
    const g = await gpu.getGPU();
    await expect(gpu.ensureAi(g, AI_MODELS[0]!)).rejects.toThrow('no pipeline');
    expect(fd.objects.filter((o) => o.label === 'uhdr-ai-weights').map((o) => o.destroyed)).toEqual([true]);
  });

  it('destroys the MicroSR weights buffer when its fragment pipeline fails to build', async () => {
    fd.refuse = (_, entry) => (entry.startsWith('fs_easu_micro') ? 'no pipeline' : undefined);
    const { gpu } = await load();
    const g = await gpu.getGPU();
    await expect(gpu.ensureMicro(g, MICRO_MODEL)).rejects.toThrow('no pipeline');
    expect(fd.objects.filter((o) => o.label === 'uhdr-micro-weights').map((o) => o.destroyed)).toEqual([true]);
  });

  it('says which AI path it built, only while timing', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    f16();
    await build();
    expect(info).not.toHaveBeenCalled();
    localStorage.setItem('uhdr-timing', '1');
    adapter!.features.add('timestamp-query');
    fd = fakeDevice();
    await build();
    expect(info).toHaveBeenLastCalledWith('[Universal HDR] AI c1f8: compute f16, SIMD32');
    fd = fakeDevice();
    fd.refuse = (code) => (code.includes('@subgroup_size(32)') ? 'out of range' : undefined);
    await build();
    expect(info).toHaveBeenLastCalledWith('[Universal HDR] AI c1f8: compute f16');
    f16();
    adapter!.features = new Set(['timestamp-query']);
    fd = fakeDevice();
    await build();
    expect(info).toHaveBeenLastCalledWith('[Universal HDR] AI c1f8: fragment');
  });

  it('falls back to the fragment pipelines when the compute shaders cannot be built at all', async () => {
    f16();
    fd.refuse = (code) => (code.startsWith('enable f16;') ? 'no f16 after all' : undefined);
    const { g, ai } = await build();
    expect(ai.compute).toBeNull();
    expect(ai.fragment).toBeTruthy();
    expect(g.buildFailures.size).toBe(0);
    expect(vi.mocked(console.warn)).toHaveBeenCalledExactlyOnceWith(
      expect.stringContaining('fragment passes'),
      'no f16 after all',
    );
  });

  /** The maps a layer reads (by the texture bindings of the feature maps) and the ones it writes. */
  type Layer = Pick<EncodedPass, 'kind' | 'bound' | 'attachments'>;
  const reads = (p: Layer) =>
    Object.entries(p.bound)
      .filter(([b]) => Number(b) >= B.AI_IN && Number(b) < B.AI_OUT)
      .map(([, label]) => label)
      .sort();
  const writes = (p: Layer) =>
    p.kind === 'render'
      ? p.attachments.sort()
      : Object.entries(p.bound)
          .filter(([b]) => Number(b) >= B.AI_STORE)
          .map(([, label]) => label)
          .sort();
  /** The network's layers of a frame: a render pass each, or a dispatch each of the compute pass, after the three of the scheduler. */
  const layersOf = (model: AiModel, passes: EncodedPass[]): Layer[] => {
    if (passes[1]!.kind === 'render') return passes.slice(1);
    const calls = passes.at(-1)!.calls.slice(3, 3 + model.mid + 3);
    return calls.map((c) => ({ kind: 'compute' as const, bound: c.textures, attachments: [] }));
  };

  /** Frames of `model` at 1920x1080 through AiTextures, on the device as it is. */
  async function frames(model: AiModel) {
    const { g, ai } = await build(model);
    const { AiTextures } = await import('../src/content/ai');
    const tex = new AiTextures();
    const timer = { writes: (stage: string, part?: string) => `${stage} ${part}` } as never;
    const encode = () => {
      const encoder = g.device.createCommandEncoder();
      tex.encode(encoder, g, ai, {} as GPUExternalTexture, 1920, 1080, timer);
      return encoder.finish() as unknown as EncodedPass[];
    };
    const final = () => {
      const encoder = g.device.createCommandEncoder();
      const res = { uniformBuffer: {}, statsBuffer: {}, toneLutView: {} } as never;
      tex.final(encoder, g, ai, {} as GPUTextureView, res);
      return (encoder.finish() as unknown as EncodedPass[])[0]!;
    };
    return { g, ai, tex, encode, final };
  }
  /** The first frame of `model`. */
  async function firstFrame(model: AiModel) {
    const run = await frames(model);
    return { ...run, passes: run.encode() };
  }

  const PATHS = EACH_MODEL.flatMap(([id, m]) => [
    [`${id}, fragment`, m, false] as const,
    [`${id}, compute`, m, true] as const,
  ]);
  it.each(PATHS)('%s: each layer reads the maps the previous one wrote', async (_name, model, compute) => {
    if (compute) f16();
    const { passes } = await firstFrame(model);
    const prepass = passes[0]!;
    const layers = layersOf(model, passes);
    const ycc = compute ? 'uhdr-ai-ycc-1' : 'uhdr-ai-ycc';
    expect(writes(prepass)).toEqual([ycc]);
    expect(layers.map((p) => p.kind)).toEqual(Array(model.mid + 3).fill(compute ? 'compute' : 'render'));
    const g = aiGroups(model);
    const map = (name: string) => Array.from({ length: g }, (_, i) => `uhdr-ai-${name}-${i}`);
    const chain = [map('f0'), ...Array.from({ length: model.mid + 1 }, (_, i) => map(i % 2 === 0 ? 'a' : 'b'))];
    layers.forEach((p, k) => {
      const skip = k === model.mid + 2 && !compute ? map('f0') : []; // the fragment layout binds it, read or not
      expect(reads(p), `layer ${k} reads`).toEqual(k === 0 ? [] : [...chain[k - 1]!, ...skip].sort());
      expect(writes(p), `layer ${k} writes`).toEqual(k === model.mid + 2 ? ['uhdr-ai-out'] : chain[k]);
    });
    expect(layers[0]!.bound[B.PREPASS]).toBe(ycc);
    expect(layers.at(-1)!.bound[B.PREPASS]).toBe(ycc);
  });

  it('schedules the 32x8 tiles, then dispatches each layer over the whole tile grid, in one pass', async () => {
    f16();
    const model = AI_MODELS[1]!; // c2f12: l0, three hidden layers, last
    const { passes, tex } = await firstFrame(model);
    expect(passes.map((p) => p.kind)).toEqual(['render', 'compute']);
    const [classify, dilate, ring, ...layers] = passes[1]!.calls;
    // 1920x1080 is 60 x 135 tiles; the scheduler's later steps take one tile per invocation, 64 to a workgroup.
    expect([classify!.counts, dilate!.counts, ring!.counts]).toEqual([
      [60, 135],
      [127, 1],
      [127, 1],
    ]);
    // In the tiles' own order: every layer covers the grid and picks its tiles by their flags.
    expect(layers.map((c) => [c.counts, c.buffers[B.TILE_FLAGS]])).toEqual(
      Array.from({ length: 6 }, () => [[60, 135], 'uhdr-ai-tileFlags']),
    );
    expect(ring!.buffers[B.TILE_FLAGS]).toBe('uhdr-ai-tileFlags');
    expect(layers.at(-1)!.textures[B.AI_STORE]).toBe('uhdr-ai-out');
    // One AI stage, scheduling included.
    expect(passes.flatMap((p, i) => (p.timestamps ? [[i, p.timestamps]] : []))).toEqual([
      [0, 'ai begin'],
      [1, 'ai end'],
    ]);
    const size = (name: string) => fd.live().find((o) => o.label === `uhdr-ai-${name}`)!.width;
    expect(['summary', 'tileClass', 'tileFlags', 'sparse'].map(size)).toEqual([32400, 32400, 32400, 16]);
    tex.release();
    expect(fd.live().filter((o) => o.label.startsWith('uhdr-ai'))).toEqual([]);
  });

  /** The last parameters written for the tile scheduler. */
  const sparseParams = () => {
    const write = fd.writes.filter((w) => (w.buffer as { label: string }).label === 'uhdr-ai-sparse').at(-1)!;
    return Array.from(write.data as Uint32Array);
  };

  it('compares each frame with the one before it, through two prepass textures that swap', async () => {
    f16();
    const { tex, encode, final } = await frames(AI_MODELS[0]!);
    const seen = () => {
      const passes = encode();
      const classify = passes[1]!.calls[0]!.textures;
      return {
        drawn: passes[0]!.target,
        compared: [classify[B.PREPASS], classify[B.PREPASS_PREV]],
        chroma: final().bound[B.PREPASS],
        forceFull: sparseParams()[2],
      };
    };
    const [a, b] = ['uhdr-ai-ycc-0', 'uhdr-ai-ycc-1'];
    expect(seen()).toEqual({ drawn: b, compared: [b, a], chroma: b, forceFull: 1 }); // nothing to compare with
    expect(sparseParams()).toEqual([60, 135, 1, 0]); // tiles, forceFull
    expect(seen()).toEqual({ drawn: a, compared: [a, b], chroma: a, forceFull: 0 });
    expect(seen()).toEqual({ drawn: b, compared: [b, a], chroma: b, forceFull: 0 });
    tex.resetTemporal();
    expect(final().bound[B.PREPASS]).toBe(b); // the picture that is there is still shown
    expect(seen()).toMatchObject({ forceFull: 1 });
    expect(seen()).toMatchObject({ forceFull: 0 });
    tex.release();
    expect(seen()).toMatchObject({ forceFull: 1 });
  });

  it('lets compute shaders write the maps, and frees them', async () => {
    f16();
    const { tex } = await firstFrame(AI_MODELS[0]!);
    const storage = (label: string) => !!(fd.live().find((o) => o.label === label)!.usage! & 8);
    expect(['uhdr-ai-ycc-0', 'uhdr-ai-f0-0', 'uhdr-ai-a-0', 'uhdr-ai-b-0', 'uhdr-ai-out'].map(storage)).toEqual([
      false, // rgb10a2unorm cannot be a storage texture
      true,
      true,
      true,
      true,
    ]);
    tex.release();
  });

  const textureOf = (label: string) => fd.live().find((o) => o.label === label)!;
  const finalPipeline = () => fd.pipelines.find((p) => p.label === 'uhdr-ai-final')!;
  const STORED = 4 | 8; // TEXTURE_BINDING | STORAGE_BINDING: nothing renders into a compute network's textures

  it('with r16float storage the doubled luma is a 2W x 2H texture that the final pass samples', async () => {
    f16();
    adapter!.features.add('texture-formats-tier1');
    await firstFrame(AI_MODELS[0]!);
    expect(textureOf('uhdr-ai-out')).toMatchObject({ format: 'r16float', width: 3840, height: 2160, usage: STORED });
    for (const map of ['f0-0', 'a-0', 'b-0'])
      expect(textureOf(`uhdr-ai-${map}`)).toMatchObject({ format: 'rgba16float', width: 1920, usage: STORED });
    expect(finalPipeline().entryPoints).toEqual(['vs_main', 'fs_final_ai_r16']);
  });

  it('without r16float storage it stays at the source size, four samples per texel', async () => {
    f16();
    await firstFrame(AI_MODELS[0]!);
    expect(textureOf('uhdr-ai-out')).toMatchObject({ format: 'rgba16float', width: 1920, usage: STORED });
    expect(finalPipeline().entryPoints).toEqual(['vs_main', 'fs_final_ai']);
  });

  it('the fragment passes keep the rgba16float output, r16float storage or not', async () => {
    adapter!.features = new Set(['texture-formats-tier1']);
    await firstFrame(AI_MODELS[0]!);
    expect(textureOf('uhdr-ai-out')).toMatchObject({ format: 'rgba16float', width: 1920 });
    expect(finalPipeline().entryPoints).toEqual(['vs_main', 'fs_final_ai']);
  });

  it('without shader-f16 the maps are render targets only', async () => {
    await firstFrame(AI_MODELS[0]!);
    for (const o of fd.live().filter((t) => t.kind === 'texture')) expect(o.usage! & 8, o.label).toBe(0);
  });

  it('draws the AI final pass in the canvas format (8-bit where there is no float canvas)', async () => {
    const { gpu } = await load();
    const g = await gpu.getGPU();
    g.canvasFormat = 'bgra8unorm';
    fd.pipelines.length = 0;
    await gpu.ensureAi(g, AI_MODELS[0]!);
    expect(fd.pipelines.find((p) => p.entryPoints.includes('fs_final_ai'))!.formats).toEqual(['bgra8unorm']);
  });

  it('builds a model once while it is pending, and keeps a failure for the device', async () => {
    const { gpu } = await load();
    const g = await gpu.getGPU();
    const model = AI_MODELS[0]!;
    fd.failNext.pipeline = new Error('out of memory');
    const failed = gpu.ensureAi(g, model);
    expect(gpu.ensureAi(g, model)).toBe(failed); // pending: the same build, not a second one
    await expect(failed).rejects.toThrow('out of memory');
    expect(g.builds.size).toBe(0);
    expect(g.ai.size).toBe(0);
    const pipelines = fd.pipelines.length;
    await expect(gpu.ensureAi(g, model)).rejects.toThrow('out of memory'); // kept for the device: not built again
    expect(fd.pipelines.length).toBe(pipelines);
    const other = AI_MODELS[1]!;
    await gpu.ensureAi(g, other); // another model is its own build
    expect(g.ai.has(other.id)).toBe(true);
  });

  it('MicroSR: one pipeline, built once; a failure is kept for the device, and a new device builds it', async () => {
    const { gpu } = await load();
    const lost = await gpu.getGPU();
    fd.failNext.pipeline = new Error('nope');
    await expect(gpu.ensureMicro(lost, MICRO_MODEL)).rejects.toThrow('nope');
    await expect(gpu.ensureMicro(lost, MICRO_MODEL)).rejects.toThrow('nope');
    expect(lost.builds.size).toBe(0);
    const lostFd = fd;
    fd = fakeDevice();
    lostFd.lose('reset');
    await new Promise((r) => setTimeout(r, 0));
    const g = await gpu.getGPU();
    expect(g).not.toBe(lost);
    fd.pipelines.length = 0;
    await Promise.all([gpu.ensureMicro(g, MICRO_MODEL), gpu.ensureMicro(g, MICRO_MODEL)]);
    expect(g.micro.get(MICRO_MODEL.hid)!.fast).toBeNull(); // no shader-f16: the fragment pass
    expect(fd.pipelines).toMatchObject([
      { label: 'uhdr-micro', entryPoints: ['vs_main', `fs_easu_micro_${MICRO_MODEL.hid}`] },
    ]);
    expect(g.micro.get(MICRO_MODEL.hid)).toBeTruthy();
  });
});

describe('ensureMicro with shader-f16', () => {
  async function build(prepare?: () => void) {
    adapter!.features = new Set(['shader-f16']);
    const { gpu } = await load();
    const g = await gpu.getGPU();
    fd.pipelines.length = 0;
    fd.objects.length = 0;
    prepare?.();
    await gpu.ensureMicro(g, MICRO_MODEL);
    return g.micro.get(MICRO_MODEL.hid)!;
  }

  it('builds the prepass, the f16 luma pass into r16float and the final pass, with no weights buffer', async () => {
    const micro = await build();
    expect(micro.fragment).toBeNull();
    expect(micro.fast).not.toBeNull();
    expect(fd.pipelines.map((p) => [p.entryPoints.at(-1), ...p.formats]).sort()).toEqual([
      ['fs_final_micro', 'rgba16float'],
      [`fs_micro_luma_${MICRO_MODEL.hid}`, 'r16float'],
      ['fs_ycc_prepass', 'rgb10a2unorm'],
    ]);
    expect(fd.pipelines.find((p) => p.formats[0] === 'r16float')!.code).toContain('enable f16;');
    expect(fd.objects).toEqual([]);
  });

  it('falls back to the fragment pass when the driver refuses the f16 module', async () => {
    const micro = await build(() => {
      fd.refuse = (code) => (code.startsWith('enable f16;') ? 'no f16 here' : undefined);
    });
    expect(micro.fast).toBeNull();
    expect(micro.fragment).not.toBeNull();
    expect(console.warn).toHaveBeenCalled();
  });
});

it('the WGSL has the vertex entry point every pass uses', () => {
  expect(WGSL).toMatch(/\bfn\s+vs_main\s*\(/);
});
