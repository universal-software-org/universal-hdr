// @vitest-environment happy-dom
// Shared GPU device lifecycle, capability probing, and AI/MicroSR pipeline build/fallback contracts.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import WGSL from 'virtual:wgsl';
import WEIGHTS from 'virtual:ai-weights';
import { fakeDevice } from './fakegpu';
import type { EncodedPass, FakeDevice } from './fakegpu';
import { AI_MODELS, MICRO_MODEL } from '../src/content/aimodels';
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
let noFloatCanvas: boolean;
let loseOnRequest: boolean;

async function load(): Promise<{ gpu: GpuModule; state: StateModule }> {
  vi.resetModules();
  (await import('../src/content/assets')).provideAssets({ wgsl: WGSL, weights: WEIGHTS });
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

describe('getGPU & releaseGPU lifecycle', () => {
  it('coalesces concurrent getGPU, releases cleanly, and destroys devices overtaken by releaseGPU', async () => {
    const { gpu } = await load();
    const [a, b] = await Promise.all([gpu.getGPU(), gpu.getGPU()]);
    expect(a).toBe(b);
    const first = fd;
    fd = fakeDevice();
    gpu.releaseGPU();
    expect(gpu.holdsGPU()).toBe(false);
    expect(first.device.destroy).toHaveBeenCalledOnce();

    // Release while setup is pending destroys the stale device and leaves a newer setup intact
    const stale = gpu.getGPU();
    gpu.releaseGPU();
    let grant!: () => void;
    adapter!.requestDevice
      .mockReturnValueOnce(Promise.resolve(fd.device))
      .mockReturnValueOnce(new Promise((r) => (grant = () => r(fd.device))));
    const current = gpu.getGPU();
    await expect(stale).rejects.toThrow('GPU released during setup');
    expect(gpu.getGPU()).toBe(current);
    await Promise.resolve();
    await Promise.resolve();
    grant();
    await current;
    expect(gpu.gpuStatus.error).toBeNull();
  });

  it('destroys device on compile/setup error, drops device lost during setup, and notifies overlays on loss', async () => {
    const { gpu, state } = await load();
    fd.refuse = () => 'bad wgsl';
    await expect(gpu.getGPU()).rejects.toThrow('bad wgsl');
    expect(fd.device.destroy).toHaveBeenCalledOnce();

    fd = fakeDevice();
    loseOnRequest = true;
    await expect(gpu.getGPU()).rejects.toThrow(/lost/i);
    expect(gpu.holdsGPU()).toBe(false);

    fd = fakeDevice();
    const g = await gpu.getGPU();
    const onDeviceLost = vi.fn();
    state.overlays.add({ onDeviceLost } as never);
    const lostFd = fd;
    fd = fakeDevice();
    lostFd.lose('reset');
    await Promise.resolve();
    await Promise.resolve();
    expect(onDeviceLost).toHaveBeenCalledOnce();
    expect(await gpu.getGPU()).not.toBe(g);
  });

  it('selects powerPreference, bgra8unorm fallback, and f16/subgroups/tier1 capabilities', async () => {
    const { gpu, state } = await load();
    state.state.power = 'battery';
    noFloatCanvas = true;
    adapter!.features = new Set(['shader-f16', 'subgroups', 'subgroup-size-control', 'texture-formats-tier1']);
    adapter!.info = { ...adapter!.info, subgroupMinSize: 32, subgroupMaxSize: 32 };
    adapter!.limits = { maxTextureDimension2D: 16384 };
    const g = await gpu.getGPU();
    expect(adapterOptions.at(-1)?.powerPreference).toBe('low-power');
    expect(g.canvasFormat).toBe('bgra8unorm');
    expect(g.hasF16).toBe(true);
    expect(g.hasSubgroupSize32).toBe(true);
    expect(g.hasFormatsTier1).toBe(true);
    expect(deviceOptions.at(-1)?.requiredLimits?.maxTextureDimension2D).toBe(16384);

    // Subgroup min > 32 disables SIMD32
    gpu.releaseGPU();
    fd = fakeDevice();
    adapter!.info = { ...adapter!.info, subgroupMinSize: 64, subgroupMaxSize: 64 };
    expect((await gpu.getGPU()).hasSubgroupSize32).toBe(false);
  });
});

describe('ensureAi & ensureMicro caching and fallbacks', () => {
  it('coalesces pending builds, caches per-device failures, and destroys weights buffer on failure', async () => {
    const { gpu } = await load();
    const g = await gpu.getGPU();
    const model = AI_MODELS[0]!;
    fd.refuse = (_, entry) => (entry.startsWith('fs_ai_') ? 'no pipeline' : undefined);
    const p1 = gpu.ensureAi(g, model);
    expect(gpu.ensureAi(g, model)).toBe(p1);
    await expect(p1).rejects.toThrow('no pipeline');
    expect(fd.objects.filter((o) => o.label === 'uhdr-ai-weights').every((o) => o.destroyed)).toBe(true);
    const count = fd.pipelines.length;
    await expect(gpu.ensureAi(g, model)).rejects.toThrow('no pipeline');
    expect(fd.pipelines.length).toBe(count);

    fd.refuse = (_, entry) => (entry.startsWith('fs_easu_micro') ? 'no micro' : undefined);
    await expect(gpu.ensureMicro(g, MICRO_MODEL)).rejects.toThrow('no micro');
    expect(fd.objects.filter((o) => o.label === 'uhdr-micro-weights').every((o) => o.destroyed)).toBe(true);
  });

  it('falls back from f16 compute/micro to fragment pipelines without poisoning buildFailures', async () => {
    adapter!.features = new Set(['shader-f16', 'subgroups', 'texture-formats-tier1']);
    adapter!.info = { ...adapter!.info, subgroupMinSize: 32, subgroupMaxSize: 32 };
    const { gpu } = await load();
    const g = await gpu.getGPU();
    fd.refuse = (code) => (code.startsWith('enable f16;') ? 'no f16' : undefined);

    await gpu.ensureAi(g, AI_MODELS[0]!);
    const ai = g.ai.get(AI_MODELS[0]!.id)!;
    expect(ai.compute).toBeNull();
    expect(ai.fragment).toBeTruthy();
    expect(g.buildFailures.size).toBe(0);

    await gpu.ensureMicro(g, MICRO_MODEL);
    const micro = g.micro.get(MICRO_MODEL.hid)!;
    expect(micro.fast).toBeNull();
    expect(micro.fragment).toBeTruthy();
  });

  it('keeps f16 compute without r16float storage when r16float storage fails', async () => {
    adapter!.features = new Set(['shader-f16', 'texture-formats-tier1']);
    const { gpu } = await load();
    const g = await gpu.getGPU();
    fd.refuse = (code) => (code.includes('texture_storage_2d<r16float') ? 'no r16' : undefined);
    await gpu.ensureAi(g, AI_MODELS[0]!);
    const ai = g.ai.get(AI_MODELS[0]!.id)!;
    expect(ai.compute?.r16).toBe(false);
    expect(ai.fragment).toBeNull();
  });

  it('compares each frame with the one before it through swapping prepass textures, and resets forceFull on resetTemporal/release', async () => {
    adapter!.features = new Set(['shader-f16']);
    const { gpu } = await load();
    const g = await gpu.getGPU();
    const model = AI_MODELS[0]!;
    await gpu.ensureAi(g, model);
    const ai = g.ai.get(model.id)!;
    const { AiTextures } = await import('../src/content/ai');
    const tex = new AiTextures();
    const sparseParams = () =>
      Array.from(
        fd.writes.filter((w) => (w.buffer as { label: string }).label === 'uhdr-ai-sparse').at(-1)!.data as Uint32Array,
      );
    const seen = () => {
      const enc = g.device.createCommandEncoder();
      tex.encode(enc, g, ai, {} as GPUExternalTexture, 1920, 1080);
      const passes = enc.finish() as unknown as EncodedPass[];
      const classify = passes[1]!.calls[0]!.textures;
      const fEnc = g.device.createCommandEncoder();
      tex.final(fEnc, g, ai, {} as GPUTextureView, { uniformBuffer: {}, statsBuffer: {}, toneLutView: {} } as never);
      const fin = (fEnc.finish() as unknown as EncodedPass[])[0]!;
      return {
        drawn: passes[0]!.target,
        compared: [classify[B.PREPASS], classify[B.PREPASS_PREV]],
        chroma: fin.bound[B.PREPASS],
        forceFull: sparseParams()[2],
      };
    };
    const [a, b] = ['uhdr-ai-ycc-0', 'uhdr-ai-ycc-1'];
    expect(seen()).toEqual({ drawn: b, compared: [b, a], chroma: b, forceFull: 1 });
    expect(seen()).toEqual({ drawn: a, compared: [a, b], chroma: a, forceFull: 0 });
    expect(seen()).toEqual({ drawn: b, compared: [b, a], chroma: b, forceFull: 0 });
    tex.resetTemporal();
    expect(seen()).toMatchObject({ forceFull: 1 });
    expect(seen()).toMatchObject({ forceFull: 0 });
    tex.release();
    expect(seen()).toMatchObject({ forceFull: 1 });
  });
});
