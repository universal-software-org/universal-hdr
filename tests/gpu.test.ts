// @vitest-environment happy-dom
// The shared GPU device and pipelines (gpu.ts) and the lazily built AI and MicroSR pipelines (ai.ts, micro.ts), against a fake device
// that checks every entry point against the real WGSL (tests/fakegpu.ts).
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import WGSL from 'virtual:wgsl';
import WEIGHTS from 'virtual:ai-weights';
import { fakeDevice } from './fakegpu';
import type { FakeDevice } from './fakegpu';
import { AI_MAX_VEC4S, AI_MODELS, MICRO_MODEL, aiShape } from '../src/content/aimodels';

type GpuModule = typeof import('../src/content/gpu');
type StateModule = typeof import('../src/content/state');

let fd: FakeDevice;
let adapterOptions: GPURequestAdapterOptions[];
let deviceOptions: (GPUDeviceDescriptor | undefined)[];
let adapter: { info: Partial<GPUAdapterInfo>; features: Set<string>; requestDevice: ReturnType<typeof vi.fn> } | null;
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
      [
        'uhdr-easu',
        'uhdr-final',
        'uhdr-final-direct',
        'uhdr-hist',
        'uhdr-hist-direct',
        'uhdr-stats',
        'uhdr-tonelut',
      ].sort(),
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
  it.each(AI_MODELS.map((m) => [m.id, m] as const))(
    '%s: builds every layer with entry points that exist in the WGSL',
    async (_, model) => {
      const { gpu } = await load();
      const g = await gpu.getGPU();
      fd.pipelines.length = 0;
      await gpu.ensureAi(g, model);
      const ai = g.ai.get(aiShape(model))!;
      expect(ai.hidden).toHaveLength(model.mid + 1);
      expect(fd.pipelines).toHaveLength(model.mid + 4); // l0, the hidden layers, last, resample
      expect(ai.loaded).toBe(model.id);
      const upload = fd.writes.find((w) => w.buffer === ai.weights)!;
      expect(upload.data.byteLength).toBeLessThanOrEqual(AI_MAX_VEC4S * 16);
    },
  );

  it('builds a shape once while it is pending, and keeps a failure for the device', async () => {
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
    const other = AI_MODELS.find((m) => aiShape(m) !== aiShape(model))!;
    await gpu.ensureAi(g, other); // another shape is its own build
    expect(g.ai.has(aiShape(other))).toBe(true);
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
    expect(fd.pipelines).toMatchObject([
      { label: 'uhdr-micro', entryPoints: ['vs_main', `fs_easu_micro_${MICRO_MODEL.hid}`] },
    ]);
    expect(g.micro.get(MICRO_MODEL.hid)).toBeTruthy();
  });
});

it('the WGSL has the vertex entry point every pass uses', () => {
  expect(WGSL).toMatch(/\bfn\s+vs_main\s*\(/);
});
