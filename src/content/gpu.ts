// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { B } from './bindings';
import { loadAssets } from './assets';
import { errMessage } from '../shared/errors';
import { probeHdrCanvas } from '../shared/canvasprobe';
import { onBattery } from '../shared/power';
import type { GpuInfo } from '../shared/types';
import { createAiGpu } from './ai';
import type { AiGpu } from './ai';
import type { AiModel, MicroModel } from './aimodels';
import { GpuTimer, timingRequested } from './gputimer';
import { createMicroGpu } from './micro';
import type { MicroGpu } from './micro';
import { state } from './state';
import { MAX_GPU_ERROR_LOGS, overlays } from './state';

export interface GpuState {
  adapter: GPUAdapter;
  device: GPUDevice;
  /** Per-stage GPU timing, only when the page opted in (`gputimer.ts`) and the adapter supports `timestamp-query`. */
  timer: GpuTimer | null;
  /** Whether the device has `shader-f16`: the AI networks then run as compute passes (aicompute.ts), else as fragment passes. */
  hasF16: boolean;
  /** Whether those passes may ask for SIMD32 (`subgroups`, `subgroup-size-control`, and subgroups that wide). */
  hasSubgroupSize32: boolean;
  /** Whether `r16float` can be a storage texture (`texture-formats-tier1`): the compute network then writes its output at 2W x 2H. */
  hasFormatsTier1: boolean;
  module: GPUShaderModule;
  /** Canvas format the final pass renders to: rgba16float where supported (HDR), else the preferred 8-bit format (Firefox: SDR only). */
  canvasFormat: GPUTextureFormat;
  /** AI upscaler pipelines per model id; a model is added by `ensureAi` (lazily, only when it is wanted). */
  ai: Map<string, AiGpu>;

  /** MicroSR (Lite) pipelines per hidden width; added by `ensureMicro` the first time Lite is wanted. */
  micro: Map<number, MicroGpu>;
  /** The lazy pipeline builds in progress, by buildKey: a second ask for one gets the same build. */
  builds: Map<string, Promise<void>>;
  /** Why a lazy build failed on this device, by buildKey: it is not tried again on it (a new device starts with none). */
  buildFailures: Map<string, string>;
  layoutEasu: GPUBindGroupLayout;
  layoutFinal: GPUBindGroupLayout;
  layoutFinalDirect: GPUBindGroupLayout;
  layoutCompute: GPUBindGroupLayout;
  layoutStats: GPUBindGroupLayout;
  /** Tone-map LUT build (`cs_tone_lut`): the uniforms and the storage texture the table is written to. */
  layoutToneLut: GPUBindGroupLayout;
  sampler: GPUSampler;
  easuPipeline: GPURenderPipeline;
  thumbPipeline: GPURenderPipeline;
  finalPipeline: GPURenderPipeline;
  finalDirectPipeline: GPURenderPipeline;
  histPipeline: GPUComputePipeline;
  statsPipeline: GPUComputePipeline;
  toneLutPipeline: GPUComputePipeline;
}

const gpu = {
  promise: null as Promise<GpuState> | null,
  state: null as GpuState | null,
  generation: 0, // bumped by releaseGPU: a device still being set up then is not kept
  /** Devices whose `lost` has resolved: one lost while the pipelines were still being built must not become the singleton. */
  lostDevices: new WeakSet<GPUDevice>(),
  error: null as string | null,
  adapterInfo: null as GpuInfo | null,
  hasF16: false,
};

export const gpuStatus = {
  get error(): string | null {
    return gpu.error;
  },
  set error(v: string | null) {
    gpu.error = v;
  },
  get adapterInfo(): GpuInfo | null {
    return gpu.adapterInfo;
  },
  get hasF16(): boolean {
    return gpu.hasF16;
  },
};

type LegacyAdapter = GPUAdapter & { requestAdapterInfo?: () => Promise<GPUAdapterInfo> };

async function createGPU(): Promise<GpuState> {
  // On battery ask for the integrated GPU (a hybrid laptop's discrete GPU would wake up and receive every decoded frame over PCIe). The device
  // is created once, so this only reflects the state at start (the content script reads the battery first); unknown counts as battery, as
  // for the battery settings.
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: onBattery(state.power) ? 'low-power' : 'high-performance',
  });
  if (!adapter) throw new Error('No WebGPU adapter available');
  let info: GPUAdapterInfo | null = null;
  try {
    // requestAdapterInfo() is the pre-adapter.info API; it is absent from current typings, hence the cast.
    const legacy = adapter as LegacyAdapter;
    info = adapter.info || (legacy.requestAdapterInfo ? await legacy.requestAdapterInfo() : null);
  } catch {
    /* ignore */
  }
  gpu.adapterInfo = info
    ? {
        vendor: info.vendor || '',
        architecture: info.architecture || '',
        device: info.device || '',
        description: info.description || '',
      }
    : { vendor: '', architecture: '', device: '', description: '' };

  const wantTiming = timingRequested() && adapter.features.has('timestamp-query');
  // Optional: they only make the AI upscaler cheaper.
  const extras = ['shader-f16', 'subgroups', 'subgroup-size-control', 'texture-formats-tier1'].filter((f) =>
    adapter.features.has(f),
  );
  // The cast: TypeScript's DOM lib does not list every feature name yet.
  const features = [...(wantTiming ? ['timestamp-query'] : []), ...extras] as GPUFeatureName[];
  // Above the default of 8192: the r16float AI output is twice the video's size (ai.ts aiFits).
  const maxTexture = adapter.limits.maxTextureDimension2D;
  const wanted: GPUDeviceDescriptor = {
    ...(features.length ? { requiredFeatures: features } : {}),
    ...(maxTexture > 8192 ? { requiredLimits: { maxTextureDimension2D: maxTexture } } : {}),
  };
  const device = await adapter.requestDevice(Object.keys(wanted).length ? wanted : undefined);
  const caps = {
    hasF16: extras.includes('shader-f16'),
    hasSubgroupSize32:
      extras.includes('subgroups') &&
      extras.includes('subgroup-size-control') &&
      (info?.subgroupMinSize ?? 32) <= 32 &&
      (info?.subgroupMaxSize ?? 32) >= 32,
    hasFormatsTier1: extras.includes('texture-formats-tier1'),
  };
  gpu.hasF16 = caps.hasF16;
  try {
    return await buildGPU(adapter, device, wantTiming, caps);
  } catch (err) {
    device.destroy(); // nothing else holds it yet, and nothing would ever destroy it
    throw err;
  }
}

/** The shader module, layouts and pipelines on a device that createGPU has just been handed. */
async function buildGPU(
  adapter: GPUAdapter,
  device: GPUDevice,
  wantTiming: boolean,
  caps: Pick<GpuState, 'hasF16' | 'hasSubgroupSize32' | 'hasFormatsTier1'>,
): Promise<GpuState> {
  // Watched from the start: building the pipelines can succeed on a device that is already lost.
  void device.lost.then((lostInfo) => {
    gpu.lostDevices.add(device);
    if (gpu.state?.device !== device) return; // still being set up: getGPU sees lostDevices and fails instead
    gpu.state = null;
    gpu.promise = null;
    console.warn('[Universal HDR] GPU device lost:', lostInfo && lostInfo.message);
    for (const ov of Array.from(overlays)) ov.onDeviceLost();
  });
  let errorLogs = 0;
  device.addEventListener('uncapturederror', (ev) => {
    if (errorLogs >= MAX_GPU_ERROR_LOGS) return;
    errorLogs += 1;
    console.warn('[Universal HDR] WebGPU error:', ev.error && ev.error.message);
  });

  const module = device.createShaderModule({ label: 'uhdr', code: (await loadAssets()).wgsl });
  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter((m) => m.type === 'error');
  if (errors.length) {
    throw new Error('WGSL compile error: ' + errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; '));
  }

  // Without a float canvas (Firefox, bug 1834395) the final pass renders to the 8-bit preferred format: SDR only.
  const probe = probeHdrCanvas(device);
  const canvasFormat: GPUTextureFormat =
    probe.float || probe.noContext ? 'rgba16float' : navigator.gpu.getPreferredCanvasFormat();

  const FRAGMENT = GPUShaderStage.FRAGMENT;
  const layoutEasu = device.createBindGroupLayout({
    label: 'uhdr-easu-layout',
    entries: [
      { binding: B.UNIFORMS, visibility: FRAGMENT, buffer: { type: 'uniform' } },
      { binding: B.SAMPLER, visibility: FRAGMENT, sampler: { type: 'filtering' } },
      { binding: B.EXTERNAL, visibility: FRAGMENT, externalTexture: {} },
    ],
  });
  const COMPUTE = GPUShaderStage.COMPUTE;
  const layoutCompute = device.createBindGroupLayout({
    label: 'uhdr-compute-layout',
    entries: [
      { binding: B.MID, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      { binding: B.HIST, visibility: COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const layoutStats = device.createBindGroupLayout({
    label: 'uhdr-stats-layout',
    entries: [
      { binding: B.UNIFORMS, visibility: COMPUTE, buffer: { type: 'uniform' } },
      { binding: B.HIST, visibility: COMPUTE, buffer: { type: 'storage' } },
      { binding: B.STATS_RW, visibility: COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const layoutFinal = device.createBindGroupLayout({
    label: 'uhdr-final-layout',
    entries: [
      { binding: B.UNIFORMS, visibility: FRAGMENT, buffer: { type: 'uniform' } },
      { binding: B.SAMPLER, visibility: FRAGMENT, sampler: { type: 'filtering' } },
      { binding: B.MID, visibility: FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      { binding: B.STATS, visibility: FRAGMENT, buffer: { type: 'read-only-storage' } },
      { binding: B.TONE_LUT, visibility: FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
    ],
  });
  const layoutFinalDirect = device.createBindGroupLayout({
    label: 'uhdr-final-direct-layout',
    entries: [
      { binding: B.UNIFORMS, visibility: FRAGMENT, buffer: { type: 'uniform' } },
      { binding: B.SAMPLER, visibility: FRAGMENT, sampler: { type: 'filtering' } },
      { binding: B.EXTERNAL, visibility: FRAGMENT, externalTexture: {} },
      { binding: B.STATS, visibility: FRAGMENT, buffer: { type: 'read-only-storage' } },
      { binding: B.TONE_LUT, visibility: FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
    ],
  });
  const layoutToneLut = device.createBindGroupLayout({
    label: 'uhdr-tonelut-layout',
    entries: [
      { binding: B.UNIFORMS, visibility: COMPUTE, buffer: { type: 'uniform' } },
      {
        binding: B.AI_IN,
        visibility: COMPUTE,
        storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
      },
    ],
  });

  const sampler = device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });

  const [
    easuPipeline,
    thumbPipeline,
    finalPipeline,
    finalDirectPipeline,
    histPipeline,
    statsPipeline,
    toneLutPipeline,
  ] = await Promise.all([
    device.createRenderPipelineAsync({
      label: 'uhdr-easu',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutEasu] }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_easu', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list' },
    }),
    device.createRenderPipelineAsync({
      label: 'uhdr-thumb',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutEasu] }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_thumb', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    }),
    device.createRenderPipelineAsync({
      label: 'uhdr-final',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutFinal] }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_final', targets: [{ format: canvasFormat }] },
      primitive: { topology: 'triangle-list' },
    }),
    device.createRenderPipelineAsync({
      label: 'uhdr-final-direct',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutFinalDirect] }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_final_direct', targets: [{ format: canvasFormat }] },
      primitive: { topology: 'triangle-list' },
    }),
    device.createComputePipelineAsync({
      label: 'uhdr-hist',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutCompute] }),
      compute: { module, entryPoint: 'cs_hist' },
    }),
    device.createComputePipelineAsync({
      label: 'uhdr-stats',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutStats] }),
      compute: { module, entryPoint: 'cs_stats' },
    }),
    device.createComputePipelineAsync({
      label: 'uhdr-tonelut',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutToneLut] }),
      compute: { module, entryPoint: 'cs_tone_lut' },
    }),
  ]);

  const g: GpuState = {
    adapter,
    device,
    timer: wantTiming ? new GpuTimer(device) : null,
    ...caps,
    module,
    canvasFormat,
    ai: new Map(),

    micro: new Map(),
    builds: new Map(),
    buildFailures: new Map(),
    layoutEasu,
    layoutFinal,
    layoutFinalDirect,
    layoutCompute,
    layoutStats,
    layoutToneLut,
    sampler,
    easuPipeline,
    thumbPipeline,
    finalPipeline,
    finalDirectPipeline,
    histPipeline,
    statsPipeline,
    toneLutPipeline,
  };

  return g;
}

export function getGPU(): Promise<GpuState> {
  if (gpu.state) return Promise.resolve(gpu.state);
  gpu.promise ??= (async () => {
    const gen = gpu.generation;
    try {
      const g = await createGPU();
      if (gen !== gpu.generation) {
        g.device.destroy();
        throw new Error('GPU released during setup');
      }
      if (gpu.lostDevices.has(g.device)) throw new Error('GPU device lost during setup');
      gpu.state = g;
      gpu.error = null;
      return g;
    } catch (err) {
      // A setup that was released meanwhile leaves alone what a newer one has put there.
      if (gen === gpu.generation) {
        gpu.promise = null; // the next call tries again
        gpu.error = errMessage(err);
      }
      throw err;
    }
  })();
  return gpu.promise;
}

/**
 * Destroys the device and everything on it (pipelines, weights), so that a page without overlays (or a copy that stopped) holds no GPU, and
 * a discrete GPU can power down. The next getGPU makes a new one. Callers make sure no overlay uses it any more.
 */
export function releaseGPU(): void {
  gpu.generation += 1;
  const g = gpu.state;
  gpu.state = null;
  gpu.promise = null;
  g?.device.destroy(); // its `lost` then resolves for a device that is no longer the singleton: no overlay hears of it
}

/** Whether a device is held (or being set up). */
export const holdsGPU = (): boolean => gpu.promise !== null || gpu.state !== null;

/** What names a lazy build in `builds` and `buildFailures`: the AI pipelines per model, the MicroSR one per hidden width. */
export const aiBuildKey = (model: AiModel): string => `ai:${model.id}`;
export const microBuildKey = (model: MicroModel): string => `micro:${model.hid}`;

/** Builds the AI pipelines of `model` (once per device and model). Resolves when `g.ai` has them; rejects on failure, which is kept. */
export function ensureAi(g: GpuState, model: AiModel): Promise<void> {
  if (g.ai.has(model.id)) return Promise.resolve();
  return once(g, aiBuildKey(model), async () => {
    const ai = await createAiGpu(g, model);
    g.ai.set(model.id, ai);
    // For the measurements (gputimer.ts): which path the times that follow are of.
    const path = ai.compute ? `compute f16${ai.compute.subgroup32 ? ', SIMD32' : ''}` : 'fragment';
    if (g.timer) console.info(`[Universal HDR] AI ${model.id}: ${path}`);
  });
}

/** Builds the MicroSR pipelines of `model` (once per device and width). Resolves when `g.micro` has it; rejects on failure, which is kept. */
export function ensureMicro(g: GpuState, model: MicroModel): Promise<void> {
  if (g.micro.has(model.hid)) return Promise.resolve();
  return once(g, microBuildKey(model), async () => {
    const micro = await createMicroGpu(g, model);
    g.micro.set(model.hid, micro);
    if (g.timer) console.info(`[Universal HDR] MicroSR ${model.id}: ${micro.fast ? 'f16 luma' : 'fragment'}`);
  });
}

/**
 * Runs `build` once per device: a build in progress is returned instead of starting another, and a failed one is not run again (every overlay
 * on the device sees it failed, so N videos do not make N failing builds).
 */
function once(g: GpuState, key: string, build: () => Promise<void>): Promise<void> {
  const failed = g.buildFailures.get(key);
  if (failed !== undefined) return Promise.reject(new Error(failed));
  const running = g.builds.get(key);
  if (running) return running;
  const p = build()
    .catch((err: unknown) => {
      g.buildFailures.set(key, errMessage(err));
      throw err;
    })
    .finally(() => g.builds.delete(key));
  g.builds.set(key, p);
  return p;
}
