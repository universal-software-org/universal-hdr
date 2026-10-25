// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { loadAssets } from './assets';
import { errMessage } from '../shared/errors';
import type { GpuInfo } from '../shared/types';
import { createAiGpu } from './ai';
import type { AiGpu } from './ai';
import { aiShape } from './aimath';
import type { AiModel, MicroModel } from './aimath';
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
  module: GPUShaderModule;
  /** Canvas format the final pass renders to: rgba16float where supported (HDR), else the preferred 8-bit format (Firefox: SDR only). */
  canvasFormat: GPUTextureFormat;
  /** AI upscaler pipelines per network shape (`aiShape`); a shape is added by `ensureAi` (lazily, only when a model of it is wanted). */
  ai: Map<string, AiGpu>;
  /** The builds in progress, by shape: a second ask for one waits for it. */
  aiPending: Map<string, Promise<void>>;
  /** MicroSR (Lite) pipelines per hidden width; added by `ensureMicro` the first time Lite is wanted. */
  micro: Map<number, MicroGpu>;
  microPending: Map<number, Promise<void>>;
  layoutEasu: GPUBindGroupLayout;
  layoutFinal: GPUBindGroupLayout;
  layoutClean: GPUBindGroupLayout;
  layoutCompute: GPUBindGroupLayout;
  /** Tone-map LUT build (`cs_tone_lut`): the uniforms and the storage texture the table is written to. */
  layoutToneLut: GPUBindGroupLayout;
  sampler: GPUSampler;
  easuPipeline: GPURenderPipeline;
  finalPipeline: GPURenderPipeline;
  cleanPipeline: GPURenderPipeline;
  histPipeline: GPUComputePipeline;
  statsPipeline: GPUComputePipeline;
  toneLutPipeline: GPUComputePipeline;
}

// GPU singleton (one per frame)
let gpuPromise: Promise<GpuState> | null = null;
let gpuState: GpuState | null = null; // resolved singleton
/** Devices whose `lost` has resolved: one lost while the pipelines were still being built must not become the singleton. */
const lostDevices = new WeakSet<GPUDevice>();
let gpuErrorMsg: string | null = null;
let adapterInfoCache: GpuInfo | null = null;

export const gpuStatus = {
  get error(): string | null {
    return gpuErrorMsg;
  },
  set error(v: string | null) {
    gpuErrorMsg = v;
  },
  get adapterInfo(): GpuInfo | null {
    return adapterInfoCache;
  },
};

type LegacyAdapter = GPUAdapter & { requestAdapterInfo?: () => Promise<GPUAdapterInfo> };

async function createGPU(): Promise<GpuState> {
  // On battery ask for the integrated GPU (a hybrid laptop's discrete GPU would wake up and receive every decoded frame over PCIe). The device
  // is created once, so this only reflects the state at start; plugged in or unknown keeps the fast GPU.
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: state.power === 'battery' ? 'low-power' : 'high-performance',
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
  adapterInfoCache = info
    ? {
        vendor: info.vendor || '',
        architecture: info.architecture || '',
        device: info.device || '',
        description: info.description || '',
      }
    : { vendor: '', architecture: '', device: '', description: '' };

  const wantTiming = timingRequested() && adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice(wantTiming ? { requiredFeatures: ['timestamp-query'] } : undefined);
  // Watched from the start: building the pipelines can succeed on a device that is already lost.
  void device.lost.then((lostInfo) => {
    lostDevices.add(device);
    if (gpuState?.device !== device) return; // still being set up: getGPU sees lostDevices and fails instead
    gpuState = null;
    gpuPromise = null;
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

  let canvasFormat: GPUTextureFormat = 'rgba16float';
  try {
    // Firefox throws on rgba16float canvases (bug 1834395): probe on a scratch canvas and fall back to the 8-bit preferred format.
    const probe = document.createElement('canvas').getContext('webgpu');
    probe?.configure({ device, format: canvasFormat, alphaMode: 'opaque' });
    probe?.unconfigure();
  } catch {
    canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  }

  const FRAGMENT = GPUShaderStage.FRAGMENT;
  const layoutEasu = device.createBindGroupLayout({
    label: 'uhdr-easu-layout',
    entries: [
      { binding: 0, visibility: FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: FRAGMENT, externalTexture: {} },
      { binding: 5, visibility: FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    ],
  });
  const layoutClean = device.createBindGroupLayout({
    label: 'uhdr-clean-layout',
    entries: [
      { binding: 0, visibility: FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 2, visibility: FRAGMENT, externalTexture: {} },
      { binding: 6, visibility: FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
    ],
  });
  const COMPUTE = GPUShaderStage.COMPUTE;
  const layoutCompute = device.createBindGroupLayout({
    label: 'uhdr-compute-layout',
    entries: [
      { binding: 0, visibility: COMPUTE, buffer: { type: 'uniform' } },
      { binding: 3, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      { binding: 7, visibility: COMPUTE, buffer: { type: 'storage' } },
      { binding: 8, visibility: COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const layoutFinal = device.createBindGroupLayout({
    label: 'uhdr-final-layout',
    entries: [
      { binding: 0, visibility: FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 3, visibility: FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      { binding: 4, visibility: FRAGMENT, buffer: { type: 'read-only-storage' } },
      { binding: 10, visibility: FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
    ],
  });
  const layoutToneLut = device.createBindGroupLayout({
    label: 'uhdr-tonelut-layout',
    entries: [
      { binding: 0, visibility: COMPUTE, buffer: { type: 'uniform' } },
      {
        binding: 11,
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

  const [easuPipeline, finalPipeline, cleanPipeline, histPipeline, statsPipeline, toneLutPipeline] = await Promise.all([
    device.createRenderPipelineAsync({
      label: 'uhdr-easu',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutEasu] }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_easu', targets: [{ format: 'rgba16float' }] },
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
      label: 'uhdr-clean',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutClean] }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_clean', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list' },
    }),
    device.createComputePipelineAsync({
      label: 'uhdr-hist',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutCompute] }),
      compute: { module, entryPoint: 'cs_hist' },
    }),
    device.createComputePipelineAsync({
      label: 'uhdr-stats',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layoutCompute] }),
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
    module,
    canvasFormat,
    ai: new Map(),
    aiPending: new Map(),
    micro: new Map(),
    microPending: new Map(),
    layoutEasu,
    layoutFinal,
    layoutClean,
    layoutCompute,
    layoutToneLut,
    sampler,
    easuPipeline,
    finalPipeline,
    cleanPipeline,
    histPipeline,
    statsPipeline,
    toneLutPipeline,
  };

  return g;
}

export function getGPU(): Promise<GpuState> {
  if (gpuState) return Promise.resolve(gpuState);
  gpuPromise ??= (async () => {
    try {
      const g = await createGPU();
      if (lostDevices.has(g.device)) throw new Error('GPU device lost during setup');
      gpuState = g;
      gpuErrorMsg = null;
      return g;
    } catch (err) {
      gpuPromise = null; // the next call tries again
      gpuErrorMsg = errMessage(err);
      throw err;
    }
  })();
  return gpuPromise;
}

/** Starts building the AI pipelines for the shape of `model` (once per device and shape). Resolves when `g.ai` has them; rejects (and allows a retry) on failure. */
export function ensureAi(g: GpuState, model: AiModel): Promise<void> {
  const shape = aiShape(model);
  if (g.ai.has(shape)) return Promise.resolve();
  return once(g.aiPending, shape, async () => {
    g.ai.set(shape, await createAiGpu(g.device, g.module, model));
  });
}

/** Starts building the MicroSR pipeline of `model` (once per device and width). Resolves when `g.micro` has it; rejects (and allows a retry) on failure. */
export function ensureMicro(g: GpuState, model: MicroModel): Promise<void> {
  if (g.micro.has(model.hid)) return Promise.resolve();
  return once(g.microPending, model.hid, async () => {
    g.micro.set(model.hid, await createMicroGpu(g.device, g.module, model));
  });
}

/** Runs `build` unless one for `key` is in progress, which is returned instead; the key is free again once it settles. */
function once<K>(pending: Map<K, Promise<void>>, key: K, build: () => Promise<void>): Promise<void> {
  const running = pending.get(key);
  if (running) return running;
  const p = build().finally(() => pending.delete(key));
  pending.set(key, p);
  return p;
}
