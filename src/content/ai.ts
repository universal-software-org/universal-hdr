// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// AI upscaler (small luma doublers, see shared/ai/models.json). A prepass (`fs_ycc_prepass`) stores the source as YCbCr in a source-size
// rgb10a2unorm texture; `mid + 3` passes run the network on its luma, writing 8- to 16-channel feature maps as 2 to 4 rgba16float
// textures each, the last one the 2x2 depth-to-space samples of the doubled luma (plus the bicubic base for residual networks); then
// `fs_final_ai` resamples that, adds the prepass's chroma and does the final pass, straight to the canvas. Where `r16float` can be a
// storage texture, the compute network instead writes those samples as a 2W x 2H luma texture, which `fs_final_ai_r16` samples with
// hardware filtering.
// The network's passes are compute shaders in f16 with the weights baked in where the device has `shader-f16` (aicompute.ts), else
// fragment passes with the weights in a uniform buffer (shared/shaders_ai.wgsl, fs_ai_*). The compute passes only run on the 32x8 tiles
// that need it: a scheduler first compares each tile's source luma with the previous frame's (two prepass textures that swap) and
// flags which layers run on each tile.
import { errMessage } from '../shared/errors';
import { AI_TILE_GROUP, aiComputeEntries, aiComputeWgsl, aiDispatch, aiSparseWgsl } from './aicompute';
import { loadedAssets } from './assets';
import { AI_MAX_VEC4S, aiGroups, aiShape, decodeWeights } from './aimodels';
import type { AiModel } from './aimodels';
import type { GpuState } from './gpu';
import type { GpuTimer } from './gputimer';
import { B } from './bindings';
import { fullscreenPass } from './pass';

const FEATURE: GPUTextureFormat = 'rgba16float';
/** The doubled luma as one texel per sample (compute path with `texture-formats-tier1`). */
const LUMA2: GPUTextureFormat = 'r16float';
/** The source as YCbCr: 10 bits per channel hold the converted 8-bit video, in half the bytes of rgba16float. */
const PREPASS: GPUTextureFormat = 'rgb10a2unorm';

/** The network's layers on one path: L0, the hidden layers L1 .. L(mid + 1), the last one, and their bind-group layouts. */
interface AiNet<P> {
  layoutL0: GPUBindGroupLayout;
  layoutHidden: GPUBindGroupLayout;
  layoutLast: GPUBindGroupLayout;
  l0: P;
  hidden: P[];
  last: P;
}

/** The passes that flag which layers run on each tile of a frame (aicompute.ts aiSparseWgsl). */
interface AiScheduler {
  layoutClassify: GPUBindGroupLayout;
  layoutDilate: GPUBindGroupLayout;
  layoutRing: GPUBindGroupLayout;
  classify: GPUComputePipeline;
  dilate: GPUComputePipeline;
  ring: GPUComputePipeline;
}

/**
 * The network as compute passes. `r16`: the output is the r16float 2x luma (LUMA2) instead of four samples per source pixel. `flat`
 * writes the bicubic base of the tiles the network does not run on.
 */
type AiComputeNet = AiNet<GPUComputePipeline> & {
  subgroup32: boolean;
  r16: boolean;
  layoutFlat: GPUBindGroupLayout;
  flat: GPUComputePipeline;
  scheduler: AiScheduler;
};

/** Device-wide AI resources for one model, created lazily the first time it is wanted. Exactly one of `compute` and `fragment` is set. */
export interface AiGpu {
  model: AiModel;
  groups: number;
  layoutPrepass: GPUBindGroupLayout;
  layoutFinal: GPUBindGroupLayout;
  prepass: GPURenderPipeline;
  final: GPURenderPipeline;
  compute: AiComputeNet | null;
  fragment: (AiNet<GPURenderPipeline> & { weights: GPUBuffer }) | null;
}

/** What of the GpuState the AI resources are made from. */
type AiDevice = Pick<
  GpuState,
  'device' | 'module' | 'canvasFormat' | 'hasF16' | 'hasSubgroupSize32' | 'hasFormatsTier1'
>;

function weightsOf(model: AiModel): Float32Array {
  const b64 = loadedAssets().weights[model.id];
  if (!b64) throw new Error(`AI weights for ${model.id} are not bundled`);
  return decodeWeights(b64, model);
}

const range = (from: number, count: number) => Array.from({ length: count }, (_, i) => from + i);
const texture = (visibility: number, binding: number, sampleType: GPUTextureSampleType): GPUBindGroupLayoutEntry => ({
  binding,
  visibility,
  texture: { sampleType, viewDimension: '2d' },
});

/** A render pipeline drawing the fullscreen triangle into `targets` color targets of `format`. */
const renderPipeline = (
  g: AiDevice,
  label: string,
  layout: GPUBindGroupLayout,
  entryPoint: string,
  targets: number,
  format: GPUTextureFormat,
) =>
  g.device.createRenderPipelineAsync({
    label,
    layout: g.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    vertex: { module: g.module, entryPoint: 'vs_main' },
    fragment: { module: g.module, entryPoint, targets: Array.from({ length: targets }, () => ({ format })) },
    primitive: { topology: 'triangle-list' },
  });

async function createScheduler(g: AiDevice): Promise<AiScheduler> {
  const C = GPUShaderStage.COMPUTE;
  const buffer = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({
    binding,
    visibility: C,
    buffer: { type },
  });
  const params = buffer(B.SPARSE_PARAMS, 'uniform');
  const [summary, classes, flags] = [B.TILE_SUMMARY, B.TILE_CLASS, B.TILE_FLAGS].map((binding) =>
    buffer(binding, 'storage'),
  );
  const layout = (label: string, entries: GPUBindGroupLayoutEntry[]) =>
    g.device.createBindGroupLayout({ label, entries });
  const layoutClassify = layout('uhdr-ai-classify-layout', [
    params,
    texture(C, B.PREPASS, 'float'),
    texture(C, B.PREPASS_PREV, 'float'),
    summary!,
  ]);
  const layoutDilate = layout('uhdr-ai-dilate-layout', [params, summary!, classes!]);
  const layoutRing = layout('uhdr-ai-ring-layout', [params, classes!, flags!]);
  const module = g.device.createShaderModule({ label: 'uhdr-ai-tiles', code: aiSparseWgsl() });
  const pipeline = (bindGroupLayout: GPUBindGroupLayout, entryPoint: string) =>
    g.device.createComputePipelineAsync({
      label: `uhdr-ai-${entryPoint}`,
      layout: g.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
      compute: { module, entryPoint },
    });
  const [classify, dilate, ring] = await Promise.all([
    pipeline(layoutClassify, 'cs_ai_classify'),
    pipeline(layoutDilate, 'cs_ai_dilate'),
    pipeline(layoutRing, 'cs_ai_ring'),
  ]);
  return { layoutClassify, layoutDilate, layoutRing, classify, dilate, ring };
}

/** The compute + f16 network, or null when this device will not build it (the fragment passes then do the work). */
async function createComputeNet(g: AiDevice, model: AiModel): Promise<AiGpu['compute']> {
  const C = GPUShaderStage.COMPUTE;
  const groups = aiGroups(model);
  const inputs = range(B.AI_IN, groups).map((b) => texture(C, b, 'unfilterable-float'));
  const skips = model.allRelu ? [] : range(B.AI_SKIP, groups).map((b) => texture(C, b, 'unfilterable-float'));
  const outputs = (count: number, format = FEATURE): GPUBindGroupLayoutEntry[] =>
    range(B.AI_STORE, count).map((binding) => ({
      binding,
      visibility: C,
      storageTexture: { access: 'write-only', format, viewDimension: '2d' },
    }));
  const source = texture(C, B.PREPASS, 'float');
  const layout = (label: string, entries: GPUBindGroupLayoutEntry[]) =>
    g.device.createBindGroupLayout({ label, entries });
  const flags: GPUBindGroupLayoutEntry = {
    binding: B.TILE_FLAGS,
    visibility: C,
    buffer: { type: 'read-only-storage' },
  };
  const layoutL0 = layout('uhdr-ai-l0-layout', [source, flags, ...outputs(groups)]);
  const layoutHidden = layout('uhdr-ai-hidden-layout', [...inputs, flags, ...outputs(groups)]);

  const weights = weightsOf(model);

  // r16float output where it can be stored, and SIMD32 where the device offers it; a driver may still refuse either, so there
  // are further tries without.
  const tries = (g.hasFormatsTier1 ? [true, false] : [false]).flatMap((r16) =>
    (g.hasSubgroupSize32 ? [true, false] : [false]).map((subgroup32) => ({ r16, subgroup32 })),
  );
  let why: unknown;
  for (const { r16, subgroup32 } of tries) {
    try {
      const output = outputs(1, r16 ? LUMA2 : FEATURE);
      // A residual network's last layer also reads the source luma, for the bicubic base.
      const layoutLast = layout('uhdr-ai-last-layout', [
        ...(model.residual ? [source] : []),
        ...inputs,
        ...skips,
        flags,
        ...output,
      ]);
      const layoutFlat = layout('uhdr-ai-flat-layout', [source, flags, ...output]);
      const module = g.device.createShaderModule({
        label: `uhdr-ai-${model.id}`,
        code: aiComputeWgsl(model, weights, subgroup32, r16),
      });
      const pipeline = (bindGroupLayout: GPUBindGroupLayout, entryPoint: string) =>
        g.device.createComputePipelineAsync({
          label: `uhdr-ai-${model.id}-${entryPoint}`,
          layout: g.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
          compute: { module, entryPoint },
        });
      const entries = aiComputeEntries(model);
      const [l0, hidden, last, flat, scheduler] = await Promise.all([
        pipeline(layoutL0, entries[0]!),
        Promise.all(entries.slice(1, -2).map((e) => pipeline(layoutHidden, e))),
        pipeline(layoutLast, entries.at(-2)!),
        pipeline(layoutFlat, entries.at(-1)!),
        createScheduler(g),
      ]);
      return { subgroup32, r16, layoutL0, layoutHidden, layoutLast, layoutFlat, l0, hidden, last, flat, scheduler };
    } catch (err) {
      why = err;
    }
  }
  console.warn('[Universal HDR] compute AI shaders unavailable, using fragment passes:', errMessage(why));
  return null;
}

/** The fragment network of the shared WGSL; its weights go into a uniform buffer. */
async function createFragmentNet(g: AiDevice, model: AiModel): Promise<NonNullable<AiGpu['fragment']>> {
  const F = GPUShaderStage.FRAGMENT;
  const groups = aiGroups(model);
  const shape = aiShape(model);
  const uniform: GPUBindGroupLayoutEntry = { binding: B.WEIGHTS, visibility: F, buffer: { type: 'uniform' } };
  const maps = (from: number) => range(from, groups).map((b) => texture(F, b, 'unfilterable-float'));
  const layout = (label: string, entries: GPUBindGroupLayoutEntry[]) =>
    g.device.createBindGroupLayout({ label, entries });
  const layoutL0 = layout('uhdr-ai-l0-layout', [uniform, texture(F, B.PREPASS, 'float')]);
  const layoutHidden = layout('uhdr-ai-hidden-layout', [uniform, ...maps(B.AI_IN)]);
  // The last layer also reads the source luma, for the bicubic base.
  const layoutLast = layout('uhdr-ai-last-layout', [
    uniform,
    texture(F, B.PREPASS, 'float'),
    ...maps(B.AI_IN),
    ...maps(B.AI_SKIP),
  ]);

  const weights = g.device.createBuffer({
    label: 'uhdr-ai-weights',
    size: AI_MAX_VEC4S * 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const pipeline = (label: string, bindGroupLayout: GPUBindGroupLayout, k: number, targets: number) =>
    renderPipeline(g, label, bindGroupLayout, `fs_ai_${shape}_l${k}`, targets, FEATURE);
  try {
    g.device.queue.writeBuffer(weights, 0, weightsOf(model));
    const [l0, hidden, last] = await Promise.all([
      pipeline('uhdr-ai-l0', layoutL0, 0, groups),
      Promise.all(range(1, model.mid + 1).map((k) => pipeline(`uhdr-ai-l${k}`, layoutHidden, k, groups))),
      pipeline('uhdr-ai-last', layoutLast, model.mid + 2, 1),
    ]);
    return { layoutL0, layoutHidden, layoutLast, weights, l0, hidden, last };
  } catch (err) {
    weights.destroy();
    throw err;
  }
}

export async function createAiGpu(g: AiDevice, model: AiModel): Promise<AiGpu> {
  const F = GPUShaderStage.FRAGMENT;
  const sampler: GPUBindGroupLayoutEntry = { binding: B.SAMPLER, visibility: F, sampler: { type: 'filtering' } };
  const layoutPrepass = g.device.createBindGroupLayout({
    label: 'uhdr-ai-prepass-layout',
    entries: [sampler, { binding: B.EXTERNAL, visibility: F, externalTexture: {} }],
  });
  const layoutFinal = g.device.createBindGroupLayout({
    label: 'uhdr-ai-final-layout',
    entries: [
      { binding: B.UNIFORMS, visibility: F, buffer: { type: 'uniform' } },
      sampler,
      texture(F, B.PREPASS, 'float'),
      texture(F, B.AI_OUT, 'float'), // filtered by fs_final_ai_r16; fs_final_ai only loads it
      { binding: B.STATS, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: B.TONE_LUT, visibility: F, texture: { sampleType: 'float', viewDimension: '3d' } },
    ],
  });

  const [prepass, compute] = await Promise.all([
    renderPipeline(g, 'uhdr-ai-prepass', layoutPrepass, 'fs_ycc_prepass', 1, PREPASS),
    g.hasF16 ? createComputeNet(g, model) : null,
  ]);
  // After the network: what it writes decides how the final pass reads it.
  const finalEntry = compute?.r16 ? 'fs_final_ai_r16' : 'fs_final_ai';
  const final = await renderPipeline(g, 'uhdr-ai-final', layoutFinal, finalEntry, 1, g.canvasFormat);
  const fragment = compute ? null : await createFragmentNet(g, model);
  return { model, groups: aiGroups(model), layoutPrepass, layoutFinal, prepass, final, compute, fragment };
}

/** Whether a `w` x `h` video is within the device's limits for `ai`'s compute passes: the r16float output is twice its size. */
export function aiFits(limits: GPUSupportedLimits, ai: AiGpu, w: number, h: number): boolean {
  if (!ai.compute) return true;
  const scale = ai.compute.r16 ? 2 : 1;
  return scale * Math.max(w, h) <= limits.maxTextureDimension2D;
}

/** One layer of a frame: what it reads through its bind group, and the color attachments it draws to (fragment passes only). */
interface LayerPass {
  bindGroup: GPUBindGroup;
  targets: GPUTextureView[];
}

/** The tile scheduler's buffers and bind groups, sized like the video. */
interface Tiles {
  x: number;
  y: number;
  params: GPUBuffer;
  /** One per prepass texture, the one drawn this frame. */
  classify: GPUBindGroup[];
  dilate: GPUBindGroup;
  ring: GPUBindGroup;
}

/** Per-overlay YCbCr prepass and feature maps (sized like the video) and the bind groups that read them. */
export class AiTextures {
  w = 0;
  h = 0;
  private of: AiGpu | null = null; // what the bind groups were made for
  private owned: (GPUTexture | GPUBuffer)[] = [];
  /** The compute path has two, to compare a frame with the one before. */
  private prepass: GPUTextureView[] = [];
  /** The prepass texture the last `encode` drew. */
  private latest = 0;
  /** The other one holds the frame before, and the output is that frame's: unchanged tiles can be skipped. */
  private hasPrev = false;
  private out: GPUTextureView | null = null;
  /** The layers, per prepass texture drawn. */
  private layers: LayerPass[][] = [];
  private tiles: Tiles | null = null;

  release(): void {
    for (const o of this.owned) {
      try {
        o.destroy();
      } catch {
        /* ignore */
      }
    }
    this.owned = [];
    this.prepass = [];
    this.latest = 0;
    this.hasPrev = false;
    this.out = null;
    this.layers = [];
    this.tiles = null;
    this.w = 0;
    this.h = 0;
    this.of = null;
  }

  get ready(): boolean {
    return this.out !== null;
  }

  /** The next frame runs every tile: what came before is not the picture it follows (a seek, another source). */
  resetTemporal(): void {
    this.hasPrev = false;
  }

  private ensure(g: GpuState, ai: AiGpu, w: number, h: number): void {
    // The bind groups reference the layouts (and weights buffer) of one AiGpu, so another model needs new ones.
    if (this.out && this.w === w && this.h === h && this.of === ai) return;
    this.release();
    const { compute } = ai;
    const rendered = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    // Compute passes store into the maps; fragment passes render into them.
    const written = compute ? GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING : rendered;
    const make = (label: string, format = FEATURE, usage = written, scale = 1): GPUTextureView => {
      const t = g.device.createTexture({ label, size: [scale * w, scale * h], format, usage });
      this.owned.push(t);
      return t.createView();
    };
    const set = (name: string) => range(0, ai.groups).map((i) => make(`uhdr-ai-${name}-${i}`));
    // rgb10a2unorm cannot be a storage texture, and only the prepass writes it.
    const ycc = (label: string) => make(label, PREPASS, rendered);
    this.prepass = compute ? range(0, 2).map((i) => ycc(`uhdr-ai-ycc-${i}`)) : [ycc('uhdr-ai-ycc')];
    const f0 = set('f0');
    const a = set('a');
    const b = set('b');
    const out = compute?.r16 ? make('uhdr-ai-out', LUMA2, written, 2) : make('uhdr-ai-out');
    this.out = out;

    const flags = compute ? this.makeTiles(g, compute, w, h) : null;
    // Layer 0 writes F0, hidden layer k (1-based) writes A (odd k) or B (even k), and each reads what the one before wrote.
    const { mid } = ai.model;
    const map = (k: number) => (k === 0 ? f0 : k % 2 === 1 ? a : b);
    const entries = (first: number, views: GPUTextureView[]): GPUBindGroupEntry[] =>
      views.map((resource, i) => ({ binding: first + i, resource }));
    const net = ai.compute ?? ai.fragment!;
    const weights = ai.fragment ? [{ binding: B.WEIGHTS, resource: { buffer: ai.fragment.weights } }] : [];
    const layer = (
      label: string,
      layout: GPUBindGroupLayout,
      reads: GPUBindGroupEntry[],
      writes: GPUTextureView[],
    ): LayerPass => {
      const outputs = flags
        ? [...entries(B.AI_STORE, writes), { binding: B.TILE_FLAGS, resource: { buffer: flags } }]
        : weights;
      const bindGroup = g.device.createBindGroup({ label, layout, entries: [...reads, ...outputs] });
      return { bindGroup, targets: writes };
    };
    // The fragment layout of the last layer always has the source and F0; the compute one only what its shader reads.
    const skip = !compute || !ai.model.allRelu ? entries(B.AI_SKIP, f0) : [];
    this.layers = this.prepass.map((resource) => {
      const source = { binding: B.PREPASS, resource };
      const lastSource = !compute || ai.model.residual ? [source] : [];
      const lastReads = [...lastSource, ...entries(B.AI_IN, map(mid + 1)), ...skip];
      return [
        layer('uhdr-ai-l0-bg', net.layoutL0, [source], f0),
        ...range(1, mid + 1).map((k) =>
          layer('uhdr-ai-hidden-bg', net.layoutHidden, entries(B.AI_IN, map(k - 1)), map(k)),
        ),
        layer('uhdr-ai-last-bg', net.layoutLast, lastReads, [out]),
        ...(compute ? [layer('uhdr-ai-flat-bg', compute.layoutFlat, [source], [out])] : []),
      ];
    });
    this.of = ai;
    this.w = w;
    this.h = h;
  }

  /** The tile scheduler's buffers and bind groups; returns the buffer of the flags the layers read. */
  private makeTiles(g: GpuState, compute: AiComputeNet, w: number, h: number): GPUBuffer {
    const [x, y] = aiDispatch(w, h);
    const buffer = (name: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
      const made = g.device.createBuffer({ label: `uhdr-ai-${name}`, size, usage });
      this.owned.push(made);
      return made;
    };
    const perTile = (name: string) => buffer(name, x * y * 4, GPUBufferUsage.STORAGE);
    const [summary, classes, flags] = [perTile('summary'), perTile('tileClass'), perTile('tileFlags')];
    const params = buffer('sparse', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const { scheduler } = compute;
    const group = (label: string, layout: GPUBindGroupLayout, entries: [number, GPUBindingResource][]) =>
      g.device.createBindGroup({
        label,
        layout,
        entries: entries.map(([binding, resource]) => ({ binding, resource })),
      });
    const buffers = (...of: [number, GPUBuffer][]): [number, GPUBindingResource][] =>
      of.map(([binding, b]) => [binding, { buffer: b }]);
    this.tiles = {
      x,
      y,
      params,
      classify: this.prepass.map((drawn, i) =>
        group('uhdr-ai-classify-bg', scheduler.layoutClassify, [
          [B.PREPASS, drawn],
          [B.PREPASS_PREV, this.prepass[1 - i]!],
          ...buffers([B.SPARSE_PARAMS, params], [B.TILE_SUMMARY, summary]),
        ]),
      ),
      dilate: group(
        'uhdr-ai-dilate-bg',
        scheduler.layoutDilate,
        buffers([B.SPARSE_PARAMS, params], [B.TILE_SUMMARY, summary], [B.TILE_CLASS, classes]),
      ),
      ring: group(
        'uhdr-ai-ring-bg',
        scheduler.layoutRing,
        buffers([B.SPARSE_PARAMS, params], [B.TILE_CLASS, classes], [B.TILE_FLAGS, flags]),
      ),
    };
    return flags;
  }

  /**
   * Records the prepass and the network passes for the current frame. `external` is the video frame, `w` x `h` its size.
   */
  encode(
    encoder: GPUCommandEncoder,
    g: GpuState,
    ai: AiGpu,
    external: GPUExternalTexture,
    w: number,
    h: number,
    timer?: GpuTimer | null,
  ): void {
    this.ensure(g, ai, w, h);
    this.latest = (this.latest + 1) % this.prepass.length;
    const ycc = this.prepass[this.latest];
    const layers = this.layers[this.latest];
    if (!ycc || !layers) throw new Error('AI textures missing');
    const bgPrepass = g.device.createBindGroup({
      // the external texture is only valid this task: fresh every frame
      label: 'uhdr-ai-prepass-bg',
      layout: ai.layoutPrepass,
      entries: [
        { binding: B.SAMPLER, resource: g.sampler },
        { binding: B.EXTERNAL, resource: external },
      ],
    });
    fullscreenPass(encoder, {
      targets: [ycc],
      pipeline: ai.prepass,
      bindGroup: bgPrepass,
      timestampWrites: timer?.writes('ai', 'begin'),
    });
    if (ai.compute) {
      this.encodeCompute(encoder, g, ai.compute, layers, timer?.writes('ai', 'end'));
    } else {
      const { l0, hidden, last } = ai.fragment!;
      const pipelines = [l0, ...hidden, last];
      const end = (i: number) => (i === layers.length - 1 ? timer?.writes('ai', 'end') : undefined);
      layers.forEach(({ bindGroup, targets }, i) =>
        fullscreenPass(encoder, { targets, pipeline: pipelines[i]!, bindGroup, timestampWrites: end(i) }),
      );
    }
  }

  /** One compute pass: the scheduler flags this frame's tiles, then each layer runs over the grid of tiles. */
  private encodeCompute(
    encoder: GPUCommandEncoder,
    g: GpuState,
    compute: AiComputeNet,
    layers: LayerPass[],
    timestampWrites?: GPUComputePassTimestampWrites,
  ): void {
    const { x, y, params, classify, dilate, ring } = this.tiles!;
    const forceFull = this.hasPrev ? 0 : 1;
    // Queued writes and submits run in order, so a frame still in flight keeps its own parameters.
    g.device.queue.writeBuffer(params, 0, new Uint32Array([x, y, forceFull, 0]));
    this.hasPrev = true;
    const p = encoder.beginComputePass({ label: 'uhdr-ai', ...(timestampWrites ? { timestampWrites } : {}) });
    const run = (pipeline: GPUComputePipeline, bindGroup: GPUBindGroup, w: number, h = 1) => {
      p.setPipeline(pipeline);
      p.setBindGroup(0, bindGroup);
      p.dispatchWorkgroups(w, h);
    };
    const { scheduler } = compute;
    run(scheduler.classify, classify[this.latest]!, x, y);
    const groups = Math.ceil((x * y) / AI_TILE_GROUP);
    run(scheduler.dilate, dilate, groups);
    run(scheduler.ring, ring, groups);
    const pipelines = [compute.l0, ...compute.hidden, compute.last, compute.flat];
    layers.forEach(({ bindGroup }, i) => run(pipelines[i]!, bindGroup, x, y));
    p.end();
  }

  /** fs_final_ai into `target` (the canvas). Call after `encode`, or again for the same frame: it reads only what `encode` left. */
  final(
    encoder: GPUCommandEncoder,
    g: GpuState,
    ai: AiGpu,
    target: GPUTextureView,
    res: { uniformBuffer: GPUBuffer; statsBuffer: GPUBuffer; toneLutView: GPUTextureView },
    timestampWrites?: GPURenderPassTimestampWrites,
  ): void {
    const ycc = this.prepass[this.latest];
    if (!ycc || !this.out) throw new Error('AI textures missing');
    const bg = g.device.createBindGroup({
      label: 'uhdr-ai-final-bg',
      layout: ai.layoutFinal,
      entries: [
        { binding: B.UNIFORMS, resource: { buffer: res.uniformBuffer } },
        { binding: B.SAMPLER, resource: g.sampler },
        { binding: B.PREPASS, resource: ycc },
        { binding: B.AI_OUT, resource: this.out },
        { binding: B.STATS, resource: { buffer: res.statsBuffer } },
        { binding: B.TONE_LUT, resource: res.toneLutView },
      ],
    });
    fullscreenPass(encoder, { targets: [target], pipeline: ai.final, bindGroup: bg, timestampWrites });
  }
}
