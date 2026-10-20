// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// AI upscaler (small luma doublers, see shared/ai/models.json), web host: `mid + 3` fragment passes write 8- or
// 16-channel feature maps as 2 or 4 rgba16float textures each (MRT), the last one the 2x2 depth-to-space samples of the doubled luma (plus the
// bicubic base for residual networks); `fs_easu_ai` then resamples that and swaps it into the normal upscale (chroma is kept).
// See shared/shaders.wgsl (fs_ai_*) for the networks. Pipelines are per network shape; switching between models of one shape only
// rewrites the weights buffer.
import WEIGHTS from 'virtual:ai-weights';
import { AI_HALF_U32S, AI_MAX_VEC4S, aiGroups, aiShape, decodeWeights, packHalfWeights } from './aimath';
import type { AiModel } from './aimath';
import type { GpuState } from './gpu';

const FEATURE: GPUTextureFormat = 'rgba16float';
const CLEAR_BLACK = { r: 0, g: 0, b: 0, a: 1 };

/** Device-wide AI resources for one network shape, created lazily the first time a model of that shape is wanted. */
export interface AiGpu {
  shape: string;
  /** Vec4 groups per feature map (2 or 4). */
  groups: number;
  layoutL0: GPUBindGroupLayout;
  layoutHidden: GPUBindGroupLayout;
  layoutLast: GPUBindGroupLayout;
  layoutResample: GPUBindGroupLayout;
  weights: GPUBuffer;
  /** fp16 variant (shader-f16): the layer passes come from the fp16 module and `weights` holds packed halves. */
  half: boolean;
  /** Id of the model whose weights are in `weights`. */
  loaded: string;
  l0: GPURenderPipeline;
  hidden: GPURenderPipeline[]; // L1 .. L(mid + 1)
  last: GPURenderPipeline;
  resample: GPURenderPipeline;
}

function weightsOf(model: AiModel, half: boolean): Float32Array | Uint32Array {
  const b64 = WEIGHTS[model.id];
  if (!b64) throw new Error(`AI weights for ${model.id} are not bundled`);
  const w = decodeWeights(b64, model);
  return half ? packHalfWeights(w) : w;
}

/** Makes `ai` run `model` (same shape): uploads its weights unless they are already there. */
export function setAiModel(device: GPUDevice, ai: AiGpu, model: AiModel): void {
  if (ai.loaded === model.id) return;
  device.queue.writeBuffer(ai.weights, 0, weightsOf(model, ai.half));
  ai.loaded = model.id;
}

/** `moduleHalf` (the fp16 variant of `module`, needs the `shader-f16` device feature) runs the layer passes in fp16 when given. */
export async function createAiGpu(device: GPUDevice, module: GPUShaderModule, model: AiModel, moduleHalf: GPUShaderModule | null = null): Promise<AiGpu> {
  const half = moduleHalf !== null;
  const F = GPUShaderStage.FRAGMENT;
  const g = aiGroups(model);
  const shape = aiShape(model);
  const tex = (binding: number, sampleType: GPUTextureSampleType): GPUBindGroupLayoutEntry =>
    ({ binding, visibility: F, texture: { sampleType, viewDimension: '2d' } });
  const uniform = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: F, buffer: { type: 'uniform' } });
  const range = (from: number) => Array.from({ length: g }, (_, i) => from + i);

  const layoutL0 = device.createBindGroupLayout({
    label: 'uhdr-ai-l0-layout',
    entries: [uniform(0), { binding: 2, visibility: F, externalTexture: {} }, tex(5, 'float'), uniform(9)],
  });
  const layoutHidden = device.createBindGroupLayout({
    label: 'uhdr-ai-hidden-layout',
    entries: [uniform(9), ...range(11).map((b) => tex(b, 'unfilterable-float'))],
  });
  // The last layer also reads the source luma (for the bicubic base), so it has the L0 bindings as well.
  const layoutLast = device.createBindGroupLayout({
    label: 'uhdr-ai-last-layout',
    entries: [
      uniform(0), { binding: 2, visibility: F, externalTexture: {} }, tex(5, 'float'), uniform(9),
      ...[...range(11), ...range(15)].map((b) => tex(b, 'unfilterable-float')),
    ],
  });
  const layoutResample = device.createBindGroupLayout({
    label: 'uhdr-ai-resample-layout',
    entries: [
      uniform(0),
      { binding: 1, visibility: F, sampler: { type: 'filtering' } },
      { binding: 2, visibility: F, externalTexture: {} },
      tex(5, 'float'),
      tex(19, 'unfilterable-float'),
    ],
  });

  const weights = device.createBuffer({
    label: 'uhdr-ai-weights',
    size: half ? AI_HALF_U32S * 4 : AI_MAX_VEC4S * 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(weights, 0, weightsOf(model, half));

  // The resample pass is the same in both variants; the layer passes use the fp16 module when there is one.
  const pipeline = (label: string, layout: GPUBindGroupLayout, entryPoint: string, targets: number, m: GPUShaderModule = moduleHalf ?? module) =>
    device.createRenderPipelineAsync({
      label,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module: m, entryPoint: 'vs_main' },
      fragment: { module: m, entryPoint, targets: Array.from({ length: targets }, () => ({ format: FEATURE })) },
      primitive: { topology: 'triangle-list' },
    });
  const entry = (k: number) => `fs_ai_${shape}_l${k}`;
  const [l0, hidden, last, resample] = await Promise.all([
    pipeline('uhdr-ai-l0', layoutL0, entry(0), g),
    Promise.all(Array.from({ length: model.mid + 1 }, (_, i) => pipeline(`uhdr-ai-l${i + 1}`, layoutHidden, entry(i + 1), g))),
    pipeline('uhdr-ai-last', layoutLast, entry(model.mid + 2), 1),
    pipeline('uhdr-ai-resample', layoutResample, 'fs_easu_ai', 1, module),
  ]);
  return { shape, groups: g, layoutL0, layoutHidden, layoutLast, layoutResample, weights, half, loaded: model.id, l0, hidden, last, resample };
}

function pass(encoder: GPUCommandEncoder, targets: GPUTextureView[], pipeline: GPURenderPipeline, bindGroup: GPUBindGroup): void {
  const p = encoder.beginRenderPass({
    colorAttachments: targets.map((view) => ({ view, loadOp: 'clear' as const, storeOp: 'store' as const, clearValue: CLEAR_BLACK })),
  });
  p.setPipeline(pipeline);
  p.setBindGroup(0, bindGroup);
  p.draw(3);
  p.end();
}

/** Per-overlay feature maps (sized like the video) and the bind groups that read them. */
export class AiTextures {
  w = 0;
  h = 0;
  private layoutOf: GPUBindGroupLayout | null = null; // the hidden layout the bind groups were made for (identifies the AiGpu)
  private textures: GPUTexture[] = [];
  private f0: GPUTextureView[] = [];
  private a: GPUTextureView[] = [];
  private b: GPUTextureView[] = [];
  private out: GPUTextureView | null = null;
  private bgF0: GPUBindGroup | null = null;
  private bgA: GPUBindGroup | null = null;
  private bgB: GPUBindGroup | null = null;

  release(): void {
    for (const t of this.textures) {
      try { t.destroy(); } catch (_) { /* ignore */ }
    }
    this.textures = [];
    this.f0 = [];
    this.a = [];
    this.b = [];
    this.out = null;
    this.bgF0 = this.bgA = this.bgB = null;
    this.w = 0;
    this.h = 0;
    this.layoutOf = null;
  }

  get ready(): boolean {
    return this.out !== null;
  }

  private ensure(g: GpuState, ai: AiGpu, w: number, h: number): void {
    // The bind groups reference the layouts and the weights buffer of one AiGpu, so a different shape needs new ones.
    if (this.out && this.w === w && this.h === h && this.bgF0 && this.layoutOf === ai.layoutHidden) return;
    this.release();
    const make = (label: string): GPUTextureView => {
      const t = g.device.createTexture({
        label,
        size: [w, h],
        format: FEATURE,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.textures.push(t);
      return t.createView();
    };
    const set = (name: string) => Array.from({ length: ai.groups }, (_, i) => make(`uhdr-ai-${name}${i}`));
    this.f0 = set('f0-');
    this.a = set('a-');
    this.b = set('b-');
    this.out = make('uhdr-ai-out');
    const hidden = (views: GPUTextureView[]) => g.device.createBindGroup({
      label: 'uhdr-ai-hidden-bg',
      layout: ai.layoutHidden,
      entries: [
        { binding: 9, resource: { buffer: ai.weights } },
        ...views.map((v, i) => ({ binding: 11 + i, resource: v })),
      ],
    });
    this.bgF0 = hidden(this.f0);
    this.bgA = hidden(this.a);
    this.bgB = hidden(this.b);
    this.layoutOf = ai.layoutHidden;
    this.w = w;
    this.h = h;
  }

  /**
   * Records the network passes for the current frame. `external` is the video frame, `clean` the pass-0 output (or the
   * dummy texture when clean-up is off), `w` x `h` the video size.
   */
  encode(
    encoder: GPUCommandEncoder, g: GpuState, ai: AiGpu, model: AiModel, uniformBuffer: GPUBuffer,
    external: GPUExternalTexture, clean: GPUTextureView, w: number, h: number,
  ): void {
    setAiModel(g.device, ai, model);
    this.ensure(g, ai, w, h);
    const { bgF0, bgA, bgB, out } = this;
    if (!bgF0 || !bgA || !bgB || !out) throw new Error('AI textures missing');
    const bgL0 = g.device.createBindGroup({ // the external texture is only valid this task: fresh every frame
      label: 'uhdr-ai-l0-bg',
      layout: ai.layoutL0,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 2, resource: external },
        { binding: 5, resource: clean },
        { binding: 9, resource: { buffer: ai.weights } },
      ],
    });
    // Hidden layer k (1-based) reads F0 (k = 1) or the previous layer's map and writes A (odd k) / B (even k); the last layer reads the
    // output of layer mid + 1 plus F0.
    const map = (k: number) => (k % 2 === 1 ? this.a : this.b);
    const bgLast = g.device.createBindGroup({ // reads the source luma too: fresh every frame like bgL0
      label: 'uhdr-ai-last-bg',
      layout: ai.layoutLast,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 2, resource: external },
        { binding: 5, resource: clean },
        { binding: 9, resource: { buffer: ai.weights } },
        ...map(model.mid + 1).map((v, i) => ({ binding: 11 + i, resource: v })),
        ...this.f0.map((v, i) => ({ binding: 15 + i, resource: v })),
      ],
    });
    pass(encoder, this.f0, ai.l0, bgL0);
    for (let k = 1; k <= model.mid + 1; k++) {
      pass(encoder, map(k), ai.hidden[k - 1]!, k === 1 ? bgF0 : (k - 1) % 2 === 1 ? bgA : bgB);
    }
    pass(encoder, [out], ai.last, bgLast);
  }

  /** fs_easu_ai into `target` (the mid texture): the normal upscale with its luma replaced by the AI luma. Call after `encode`. */
  resample(
    encoder: GPUCommandEncoder, g: GpuState, ai: AiGpu, target: GPUTextureView, uniformBuffer: GPUBuffer,
    external: GPUExternalTexture, clean: GPUTextureView,
  ): void {
    if (!this.out) throw new Error('AI textures missing');
    const bg = g.device.createBindGroup({
      label: 'uhdr-ai-resample-bg',
      layout: ai.layoutResample,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: g.sampler },
        { binding: 2, resource: external },
        { binding: 5, resource: clean },
        { binding: 19, resource: this.out },
      ],
    });
    pass(encoder, [target], ai.resample, bg);
  }
}
