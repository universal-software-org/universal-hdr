// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// AI upscaler (ArtCNN C4F16 on luma), web host: seven fragment passes write 16-channel feature maps as
// four rgba16float textures each (MRT), the last one the 2x2 depth-to-space samples of the doubled luma; `fs_easu_ai` then
// resamples that and swaps it into the normal upscale (chroma is kept). See shared/shaders.wgsl (fs_ai_*) for the network.
import WEIGHTS_B64 from 'virtual:ai-weights';
import { decodeWeights } from './aimath';
import type { GpuState } from './gpu';

const FEATURE: GPUTextureFormat = 'rgba16float';
const CLEAR_BLACK = { r: 0, g: 0, b: 0, a: 1 };

/** Device-wide AI resources, created lazily the first time the AI upscaler is wanted (nine extra pipelines). */
export interface AiGpu {
  layoutL0: GPUBindGroupLayout;
  layoutHidden: GPUBindGroupLayout;
  layoutL6: GPUBindGroupLayout;
  layoutResample: GPUBindGroupLayout;
  weights: GPUBuffer;
  l0: GPURenderPipeline;
  hidden: GPURenderPipeline[]; // L1..L5
  l6: GPURenderPipeline;
  resample: GPURenderPipeline;
}

export async function createAiGpu(device: GPUDevice, module: GPUShaderModule): Promise<AiGpu> {
  const F = GPUShaderStage.FRAGMENT;
  const tex = (binding: number, sampleType: GPUTextureSampleType): GPUBindGroupLayoutEntry =>
    ({ binding, visibility: F, texture: { sampleType, viewDimension: '2d' } });
  const uniform = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: F, buffer: { type: 'uniform' } });
  const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i);

  const layoutL0 = device.createBindGroupLayout({
    label: 'uhdr-ai-l0-layout',
    entries: [uniform(0), { binding: 2, visibility: F, externalTexture: {} }, tex(5, 'float'), uniform(9)],
  });
  const layoutHidden = device.createBindGroupLayout({
    label: 'uhdr-ai-hidden-layout',
    entries: [uniform(9), ...range(11, 14).map((b) => tex(b, 'unfilterable-float'))],
  });
  const layoutL6 = device.createBindGroupLayout({
    label: 'uhdr-ai-l6-layout',
    entries: [uniform(9), ...range(11, 18).map((b) => tex(b, 'unfilterable-float'))],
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
    size: decodeWeights(WEIGHTS_B64).byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(weights, 0, decodeWeights(WEIGHTS_B64));

  const pipeline = (label: string, layout: GPUBindGroupLayout, entryPoint: string, targets: number) =>
    device.createRenderPipelineAsync({
      label,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint, targets: Array.from({ length: targets }, () => ({ format: FEATURE })) },
      primitive: { topology: 'triangle-list' },
    });
  const [l0, h1, h2, h3, h4, h5, l6, resample] = await Promise.all([
    pipeline('uhdr-ai-l0', layoutL0, 'fs_ai_l0', 4),
    pipeline('uhdr-ai-l1', layoutHidden, 'fs_ai_l1', 4),
    pipeline('uhdr-ai-l2', layoutHidden, 'fs_ai_l2', 4),
    pipeline('uhdr-ai-l3', layoutHidden, 'fs_ai_l3', 4),
    pipeline('uhdr-ai-l4', layoutHidden, 'fs_ai_l4', 4),
    pipeline('uhdr-ai-l5', layoutHidden, 'fs_ai_l5', 4),
    pipeline('uhdr-ai-l6', layoutL6, 'fs_ai_l6', 1),
    pipeline('uhdr-ai-resample', layoutResample, 'fs_easu_ai', 1),
  ]);
  return { layoutL0, layoutHidden, layoutL6, layoutResample, weights, l0, hidden: [h1, h2, h3, h4, h5], l6, resample };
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
  private textures: GPUTexture[] = [];
  private f0: GPUTextureView[] = [];
  private x: GPUTextureView[] = [];
  private y: GPUTextureView[] = [];
  private out: GPUTextureView | null = null;
  private bgF0: GPUBindGroup | null = null;
  private bgX: GPUBindGroup | null = null;
  private bgY: GPUBindGroup | null = null;
  private bgL6: GPUBindGroup | null = null;

  release(): void {
    for (const t of this.textures) {
      try { t.destroy(); } catch (_) { /* ignore */ }
    }
    this.textures = [];
    this.f0 = [];
    this.x = [];
    this.y = [];
    this.out = null;
    this.bgF0 = this.bgX = this.bgY = this.bgL6 = null;
    this.w = 0;
    this.h = 0;
  }

  get ready(): boolean {
    return this.out !== null;
  }

  private ensure(g: GpuState, ai: AiGpu, w: number, h: number): void {
    if (this.out && this.w === w && this.h === h) return;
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
    const set = (name: string) => [0, 1, 2, 3].map((i) => make(`uhdr-ai-${name}${i}`));
    this.f0 = set('f0-');
    this.x = set('x-');
    this.y = set('y-');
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
    this.bgX = hidden(this.x);
    this.bgY = hidden(this.y);
    this.bgL6 = g.device.createBindGroup({
      label: 'uhdr-ai-l6-bg',
      layout: ai.layoutL6,
      entries: [
        { binding: 9, resource: { buffer: ai.weights } },
        ...this.x.map((v, i) => ({ binding: 11 + i, resource: v })),
        ...this.f0.map((v, i) => ({ binding: 15 + i, resource: v })),
      ],
    });
    this.w = w;
    this.h = h;
  }

  /**
   * Records the seven network passes for the current frame. `external` is the video frame, `clean` the pass-0 output (or the
   * dummy texture when clean-up is off), `w` x `h` the video size.
   */
  encode(
    encoder: GPUCommandEncoder, g: GpuState, ai: AiGpu, uniformBuffer: GPUBuffer,
    external: GPUExternalTexture, clean: GPUTextureView, w: number, h: number,
  ): void {
    this.ensure(g, ai, w, h);
    const { bgF0, bgX, bgY, bgL6, out } = this;
    if (!bgF0 || !bgX || !bgY || !bgL6 || !out) throw new Error('AI textures missing');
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
    const [h1, h2, h3, h4, h5] = ai.hidden as [GPURenderPipeline, GPURenderPipeline, GPURenderPipeline, GPURenderPipeline, GPURenderPipeline];
    pass(encoder, this.f0, ai.l0, bgL0);
    pass(encoder, this.x, h1, bgF0); // L1: F0 -> X
    pass(encoder, this.y, h2, bgX); //  L2: X -> Y
    pass(encoder, this.x, h3, bgY); //  L3: Y -> X
    pass(encoder, this.y, h4, bgX); //  L4: X -> Y
    pass(encoder, this.x, h5, bgY); //  L5: Y -> X
    pass(encoder, [out], ai.l6, bgL6); // L6: X + F0 -> out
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
