// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The GPU objects one overlay owns on one device. They are created together and freed together (`destroy`), so a new buffer or
// texture only has to be added here, and a lost device is handled by dropping the whole object.
import { B } from './bindings';
import { AiTextures } from './ai';
import { MicroTextures } from './micro';
import type { GpuState } from './gpu';
import { PixelProbe } from './probe';
import { UNIFORM_FLOATS } from './uniforms';

/** Nodes per side of the tone-map LUT (the error against the exact math is measured by tools/lut-harness.mjs). */
export const TONE_LUT_SIZE = 65;
/** Tiny thumbnail target (64x36 grid x 2x2 taps = 128x72, 36 KB) for direct-path Adaptive HDR analysis. */
const THUMB_W = 128;
const THUMB_H = 72;

/** Frees a GPU object; a failure (the device is already gone) must not stop the others from being freed. */
function free(o: { destroy(): void } | null | undefined): void {
  try {
    o?.destroy();
  } catch {
    /* ignore */
  }
}

/** The upscaled picture at destination size, and the bind groups of the passes that read it. */
export interface MidTarget {
  w: number;
  h: number;
  texture: GPUTexture;
  view: GPUTextureView;
  bindGroupFinal: GPUBindGroup;
  bindGroupCompute: GPUBindGroup;
}

export class FrameResources {
  readonly g: GpuState;
  readonly uniformBuffer: GPUBuffer;
  readonly histBuffer: GPUBuffer;
  readonly statsBuffer: GPUBuffer;
  readonly statsBindGroup: GPUBindGroup;
  /** What the tone-map LUT was last built for ('' = not built since it was made). */
  toneLutKey = '';
  mid: MidTarget | null = null;
  /** AI upscaler feature maps (empty unless the AI upscaler is running). */
  readonly ai = new AiTextures();
  /** Lite's f16 path: the source copy and the upscaled luma (empty unless it is running). */
  readonly micro = new MicroTextures();
  /** Output pixel read-back, only when the page asked for it (probe.ts). */
  readonly probe: PixelProbe | null = null;
  private readonly fixed: { destroy(): void }[] = [];
  /** The tone-map LUT (65³ rgba16float, about 2 MB): made on first use, freed with the frame-sized textures. */
  private toneLut: { texture: GPUTexture; view: GPUTextureView; bindGroup: GPUBindGroup } | null = null;
  /** Tiny 128x72 rgba8unorm thumbnail for direct-path Adaptive HDR (avoids binding texture_external in compute). */
  private thumb: { texture: GPUTexture; view: GPUTextureView; bindGroupCompute: GPUBindGroup } | null = null;
  destroyed = false;

  constructor(g: GpuState, probe = false) {
    this.g = g;
    const device = g.device;
    try {
      this.uniformBuffer = this.own(
        device.createBuffer({
          label: 'uhdr-uniforms',
          size: UNIFORM_FLOATS * 4,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        }),
      );
      this.histBuffer = this.own(
        device.createBuffer({ label: 'uhdr-hist', size: 64 * 4, usage: GPUBufferUsage.STORAGE }),
      );
      this.statsBuffer = this.own(
        device.createBuffer({ label: 'uhdr-stats', size: 32, usage: GPUBufferUsage.STORAGE }),
      );
      this.statsBindGroup = device.createBindGroup({
        label: 'uhdr-stats-bg',
        layout: g.layoutStats,
        entries: [
          { binding: B.UNIFORMS, resource: { buffer: this.uniformBuffer } },
          { binding: B.HIST, resource: { buffer: this.histBuffer } },
          { binding: B.STATS_RW, resource: { buffer: this.statsBuffer } },
        ],
      });
      if (probe) this.probe = this.own(new PixelProbe(device, g.canvasFormat));
    } catch (err) {
      this.destroy(); // what was created before the failure
      throw err;
    }
  }

  private own<T extends { destroy(): void }>(o: T): T {
    this.fixed.push(o);
    return o;
  }

  /** The bind group of the pass that builds the tone-map LUT (made with the LUT, which starts unbuilt: toneLutKey ''). */
  get toneLutBindGroup(): GPUBindGroup {
    return this.ensureToneLut().bindGroup;
  }

  /** View of the tone-map LUT for the direct single-pass final shader. */
  get toneLutView(): GPUTextureView {
    return this.ensureToneLut().view;
  }

  private ensureToneLut(): { texture: GPUTexture; view: GPUTextureView; bindGroup: GPUBindGroup } {
    if (this.toneLut) return this.toneLut;
    const texture = this.g.device.createTexture({
      label: 'uhdr-tonelut',
      size: [TONE_LUT_SIZE, TONE_LUT_SIZE, TONE_LUT_SIZE],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    try {
      const view = texture.createView();
      const bindGroup = this.g.device.createBindGroup({
        label: 'uhdr-tonelut-bg',
        layout: this.g.layoutToneLut,
        entries: [
          { binding: B.UNIFORMS, resource: { buffer: this.uniformBuffer } },
          { binding: B.AI_IN, resource: view },
        ],
      });
      this.toneLut = { texture, view, bindGroup };
      this.toneLutKey = '';
      return this.toneLut;
    } catch (err) {
      free(texture);
      throw err;
    }
  }

  /** The destination-size target, recreated when the size changes. */
  ensureMid(w: number, h: number): MidTarget {
    if (this.mid && this.mid.w === w && this.mid.h === h) return this.mid;
    free(this.mid?.texture);
    this.mid = null;
    const { device } = this.g;
    const texture = device.createTexture({
      label: 'uhdr-mid',
      size: [w, h],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    try {
      const view = texture.createView();
      const bindGroupFinal = device.createBindGroup({
        label: 'uhdr-final-bg',
        layout: this.g.layoutFinal,
        entries: [
          { binding: B.UNIFORMS, resource: { buffer: this.uniformBuffer } },
          { binding: B.SAMPLER, resource: this.g.sampler },
          { binding: B.MID, resource: view },
          { binding: B.STATS, resource: { buffer: this.statsBuffer } },
          { binding: B.TONE_LUT, resource: this.ensureToneLut().view },
        ],
      });
      const bindGroupCompute = device.createBindGroup({
        label: 'uhdr-compute-bg',
        layout: this.g.layoutCompute,
        entries: [
          { binding: B.MID, resource: view },
          { binding: B.HIST, resource: { buffer: this.histBuffer } },
        ],
      });
      this.mid = { w, h, texture, view, bindGroupFinal, bindGroupCompute };
      return this.mid;
    } catch (err) {
      free(texture);
      throw err;
    }
  }

  /** The 128x72 rgba8unorm thumbnail target for direct-path Adaptive HDR analysis, made on first use. */
  ensureThumb(): { view: GPUTextureView; bindGroupCompute: GPUBindGroup } {
    if (this.thumb) return this.thumb;
    const { device } = this.g;
    const texture = device.createTexture({
      label: 'uhdr-thumb',
      size: [THUMB_W, THUMB_H],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    try {
      const view = texture.createView();
      const bindGroupCompute = device.createBindGroup({
        label: 'uhdr-thumb-compute-bg',
        layout: this.g.layoutCompute,
        entries: [
          { binding: B.MID, resource: view },
          { binding: B.HIST, resource: { buffer: this.histBuffer } },
        ],
      });
      this.thumb = { texture, view, bindGroupCompute };
      return this.thumb;
    } catch (err) {
      free(texture);
      throw err;
    }
  }

  /** Frees the intermediate upscaled target (used when switching from VSR to the direct single-pass HDR path). */
  releaseMid(): void {
    free(this.mid?.texture);
    this.mid = null;
  }

  /**
   * Frees the textures sized by the video or the picture (the destination target, Lite's and the AI upscaler's) and the tone-map
   * LUT, which are most of an overlay's GPU memory; the next frame makes them again. For an overlay whose video is offscreen, so that a page full of videos only
   * holds them for the ones on screen.
   */
  releaseFrameSized(): void {
    this.releaseMid(); // before the LUT: its bind group refers to it
    free(this.thumb?.texture);
    this.thumb = null;
    free(this.toneLut?.texture);
    this.toneLut = null;
    this.toneLutKey = '';
    this.ai.release();
    this.micro.release();
  }

  /** Frees everything. Safe to call more than once and after the device was lost. */
  destroy(): void {
    this.destroyed = true;
    for (const o of this.fixed) free(o);
    this.fixed.length = 0;
    this.releaseFrameSized();
  }
}
