// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import WGSL from 'virtual:wgsl';
import WEIGHTS from 'virtual:ai-weights';
import golden from '../../shared/ai/golden.json';
import goldenMicro from '../../shared/ai/golden_micro.json';
import { AiTextures, createAiGpu } from '../../src/content/ai';
import { AI_RUN, aiHaloRadius } from '../../src/content/aicompute';
import { provideAssets } from '../../src/content/assets';
import type { AiGpu } from '../../src/content/ai';
import { AI_MODELS, MICRO_MODEL } from '../../src/content/aimodels';
import { createMicroGpu, microPass, MicroTextures } from '../../src/content/micro';
import { TONE_LUT_SIZE } from '../../src/content/resources';
import { packUniforms, UNIFORM_FLOATS } from '../../src/content/uniforms';
import { B } from '../../src/content/bindings';
import { DEFAULTS } from '../../src/shared/settings';

provideAssets({ wgsl: WGSL, weights: WEIGHTS }); // no background worker here

const out: string[] = [];
const log = (s: string) => {
  out.push(s);
};

function testLuma(w: number, h: number): Float32Array {
  const v = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const base = (((x * 5 + y * 3) % 256) / 256) * 0.5;
      const box = x >= 10 && x < 30 && y >= 8 && y < 24 ? 0.4 : 0;
      const tex = (0.05 * ((x * y) % 7)) / 6;
      v[y * w + x] = base + box + tex;
    }
  return v;
}

function frameFrom(luma: Float32Array, w: number, h: number): VideoFrame {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const b = Math.round(Math.min(1, Math.max(0, luma[i]!)) * 255);
    img.data[i * 4] = b;
    img.data[i * 4 + 1] = b;
    img.data[i * 4 + 2] = b;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return new VideoFrame(c, { timestamp: 0 });
}

const f16 = (h: number): number => {
  const s = h >> 15 ? -1 : 1;
  const e = (h >> 10) & 31;
  const m = h & 1023;
  return s * (e === 0 ? m * 2 ** -24 : (1 + m / 1024) * 2 ** (e - 15));
};

/** The binary16 bits of node `i` of `n` on an identity axis. */
const toF16 = (i: number, n: number): number => {
  const v = i / (n - 1);
  if (v === 0) return 0;
  const e = Math.floor(Math.log2(v));
  return ((e + 15) << 10) + Math.round((v / 2 ** e - 1) * 1024);
};

async function main() {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no adapter');
  log(
    'adapter: ' + JSON.stringify({ v: adapter.info.vendor, a: adapter.info.architecture, d: adapter.info.description }),
  );
  // As gpu.ts does.
  const features = ['shader-f16', 'subgroups', 'subgroup-size-control', 'texture-formats-tier1'].filter((f) =>
    adapter.features.has(f),
  );
  const device = await adapter.requestDevice({ requiredFeatures: features as GPUFeatureName[] });
  log('features: ' + (features.join(', ') || 'none'));
  device.addEventListener('uncapturederror', (e) => log('UNCAPTURED: ' + e.error.message));
  // The network output is read back below: let every texture be copied from, and remember it by label.
  const textures = new Map<string, GPUTexture>();
  const createTexture = device.createTexture.bind(device);
  device.createTexture = (d) => {
    const t = createTexture({ ...d, usage: d.usage | GPUTextureUsage.COPY_SRC });
    textures.set(d.label ?? '', t);
    return t;
  };
  // And the tile scheduler's flags.
  const buffers = new Map<string, GPUBuffer>();
  const createBuffer = device.createBuffer.bind(device);
  device.createBuffer = (d) => {
    const copied = d.label === 'uhdr-ai-tileFlags' ? GPUBufferUsage.COPY_SRC : 0;
    const b = createBuffer({ ...d, usage: d.usage | copied });
    buffers.set(d.label ?? '', b);
    return b;
  };
  const module = device.createShaderModule({ label: 'uhdr', code: WGSL });
  const info = await module.getCompilationInfo();
  for (const m of info.messages) log(`wgsl ${m.type} ${m.lineNum}:${m.linePos} ${m.message}`);
  if (info.messages.some((m) => m.type === 'error')) throw new Error('WGSL compile error');
  const sampler = device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });
  const g = {
    device,
    module,
    sampler,
    canvasFormat: 'rgba16float' as const,
    hasF16: features.includes('shader-f16'),
    hasSubgroupSize32:
      features.includes('subgroups') &&
      features.includes('subgroup-size-control') &&
      (adapter.info.subgroupMinSize ?? 32) <= 32 &&
      (adapter.info.subgroupMaxSize ?? 32) >= 32,
    hasFormatsTier1: features.includes('texture-formats-tier1'),
  };

  /** Records the prepass and the network for `frame` and submits it. */
  const submit = (tex: AiTextures, ai: AiGpu, frame: VideoFrame, w: number, h: number) => {
    const external = device.importExternalTexture({ source: frame });
    const enc = device.createCommandEncoder();
    tex.encode(enc, g as never, ai, external, w, h);
    device.queue.submit([enc.finish()]);
  };

  /** The bytes of a texture, rows tightly packed. */
  const readTexture = async (texture: GPUTexture, bytesPerTexel: number): Promise<Uint16Array> => {
    const { width, height } = texture;
    const bytesPerRow = Math.ceil((width * bytesPerTexel) / 256) * 256;
    const buf = device.createBuffer({
      size: bytesPerRow * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow }, [width, height]);
    device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const all = new Uint16Array(buf.getMappedRange());
    const perRow = (width * bytesPerTexel) / 2;
    const out = new Uint16Array(perRow * height);
    for (let y = 0; y < height; y++)
      out.set(all.subarray((y * bytesPerRow) / 2, (y * bytesPerRow) / 2 + perRow), y * perRow);
    buf.destroy();
    return out;
  };

  /**
   * The network output in `texture` for a `w` x `h` video as floats clamped to 0..1, four depth-to-space samples per source pixel,
   * from either layout: rgba16float at the source size, or the r16float 2x luma.
   */
  const readOutput = async (texture: GPUTexture, w: number, h: number): Promise<Float32Array> => {
    const r16 = texture.format === 'r16float';
    const raw = await readTexture(texture, r16 ? 2 : 8);
    const v = new Float32Array(w * h * 4);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        for (let i = 0; i < 4; i++) {
          const at = r16 ? (2 * y + (i >> 1)) * 2 * w + 2 * x + (i & 1) : (y * w + x) * 4 + i;
          v[(y * w + x) * 4 + i] = Math.min(1, Math.max(0, f16(raw[at]!)));
        }
    return v;
  };

  const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
    let d = 0;
    for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i]! - b[i]!));
    return d;
  };

  /** One frame of `luma` through `tex`, and the output it leaves. */
  const run = async (ai: AiGpu, tex: AiTextures, luma: Float32Array, w: number, h: number) => {
    const frame = frameFrom(luma, w, h);
    submit(tex, ai, frame, w, h);
    frame.close();
    // Created by this instance's first encode: remember which are its own.
    let own = owned.get(tex);
    if (!own) owned.set(tex, (own = { out: textures.get('uhdr-ai-out')!, flags: buffers.get('uhdr-ai-tileFlags') }));
    return readOutput(own.out, w, h);
  };
  const owned = new Map<AiTextures, { out: GPUTexture; flags?: GPUBuffer }>();

  /** The output of a frame on its own: every tile runs. */
  const output = async (ai: AiGpu, luma: Float32Array, w: number, h: number): Promise<Float32Array> => {
    const tex = new AiTextures();
    const v = await run(ai, tex, luma, w, h);
    owned.delete(tex);
    tex.release();
    return v;
  };

  /** The tiles of `tex`'s last frame: NET, NET or next to one (DILATED), FLAT, and both FLAT and next to a NET one. */
  const tileCounts = async (tex: AiTextures): Promise<number[]> => {
    const flags = owned.get(tex)!.flags!;
    const buf = device.createBuffer({ size: flags.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(flags, 0, buf, 0, flags.size);
    device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const v = Array.from(new Uint32Array(buf.getMappedRange()));
    buf.destroy();
    const { net, ring, flat } = AI_RUN;
    return [net, ring, flat, ring | flat].map((bits) => v.filter((f) => (f & bits) === bits).length);
  };

  /**
   * Frames that each change a little of the one before: single pixels, among them right at the edge of a tile's halo, and small
   * boxes, some flat. A flat half to start with, so all of SKIP, FLAT and NET happen.
   */
  function sequence(w: number, h: number, radius: number): Float32Array[] {
    let seed = 1;
    const random = (n: number) => (seed = (seed * 48271) % 2147483647) % n;
    const frames = [testLuma(w, h)];
    for (let y = 0; y < h; y++) for (let x = w >> 1; x < w; x++) frames[0]![y * w + x] = 0.5;
    const next = (change: (v: Float32Array) => void) => {
      const v = frames.at(-1)!.slice();
      change(v);
      frames.push(v);
    };
    const poke = (x: number, y: number, value: number) =>
      next((v) => {
        v[y * w + x] = value;
      });
    next(() => {}); // nothing changed
    // One pixel just inside and just outside the halo of the tile at (64, 16), on each side.
    let n = 0;
    for (const d of [radius, radius + 1]) {
      poke(64 - d, 20, (n++ % 2) * 0.9);
      poke(95 + d, 20, (n++ % 2) * 0.9);
      poke(80, 16 - d, (n++ % 2) * 0.9);
      poke(80, 23 + d, (n++ % 2) * 0.9);
      poke(w - 100 - d, h - 12, (n++ % 2) * 0.9); // in the flat half
    }
    for (let i = 0; i < 6; i++)
      next((v) => {
        const bw = 1 + random(40);
        const bh = 1 + random(20);
        const x0 = random(w - bw);
        const y0 = random(h - bh);
        const flat = i % 2 ? random(256) / 255 : -1;
        for (let y = y0; y < y0 + bh; y++)
          for (let x = x0; x < x0 + bw; x++) v[y * w + x] = flat < 0 ? random(256) / 255 : flat;
      });
    // The flat half changes level: FLAT tiles that are not skipped.
    next((v) => {
      for (let y = 0; y < h; y++) for (let x = w >> 1; x < w; x++) v[y * w + x] = 0.25;
    });
    next(() => {});
    return frames;
  }

  /** What the tile scheduler calls FLAT (and leaves the network out of): level areas, one code of noise, a very slow ramp. */
  function flatLuma(w: number, h: number): Float32Array {
    const v = testLuma(w, h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        if (x < 96) continue; // textured, so NET tiles border on FLAT ones
        const noise = (((x * 7 + y * 13) % 5) % 2) / 255;
        if (y < h / 3) v[y * w + x] = 0.5;
        else if (y < (2 * h) / 3) v[y * w + x] = 100 / 255 + noise;
        else v[y * w + x] = (60 + Math.floor((x - 96) / 24)) / 255;
      }
    return v;
  }

  /** fs_final_ai of one frame, scaled 2.1x into an rgba16float target, as floats. */
  const finalPicture = async (ai: AiGpu, luma: Float32Array, w: number, h: number): Promise<Float32Array> => {
    const dw = Math.round(w * 2.1);
    const dh = Math.round(h * 2.1);
    const uniformBuffer = device.createBuffer({
      size: UNIFORM_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const u = new Float32Array(UNIFORM_FLOATS);
    packUniforms(
      {
        layout: { x: 0, y: 0, w: dw, h: dh, u0: 0, v0: 0, u1: 1, v1: 1 },
        settings: { ...DEFAULTS, vsr: true, hdr: false },
        sourceHdr: false,
        hdrAvailable: false,
        canvasSrgbFallback: false,
        resetStats: false,
      },
      u,
    );
    device.queue.writeBuffer(uniformBuffer, 0, u);
    const statsBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE });
    // An identity tone LUT: the two ends of each axis are enough, the lookup interpolates.
    const lut = device.createTexture({
      size: [2, 2, 2],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const nodes = new Uint16Array(32);
    for (let i = 0; i < 8; i++)
      nodes.set([(i & 1) * 0x3c00, ((i >> 1) & 1) * 0x3c00, (i >> 2) * 0x3c00, 0x3c00], i * 4);
    device.queue.writeTexture({ texture: lut }, nodes, { bytesPerRow: 16, rowsPerImage: 2 }, [2, 2, 2]);
    const target = device.createTexture({
      size: [dw, dh],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const tex = new AiTextures();
    const frame = frameFrom(luma, w, h);
    submit(tex, ai, frame, w, h);
    frame.close();
    const enc = device.createCommandEncoder();
    const res = { uniformBuffer, statsBuffer, toneLutView: lut.createView({ dimension: '3d' }) };
    tex.final(enc, g as never, ai, target.createView(), res);
    device.queue.submit([enc.finish()]);
    const raw = await readTexture(target, 8);
    tex.release();
    return Float32Array.from(raw, f16);
  };

  /**
   * MicroSR's f16 path (luma into r16float, fs_final_micro) against the golden values and against the fragment path (fs_easu_micro into an
   * rgba16float target, then fs_final), on gray frames, where the two must agree: chroma is zero and the luma is the RGB value.
   */
  const checkMicro = async (): Promise<void> => {
    const fast = (await createMicroGpu({ ...g, hasF16: true }, MICRO_MODEL)).fast;
    if (!fast) throw new Error('the f16 MicroSR path did not build');
    const fragment = (await createMicroGpu({ ...g, hasF16: false }, MICRO_MODEL)).fragment!;
    const finalModule = device.createShaderModule({ code: WGSL });
    const finalPipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: finalModule, entryPoint: 'vs_main' },
      fragment: { module: finalModule, entryPoint: 'fs_final', targets: [{ format: 'rgba16float' }] },
    });
    // An identity tone LUT at the extension's size: with only two nodes per axis the filter's 8-bit weights would round the picture to
    // 1/256 steps, which turns a tiny difference between the paths into a whole step.
    const N = TONE_LUT_SIZE;
    const lut = device.createTexture({
      size: [N, N, N],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const nodes = new Uint16Array(N * N * N * 4);
    for (let i = 0; i < N * N * N; i++)
      nodes.set([toF16(i % N, N), toF16(Math.floor(i / N) % N, N), toF16(Math.floor(i / (N * N)), N), 0x3c00], i * 4);
    device.queue.writeTexture({ texture: lut }, nodes, { bytesPerRow: N * 8, rowsPerImage: N }, [N, N, N]);
    const statsBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE });
    const uniformBuffer = device.createBuffer({
      size: UNIFORM_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const toneLutView = lut.createView({ dimension: '3d' });
    const target = (width: number, height: number) =>
      device.createTexture({
        size: [width, height],
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });

    /** `luma` upscaled to `dw` x `dh` at (x, y) of a canvas that much larger, by both paths: the luma and the final picture of each. */
    const both = async (
      luma: Float32Array,
      w: number,
      h: number,
      layout: { x: number; y: number; w: number; h: number; u0: number; v0: number; u1: number; v1: number },
    ) => {
      const u = new Float32Array(UNIFORM_FLOATS);
      packUniforms(
        {
          layout,
          settings: { ...DEFAULTS, vsr: true, hdr: false, adaptive: 0, blackFloor: 0, shadowGamma: 1 },
          sourceHdr: false,
          hdrAvailable: false,
          canvasSrgbFallback: false,
          resetStats: false,
        },
        u,
      );
      device.queue.writeBuffer(uniformBuffer, 0, u);
      const { w: dw, h: dh } = layout;
      const canvas = [dw + 2 * Math.max(0, layout.x), dh + 2 * Math.max(0, layout.y)] as const;
      const [fastFinal, slowFinal] = [target(...canvas), target(...canvas)];
      const mid = target(dw, dh);
      const tex = new MicroTextures();
      const frame = frameFrom(luma, w, h);
      const external = device.importExternalTexture({ source: frame });
      const enc = device.createCommandEncoder();
      tex.encode(enc, g as never, fast, external, uniformBuffer, w, h, dw, dh);
      const fastLuma = textures.get('uhdr-micro-luma')!;
      tex.final(enc, g as never, fast, fastFinal.createView(), { uniformBuffer, statsBuffer, toneLutView });
      microPass(enc, g as never, fragment, mid.createView(), uniformBuffer, external);
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: slowFinal.createView(), loadOp: 'clear', storeOp: 'store' }],
      });
      pass.setPipeline(finalPipeline);
      pass.setBindGroup(
        0,
        device.createBindGroup({
          layout: finalPipeline.getBindGroupLayout(0),
          entries: [
            { binding: B.UNIFORMS, resource: { buffer: uniformBuffer } },
            { binding: B.SAMPLER, resource: sampler },
            { binding: B.MID, resource: mid.createView() },
            { binding: B.STATS, resource: { buffer: statsBuffer } },
            { binding: B.TONE_LUT, resource: toneLutView },
          ],
        }),
      );
      pass.draw(3);
      pass.end();
      device.queue.submit([enc.finish()]);
      frame.close();
      const gotLuma = Float32Array.from(await readTexture(fastLuma, 2), f16);
      const wantLuma = Float32Array.from(await readTexture(mid, 8), f16).filter((_, i) => i % 4 === 0);
      const gotFinal = Float32Array.from(await readTexture(fastFinal, 8), f16);
      const wantFinal = Float32Array.from(await readTexture(slowFinal, 8), f16);
      tex.release();
      for (const t of [fastFinal, slowFinal, mid]) t.destroy();
      return { gotLuma, wantLuma, gotFinal, wantFinal };
    };

    const whole = { u0: 0, v0: 0, u1: 1, v1: 1 };
    const small = await both(testLuma(48, 40), 48, 40, { x: 0, y: 0, w: 72, h: 60, ...whole });
    let goldenErr = 0;
    for (const [x, y, want] of (goldenMicro as Record<string, number[][]>)[MICRO_MODEL.id]!)
      goldenErr = Math.max(goldenErr, Math.abs(small.gotLuma[y! * 72 + x!]! - want!));
    log(`MicroSR f16 luma: golden max err ${goldenErr.toFixed(5)}`);

    let worstLuma = goldenErr;
    let worstFinal = 0;
    const cases = [
      ['1.5x, 48x40', testLuma(48, 40), 48, 40, { x: 0, y: 0, w: 72, h: 60, ...whole }],
      ['2.1x, letterboxed', testLuma(333, 187), 333, 187, { x: 17, y: 9, w: 700, h: 393, ...whole }],
      ['2.1x, flat areas', flatLuma(333, 187), 333, 187, { x: 0, y: 0, w: 700, h: 393, ...whole }],
      [
        '3x, cropped',
        testLuma(333, 187),
        333,
        187,
        { x: 0, y: 0, w: 749, h: 449, u0: 0.125, v0: 0.1, u1: 0.875, v1: 0.9 },
      ],
      ['3x, to the edges', testLuma(64, 48), 64, 48, { x: 0, y: 0, w: 192, h: 144, ...whole }],
    ] as const;
    for (const [name, luma, w, h, layout] of cases) {
      const r = await both(luma, w, h, layout);
      const lumaDiff = maxDiff(r.gotLuma, r.wantLuma);
      const finalDiff = maxDiff(r.gotFinal, r.wantFinal);
      worstLuma = Math.max(worstLuma, lumaDiff);
      worstFinal = Math.max(worstFinal, finalDiff);
      log(
        `MicroSR f16 vs fragment, ${name}: luma max diff ${lumaDiff.toFixed(5)}, final picture ${finalDiff.toFixed(5)}`,
      );
    }
    log(`MICRO_MAX_ERR ${worstLuma.toFixed(5)}`);
    log(`MICRO_FINAL_MAX_ERR ${worstFinal.toFixed(5)}`);
  };
  /**
   * The prepass when the decoded frame is half the size of its target (videoWidth can lead the frames during a rendition switch):
   * the whole frame must still cover the whole target. A ramp along x, then along y (which also shows a vertical flip).
   */
  const checkPrepassUv = async (): Promise<void> => {
    const ai = await createAiGpu({ ...g, hasF16: false }, AI_MODELS[0]!);
    let worstUv = 0;
    for (const axis of ['x', 'y'] as const) {
      const [w, h] = [80, 45];
      const luma = new Float32Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) luma[y * w + x] = axis === 'x' ? x / 79 : y / 44;
      const tex = new AiTextures();
      const frame = frameFrom(luma, w, h);
      submit(tex, ai, frame, 160, 90);
      frame.close();
      // rgb10a2unorm: the luma is the low 10 bits of the first half.
      const raw = await readTexture(textures.get('uhdr-ai-ycc')!, 4);
      const got = [1, 2, 3].map((q) => {
        const [x, y] = axis === 'x' ? [40 * q, 45] : [80, Math.floor((90 * q) / 4)];
        return Math.round(((raw[(y * 160 + x) * 2]! & 1023) / 1023) * 255);
      });
      // The source position of the centre of that target texel.
      const want = [1, 2, 3].map((q) => {
        const n = axis === 'x' ? w : h;
        const at = axis === 'x' ? 40 * q : Math.floor((90 * q) / 4);
        return Math.round((((at + 0.5) / 2 - 0.5) / (n - 1)) * 255);
      });
      worstUv = Math.max(worstUv, maxDiff(got, want));
      log(`prepass of an 80x45 frame into 160x90, ramp along ${axis}: ${got.join('/')}, want ${want.join('/')}`);
      tex.release();
    }
    log(`PREPASS_UV_MAX_ERR ${worstUv}`);
  };
  await checkPrepassUv();

  if (g.hasF16) await checkMicro();
  else log('MicroSR: no shader-f16, the f16 path is not checked');

  // Per model and path: the output against the numpy golden values (gray image: output (x, y) of the doubled luma is sample
  // (x & 1, y & 1) of source pixel (x >> 1, y >> 1)), the two paths against each other over a whole frame, and ms/frame at 1080p.
  // The compute path also: sparse runs against dense ones, and both final passes against each other.
  const paths = [
    ['fragment', false, false],
    ...(g.hasF16 ? [['compute', true, false] as const] : []),
    ...(g.hasF16 && g.hasFormatsTier1 ? [['compute r16', true, true] as const] : []),
  ] as const;
  const W = 48;
  const H = 40;
  let worst = 0;
  let sparseWorst = 0;
  let finalWorst = 0;
  for (const model of AI_MODELS) {
    let reference: Float32Array | null = null;
    let flatReference: Float32Array | null = null;
    let picture: Float32Array | null = null;
    for (const [path, compute, r16] of paths) {
      const t0 = performance.now();
      const ai = await createAiGpu({ ...g, hasF16: compute, hasFormatsTier1: r16 }, model);
      const built = performance.now() - t0;
      if (compute && ai.compute?.r16 !== r16) throw new Error(`${model.id}: the ${path} path did not build`);
      const name = `${model.name.padEnd(10)} ${path}${ai.compute?.subgroup32 ? ' SIMD32' : ''}`;
      const small = await output(ai, testLuma(W, H), W, H);
      let err = 0;
      for (const [x, y, want] of (golden as Record<string, number[][]>)[model.id]!) {
        const got = small[((y! >> 1) * W + (x! >> 1)) * 4 + (y! & 1) * 2 + (x! & 1)]!;
        err = Math.max(err, Math.abs(got - want!));
      }
      worst = Math.max(worst, err);

      // A width and height that are not multiples of the 32x8 tile.
      const odd = await output(ai, testLuma(333, 187), 333, 187);
      let diff = 0;
      if (reference) diff = maxDiff(odd, reference);
      else reference = odd;
      worst = Math.max(worst, diff);
      const flat = await output(ai, flatLuma(333, 187), 333, 187);
      let flatDiff = 0;
      if (flatReference) flatDiff = maxDiff(flat, flatReference);
      else flatReference = flat;
      worst = Math.max(worst, flatDiff);
      log(
        `${name}: built in ${built.toFixed(0)} ms, golden max err ${err.toFixed(5)}` +
          (compute ? `, max diff to fragment ${diff.toFixed(5)}, on flat areas ${flatDiff.toFixed(5)}` : ''),
      );

      if (compute) {
        // One instance over a changing picture (skipping what did not change) against a fresh one per frame.
        const [w, h] = [333, 187];
        const kept = new AiTextures();
        let sparse = 0;
        const counts: string[] = [];
        for (const luma of sequence(w, h, aiHaloRadius(model))) {
          const got = await run(ai, kept, luma, w, h);
          counts.push((await tileCounts(kept)).join('/'));
          sparse = Math.max(sparse, maxDiff(got, await output(ai, luma, w, h)));
        }
        kept.release();
        sparseWorst = Math.max(sparseWorst, sparse);
        log(`${name}: sparse vs dense max diff ${sparse.toFixed(5)} over ${counts.length} frames`);
        log(
          `${name}: tiles NET/DILATED/FLAT/FLAT-and-DILATED of ${Math.ceil(w / 32) * Math.ceil(h / 8)}: ${counts.join(' ')}`,
        );
      }

      const rendered = await finalPicture(ai, testLuma(333, 187), 333, 187);
      if (picture) {
        const d = maxDiff(rendered, picture);
        finalWorst = Math.max(finalWorst, d);
        log(`${name}: final pass at 2.1x, max diff to fragment ${d.toFixed(5)}`);
      } else picture = rendered;

      // Timing: every tile changed each frame (two pictures a code apart take turns), then a still picture.
      const luma = testLuma(1920, 1080);
      const other = luma.map((v) => v + 1 / 255);
      const frames = [frameFrom(luma, 1920, 1080), frameFrom(other, 1920, 1080)];
      const tex = new AiTextures();
      const time = async (pick: (i: number) => VideoFrame) => {
        submit(tex, ai, pick(1), 1920, 1080);
        await device.queue.onSubmittedWorkDone();
        const t = performance.now();
        for (let i = 0; i < 20; i++) {
          submit(tex, ai, pick(i), 1920, 1080);
          await device.queue.onSubmittedWorkDone();
        }
        return ((performance.now() - t) / 20).toFixed(2);
      };
      const moving = await time((i) => frames[i % 2]!);
      const still = await time(() => frames[0]!);
      tex.release();
      for (const f of frames) f.close();
      log(
        `${name}: ${moving} ms/frame changing, ${still} ms/frame still, prepass + network at 1920x1080 (includes importExternalTexture + readiness wait)`,
      );
    }
  }
  log(`GOLDEN_MAX_ERR ${worst.toFixed(5)}`);
  log(`SPARSE_MAX_ERR ${sparseWorst.toFixed(5)}`);
  log(`FINAL_MAX_ERR ${finalWorst.toFixed(5)}`);
}

main()
  .then(
    () => log('DONE'),
    (e) => log('ERROR: ' + ((e && e.message) || e)),
  )
  .finally(() => {
    void fetch('http://localhost:8765/', { method: 'POST', mode: 'no-cors', body: out.join('\n') });
    document.body.setAttribute('data-result', out.join('\n'));
    document.title = 'finished';
    const pre = document.createElement('pre');
    pre.id = 'result';
    pre.textContent = out.join('\n');
    document.body.appendChild(pre);
  });
