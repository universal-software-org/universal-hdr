// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import WGSL from 'virtual:wgsl';
import WGSL_F16 from 'virtual:wgsl-f16';
import golden from '../../shared/ai/golden.json';
import { AiTextures, createAiGpu } from '../../src/content/ai';
import type { AiGpu } from '../../src/content/ai';
import { AI_MODELS, aiShape } from '../../src/content/aimath';
import type { AiModel } from '../../src/content/aimath';

const out: string[] = [];
const log = (s: string) => { out.push(s); };

function testLuma(w: number, h: number): Float32Array {
  const v = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const base = ((x * 5 + y * 3) % 256) / 256 * 0.5;
    const box = x >= 10 && x < 30 && y >= 8 && y < 24 ? 0.4 : 0;
    const tex = 0.05 * ((x * y) % 7) / 6;
    v[y * w + x] = base + box + tex;
  }
  return v;
}

function frameFrom(luma: Float32Array, w: number, h: number): VideoFrame {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const b = Math.round(Math.min(1, Math.max(0, luma[i]!)) * 255);
    img.data[i * 4] = b; img.data[i * 4 + 1] = b; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return new VideoFrame(c, { timestamp: 0 });
}

async function main() {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no adapter');
  log('adapter: ' + JSON.stringify({ v: adapter.info.vendor, a: adapter.info.architecture, d: adapter.info.description }));
  const hasF16 = adapter.features.has('shader-f16');
  log('shader-f16: ' + hasF16);
  const device = await adapter.requestDevice(hasF16 ? { requiredFeatures: ['shader-f16'] } : undefined);
  device.addEventListener('uncapturederror', (e) => log('UNCAPTURED: ' + e.error.message));
  const module = device.createShaderModule({ label: 'uhdr', code: WGSL });
  const info = await module.getCompilationInfo();
  for (const m of info.messages) log(`wgsl ${m.type} ${m.lineNum}:${m.linePos} ${m.message}`);
  if (info.messages.some((m) => m.type === 'error')) throw new Error('WGSL compile error');
  let moduleF16: GPUShaderModule | null = null;
  if (hasF16) {
    moduleF16 = device.createShaderModule({ label: 'uhdr-f16', code: WGSL_F16 });
    const info16 = await moduleF16.getCompilationInfo();
    for (const m of info16.messages) log(`wgsl(f16) ${m.type} ${m.lineNum}:${m.linePos} ${m.message}`);
    if (info16.messages.some((m) => m.type === 'error')) throw new Error('WGSL (f16) compile error');
  }
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  const g = { device, sampler } as never;
  const dummy = device.createTexture({ size: [1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING }).createView();

  const run = async (ai: AiGpu, model: AiModel, w: number, h: number, dw: number, dh: number, luma: Float32Array, iters: number) => {
    const ub = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const u = new Float32Array(28);
    u[2] = 1; u[3] = 1; u[6] = dw; u[7] = dh; u[12] = 1;
    device.queue.writeBuffer(ub, 0, u);
    const target = device.createTexture({ size: [dw, dh], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const tv = target.createView();
    const tex = new AiTextures();
    const frame = frameFrom(luma, w, h);
    const submit = () => {
      const external = device.importExternalTexture({ source: frame });
      const enc = device.createCommandEncoder();
      tex.encode(enc, g, ai, model, ub, external, dummy, w, h);
      tex.resample(enc, g, ai, tv, ub, external, dummy);
      device.queue.submit([enc.finish()]);
    };
    submit();
    await device.queue.onSubmittedWorkDone();
    let ms = 0;
    if (iters > 0) {
      const t = performance.now();
      for (let i = 0; i < iters; i++) { submit(); if (i % 10 === 9) await device.queue.onSubmittedWorkDone(); } // batched: closer to GPU time than waiting per frame
      await device.queue.onSubmittedWorkDone();
      ms = (performance.now() - t) / iters;
    }
    return { target, ms, frame };
  };

  // Per model: correctness vs numpy golden values (gray image, exact 2x => output gray = doubled luma), then timing at 1080p -> 4K.
  // Models of one shape share their pipelines (like the extension does), so only the first one of a shape pays for the build.
  const big = testLuma(1920, 1080);
  let worst = 0;
  for (const half of hasF16 ? [false, true] : [false]) {
  const shapes = new Map<string, AiGpu>();
  log(half ? '--- fp16 module ---' : '--- fp32 module ---');
  for (const model of AI_MODELS) {
    const t0 = performance.now();
    let ai = shapes.get(aiShape(model));
    if (!ai) {
      ai = await createAiGpu(device, module, model, half ? moduleF16 : null);
      shapes.set(aiShape(model), ai);
      log(`${aiShape(model)}: pipelines created in ${(performance.now() - t0).toFixed(0)} ms`);
    }
    const W = 48, H = 40;
    const { target } = await run(ai, model, W, H, W * 2, H * 2, testLuma(W, H), 0);
    const bpr = Math.ceil(W * 2 * 8 / 256) * 256;
    const buf = device.createBuffer({ size: bpr * H * 2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: target }, { buffer: buf, bytesPerRow: bpr }, [W * 2, H * 2]);
    device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const dv = new DataView(buf.getMappedRange());
    const f16 = (o: number) => {
      const h = dv.getUint16(o, true), s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
      const v = e === 0 ? m * 2 ** -24 : (1 + m / 1024) * 2 ** (e - 15);
      return s ? -v : v;
    };
    let err = 0;
    for (const [x, y, want] of (golden as Record<string, number[][]>)[model.id]!) {
      err = Math.max(err, Math.abs(f16(y! * bpr + x! * 8) - want!));
    }
    worst = Math.max(worst, err);
    const r = await run(ai, model, 1920, 1080, 3840, 2160, big, 100);
    log(`${half ? 'f16' : 'f32'} ${model.name.padEnd(10)} golden max err ${err.toFixed(5)}, ${r.ms.toFixed(2)} ms/frame 1920x1080 -> 3840x2160 (includes importExternalTexture + readiness wait)`);
  }
  }
  log(`GOLDEN_MAX_ERR ${worst.toFixed(5)}`);
}

main().then(() => log('DONE'), (e) => log('ERROR: ' + (e && e.message || e)))
  .finally(() => { void fetch('http://localhost:8765/', { method: 'POST', mode: 'no-cors', body: out.join('\n') }); document.body.setAttribute('data-result', out.join('\n')); document.title = 'finished'; const pre = document.createElement('pre'); pre.id = 'result'; pre.textContent = out.join('\n'); document.body.appendChild(pre); });
