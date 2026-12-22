// @vitest-environment happy-dom
// GPU helper contracts: FrameResources lifecycle/rollback, GpuTimer 60-frame summary, PixelProbe decoding, and probeSupport.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fakeDevice, fakeGpu } from './fakegpu';
import { GpuTimer, timingRequested } from '../src/content/gputimer';
import { PROBE_POINTS, PixelProbe, decodeTexel, halfToFloat, probeRequested } from '../src/content/probe';
import { FrameResources } from '../src/content/resources';
import { probeSupport } from '../src/popup/support';

afterEach(() => {
  localStorage.clear();
  vi.restoreAllMocks();
});

describe('FrameResources', () => {
  const FIXED = ['uhdr-uniforms', 'uhdr-hist', 'uhdr-stats'];

  it('rolls back on mid-constructor or bindGroup failure, resizes mid, and destroy() survives throws', () => {
    const fd = fakeDevice();
    const create = fd.device.createBuffer.bind(fd.device);
    let n = 0;
    fd.device.createBuffer = ((d: GPUBufferDescriptor) => {
      if (n++ === 3) throw new Error('OOM');
      return create(d);
    }) as GPUDevice['createBuffer'];
    expect(() => new FrameResources(fakeGpu(fd), true)).toThrow('OOM');
    expect(fd.live()).toEqual([]);

    const fd2 = fakeDevice();
    const r = new FrameResources(fakeGpu(fd2));
    const bg = r.toneLutBindGroup;
    expect(r.toneLutBindGroup).toBe(bg);
    const a = r.ensureMid(1920, 1080);
    const b = r.ensureMid(1280, 720);
    expect(a.texture).toMatchObject({ destroyed: true });
    expect(b.texture).toMatchObject({ destroyed: false, width: 1280 });

    r.releaseFrameSized();
    expect(r.mid).toBeNull();
    expect(fd2.live().map((o) => o.label)).toEqual(FIXED);

    fd2.failNext.bindGroup = new Error('bad layout');
    expect(() => r.ensureMid(640, 360)).toThrow('bad layout');
    expect(fd2.live().map((o) => o.label)).toEqual(FIXED);

    fd2.objects[0]!.destroy = () => {
      throw new Error('lost');
    };
    r.destroy();
    r.destroy();
    expect(r.destroyed).toBe(true);
    expect(fd2.live().map((o) => o.label)).toEqual(['uhdr-uniforms']);
  });
});

describe('GpuTimer', () => {
  const device = (ns: bigint[], fail = false) => {
    const read = {
      mapAsync: vi.fn(() => (fail ? Promise.reject(new Error('lost')) : Promise.resolve())),
      getMappedRange: () => new BigUint64Array(ns).buffer,
      unmap: vi.fn(),
    };
    const buffers = [{}, read];
    return {
      dev: {
        createQuerySet: vi.fn(() => ({ id: 'qs' })),
        createBuffer: vi.fn(() => buffers.shift()),
      } as unknown as GPUDevice,
      read,
    };
  };
  const enc = () => ({ resolveQuerySet: vi.fn(), copyBufferToBuffer: vi.fn() }) as unknown as GPUCommandEncoder;

  it('tracks slots, busy-gates until read-back (even on failure), and logs 60-frame means with - for skipped stages', async () => {
    expect(timingRequested()).toBe(false);
    localStorage.setItem('uhdr-timing', '');
    expect(timingRequested()).toBe(true);

    for (const fail of [false, true]) {
      const t = new GpuTimer(device([0n, 0n], fail).dev);
      t.resolve(enc());
      expect(t.free).toBe(false);
      t.read();
      await Promise.resolve();
      await Promise.resolve();
      expect(t.free).toBe(true);
    }

    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    const NS = [1_000_000n, 3_000_000n, 3_000_000n, 3_250_000n, 3_500_000n, 4_000_000n];
    const { dev, read } = device(NS);
    const t = new GpuTimer(dev);
    for (let i = 0; i < 60; i++) {
      t.writes('ai', 'begin');
      t.writes('ai', 'end');
      t.writes('final');
      t.resolve(enc());
      t.read();
      await Promise.resolve();
      await Promise.resolve();
    }
    expect(read.unmap).toHaveBeenCalledTimes(60);
    expect(info).toHaveBeenCalledExactlyOnceWith(
      '[Universal HDR] GPU ms per frame over 60: ai 2.000 resample - final 0.500 total 2.500',
    );
  });
});

describe('PixelProbe & probeSupport', () => {
  it('decodes IEEE-754 half/8-bit texels and guards PixelProbe in-flight & failed read-back', async () => {
    expect(probeRequested()).toBe(false);
    localStorage.setItem('uhdr-probe', '');
    expect(probeRequested()).toBe(true);
    expect([halfToFloat(0x3c00), halfToFloat(0xc000), halfToFloat(0x0001), halfToFloat(0x7c00)]).toEqual([
      1,
      -2,
      2 ** -24,
      Infinity,
    ]);
    expect(halfToFloat(0x7e00)).toBeNaN();

    const v = new DataView(new ArrayBuffer(8));
    [0x3c00, 0x3800, 0x0000, 0x3c00].forEach((h, i) => v.setUint16(i * 2, h, true));
    expect(decodeTexel(v, 0, 'rgba16float')).toEqual([1, 0.5, 0, 1]);
    expect(decodeTexel(new DataView(new Uint8Array([255, 0, 51, 255]).buffer), 0, 'bgra8unorm')).toEqual([
      0.2, 0, 1, 1,
    ]);

    const bytes = new Uint8Array(256 * PROBE_POINTS.length);
    bytes.set([255, 0, 0, 255], 0);
    let fail = false;
    const buffer = {
      mapAsync: vi.fn(() => (fail ? Promise.reject(new Error('lost')) : Promise.resolve())),
      getMappedRange: () => bytes.buffer,
      unmap: vi.fn(),
      destroy: vi.fn(),
    };
    const probe = new PixelProbe({ createBuffer: () => buffer } as unknown as GPUDevice, 'rgba8unorm');
    const encoder = { copyTextureToBuffer: vi.fn() } as unknown as GPUCommandEncoder;
    const tex = { width: 1000, height: 600 } as GPUTexture;
    const L = { x: 100, y: 50, w: 800, h: 400, u0: 0, v0: 0, u1: 1, v1: 1 };
    expect(probe.copy(encoder, tex, { ...L, w: 0 })).toBe(false);
    expect(probe.copy(encoder, tex, L)).toBe(true);
    expect(probe.copy(encoder, tex, L)).toBe(false);
    probe.read();
    await Promise.resolve();
    expect(probe.values?.[0]).toEqual([1, 0, 0, 1]);

    fail = true;
    expect(probe.copy(encoder, tex, L)).toBe(true);
    probe.read();
    await Promise.resolve();
    await Promise.resolve();
    expect(probe.copy(encoder, tex, L)).toBe(true);
    probe.destroy();
    expect(buffer.destroy).toHaveBeenCalled();
  });

  it('probeSupport classifies no-WebGPU, Firefox (no float canvas), standard toneMapping, and Chrome extended', async () => {
    expect((await probeSupport(undefined)).hdr).toMatch(/no WebGPU/);
    const make = (opts: { throws?: boolean; tone?: string; noCanvas?: boolean } = {}) => {
      const destroy = vi.fn();
      const ctx = {
        configure: vi.fn(() => {
          if (opts.throws) throw new TypeError('unsupported');
        }),
        unconfigure: vi.fn(),
        ...(opts.tone ? { getConfiguration: () => ({ toneMapping: { mode: opts.tone } }) } : {}),
      };
      vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue((opts.noCanvas ? null : ctx) as never);
      return {
        gpu: { requestAdapter: async () => ({ requestDevice: async () => ({ destroy }) }) } as unknown as GPU,
        destroy,
      };
    };
    const ff = make({ throws: true });
    expect(await probeSupport(ff.gpu)).toEqual({ hdr: expect.stringMatching(/cannot draw HDR/), vsr: null });
    expect(ff.destroy).toHaveBeenCalled();
    expect((await probeSupport(make({ tone: 'standard' }).gpu)).hdr).toMatch(/cannot draw HDR/);
    expect(await probeSupport(make({ tone: 'extended' }).gpu)).toEqual({ hdr: null, vsr: null });
    expect((await probeSupport(make({ noCanvas: true }).gpu)).vsr).toMatch(/no WebGPU/);
  });
});
