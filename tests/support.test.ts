// @vitest-environment happy-dom
// The popup's browser-support probe against fake WebGPU objects: what a browser without WebGPU, Firefox (no float canvas) and Chrome give.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { probeSupport } from '../src/popup/support';

/** A fake GPU whose canvas throws on `configure` (Firefox) or reports the tone mapping it kept. */
function fakeGpu(canvas: { throws?: boolean; tone?: string | null; noCanvas?: boolean } = {}) {
  const destroy = vi.fn();
  const ctx = {
    configure: vi.fn(() => {
      if (canvas.throws) throw new TypeError('rgba16float not supported');
    }),
    unconfigure: vi.fn(),
    ...(canvas.tone !== undefined ? { getConfiguration: () => ({ toneMapping: { mode: canvas.tone } }) } : {}),
  };
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue((canvas.noCanvas ? null : ctx) as never);
  const gpu = { requestAdapter: async () => ({ requestDevice: async () => ({ destroy }) }) } as unknown as GPU;
  return { gpu, destroy };
}

afterEach(() => vi.restoreAllMocks());

describe('browser support probe', () => {
  it('without WebGPU neither part can run', async () => {
    const s = await probeSupport(undefined);
    expect(s.hdr).toMatch(/no WebGPU/);
    expect(s.vsr).toBe(s.hdr);
    expect((await probeSupport({ requestAdapter: async () => null } as unknown as GPU)).vsr).toMatch(/no WebGPU/);
    const failing = { requestAdapter: async () => Promise.reject(new Error('blocked')) } as unknown as GPU;
    expect((await probeSupport(failing)).hdr).toMatch(/no WebGPU/);
  });

  it('a browser that refuses the float canvas (Firefox) upscales but has no HDR', async () => {
    const { gpu, destroy } = fakeGpu({ throws: true });
    const s = await probeSupport(gpu);
    expect(s.vsr).toBeNull();
    expect(s.hdr).toMatch(/cannot draw HDR/);
    expect(destroy).toHaveBeenCalled();
  });

  it('a canvas that drops extended tone mapping has no HDR either', async () => {
    expect((await probeSupport(fakeGpu({ tone: 'standard' }).gpu)).hdr).toMatch(/cannot draw HDR/);
  });

  it('Chrome and Edge run both; a browser without getConfiguration is trusted, as in the overlay', async () => {
    const { gpu, destroy } = fakeGpu({ tone: 'extended' });
    expect(await probeSupport(gpu)).toEqual({ hdr: null, vsr: null });
    expect(destroy).toHaveBeenCalled();
    expect(await probeSupport(fakeGpu().gpu)).toEqual({ hdr: null, vsr: null });
  });

  it('no WebGPU canvas context means nothing can be drawn', async () => {
    expect((await probeSupport(fakeGpu({ noCanvas: true }).gpu)).vsr).toMatch(/no WebGPU/);
  });
});
