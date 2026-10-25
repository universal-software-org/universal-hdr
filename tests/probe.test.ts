// @vitest-environment happy-dom
// The opt-in output pixel probe: the opt-in key, texel decoding and the read-back against a fake buffer.
import { afterEach, describe, expect, it, vi } from 'vitest';
import './fakegpu';
import { PROBE_POINTS, PixelProbe, decodeTexel, halfToFloat, probeRequested } from '../src/content/probe';

afterEach(() => localStorage.clear());

describe('probeRequested', () => {
  it('follows the uhdr-probe key', () => {
    expect(probeRequested()).toBe(false);
    localStorage.setItem('uhdr-probe', '');
    expect(probeRequested()).toBe(true);
  });
});

describe('halfToFloat', () => {
  it.each([
    [0x0000, 0],
    [0x3c00, 1],
    [0xc000, -2],
    [0x3800, 0.5],
    [0x0001, 2 ** -24],
    [0x7bff, 65504],
    [0x7c00, Infinity],
  ])('%s', (h, want) => expect(halfToFloat(h)).toBe(want));
  it('NaN', () => expect(halfToFloat(0x7e00)).toBeNaN());
});

describe('decodeTexel', () => {
  it('reads rgba16float, rgba8unorm and bgra8unorm', () => {
    const v = new DataView(new ArrayBuffer(8));
    [0x3c00, 0x3800, 0x0000, 0x3c00].forEach((h, i) => v.setUint16(i * 2, h, true));
    expect(decodeTexel(v, 0, 'rgba16float')).toEqual([1, 0.5, 0, 1]);
    const b = new DataView(new Uint8Array([255, 0, 51, 255]).buffer);
    expect(decodeTexel(b, 0, 'rgba8unorm')).toEqual([1, 0, 0.2, 1]);
    expect(decodeTexel(b, 0, 'bgra8unorm')).toEqual([0.2, 0, 1, 1]);
  });
});

describe('PixelProbe', () => {
  function setup(fail = false) {
    const bytes = new Uint8Array(256 * PROBE_POINTS.length);
    bytes.set([255, 0, 0, 255], 0);
    bytes.set([0, 0, 255, 255], 256);
    const buffer = {
      mapAsync: vi.fn(() => (fail ? Promise.reject(new Error('lost')) : Promise.resolve())),
      getMappedRange: () => bytes.buffer,
      unmap: vi.fn(),
      destroy: vi.fn(),
    };
    const device = { createBuffer: () => buffer } as unknown as GPUDevice;
    const copies: { origin: number[]; offset: number }[] = [];
    const encoder = {
      copyTextureToBuffer: (src: { origin: number[] }, dst: { offset: number }) =>
        copies.push({ origin: src.origin, offset: dst.offset }),
    } as unknown as GPUCommandEncoder;
    const texture = { width: 1000, height: 600 } as GPUTexture;
    return { probe: new PixelProbe(device, 'rgba8unorm'), buffer, encoder, texture, copies };
  }
  const L = { x: 100, y: 50, w: 800, h: 400, u0: 0, v0: 0, u1: 1, v1: 1 };

  it('copies each point of the destination rectangle and decodes the read-back', async () => {
    const { probe, encoder, texture, copies } = setup();
    expect(probe.copy(encoder, texture, L)).toBe(true);
    expect(copies).toEqual([
      { origin: [300, 290], offset: 0 },
      { origin: [700, 290], offset: 256 },
    ]);
    expect(probe.copy(encoder, texture, L)).toBe(false); // the read-back is still in flight
    probe.read();
    await Promise.resolve();
    expect(probe.values).toEqual([
      [1, 0, 0, 1],
      [0, 0, 1, 1],
    ]);
    expect(probe.copy(encoder, texture, L)).toBe(true);
  });

  it('copies nothing for an empty rectangle, and recovers from a failed read-back', async () => {
    const { probe, encoder, texture, buffer } = setup(true);
    expect(probe.copy(encoder, texture, { ...L, w: 0 })).toBe(false);
    expect(probe.copy(encoder, texture, L)).toBe(true);
    probe.read();
    await Promise.resolve();
    await Promise.resolve();
    expect(probe.values).toBeNull();
    expect(probe.copy(encoder, texture, L)).toBe(true);
    probe.destroy();
    expect(buffer.destroy).toHaveBeenCalled();
  });
});
