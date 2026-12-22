// @vitest-environment happy-dom
// The opt-in GPU stage timer against a fake device: query slots, read-back and the summary every 60 frames.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { GpuTimer, timingRequested } from '../src/content/gputimer';

vi.stubGlobal('GPUBufferUsage', { QUERY_RESOLVE: 1, COPY_SRC: 2, COPY_DST: 4, MAP_READ: 8 });
vi.stubGlobal('GPUMapMode', { READ: 1 });

/** A device whose read-back buffer maps to the given timestamps (ns), or rejects. */
function device(ns: bigint[], fail = false) {
  const read = {
    mapAsync: vi.fn(() => (fail ? Promise.reject(new Error('lost')) : Promise.resolve())),
    getMappedRange: () => new BigUint64Array(ns).buffer,
    unmap: vi.fn(),
  };
  const buffers = [{}, read];
  const dev = {
    createQuerySet: vi.fn(() => ({ id: 'qs' })),
    createBuffer: vi.fn(() => buffers.shift()),
  };
  return { dev: dev as unknown as GPUDevice, read };
}

afterEach(() => {
  localStorage.clear();
  vi.restoreAllMocks();
});

describe('timingRequested', () => {
  it('follows the uhdr-timing key', () => {
    expect(timingRequested()).toBe(false);
    localStorage.setItem('uhdr-timing', '');
    expect(timingRequested()).toBe(true);
  });
});

describe('GpuTimer', () => {
  const encoder = () =>
    ({
      resolveQuerySet: vi.fn(),
      copyBufferToBuffer: vi.fn(),
    }) as unknown as GPUCommandEncoder;

  it('gives each stage its own pair of slots, split over two passes when asked', () => {
    const t = new GpuTimer(device([]).dev);
    expect(t.writes('ai', 'begin')).toEqual(expect.objectContaining({ beginningOfPassWriteIndex: 0 }));
    expect(t.writes('ai', 'begin')).not.toHaveProperty('endOfPassWriteIndex');
    expect(t.writes('ai', 'end')).toEqual(expect.objectContaining({ endOfPassWriteIndex: 1 }));
    expect(t.writes('ai', 'end')).not.toHaveProperty('beginningOfPassWriteIndex');
    expect(t.writes('resample')).toMatchObject({
      beginningOfPassWriteIndex: 2,
      endOfPassWriteIndex: 3,
    });
    expect(t.writes('final')).toMatchObject({
      beginningOfPassWriteIndex: 4,
      endOfPassWriteIndex: 5,
    });
  });

  it('is busy from the resolve until the read-back lands, also when it fails', async () => {
    for (const fail of [false, true]) {
      const t = new GpuTimer(device([0n, 0n], fail).dev);
      const enc = encoder();
      t.resolve(enc);
      expect(enc.resolveQuerySet).toHaveBeenCalledOnce();
      expect(t.free).toBe(false);
      t.read();
      await vi.waitFor(() => expect(t.free).toBe(true));
    }
  });

  /** Measures `frames` frames that each encode `stages`. */
  async function measure(t: GpuTimer, frames: number, stages: ('ai' | 'resample' | 'final')[]) {
    for (let i = 0; i < frames; i++) {
      for (const stage of stages) t.writes(stage);
      t.resolve(encoder());
      t.read();
      await vi.waitFor(() => expect(t.free).toBe(true));
    }
  }

  // ai 2 ms, resample 0.25 ms, final 0.5 ms
  const NS = [1_000_000n, 3_000_000n, 3_000_000n, 3_250_000n, 3_500_000n, 4_000_000n];

  it('logs the mean stage times and their total every 60 frames', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    const { dev, read } = device(NS);
    await measure(new GpuTimer(dev), 60, ['ai', 'resample', 'final']);
    expect(read.unmap).toHaveBeenCalledTimes(60);
    expect(info).toHaveBeenCalledExactlyOnceWith(
      '[Universal HDR] GPU ms per frame over 60: ai 2.000 resample 0.250 final 0.500 total 2.750',
    );
  });

  it('reports a stage that did not run as -, whatever its slots still hold', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    await measure(new GpuTimer(device(NS).dev), 60, ['final']);
    expect(info).toHaveBeenCalledExactlyOnceWith(
      '[Universal HDR] GPU ms per frame over 60: ai - resample - final 0.500 total 0.500',
    );
  });
});
