// @vitest-environment happy-dom
// The opt-in GPU stage timer against a fake device: query slots, read-back and the summary every 120 frames.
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
  it('hands out slots 0-1 for the clean-up pass and 2-3 for the final pass', () => {
    const t = new GpuTimer(device([]).dev);
    expect(t.writes('clean')).toMatchObject({ beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 });
    expect(t.writes('final')).toMatchObject({ beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 });
  });

  it('is busy from the resolve until the read-back lands, also when it fails', async () => {
    for (const fail of [false, true]) {
      const t = new GpuTimer(device([0n, 0n, 0n, 0n], fail).dev);
      const enc = { resolveQuerySet: vi.fn(), copyBufferToBuffer: vi.fn() };
      t.resolve(enc as unknown as GPUCommandEncoder);
      expect(enc.resolveQuerySet).toHaveBeenCalledOnce();
      expect(t.free).toBe(false);
      t.read(true);
      await vi.waitFor(() => expect(t.free).toBe(true));
    }
  });

  it('logs the mean stage times every 120 frames', async () => {
    const info = vi.spyOn(console, 'info').mockImplementation(() => {});
    // clean 1 ms, upscale + analysis 2 ms, final 0.5 ms
    const { dev, read } = device([0n, 1_000_000n, 3_000_000n, 3_500_000n]);
    const t = new GpuTimer(dev);
    for (let i = 0; i < 120; i++) {
      t.read(i % 2 === 0);
      await Promise.resolve();
      await Promise.resolve();
    }
    await vi.waitFor(() => expect(info).toHaveBeenCalledOnce());
    expect(read.unmap).toHaveBeenCalledTimes(120);
    expect(info.mock.calls[0]![0]).toMatch(/over 120: clean 1\.000, upscale\+analysis 2\.000, final 0\.500/);
  });
});
