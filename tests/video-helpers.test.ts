// @vitest-environment happy-dom
// Video & asset helpers: FramePump single-pending/offscreen invariants, SourceProbe cadence/leak check, and loadAssets retry.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { FramePump } from '../src/content/framepump';
import { SourceProbe } from '../src/content/sourceprobe';

afterEach(() => vi.unstubAllGlobals());

describe('FramePump', () => {
  it('keeps at most 1 callback pending, cancels offscreen (no re-arm), and tolerates missing cancelVideoFrameCallback', () => {
    let next = 1;
    const pending = new Map<number, () => void>();
    const video = {
      requestVideoFrameCallback: (cb: () => void) => (pending.set(next, cb), next++),
      cancelVideoFrameCallback: (id: number) => void pending.delete(id),
      deliver: () => {
        const cbs = [...pending.values()];
        pending.clear();
        cbs.forEach((cb) => cb());
      },
    };
    let visible = true;
    let frames = 0;
    const pump = new FramePump(
      video,
      () => {
        frames++;
        pump.next();
      },
      () => visible,
    );
    pump.arm();
    pump.arm();
    expect(pending.size).toBe(1);
    video.deliver();
    expect(frames).toBe(1);
    expect(pending.size).toBe(1);

    // Offscreen during in-flight frame cancels and blocks re-arming (YouTube source-drop regression)
    visible = false;
    video.deliver();
    pump.arm();
    pump.next();
    expect(pending.size).toBe(0);

    visible = true;
    pump.arm();
    expect(pending.size).toBe(1);
    pump.cancel();
    expect(pump.pending).toBe(false);

    const bare = new FramePump(
      { requestVideoFrameCallback: () => 7 },
      () => {},
      () => true,
    );
    bare.arm();
    expect(() => bare.cancel()).not.toThrow();
    expect(bare.pending).toBe(false);
  });
});

describe('SourceProbe', () => {
  it('probes frame 1 and every 120 frames, closes VideoFrames, resets on src change, and gives up after 5 failures', () => {
    let transfer: string = 'bt709';
    let fail = false;
    let made = 0;
    let closed = 0;
    vi.stubGlobal(
      'VideoFrame',
      class {
        colorSpace = { transfer };
        constructor() {
          made++;
          if (fail) throw new DOMException('no frame', 'InvalidStateError');
        }
        close() {
          closed++;
        }
      },
    );
    const vid = (src = 'https://a.test/1.mp4') => {
      const v = document.createElement('video');
      Object.defineProperty(v, 'currentSrc', { configurable: true, get: () => src });
      return v;
    };
    const p = new SourceProbe();
    const v = vid();
    expect(p.check(v)).toBe(false);
    transfer = 'pq';
    for (let i = 2; i <= 120; i++) expect(p.check(v)).toBe(false);
    expect(made).toBe(1);
    expect(p.check(v)).toBe(true);
    expect([p.hdr, p.transfer, closed]).toEqual([true, 'pq', 2]);

    transfer = 'bt709';
    expect(p.check(vid('https://a.test/2.mp4'))).toBe(true);
    expect(p.hdr).toBe(false);

    const p2 = new SourceProbe();
    fail = true;
    for (let i = 0; i < 6; i++) p2.check(v);
    expect(made).toBe(8); // 3 earlier + 5 failures, then gave up

    vi.stubGlobal('VideoFrame', undefined);
    expect(new SourceProbe().check(v)).toBe(false);
  });
});

describe('loadAssets', () => {
  it('dedupes single-flight requests, guards loadedAssets(), and retries after errors', async () => {
    vi.resetModules();
    let lastError: { message: string } | undefined;
    let answer: (cb: (res?: unknown) => void) => void = () => {};
    const sendMessage = vi.fn((_m: unknown, cb: (res?: unknown) => void) => answer(cb));
    vi.stubGlobal('chrome', {
      runtime: {
        sendMessage,
        get lastError() {
          return lastError;
        },
      },
    });
    const ASSETS = { wgsl: 'fn vs_main() {}', weights: { m: 'AAAA' } };
    const { loadAssets, loadedAssets } = await import('../src/content/assets');
    expect(() => loadedAssets()).toThrow('shaders not loaded');

    answer = (cb) => {
      lastError = { message: 'gone' };
      cb(undefined);
      lastError = undefined;
    };
    await expect(loadAssets()).rejects.toThrow('gone');
    answer = (cb) => cb({ bad: true });
    await expect(loadAssets()).rejects.toThrow('no answer');

    answer = (cb) => queueMicrotask(() => cb(ASSETS));
    const [a, b] = await Promise.all([loadAssets(), loadAssets()]);
    expect(a).toBe(ASSETS);
    expect(b).toBe(ASSETS);
    expect(loadedAssets()).toBe(ASSETS);
    expect(sendMessage).toHaveBeenCalledTimes(3);
  });
});
