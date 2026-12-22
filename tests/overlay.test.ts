// @vitest-environment happy-dom
// Overlay edge-case contracts + randomized formal/overlay.qnt invariant driver against a fake GPU.
// Basic rendering and real GPU loss are covered in e2e/render.spec.ts and e2e/lifecycle.spec.ts.
import fc from 'fast-check';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import WEIGHTS from 'virtual:ai-weights';
import type { AiModel } from '../src/content/aimodels';
import { provideAssets } from '../src/content/assets';
import type { GpuState } from '../src/content/gpu';
import { U } from '../src/content/uniforms';
import { fakeDevice, fakeGpu, pipelineName } from './fakegpu';
import type { FakeDevice } from './fakegpu';

const gpu = vi.hoisted(() => ({
  current: null as unknown as GpuState,
  getGPU: vi.fn(),
  ensureAi: vi.fn(),
  ensureMicro: vi.fn(),
}));
vi.mock('../src/content/gpu', async (importOriginal) => {
  const real = await importOriginal<typeof import('../src/content/gpu')>();
  return {
    aiBuildKey: real.aiBuildKey,
    microBuildKey: real.microBuildKey,
    getGPU: gpu.getGPU,
    ensureAi: gpu.ensureAi,
    ensureMicro: gpu.ensureMicro,
    gpuStatus: real.gpuStatus,
  };
});

const intersections: ((entries: { isIntersecting: boolean }[]) => void)[] = [];
vi.stubGlobal(
  'IntersectionObserver',
  class {
    constructor(cb: (entries: { isIntersecting: boolean }[]) => void) {
      intersections.push(cb);
    }
    observe() {}
    disconnect() {}
  },
);
vi.stubGlobal(
  'ResizeObserver',
  class {
    observe() {}
    disconnect() {}
  },
);
const hdrDisplay = Object.assign(new EventTarget(), { matches: true });
vi.stubGlobal('matchMedia', (query: string) => (query === '(dynamic-range: high)' ? hdrDisplay : { matches: false }));

const { Overlay } = await import('../src/content/overlay');
const { failedVideos, overlayByVideo, overlays, setStoredSettings, FRAME_STALL_MS } = await import(
  '../src/content/state'
);

let fd: FakeDevice;
let ctx: {
  configure: ReturnType<typeof vi.fn>;
  unconfigure: ReturnType<typeof vi.fn>;
  getCurrentTexture: () => unknown;
  getConfiguration: () => unknown;
  config: Record<string, unknown> | null;
  noLinear: boolean;
};

function freshGpu(): void {
  fd = fakeDevice();
  gpu.current = fakeGpu(fd);
}

interface TestVideo extends HTMLVideoElement {
  frame(): void;
  rvfc: ReturnType<typeof vi.fn>;
  set(props: Record<string, unknown>): void;
}

function makeVideo(): TestVideo {
  const v = document.createElement('video') as TestVideo;
  const props: Record<string, unknown> = {
    readyState: 4,
    videoWidth: 320,
    videoHeight: 180,
    clientWidth: 960,
    clientHeight: 540,
    paused: false,
    controls: false,
    mediaKeys: null,
    currentSrc: 'https://example.test/a.mp4',
    currentTime: 0,
  };
  for (const k of Object.keys(props)) Object.defineProperty(v, k, { configurable: true, get: () => props[k] });
  v.set = (p) => Object.assign(props, p);
  let pending: (() => void) | null = null;
  v.rvfc = vi.fn((cb: () => void) => {
    pending = cb;
    return 1;
  });
  v.requestVideoFrameCallback = v.rvfc as never;
  v.cancelVideoFrameCallback = () => {
    pending = null;
  };
  v.frame = () => {
    const cb = pending;
    pending = null;
    cb?.();
  };
  document.body.append(v);
  return v;
}

async function startOverlay(v = makeVideo()) {
  const ov = new Overlay(v);
  overlays.add(ov);
  overlayByVideo.set(v, ov);
  await ov.start();
  return { ov, v };
}

const lastFrame = (): string[] => (fd.frames.at(-1) ?? []).map(pipelineName);
provideAssets({ wgsl: '', weights: WEIGHTS });

beforeEach(() => {
  freshGpu();
  gpu.getGPU.mockImplementation(() => Promise.resolve(gpu.current));
  gpu.ensureAi.mockReset();
  gpu.ensureMicro.mockReset();
  intersections.length = 0;
  ctx = {
    config: null,
    noLinear: false,
    configure: vi.fn((c: Record<string, unknown>) => {
      if (c.colorSpace === 'srgb-linear' && ctx.noLinear) throw new TypeError('not a valid enum value');
      ctx.config = c;
    }),
    unconfigure: vi.fn(),
    getCurrentTexture: () => ({
      label: 'canvas',
      width: 960,
      height: 540,
      createView: () => ({ of: { label: 'canvas' } }),
    }),
    getConfiguration: () => ctx.config,
  };
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(((type: string) =>
    type === 'webgpu' ? ctx : null) as never);
  setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 0 });
});

afterEach(() => {
  for (const ov of Array.from(overlays)) ov.destroy('test end', false);
  document.body.innerHTML = '';
  vi.restoreAllMocks();
});

describe('Overlay edge-case contracts', () => {
  it('falls back to srgb when srgb-linear throws, and to 8-bit without float canvases', async () => {
    ctx.noLinear = true;
    const { ov } = await startOverlay();
    expect(ov.status().colorSpace).toBe('srgb (fallback)');
    ov.destroy('done', false);

    gpu.current.canvasFormat = 'bgra8unorm';
    const second = await startOverlay();
    expect(second.ov.status()).toMatchObject({ colorSpace: 'srgb (fallback)', hdrAvailable: false });
  });

  it('ends on EME (encrypted), CORS SecurityError, and persistent OperationError, but ignores transient OperationError', async () => {
    const { ov, v } = await startOverlay();
    v.dispatchEvent(new Event('encrypted'));
    expect(ov.destroyed).toBe(true);
    expect(failedVideos.has(v)).toBe(true);

    const s2 = await startOverlay();
    fd.importError = Object.assign(new Error('tainted'), { name: 'SecurityError' });
    s2.v.frame();
    expect(s2.ov.destroyed).toBe(true);
    fd.importError = null;

    const s3 = await startOverlay();
    fd.importError = Object.assign(new Error("doesn't have back resource"), { name: 'OperationError' });
    const framesBefore = fd.frames.length;
    s3.v.frame();
    expect(s3.ov.destroyed).toBe(false);
    expect(fd.frames.length).toBe(framesBefore);
    for (let i = 0; i < 120; i++) s3.v.frame();
    expect(s3.ov.destroyed).toBe(true);
  });

  it('steps aside for native HDR VideoFrame and ShadowRoot fullscreen, and restores when done', async () => {
    let transfer: string = 'pq';
    vi.stubGlobal(
      'VideoFrame',
      class {
        colorSpace = { transfer };
        close() {}
      },
    );
    const { ov, v } = await startOverlay();
    expect(ov.status().sourceHdr).toBe(true);
    expect(ov.canvas.style.display).toBe('none');
    expect(v.style.opacity).toBe('');

    transfer = 'bt709';
    v.set({ currentSrc: 'https://example.test/sdr.mp4' });
    v.dispatchEvent(new Event('loadeddata'));
    v.frame();
    expect(ov.status().sourceHdr).toBe(false);
    expect(ov.canvas.style.display).not.toBe('none');

    // ShadowRoot fullscreen
    const host = document.createElement('div');
    const shadow = host.attachShadow({ mode: 'open' });
    const sv = makeVideo();
    shadow.append(sv);
    document.body.append(host);
    const s = await startOverlay(sv);
    Object.defineProperty(document, 'fullscreenElement', { configurable: true, value: host });
    Object.defineProperty(shadow, 'fullscreenElement', { configurable: true, value: sv });
    document.dispatchEvent(new Event('fullscreenchange'));
    expect(s.ov.canvas.style.display).toBe('none');
    Object.defineProperty(document, 'fullscreenElement', { configurable: true, value: null });
    Object.defineProperty(shadow, 'fullscreenElement', { configurable: true, value: null });
  });

  it('clips canvas off native controls on pause/hover, re-hides on site opacity write, and re-arms via watchdog', async () => {
    const { ov, v } = await startOverlay();
    v.set({ controls: true, paused: true });
    v.dispatchEvent(new Event('pause'));
    expect(ov.canvas.style.clipPath).toContain('inset');
    expect(v.style.opacity).toBe('');

    v.set({ paused: false });
    v.dispatchEvent(new Event('play'));
    v.style.opacity = '0.9';
    await Promise.resolve();
    expect(v.style.opacity).toBe('0');

    const now = performance.now();
    vi.spyOn(performance, 'now').mockReturnValue(now + FRAME_STALL_MS + 1000);
    const calls = v.rvfc.mock.calls.length;
    ov.watchdog();
    expect(v.rvfc.mock.calls.length).toBeGreaterThan(calls);
  });

  it('defers canvas resize while frames are in flight or ABR import fails, and caches AI build failure per device', async () => {
    setStoredSettings({ preset: 'low', powerSource: 'plugged', hdr: true, vsr: false, adaptive: 0 });
    const { ov, v } = await startOverlay();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([320, 180]);
    fd.holdWork = true;
    v.frame();
    v.frame();
    setStoredSettings({ preset: 'low', powerSource: 'plugged', hdr: true, vsr: true, adaptive: 0 });
    ov.applySettings();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([320, 180]);
    fd.holdWork = false;
    fd.finishWork();
    await Promise.resolve();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([960, 540]);
    expect(lastFrame()).toEqual(['easu', 'final']);

    // Device-level AI build failure surfaces an error note and stays on EASU
    gpu.ensureAi.mockImplementation(async (g: GpuState, m: { id: string }) => {
      g.buildFailures.set(`ai:${m.id}`, 'OOM');
      throw new Error('OOM');
    });
    setStoredSettings({ preset: 'high', powerSource: 'plugged', adaptive: 0 });
    ov.applySettings();
    await Promise.resolve();
    await Promise.resolve();
    const tries = gpu.ensureAi.mock.calls.length;
    ov.applySettings();
    await Promise.resolve();
    expect(gpu.ensureAi.mock.calls.length).toBe(tries);
    expect(ov.status().upscalerNote?.severity).toBe('error');
  });

  it('keeps stats on pause/resume, resets on MSE stream switch, and forces full tiles after seek or new source', async () => {
    setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 1, hdr: true });
    const { v } = await startOverlay();
    v.frame();
    v.frame();
    v.dispatchEvent(new Event('playing'));
    expect((fd.writes.at(-1)!.data as Float32Array)[U.RESET_STATS]).toBe(0);
    v.set({ currentSrc: 'blob:https://example.test/programme' });
    v.dispatchEvent(new Event('playing'));
    expect((fd.writes.at(-1)!.data as Float32Array)[U.RESET_STATS]).toBe(1);

    const named = (name: string) => ({ name }) as never;
    const computeAi = (model: AiModel) => ({
      model,
      groups: 2,
      layoutPrepass: named('p'),
      layoutFinal: named('f'),
      prepass: named('ai-prepass'),
      final: named('ai-final'),
      fragment: null,
      compute: {
        r16: false,
        layoutL0: named('l0'),
        layoutHidden: named('lh'),
        layoutLast: named('ll'),
        layoutFlat: named('lf'),
        l0: named('ai-l0'),
        hidden: Array.from({ length: model.mid + 1 }, () => named('ai-hidden')),
        last: named('ai-last'),
        flat: named('ai-flat'),
        scheduler: {
          layoutClassify: named('c'),
          layoutDilate: named('d'),
          layoutRing: named('r'),
          classify: named('ai-classify'),
          dilate: named('ai-dilate'),
          ring: named('ai-ring'),
        },
      },
    });
    setStoredSettings({ preset: 'medium', powerSource: 'plugged', adaptive: 0 });
    gpu.ensureAi.mockImplementation((g: GpuState, model: AiModel) => {
      g.ai.set(model.id, computeAi(model) as never);
      return Promise.resolve();
    });
    const { v: v2 } = await startOverlay();
    await Promise.resolve();
    const full = () =>
      (
        fd.writes.filter((w) => (w.buffer as { label?: string }).label === 'uhdr-ai-sparse').at(-1)!.data as Uint32Array
      )[2] === 1;
    expect(full()).toBe(true);
    v2.set({ currentTime: 1 });
    v2.frame();
    expect(full()).toBe(false);
    v2.set({ currentTime: 9 });
    v2.dispatchEvent(new Event('seeked'));
    expect(full()).toBe(true);
    v2.set({ currentTime: 10 });
    v2.frame();
    expect(full()).toBe(false);
    v2.set({ currentSrc: 'https://example.test/b.mp4', currentTime: 0 });
    v2.dispatchEvent(new Event('loadstart'));
    expect(full()).toBe(true);
  });
});

// Keeps formal/overlay.qnt honest: real Overlay driven through random event orders.
describe('any order of device loss, teardown, scrolling and frames', () => {
  const event = fc.constantFrom(
    'frame',
    'frame',
    'frame',
    'workDone',
    'grant',
    'fail',
    'lose',
    'destroy',
    'offscreen',
    'onscreen',
  );
  const tick = async () => {
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
  };

  it('tears down cleanly, never queues more than two frames or draws on a lost device, and never gets stuck', async () => {
    await fc.assert(
      fc.asyncProperty(fc.array(event, { maxLength: 30 }), async (events) => {
        freshGpu();
        fd.holdWork = true;
        intersections.length = 0;
        const waiting: { grant: () => void; fail: () => void }[] = [];
        gpu.getGPU.mockImplementation(
          () =>
            new Promise((resolve, reject) =>
              waiting.push({ grant: () => resolve(gpu.current), fail: () => reject(new Error('no GPU')) }),
            ),
        );
        const settle = (how: 'grant' | 'fail') => waiting.splice(0).forEach((w) => w[how]());
        const lost: { device: FakeDevice; frames: number }[] = [];
        const v = makeVideo();
        const ov = new Overlay(v);
        overlays.add(ov);
        overlayByVideo.set(v, ov);
        void ov.start();
        let unfinished = 0;

        for (const e of events) {
          const before = fd.frames.length;
          if (e === 'frame') v.frame();
          else if (e === 'workDone') {
            fd.finishWork();
            unfinished = 0;
          } else if (e === 'grant' || e === 'fail') settle(e);
          else if (e === 'lose') {
            lost.push({ device: fd, frames: fd.frames.length });
            freshGpu();
            fd.holdWork = true;
            unfinished = 0;
            if (overlays.has(ov)) ov.onDeviceLost();
          } else if (e === 'destroy') ov.destroy('test', false);
          else intersections.at(-1)?.([{ isIntersecting: e === 'onscreen' }]);
          await tick();

          if (e !== 'lose') unfinished += fd.frames.length - before;
          else unfinished = fd.frames.length;
          expect(unfinished).toBeLessThanOrEqual(2);
          for (const l of lost) expect(l.device.frames).toHaveLength(l.frames);
          if (ov.destroyed) {
            expect(v.style.getPropertyValue('opacity')).toBe('');
            expect(ov.canvas.isConnected).toBe(false);
            expect(overlays.has(ov)).toBe(false);
          }
        }

        settle('grant');
        await tick();
        fd.finishWork();
        await tick();
        intersections.at(-1)?.([{ isIntersecting: true }]);
        await tick();
        const before = fd.frames.length;
        v.frame();
        if (ov.destroyed) expect(fd.frames).toHaveLength(before);
        else expect(fd.frames.length).toBeGreaterThan(before);

        ov.destroy('next run', false);
        document.body.innerHTML = '';
      }),
      { numRuns: 80 },
    );
  });
});
