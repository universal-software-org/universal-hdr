// @vitest-environment happy-dom
// The overlay's life cycle against a fake WebGPU device (tests/fakegpu.ts): start-up and its refusals, hiding and restoring the video,
// the passes of a frame, the lazy AI pipelines, device loss and every way an overlay ends. Real rendering is in e2e/render.spec.ts.
import fc from 'fast-check';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fakeDevice, fakeGpu, pipelineName } from './fakegpu';
import type { FakeDevice } from './fakegpu';
import type { GpuState } from '../src/content/gpu';
import { MICRO_MODEL } from '../src/content/aimodels';
import { U } from '../src/content/uniforms';
import { provideAssets } from '../src/content/assets';
import WEIGHTS from 'virtual:ai-weights';
import type { AiModel } from '../src/content/aimodels';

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

// Observers the tests drive by hand (happy-dom has no layout, so it would never report anything).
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
type ResizeEntry = Partial<Pick<ResizeObserverEntry, 'devicePixelContentBoxSize' | 'contentRect'>>;
const resizes: ((entries: ResizeEntry[]) => void)[] = [];
vi.stubGlobal(
  'ResizeObserver',
  class {
    constructor(cb: (entries: ResizeEntry[]) => void) {
      resizes.push(cb);
    }
    observe() {}
    disconnect() {}
  },
);

// An HDR display (state.ts reads it at load): happy-dom answers no to every media query.
const hdrDisplay = Object.assign(new EventTarget(), { matches: true });
vi.stubGlobal('matchMedia', (query: string) => (query === '(dynamic-range: high)' ? hdrDisplay : { matches: false }));

const { Overlay, DEVICE_LOSS_WINDOW_MS } = await import('../src/content/overlay');
const { failedVideos, overlayByVideo, overlays, setStoredSettings, state } = await import('../src/content/state');
const { FRAME_STALL_MS, MAX_DIM } = await import('../src/content/state');

let fd: FakeDevice;
/** The canvas context every overlay canvas gets; `noLinear` makes 'srgb-linear' throw like Brave does. */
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
  /** Runs the pending requestVideoFrameCallback, as a new video frame would. */
  frame(): void;
  rvfc: ReturnType<typeof vi.fn>;
  set(
    props: Partial<
      Record<
        | 'paused'
        | 'controls'
        | 'readyState'
        | 'videoWidth'
        | 'videoHeight'
        | 'clientWidth'
        | 'clientHeight'
        | 'mediaKeys'
        | 'currentSrc'
        | 'currentTime',
        unknown
      >
    >,
  ): void;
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

/** The pipelines of the last submitted frame, in pass order. */
const lastFrame = (): string[] => (fd.frames.at(-1) ?? []).map(pipelineName);

provideAssets({ wgsl: '', weights: WEIGHTS }); // what the background sends (the AI layers upload the real weights)

beforeEach(() => {
  freshGpu();
  gpu.getGPU.mockImplementation(() => Promise.resolve(gpu.current));
  gpu.ensureAi.mockReset();
  gpu.ensureMicro.mockReset();
  intersections.length = 0;
  resizes.length = 0;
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

describe('start', () => {
  it('leaves the video (its poster) showing and the canvas hidden until the first frame is drawn', async () => {
    const v = makeVideo();
    v.set({ readyState: 1 }); // metadata only: nothing to draw yet
    const { ov } = await startOverlay(v);
    expect(fd.frames).toHaveLength(0);
    expect(v.style.getPropertyValue('opacity')).toBe('');
    expect(ov.canvas.style.display).toBe('none');
    v.set({ readyState: 4 });
    v.frame();
    expect(fd.frames).toHaveLength(1);
    expect(v.style.getPropertyValue('opacity')).toBe('0');
    expect(ov.canvas.style.display).toBe('block');
  });

  it('puts the canvas after the video, hides the video and draws a frame', async () => {
    const { ov, v } = await startOverlay();
    expect(v.nextSibling).toBe(ov.canvas);
    expect([ov.canvas.width, ov.canvas.height]).toEqual([960, 540]);
    expect(v.style.getPropertyValue('opacity')).toBe('0');
    expect(v.style.getPropertyPriority('opacity')).toBe('important');
    expect(ctx.config).toMatchObject({
      format: 'rgba16float',
      colorSpace: 'srgb-linear',
      toneMapping: { mode: 'extended' },
    });
    expect(lastFrame()).toEqual(['easu', 'toneLut', 'final']);
    expect(ov.status()).toMatchObject({
      state: 'running',
      w: 960,
      h: 540,
      srcW: 320,
      srcH: 180,
      colorSpace: 'srgb-linear',
    });
    expect(v.rvfc).toHaveBeenCalled();
  });

  it("falls back to 'srgb' where 'srgb-linear' is missing, and to an 8-bit canvas without float canvases", async () => {
    ctx.noLinear = true;
    const { ov } = await startOverlay();
    expect(ctx.config).toMatchObject({ colorSpace: 'srgb' });
    expect(ov.status()).toMatchObject({ colorSpace: 'srgb (fallback)', encoding: 'sRGB curve' });
    gpu.current = fakeGpu(fd, 'bgra8unorm');
    const second = await startOverlay();
    expect(ctx.config).toMatchObject({ format: 'bgra8unorm', colorSpace: 'srgb' });
    expect(second.ov.status()).toMatchObject({ toneMapping: false, hdrAvailable: false });
  });

  it.each([
    [
      'requestVideoFrameCallback unsupported',
      (v: TestVideo) => Object.assign(v, { requestVideoFrameCallback: undefined }),
    ],
    ['DRM-protected (EME)', (v: TestVideo) => v.set({ mediaKeys: {} })],
  ])('refuses a video when %s, for good', async (reason, prepare) => {
    const v = makeVideo();
    prepare(v);
    const { ov } = await startOverlay(v);
    expect(ov.destroyed).toBe(true);
    expect(failedVideos.get(v)).toBe(reason);
    expect(v.style.getPropertyValue('opacity')).toBe('');
    expect(document.querySelector('canvas')).toBeNull();
  });

  it('a video without a parent is skipped but may be tried again', async () => {
    const v = makeVideo();
    v.remove();
    const { ov } = await startOverlay(v);
    expect(ov.destroyed).toBe(true);
    expect(failedVideos.has(v)).toBe(false);
  });

  it('restores the video when the GPU cannot be set up', async () => {
    gpu.getGPU.mockImplementation(() => Promise.reject(new Error('No WebGPU adapter available')));
    const { ov, v } = await startOverlay();
    expect(ov.destroyed).toBe(true);
    expect(failedVideos.get(v)).toBe('init error: No WebGPU adapter available');
    expect(v.style.getPropertyValue('opacity')).toBe('');
  });

  it('frees what it created when destroyed while the GPU was still coming up', async () => {
    let resolve!: (g: GpuState) => void;
    gpu.getGPU.mockImplementation(() => new Promise((r) => (resolve = r)));
    const v = makeVideo();
    const ov = new Overlay(v);
    const started = ov.start();
    ov.destroy('removed', false);
    resolve(gpu.current);
    await started;
    expect(fd.objects).toEqual([]);
    expect(v.style.getPropertyValue('opacity')).toBe('');
  });
});

describe('destroy', () => {
  it('frees every GPU object, removes the canvas and gives the video its own opacity back', async () => {
    const v = makeVideo();
    v.style.setProperty('opacity', '0.5', 'important');
    const { ov } = await startOverlay(v);
    setStoredSettings({ preset: 'low', powerSource: 'plugged' });
    ov.applySettings();
    expect(fd.live().length).toBeGreaterThan(0);
    ov.destroy('removed', false);
    expect(fd.live()).toEqual([]);
    expect(ctx.unconfigure).toHaveBeenCalled();
    expect(ov.canvas.isConnected).toBe(false);
    expect(v.style.getPropertyValue('opacity')).toBe('0.5');
    expect(v.style.getPropertyPriority('opacity')).toBe('important');
    expect(overlays.has(ov)).toBe(false);
    expect(overlayByVideo.has(v)).toBe(false);
    expect(failedVideos.has(v)).toBe(false);
  });

  it('a permanent failure is forgotten when the video gets a new source', async () => {
    const { ov, v } = await startOverlay();
    ov.destroy('render error: x', true);
    expect(failedVideos.get(v)).toBe('render error: x');
    v.dispatchEvent(new Event('emptied'));
    expect(failedVideos.has(v)).toBe(false);
  });
});

describe('frames', () => {
  it('draws on every video frame and keeps the callback armed', async () => {
    const { v } = await startOverlay();
    const before = fd.frames.length;
    v.frame();
    v.frame();
    expect(fd.frames.length).toBe(before + 2);
    expect(lastFrame()).toEqual(['easu', 'final']); // the tone LUT is built once
  });

  it('drops frames while the GPU has two unfinished, and draws again once it catches up', async () => {
    const { ov, v } = await startOverlay();
    fd.holdWork = true;
    const before = fd.frames.length;
    for (let i = 0; i < 5; i++) v.frame();
    expect(fd.frames.length).toBe(before + 2);
    fd.finishWork();
    await Promise.resolve();
    v.frame();
    expect(fd.frames.length).toBe(before + 3);
    expect(ov.destroyed).toBe(false);
  });

  it('rebuilds the tone LUT only when what it depends on changes', async () => {
    const { ov, v } = await startOverlay();
    v.frame();
    expect(lastFrame()).not.toContain('toneLut');
    setStoredSettings({ preset: 'low', powerSource: 'plugged', saturation: 1.2 });
    ov.applySettings();
    expect(lastFrame()).toContain('toneLut');
  });

  it('clears the canvas when the picture lands outside it', async () => {
    const { v } = await startOverlay();
    v.style.objectFit = 'none';
    v.style.objectPosition = '5000px 0px';
    v.set({ videoWidth: 321 }); // a new intrinsic size makes the frame lay the picture out again
    v.frame();
    expect(fd.frames.at(-1)!.map((p) => p.target)).toEqual(['canvas']);
    expect(fd.frames.at(-1)![0]!.draws).toBe(0);
  });

  it('draws nothing offscreen, cancels the frame callback, and resumes when visible again', async () => {
    const { v } = await startOverlay();
    const before = fd.frames.length;
    intersections.at(-1)!([{ isIntersecting: false }]);
    v.frame();
    expect(fd.frames.length).toBe(before);
    intersections.at(-1)!([{ isIntersecting: true }]);
    expect(fd.frames.length).toBe(before + 1);
    v.frame();
    expect(fd.frames.length).toBe(before + 2);
  });

  it('a cross-origin video ends the overlay with a reason, other import errors too', async () => {
    const { ov, v } = await startOverlay();
    fd.importError = Object.assign(new Error('tainted'), { name: 'SecurityError' });
    v.frame();
    expect(ov.destroyed).toBe(true);
    expect(failedVideos.get(v)).toBe('cross-origin video (no CORS)');
    fd.importError = null;
    const second = await startOverlay();
    fd.importError = new Error('busy');
    second.v.frame();
    expect(failedVideos.get(second.v)).toBe('importExternalTexture failed: busy');
  });

  it('a video with no current frame skips the frame without touching the canvas, and gives up only if it lasts', async () => {
    const { ov, v } = await startOverlay();
    const before = fd.frames.length;
    let taken = 0;
    const getCurrentTexture = ctx.getCurrentTexture;
    ctx.getCurrentTexture = () => {
      taken++;
      return getCurrentTexture();
    };
    fd.importError = Object.assign(new Error("doesn't have back resource"), { name: 'OperationError' });
    v.frame();
    expect(ov.destroyed).toBe(false);
    expect(fd.frames.length).toBe(before);
    expect(taken).toBe(0);
    fd.importError = null;
    v.frame();
    expect(fd.frames.length).toBe(before + 1);
    fd.importError = Object.assign(new Error("doesn't have back resource"), { name: 'OperationError' });
    for (let i = 0; i < 200 && !ov.destroyed; i++) v.frame();
    expect(ov.destroyed).toBe(true);
    expect(failedVideos.get(v)).toBe("importExternalTexture failed: doesn't have back resource");
  });

  it('a render error ends the overlay instead of leaving the video hidden behind a frozen canvas', async () => {
    const { ov, v } = await startOverlay();
    ctx.getCurrentTexture = () => {
      throw new Error('context lost');
    };
    v.frame();
    expect(ov.destroyed).toBe(true);
    expect(failedVideos.get(v)).toBe('canvas error: context lost');
    expect(v.style.getPropertyValue('opacity')).toBe('');
  });

  it('the watchdog re-arms a playing video whose frame callbacks stopped', async () => {
    const now = vi.spyOn(performance, 'now');
    const { ov, v } = await startOverlay();
    v.frame(); // at currentTime 0
    const calls = v.rvfc.mock.calls.length;
    ov.watchdog();
    expect(v.rvfc.mock.calls.length).toBe(calls); // not stalled yet
    now.mockReturnValue(performance.now() + FRAME_STALL_MS + 1000);
    ov.watchdog();
    expect(v.rvfc.mock.calls.length).toBe(calls); // the video did not move: buffering, nothing was missed
    v.set({ currentTime: 3 }); // it plays, but no frame came
    ov.watchdog();
    expect(v.rvfc.mock.calls.length).toBe(calls + 1);
    v.set({ paused: true });
    now.mockReturnValue(performance.now() + 10 * FRAME_STALL_MS);
    ov.watchdog();
    expect(v.rvfc.mock.calls.length).toBe(calls + 1); // a paused video sends no frames on purpose
  });
});

describe('the video element', () => {
  it('shows native controls while paused or hovered, with the canvas clipped off them', async () => {
    const v = makeVideo();
    v.set({ controls: true, paused: true });
    const { ov } = await startOverlay(v);
    expect(v.style.getPropertyValue('opacity')).toBe('');
    expect(ov.canvas.style.getPropertyValue('clip-path')).toBe('inset(0px 0px 48px 0px)');
    v.set({ paused: false });
    v.dispatchEvent(new Event('play'));
    expect(v.style.getPropertyValue('opacity')).toBe('0');
    expect(ov.canvas.style.getPropertyValue('clip-path')).toBe('none');
    v.dispatchEvent(new Event('pointerenter'));
    expect(v.style.getPropertyValue('opacity')).toBe('');
    v.dispatchEvent(new Event('pointerleave'));
    expect(v.style.getPropertyValue('opacity')).toBe('0');
  });

  it('hides the video again when the site changes its opacity, and restores the site value at the end', async () => {
    const { ov, v } = await startOverlay();
    v.style.setProperty('opacity', '0.8');
    await new Promise((r) => setTimeout(r, 0)); // MutationObserver
    expect(v.style.getPropertyValue('opacity')).toBe('0');
    ov.destroy('x', false);
    expect(v.style.getPropertyValue('opacity')).toBe('0.8');
  });

  it('a resume after a pause keeps the frame history; a new stream at the same event starts afresh', async () => {
    setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 1, hdr: true });
    const { v } = await startOverlay();
    v.frame();
    v.frame();
    v.dispatchEvent(new Event('playing')); // the same stream resumed
    expect((fd.writes.at(-1)!.data as Float32Array)[U.RESET_STATS]).toBe(0);
    v.set({ currentSrc: 'blob:https://example.test/programme' }); // MSE switched streams
    v.dispatchEvent(new Event('playing'));
    expect((fd.writes.at(-1)!.data as Float32Array)[U.RESET_STATS]).toBe(1);
  });

  it('steps aside while a video in a shadow root is fullscreen (the document reports the host)', async () => {
    const host = document.createElement('div');
    document.body.append(host);
    const shadow = host.attachShadow({ mode: 'open' });
    const v = makeVideo();
    shadow.append(v); // moved out of the document body
    const { ov } = await startOverlay(v);
    Object.defineProperty(shadow, 'fullscreenElement', { configurable: true, get: () => v });
    Object.defineProperty(document, 'fullscreenElement', { configurable: true, get: () => host });
    document.dispatchEvent(new Event('fullscreenchange'));
    expect(ov.status().state).toBe('suspended (video fullscreen)');
    Object.defineProperty(document, 'fullscreenElement', { configurable: true, get: () => null });
  });

  it('steps aside while the video itself is fullscreen', async () => {
    const { ov, v } = await startOverlay();
    Object.defineProperty(document, 'fullscreenElement', { configurable: true, get: () => v });
    document.dispatchEvent(new Event('fullscreenchange'));
    expect(ov.status().state).toBe('suspended (video fullscreen)');
    expect(v.style.getPropertyValue('opacity')).toBe('');
    const before = fd.frames.length;
    v.frame();
    expect(fd.frames.length).toBe(before);
    Object.defineProperty(document, 'fullscreenElement', { configurable: true, get: () => null });
    document.dispatchEvent(new Event('fullscreenchange'));
    expect(ov.status().state).toBe('running');
    expect(v.style.getPropertyValue('opacity')).toBe('0');
  });

  it('steps aside for a native HDR source and comes back for SDR', async () => {
    let transfer = 'pq';
    vi.stubGlobal(
      'VideoFrame',
      class {
        get colorSpace() {
          return { transfer };
        }
        close() {}
      },
    );
    try {
      const { ov, v } = await startOverlay();
      expect(ov.status()).toMatchObject({
        state: 'bypassed (native HDR source)',
        sourceTransfer: 'pq',
        sourceHdr: true,
      });
      expect(v.style.getPropertyValue('opacity')).toBe('');
      expect(ov.canvas.style.getPropertyValue('display')).toBe('none');
      transfer = 'bt709';
      v.set({ currentSrc: 'https://example.test/b.mp4' });
      v.frame();
      expect(ov.status()).toMatchObject({ state: 'running', sourceHdr: false });
      expect(v.style.getPropertyValue('opacity')).toBe('0');
      expect(ov.canvas.style.getPropertyValue('display')).toBe('block');
    } finally {
      vi.stubGlobal('VideoFrame', undefined);
    }
  });

  it('a new source starts from fresh per-video state and re-arms the frame callback', async () => {
    setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 1, hdr: true });
    const { v } = await startOverlay();
    const resetStats = () => (fd.writes.at(-1)!.data as Float32Array)[U.RESET_STATS];
    v.frame();
    expect(resetStats()).toBe(0); // the scene analysis has a previous frame now
    const calls = v.rvfc.mock.calls.length;
    v.dispatchEvent(new Event('loadstart'));
    expect(resetStats()).toBe(1);
    expect(v.rvfc.mock.calls.length).toBeGreaterThan(calls);
  });

  it('an encrypted event ends the overlay', async () => {
    const { ov, v } = await startOverlay();
    v.dispatchEvent(new Event('encrypted'));
    expect(ov.destroyed).toBe(true);
    expect(failedVideos.get(v)).toBe('DRM-protected (EME)');
  });
});

/** An AI build that fails the way gpu.ts records it: on the device, for every overlay on it. */
const failingBuild = (g: GpuState, model: AiModel): Promise<void> => {
  g.buildFailures.set(`ai:${model.id}`, 'pipeline failed');
  return Promise.reject(new Error('pipeline failed'));
};

describe('AI upscaler', () => {
  const named = (name: string) => ({ name }) as never;
  const fakeAi = (model: AiModel) => ({
    model,
    groups: 2,
    layoutPrepass: named('prepass-layout'),
    layoutFinal: named('final-layout'),
    prepass: named('ai-prepass'),
    final: named('ai-final'),
    compute: null,
    fragment: {
      layoutL0: named('l0-layout'),
      layoutHidden: named('hidden-layout'),
      layoutLast: named('last-layout'),
      weights: named('weights'),
      l0: named('ai-l0'),
      hidden: Array.from({ length: model.mid + 1 }, () => named('ai-hidden')),
      last: named('ai-last'),
    },
  });
  /** The pipelines are there at once, as after a finished build. */
  const builtAi = () =>
    gpu.ensureAi.mockImplementation((g: GpuState, model: AiModel) => {
      g.ai.set(model.id, fakeAi(model) as never);
      return Promise.resolve();
    });
  // Medium is c1f8: L0, two hidden layers, the last layer.
  const NETWORK = ['ai-prepass', 'ai-l0', 'ai-hidden', 'ai-hidden', 'ai-last'];
  const liveMid = () => fd.live().some((o) => o.label === 'uhdr-mid');

  it('builds the pipelines once, runs EASU until they exist, then the network', async () => {
    setStoredSettings({ preset: 'medium', powerSource: 'plugged', adaptive: 0 });
    let done!: () => void;
    gpu.ensureAi.mockImplementation((g: GpuState, model: AiModel) => {
      const build = new Promise<void>((r) => {
        done = () => {
          g.builds.delete(`ai:${model.id}`);
          g.ai.set(model.id, fakeAi(model) as never);
          r();
        };
      });
      g.builds.set(`ai:${model.id}`, build);
      return build;
    });
    const { ov, v } = await startOverlay();
    expect(lastFrame()[0]).toBe('easu');
    v.frame();
    expect(gpu.ensureAi).toHaveBeenCalledOnce();
    done();
    await Promise.resolve();
    expect(lastFrame()).toEqual([...NETWORK, 'ai-final']);
    expect(ov.status()).toMatchObject({ tier: 'medium', upscaler: 'Medium', upscalerNote: null });
    // A re-render of the same frame keeps the prepass and the network output and only redoes the final pass.
    ov.renderOnce();
    expect(lastFrame()).toEqual(['ai-final']);
    // Plain EASU again: the feature maps are freed.
    setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 0 });
    ov.applySettings();
    expect(lastFrame()).toEqual(['easu', 'final']);
    expect(fd.objects.filter((o) => o.label.startsWith('uhdr-ai')).every((o) => o.destroyed)).toBe(true);
    expect(liveMid()).toBe(true);
  });

  it('draws the AI picture straight to the canvas: no destination-size texture, a source-size 10-bit prepass instead', async () => {
    setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 0 });
    builtAi();
    const { ov } = await startOverlay();
    expect(liveMid()).toBe(true); // EASU so far
    setStoredSettings({ preset: 'medium', powerSource: 'plugged', adaptive: 0 });
    ov.applySettings(); // starts the build; EASU until it is there
    await Promise.resolve();
    expect(liveMid()).toBe(false);
    expect(fd.frames.at(-1)!.at(-1)!.target).toBe('canvas');
    expect(fd.live().find((o) => o.label === 'uhdr-ai-ycc')).toMatchObject({
      width: 320,
      height: 180,
      format: 'rgb10a2unorm',
    });
  });

  it('analyses the scene for adaptive HDR from the source thumbnail, at most every 100 ms', async () => {
    const now = vi.spyOn(performance, 'now').mockReturnValue(1000);
    setStoredSettings({ preset: 'medium', powerSource: 'plugged', adaptive: 1, hdr: true });
    builtAi();
    const { v } = await startOverlay();
    await Promise.resolve();
    v.set({ currentTime: 1 });
    now.mockReturnValue(1200);
    v.frame();
    expect(lastFrame()).toEqual([...NETWORK, 'thumb', 'stats', 'ai-final']);
    v.set({ currentTime: 2 });
    now.mockReturnValue(1233);
    v.frame();
    expect(lastFrame()).toEqual([...NETWORK, 'ai-final']);
  });

  it('times the prepass and the network as one AI stage, then the final pass; there is no resample', async () => {
    setStoredSettings({ preset: 'medium', powerSource: 'plugged', adaptive: 0 });
    builtAi();
    gpu.current.timer = {
      free: true,
      writes: (stage: string, part?: string) => (part ? `${stage} ${part}` : stage),
      resolve: () => {},
      read: () => {},
    } as never;
    const { v } = await startOverlay();
    await Promise.resolve();
    v.set({ currentTime: 1 });
    v.frame();
    expect(fd.frames.at(-1)!.flatMap((p) => (p.timestamps ? [[pipelineName(p), p.timestamps]] : []))).toEqual([
      ['ai-prepass', 'ai begin'],
      ['ai-last', 'ai end'],
      ['ai-final', 'final'],
    ]);
  });

  /** The network as compute passes, which skip the tiles that did not change since the frame before. */
  const computeAi = (model: AiModel) => ({
    ...fakeAi(model),
    fragment: null,
    compute: {
      r16: false,
      layoutL0: named('l0-layout'),
      layoutHidden: named('hidden-layout'),
      layoutLast: named('last-layout'),
      layoutFlat: named('flat-layout'),
      l0: named('ai-l0'),
      hidden: Array.from({ length: model.mid + 1 }, () => named('ai-hidden')),
      last: named('ai-last'),
      flat: named('ai-flat'),
      scheduler: {
        layoutClassify: named('classify-layout'),
        layoutDilate: named('dilate-layout'),
        layoutRing: named('ring-layout'),
        classify: named('ai-classify'),
        dilate: named('ai-dilate'),
        ring: named('ai-ring'),
      },
    },
  });
  it('runs every tile again after a seek or a new source, else only the ones that changed', async () => {
    setStoredSettings({ preset: 'medium', powerSource: 'plugged', adaptive: 0 });
    gpu.ensureAi.mockImplementation((g: GpuState, model: AiModel) => {
      g.ai.set(model.id, computeAi(model) as never);
      return Promise.resolve();
    });
    const { v } = await startOverlay();
    await Promise.resolve();
    /** Whether the last encoded frame ran every tile. */
    const full = () => {
      const params = fd.writes.filter((w) => (w.buffer as { label?: string }).label === 'uhdr-ai-sparse');
      return (params.at(-1)!.data as Uint32Array)[2] === 1;
    };
    const next = (currentTime: number) => {
      v.set({ currentTime });
      v.frame();
      return full();
    };
    expect(full()).toBe(true); // the first
    expect(next(1)).toBe(false);
    v.set({ currentTime: 9 });
    v.dispatchEvent(new Event('seeked'));
    expect(full()).toBe(true);
    expect(next(10)).toBe(false);
    v.set({ currentSrc: 'https://example.test/b.mp4', currentTime: 0 });
    v.dispatchEvent(new Event('loadstart'));
    expect(full()).toBe(true);
    expect(next(1)).toBe(false);
  });

  it.each([
    // 2W x 2H output: 8448 texels, over the default texture limit of 8192
    [true, 4224, 2376, false],
    // four samples per texel: the texture fits
    [false, 4224, 2376, true],
    // 180 x 405 tiles: the 2D dispatches only limit each side to 65535, not the product
    [false, 5760, 3240, true],
  ])('a source too large for the compute network stays on EASU (r16 %s, %i x %i)', async (r16, vw, vh, runs) => {
    setStoredSettings({ preset: 'medium', powerSource: 'plugged', adaptive: 0 });
    gpu.ensureAi.mockImplementation((g: GpuState, model: AiModel) => {
      const ai = computeAi(model);
      g.ai.set(model.id, { ...ai, compute: { ...ai.compute, r16 } } as never);
      return Promise.resolve();
    });
    const v = makeVideo();
    v.set({ videoWidth: vw, videoHeight: vh, clientWidth: 7680, clientHeight: 4320 });
    const { ov } = await startOverlay(v);
    await Promise.resolve();
    expect(lastFrame().at(-1)).toBe(runs ? 'ai-final' : 'final');
    expect(ov.status().upscalerNote?.text ?? null).toBe(
      runs ? null : 'AI unavailable, using EASU: the video is too large for the GPU',
    );
  });

  it('stays on EASU with a note when the build fails; tries again only for another model or a new device, not on any settings change', async () => {
    setStoredSettings({ preset: 'high', powerSource: 'plugged', adaptive: 0 });
    gpu.ensureAi.mockImplementation(failingBuild);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { ov, v } = await startOverlay();
    await Promise.resolve();
    await Promise.resolve();
    v.frame();
    expect(gpu.ensureAi).toHaveBeenCalledOnce();
    expect(warn).toHaveBeenCalledOnce();
    expect(lastFrame()[0]).toBe('easu');
    expect(ov.status().upscalerNote?.text).toBe('AI unavailable, using EASU: pipeline failed');
    for (let i = 0; i < 5; i++) {
      setStoredSettings({ preset: 'high', powerSource: 'plugged', adaptive: 0, saturation: 1 + i / 20 });
      ov.applySettings(); // a slider drag
    }
    expect(gpu.ensureAi).toHaveBeenCalledOnce();
    expect(ov.status().upscalerNote?.text).toBe('AI unavailable, using EASU: pipeline failed');
    setStoredSettings({ preset: 'max', powerSource: 'plugged', adaptive: 0 });
    ov.applySettings(); // another model: built
    expect(gpu.ensureAi).toHaveBeenCalledTimes(2);
    await Promise.resolve();
    setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 0 });
    ov.applySettings();
    expect(ov.status().upscalerNote).toBeNull(); // the failure is about a model that is not wanted any more
  });

  it('a build that failed on the device is not tried again by the other overlays on it', async () => {
    setStoredSettings({ preset: 'high', powerSource: 'plugged', adaptive: 0 });
    gpu.ensureAi.mockImplementation(failingBuild);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const first = await startOverlay();
    const second = await startOverlay();
    await Promise.resolve();
    first.v.frame();
    second.v.frame();
    expect(gpu.ensureAi).toHaveBeenCalledOnce();
    expect(warn).toHaveBeenCalledOnce();
    expect(second.ov.status().upscalerNote?.text).toBe('AI unavailable, using EASU: pipeline failed');
  });

  it('Lite replaces the EASU pass with the MicroSR pass', async () => {
    setStoredSettings({ preset: 'lite', powerSource: 'plugged', adaptive: 0 });
    gpu.ensureMicro.mockImplementation((g: GpuState) => {
      g.micro.set(MICRO_MODEL.hid, {
        hid: MICRO_MODEL.hid,
        fast: null,
        fragment: { layout: named('l'), weights: named('w'), pipeline: named('micro') },
      });
      return Promise.resolve();
    });
    const { ov } = await startOverlay();
    await Promise.resolve();
    expect(lastFrame()).toEqual(['micro', 'final']);
    expect(ov.status()).toMatchObject({ tier: 'lite', upscaler: 'Lite' });
  });

  describe('Lite with shader-f16', () => {
    const builtMicro = () =>
      gpu.ensureMicro.mockImplementation((g: GpuState) => {
        g.micro.set(MICRO_MODEL.hid, {
          hid: MICRO_MODEL.hid,
          fragment: null,
          fast: {
            layoutPrepass: named('prepass-layout'),
            layoutLuma: named('luma-layout'),
            layoutFinal: named('final-layout'),
            prepass: named('micro-prepass'),
            luma: named('micro-luma'),
            final: named('micro-final'),
          },
        });
        return Promise.resolve();
      });
    const startLite = async (settings = {}) => {
      setStoredSettings({ preset: 'lite', powerSource: 'plugged', adaptive: 0, ...settings });
      builtMicro();
      const started = await startOverlay();
      await Promise.resolve();
      return started;
    };
    const microTextures = () => fd.live().filter((o) => o.label.startsWith('uhdr-micro-'));
    const mids = () => fd.live().filter((o) => o.label === 'uhdr-mid');

    it('prepass at source size, luma at picture size, final straight to the canvas: no intermediate picture', async () => {
      const { ov, v } = await startLite();
      expect(lastFrame()).toEqual(['micro-prepass', 'micro-luma', 'micro-final']);
      expect(microTextures().map((o) => [o.label, o.format, o.width, o.height])).toEqual([
        ['uhdr-micro-ycc', 'rgb10a2unorm', 320, 180],
        ['uhdr-micro-luma', 'r16float', 960, 540],
      ]);
      expect(mids()).toEqual([]);
      const textures = fd.objects.length;
      v.set({ currentTime: 1 });
      v.frame();
      expect(fd.objects.length).toBe(textures); // the same ones for the next frame
      expect(ov.status()).toMatchObject({ tier: 'lite', upscaler: 'Lite' });
    });

    it('releases its textures for another upscaler, and takes them again', async () => {
      const { ov } = await startLite();
      setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 0 });
      ov.applySettings();
      expect(lastFrame()).toEqual(['easu', 'final']);
      expect(microTextures()).toEqual([]);
      expect(mids()).toHaveLength(1);
      setStoredSettings({ preset: 'lite', powerSource: 'plugged', adaptive: 0 });
      ov.applySettings();
      expect(lastFrame()).toEqual(['micro-prepass', 'micro-luma', 'micro-final']);
      expect(microTextures()).toHaveLength(2);
      expect(mids()).toEqual([]);
    });

    it.each([
      ['VSR off', () => ({ preset: 'lite', vsr: false }), 'finalDirect'],
      ['an AI preset', () => ({ preset: 'medium' }), 'ai-final'],
    ])('releases its textures with %s', async (_, settings, last) => {
      const { ov } = await startLite();
      gpu.ensureAi.mockImplementation((g: GpuState, model: AiModel) => {
        g.ai.set(model.id, fakeAi(model) as never);
        return Promise.resolve();
      });
      setStoredSettings({ powerSource: 'plugged', adaptive: 0, ...settings() } as never);
      ov.applySettings();
      await Promise.resolve();
      expect(lastFrame().at(-1)).toBe(last);
      expect(microTextures()).toEqual([]);
    });

    it('holds no texture offscreen or once destroyed', async () => {
      const { ov } = await startLite();
      intersections.at(-1)!([{ isIntersecting: false }]);
      expect(microTextures()).toEqual([]);
      intersections.at(-1)!([{ isIntersecting: true }]);
      expect(microTextures()).toHaveLength(2);
      ov.destroy('test', false);
      expect(fd.live()).toEqual([]);
    });

    it('analyses the source thumbnail for Adaptive HDR', async () => {
      const now = vi.spyOn(performance, 'now').mockReturnValue(1000);
      const { v } = await startLite({ adaptive: 1, hdr: true });
      now.mockReturnValue(1200); // an analysis is due again
      v.set({ currentTime: 1 });
      v.frame();
      expect(lastFrame().filter((n) => n !== 'toneLut')).toEqual([
        'micro-prepass',
        'micro-luma',
        'thumb',
        'stats',
        'micro-final',
      ]);
      expect(mids()).toEqual([]);
    });

    it('times the prepass and the luma network as one resample stage, then the final pass', async () => {
      gpu.current.timer = {
        free: true,
        writes: (stage: string, part?: string) => (part ? `${stage} ${part}` : stage),
        resolve: () => {},
        read: () => {},
      } as never;
      await startLite();
      expect(fd.frames.at(-1)!.flatMap((p) => (p.timestamps ? [[pipelineName(p), p.timestamps]] : []))).toEqual([
        ['micro-prepass', 'resample begin'],
        ['micro-luma', 'resample end'],
        ['micro-final', 'final'],
      ]);
    });
  });

  it('does not upscale with a network when the picture is not enlarged enough', async () => {
    setStoredSettings({ preset: 'medium', powerSource: 'plugged', adaptive: 0 });
    const v = makeVideo();
    v.set({ videoWidth: 960 });
    Object.defineProperty(v, 'videoHeight', { configurable: true, get: () => 540 });
    const { ov } = await startOverlay(v);
    expect(gpu.ensureAi).not.toHaveBeenCalled();
    expect(ov.status().upscalerNote?.text).toBe(
      'AI only runs when the video is upscaled by more than 1.3x (using EASU now)',
    );
  });
});

describe('device loss', () => {
  it('starts again on a new device, and gives up when it is lost again within a minute', async () => {
    const now = vi.spyOn(performance, 'now').mockReturnValue(1000);
    const { ov, v } = await startOverlay();
    const first = fd;
    freshGpu();
    ov.onDeviceLost();
    await Promise.resolve();
    await Promise.resolve();
    expect(first.live()).toEqual([]);
    expect(ov.destroyed).toBe(false);
    expect(fd.frames.length).toBeGreaterThan(0); // drawn on the new device
    now.mockReturnValue(1000 + DEVICE_LOSS_WINDOW_MS + 1);
    freshGpu();
    ov.onDeviceLost(); // a minute later: recovered from again
    await Promise.resolve();
    await Promise.resolve();
    expect(ov.destroyed).toBe(false);
    now.mockReturnValue(1000 + DEVICE_LOSS_WINDOW_MS + 5000);
    ov.onDeviceLost();
    expect(ov.destroyed).toBe(true);
    expect(failedVideos.get(v)).toBe('GPU device lost twice within a minute');
  });

  it('an AI build that fails after the device was lost does not count against the new device', async () => {
    setStoredSettings({ preset: 'high', powerSource: 'plugged', adaptive: 0 });
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    let fail!: (err: Error) => void;
    gpu.ensureAi.mockImplementationOnce(() => new Promise<void>((_, reject) => (fail = reject)));
    const { ov } = await startOverlay(); // starts the build on the first device
    gpu.ensureAi.mockResolvedValue(undefined); // the new device's builds succeed (without pipelines: asked again each frame)
    freshGpu();
    ov.onDeviceLost();
    await Promise.resolve();
    await Promise.resolve();
    fail(new Error('device lost')); // the first device's build, late
    await Promise.resolve();
    gpu.ensureAi.mockClear();
    ov.renderOnce();
    expect(gpu.ensureAi).toHaveBeenCalledOnce(); // still built on the new device, not skipped as failed
    expect(ov.status().upscalerNote?.text ?? '').not.toMatch(/AI unavailable/);
  });

  it('ends the overlay when no new device can be had', async () => {
    const { ov, v } = await startOverlay();
    gpu.getGPU.mockImplementation(() => Promise.reject(new Error('No WebGPU adapter available')));
    ov.onDeviceLost();
    await new Promise((r) => setTimeout(r, 0));
    expect(ov.destroyed).toBe(true);
    expect(failedVideos.get(v)).toBe('GPU re-init failed: No WebGPU adapter available');
  });
});

describe('offscreen', () => {
  it('frees the picture-sized textures while the video is offscreen, and draws afresh when it is back', async () => {
    setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 1, hdr: true });
    const { v } = await startOverlay();
    const big = () => fd.live().filter((o) => /uhdr-mid/.test(o.label)).length;
    expect(big()).toBe(1); // the destination target
    intersections.at(-1)!([{ isIntersecting: false }]);
    expect(big()).toBe(0);
    const frames = fd.frames.length;
    v.frame();
    expect(fd.frames.length).toBe(frames); // nothing drawn offscreen
    intersections.at(-1)!([{ isIntersecting: true }]);
    expect(big()).toBe(1);
    expect((fd.writes.at(-1)!.data as Float32Array)[U.RESET_STATS]).toBe(1); // no scene statistics survived
  });
});

describe('resizes', () => {
  it('sizes the drawing buffer from the device-pixel box, else the CSS box times the pixel ratio, within the GPU limit', async () => {
    const { ov } = await startOverlay();
    const resize = resizes.at(-1)!;
    const frames = fd.frames.length;
    resize([{ devicePixelContentBoxSize: [{ inlineSize: 1280, blockSize: 720 }] }]);
    expect([ov.canvas.width, ov.canvas.height]).toEqual([1280, 720]);
    expect(fd.frames.length).toBe(frames + 1); // drawn at the new size
    vi.stubGlobal('devicePixelRatio', 2);
    resize([{ contentRect: { width: 400, height: 300 } as DOMRectReadOnly }]);
    expect([ov.canvas.width, ov.canvas.height]).toEqual([800, 600]);
    resize([{ devicePixelContentBoxSize: [{ inlineSize: 100_000, blockSize: 0 }] }]);
    expect([ov.canvas.width, ov.canvas.height]).toEqual([MAX_DIM, 1]);
    resize([]);
    ov.destroy('x', false);
    resize([{ devicePixelContentBoxSize: [{ inlineSize: 10, blockSize: 10 }] }]);
    expect(ov.canvas.width).toBe(MAX_DIM); // a destroyed overlay ignores it
    vi.stubGlobal('devicePixelRatio', 1);
  });
});

describe('scene analysis', () => {
  it('runs with adaptive on and HDR out, snaps the first stats and smooths later ones by the time between frames', async () => {
    vi.spyOn(performance, 'now').mockReturnValue(1000);
    setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 0.5, hdr: true });
    const { ov, v } = await startOverlay();
    expect(ov.status().hdrAvailable).toBe(true);
    const u = () => fd.writes.at(-1)!.data as Float32Array;
    expect(lastFrame()).toContain('stats'); // the histogram and the stats, in one compute pass
    expect(u()[U.RESET_STATS]).toBe(1);
    vi.mocked(performance.now).mockReturnValue(1100);
    v.frame();
    expect(u()[U.RESET_STATS]).toBe(0);
    expect(u()[U.STATS_DT]).toBeCloseTo(0.1);
    vi.mocked(performance.now).mockReturnValue(5000);
    v.frame();
    expect(u()[U.STATS_DT]).toBeCloseTo(0.25); // a long gap counts as at most a quarter second
  });
});

describe('status', () => {
  it('tells offscreen and paused apart from running', async () => {
    const { ov, v } = await startOverlay();
    expect(ov.status().state).toBe('running');
    v.set({ paused: true });
    expect(ov.status()).toMatchObject({ state: 'paused', fps: 0 });
    intersections.at(-1)!([{ isIntersecting: false }]);
    expect(ov.status().state).toBe('offscreen');
  });

  it('explains a fixed AI preset that does not run', async () => {
    setStoredSettings({ preset: 'high', powerSource: 'plugged', adaptive: 0, vsr: false });
    const { ov } = await startOverlay();
    expect(ov.status().upscalerNote?.text).toBe('AI needs upscaling turned on');
    const v = makeVideo();
    v.set({ videoWidth: 960, videoHeight: 540 }); // shown at its own size: nothing to upscale
    setStoredSettings({ preset: 'high', powerSource: 'plugged', adaptive: 0 });
    const second = await startOverlay(v);
    expect(second.ov.status().upscalerNote?.text).toBe(
      'AI only runs when the video is upscaled by more than 1.3x (using EASU now)',
    );
    setStoredSettings({ preset: 'auto', powerSource: 'plugged', adaptive: 0 });
    second.ov.applySettings();
    expect(second.ov.status().upscalerNote).toBeNull();
  });
});

describe('settings', () => {
  it('uploads the settings to the uniforms and redraws', async () => {
    const { ov } = await startOverlay();
    const writes = fd.writes.length;
    setStoredSettings({ preset: 'low', powerSource: 'plugged', adaptive: 0, peakNits: 1500 });
    ov.applySettings();
    expect(fd.writes.length).toBeGreaterThan(writes);
    expect(Array.from(fd.writes.at(-1)!.data as Float32Array)).toContain(1500);
    expect(state.settings.peakNits).toBe(1500);
  });

  it('uses the single-pass direct HDR path with no intermediate texture and native-res canvas when VSR is off', async () => {
    setStoredSettings({ preset: 'low', powerSource: 'plugged', hdr: true, vsr: false, adaptive: 1 });
    const { ov, v } = await startOverlay();
    // Video is 320x180 shown at 960x540: without VSR the canvas stays at native 320x180 and skips mid/EASU.
    expect([ov.canvas.width, ov.canvas.height]).toEqual([320, 180]);
    expect(fd.live().some((o) => o.label === 'uhdr-mid')).toBe(false);
    expect(lastFrame()).toEqual(['toneLut', 'thumb', 'stats', 'finalDirect']);
    // Immediate next frame skips both toneLut and amortized stats, running only the single direct pass.
    v.frame();
    expect(lastFrame()).toEqual(['finalDirect']);
    // Turning VSR back on restores full display resolution and the two-pass pipeline.
    setStoredSettings({ preset: 'low', powerSource: 'plugged', hdr: true, vsr: true, adaptive: 0 });
    ov.applySettings();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([960, 540]);
    expect(fd.live().some((o) => o.label === 'uhdr-mid')).toBe(true);
    expect(lastFrame()).toEqual(['easu', 'final']);
    // Turning VSR off again frees the intermediate texture and caps canvas size back to native.
    setStoredSettings({ preset: 'low', powerSource: 'plugged', hdr: true, vsr: false, adaptive: 0 });
    ov.applySettings();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([320, 180]);
    expect(fd.live().some((o) => o.label === 'uhdr-mid')).toBe(false);
    expect(lastFrame()).toEqual(['finalDirect']);
  });

  it('defers canvas resize when a draw is skipped and applies it once in-flight work finishes', async () => {
    setStoredSettings({ preset: 'low', powerSource: 'plugged', hdr: true, vsr: false, adaptive: 0 });
    const { ov, v } = await startOverlay();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([320, 180]);
    // Hold 2 frames in flight, then switch to VSR on (wants 960x540): canvas must NOT clear/resize while skipped.
    fd.holdWork = true;
    v.frame();
    v.frame();
    setStoredSettings({ preset: 'low', powerSource: 'plugged', hdr: true, vsr: true, adaptive: 0 });
    ov.applySettings();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([320, 180]);
    // Finishing the in-flight work retries the deferred draw and applies the new canvas size.
    fd.holdWork = false;
    fd.finishWork();
    await Promise.resolve();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([960, 540]);
    expect(lastFrame()).toEqual(['easu', 'final']);
    // A failed video frame import on an ABR resolution switch also leaves the existing canvas intact.
    setStoredSettings({ preset: 'low', powerSource: 'plugged', hdr: true, vsr: false, adaptive: 0 });
    ov.applySettings();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([320, 180]);
    fd.importError = Object.assign(new Error("doesn't have back resource"), { name: 'OperationError' });
    v.set({ videoWidth: 640, videoHeight: 360 });
    v.frame();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([320, 180]);
    fd.importError = null;
    v.frame();
    expect([ov.canvas.width, ov.canvas.height]).toEqual([640, 360]);
  });

  it('frees the direct-path thumbnail offscreen and recovers cleanly on device loss', async () => {
    setStoredSettings({ preset: 'low', powerSource: 'plugged', hdr: true, vsr: false, adaptive: 1 });
    const { ov } = await startOverlay();
    expect(fd.live().some((o) => o.label === 'uhdr-thumb')).toBe(true);
    intersections.at(-1)!([{ isIntersecting: false }]);
    expect(fd.live().some((o) => o.label === 'uhdr-thumb')).toBe(false);
    intersections.at(-1)!([{ isIntersecting: true }]);
    expect(fd.live().some((o) => o.label === 'uhdr-thumb')).toBe(true);
    const oldFd = fd;
    freshGpu();
    ov.onDeviceLost();
    await Promise.resolve();
    await Promise.resolve();
    expect(oldFd.live()).toEqual([]);
    expect(ov.destroyed).toBe(false);
    expect(lastFrame()).toEqual(['toneLut', 'thumb', 'stats', 'finalDirect']);
  });
});

// Keeps formal/overlay.qnt honest: the real Overlay driven through the model's events in random order, a getGPU() left pending until
// the sequence grants it, with the model's invariants checked after each.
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
  const tick = () => new Promise((r) => setImmediate(r)); // a timer would wait a millisecond, thousands of times over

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
      { numRuns: 300 },
    );
  });
});
