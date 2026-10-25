// @vitest-environment happy-dom
// The content script with the real scanner (only the Overlay is fake): where overlays may start at all, across the module seams that
// tests/content-index.test.ts mocks away.
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

const made: HTMLVideoElement[] = [];
vi.mock('../src/content/overlay', () => ({
  Overlay: class {
    constructor(readonly video: HTMLVideoElement) {
      made.push(video);
    }
    start = async () => {};
    destroy = () => {};
    applySettings = () => {};
    ensurePlaced = () => {};
    watchdog = () => {};
  },
}));

function fakeChrome() {
  const noop = { addListener: () => {} };
  return {
    runtime: {
      id: 'ext',
      lastError: undefined,
      onMessage: noop,
      // The display reply carries the top page's host, which re-applies the settings.
      sendMessage: (msg: { type: string }, cb?: (r: unknown) => void) =>
        cb?.(
          msg.type === 'uhdr-get-display' ? { display: { id: 9, name: 'Side' }, topHost: 'top.example' } : undefined,
        ),
    },
    storage: {
      local: { get: (key: string, cb: (r: Record<string, unknown>) => void) => cb({ [key]: undefined }) },
      onChanged: noop,
    },
  };
}

/** A <video> with metadata and a layout size (happy-dom does no layout). */
function addVideo(): HTMLVideoElement {
  const v = document.createElement('video');
  Object.defineProperty(v, 'clientWidth', { get: () => 640 });
  Object.defineProperty(v, 'clientHeight', { get: () => 360 });
  Object.defineProperty(v, 'readyState', { get: () => 4 });
  document.body.append(v);
  return v;
}

async function start(gpu: boolean) {
  vi.resetModules();
  vi.stubGlobal('chrome', fakeChrome());
  vi.stubGlobal('navigator', { userAgent: navigator.userAgent, gpu: gpu ? {} : undefined });
  const { startContent } = await import('../src/content/index');
  const { state } = await import('../src/content/state');
  startContent();
  await vi.waitFor(() => expect(state.topHost).toBe('top.example'));
}

beforeEach(() => {
  made.length = 0;
  vi.useFakeTimers();
});
afterEach(() => {
  // Ends this test's copy the way an update does, so its window listeners do not answer in the next test.
  (globalThis as unknown as { chrome: { runtime: { id?: string } } }).chrome.runtime.id = undefined;
  window.dispatchEvent(new Event('uhdr-takeover'));
  vi.useRealTimers();
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
});

it('without WebGPU no overlay starts, so a page with a video shows no error', async () => {
  addVideo();
  await start(false);
  await vi.advanceTimersByTimeAsync(5000);
  expect(made).toEqual([]);
});

it('with WebGPU the video gets an overlay', async () => {
  const v = addVideo();
  await start(true);
  expect(made).toEqual([v]);
});
