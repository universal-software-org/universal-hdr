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

type Callback = (r: unknown) => void;
/** Answers that wait until the test lets them through: the display reply and the stored settings. */
let held: { display: (() => void) | null; settings: (() => void) | null };
let holdReplies: boolean;
let storageListeners: ((changes: Record<string, { newValue?: unknown }>, area: string) => void)[];

function fakeChrome() {
  const noop = { addListener: () => {} };
  return {
    runtime: {
      id: 'ext',
      lastError: undefined,
      onMessage: noop,
      // The display reply carries the top page's host, which re-applies the settings.
      sendMessage: (msg: { type: string }, cb?: Callback) => {
        if (msg.type !== 'uhdr-get-display') return cb?.(undefined);
        const answer = () => cb?.({ display: { id: 9, name: 'Side' }, topHost: 'top.example' });
        if (holdReplies) held.display = answer;
        else answer();
      },
    },
    storage: {
      local: {
        get: (key: string, cb: (r: Record<string, unknown>) => void) => {
          const answer = () => cb({ [key]: key === 'uhdr' ? { hdr: true } : undefined });
          if (holdReplies && key === 'uhdr') held.settings = answer;
          else answer();
        },
      },
      onChanged: { addListener: (l: (typeof storageListeners)[number]) => storageListeners.push(l) },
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
  if (!holdReplies) await vi.waitFor(() => expect(state.topHost).toBe('top.example'));
  return state;
}

beforeEach(() => {
  made.length = 0;
  held = { display: null, settings: null };
  holdReplies = false;
  storageListeners = [];
  vi.useFakeTimers();
});
afterEach(() => {
  Object.defineProperty(window, 'top', { configurable: true, get: () => window });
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

it("an iframe that cannot read its ancestors (Firefox) waits for the tab's site before it looks, so a disabled site shows nothing", async () => {
  Object.defineProperty(window, 'top', { configurable: true, get: () => ({}) });
  holdReplies = true;
  addVideo();
  const state = await start(true);
  held.settings!();
  const { setStoredSettings } = await import('../src/content/state');
  await vi.advanceTimersByTimeAsync(0);
  setStoredSettings({ disabledSites: ['top.example'] });
  await vi.advanceTimersByTimeAsync(500);
  expect(made).toEqual([]); // still waiting
  held.display!();
  await vi.advanceTimersByTimeAsync(0);
  expect(state.topHost).toBe('top.example');
  expect(made).toEqual([]); // the site is disabled
});

it('an iframe gives up waiting for the background after a second', async () => {
  Object.defineProperty(window, 'top', { configurable: true, get: () => ({}) });
  holdReplies = true;
  const v = addVideo();
  await start(true);
  held.settings!();
  await vi.advanceTimersByTimeAsync(999);
  expect(made).toEqual([]);
  await vi.advanceTimersByTimeAsync(1);
  expect(made).toEqual([v]);
});

it('a settings change made while the stored settings load wins over what the load read', async () => {
  holdReplies = true;
  const state = await start(true);
  storageListeners.forEach((l) => l({ uhdr: { newValue: { hdr: false } } }, 'local'));
  held.settings!(); // the load read the value from before the change
  await vi.advanceTimersByTimeAsync(0);
  expect(state.settings.hdr).toBe(false);
});

it('a copy that starts removes what a copy whose world was destroyed left behind (Firefox update)', async () => {
  const v = addVideo();
  v.setAttribute('style', 'opacity: 0 !important');
  v.setAttribute('data-uhdr-opacity', '["0.6",""]');
  const stale = document.createElement('canvas');
  stale.setAttribute('data-uhdr', '2');
  v.after(stale);
  await start(false);
  expect(stale.isConnected).toBe(false);
  expect(v.style.getPropertyValue('opacity')).toBe('0.6');
});
