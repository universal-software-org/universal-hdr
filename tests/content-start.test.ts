// @vitest-environment happy-dom
// Content script + real scanner startup seam: WebGPU gating, Firefox iframe topHost wait/timeout, settings/battery races, stale DOM cleanup.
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

let held: { display: (() => void) | null; settings: (() => void) | null; remembered: (() => void) | null };
let holdReplies: boolean;
let holdRemembered: boolean;
let remembered: unknown;
let storageListeners: ((changes: Record<string, { newValue?: unknown }>, area: string) => void)[];

function fakeChrome() {
  return {
    runtime: {
      id: 'ext',
      lastError: undefined,
      onMessage: { addListener: () => {} },
      sendMessage: (msg: { type: string }, cb?: (r: unknown) => void) => {
        if (msg.type !== 'uhdr-get-display') return cb?.(undefined);
        const answer = () => cb?.({ display: { id: 9, name: 'Side' }, topHost: 'top.example' });
        if (holdReplies) held.display = answer;
        else answer();
      },
    },
    storage: {
      local: {
        get: (key: string, cb: (r: Record<string, unknown>) => void) => {
          const answer = () =>
            cb({ [key]: key === 'uhdr' ? { hdr: true } : key === 'uhdr-companion-displays' ? remembered : undefined });
          if (holdReplies && key === 'uhdr') held.settings = answer;
          else if (holdRemembered && key === 'uhdr-companion-displays') held.remembered = answer;
          else answer();
        },
      },
      onChanged: { addListener: (l: (typeof storageListeners)[number]) => storageListeners.push(l) },
    },
  };
}

function addVideo(): HTMLVideoElement {
  const v = document.createElement('video');
  Object.defineProperty(v, 'clientWidth', { get: () => 640 });
  Object.defineProperty(v, 'clientHeight', { get: () => 360 });
  Object.defineProperty(v, 'readyState', { get: () => 4 });
  document.body.append(v);
  return v;
}

async function start(gpu: boolean, battery?: () => Promise<unknown>) {
  vi.resetModules();
  vi.stubGlobal('chrome', fakeChrome());
  vi.stubGlobal('navigator', {
    userAgent: navigator.userAgent,
    gpu: gpu ? {} : undefined,
    ...(battery ? { getBattery: battery } : {}),
  });
  const { startContent } = await import('../src/content/index');
  const { state } = await import('../src/content/state');
  startContent();
  if (!holdReplies) await vi.advanceTimersByTimeAsync(0);
  return state;
}

beforeEach(() => {
  made.length = 0;
  held = { display: null, settings: null, remembered: null };
  holdReplies = false;
  holdRemembered = false;
  remembered = undefined;
  storageListeners = [];
  vi.useFakeTimers();
});
afterEach(() => {
  Object.defineProperty(window, 'top', { configurable: true, get: () => window });
  (globalThis as unknown as { chrome: { runtime: { id?: string } } }).chrome.runtime.id = undefined;
  window.dispatchEvent(new Event('uhdr-takeover'));
  vi.useRealTimers();
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
});

it('gates on WebGPU and cleans up stale leftover canvas/opacity on start', async () => {
  const v = addVideo();
  v.setAttribute('style', 'opacity: 0 !important');
  v.setAttribute('data-uhdr-opacity', '["0.6",""]');
  const stale = document.createElement('canvas');
  stale.setAttribute('data-uhdr', '');
  v.after(stale);
  await start(false);
  await vi.advanceTimersByTimeAsync(5000);
  expect(made).toEqual([]);
  expect(stale.isConnected).toBe(false);
  expect(v.style.getPropertyValue('opacity')).toBe('0.6');
});

it('Firefox iframe waits for topHost before scanning and skips disabledSites when topHost arrives', async () => {
  Object.defineProperty(window, 'top', { configurable: true, get: () => ({}) });
  holdReplies = true;
  addVideo();
  const state = await start(true);
  held.settings!();
  const { setStoredSettings } = await import('../src/content/state');
  await vi.advanceTimersByTimeAsync(0);
  setStoredSettings({ disabledSites: ['top.example'] });
  await vi.advanceTimersByTimeAsync(500);
  expect(made).toEqual([]);
  held.display!();
  await vi.advanceTimersByTimeAsync(0);
  expect(state.topHost).toBe('top.example');
  expect(made).toEqual([]);
});

it('Firefox iframe gives up waiting for topHost after 1s', async () => {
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

it('live storage change beats slow initial load and still applies remembered Auto peak', async () => {
  holdReplies = true;
  holdRemembered = true;
  remembered = [{ id: 'a', name: '', primary: true, hdr: true, peakNits: 1350, sdrWhiteNits: 240 }];
  const state = await start(true, () => new Promise(() => {}));
  storageListeners.forEach((l) => l({ uhdr: { newValue: { hdr: false, peakAuto: true } } }, 'local'));
  held.remembered!();
  await vi.advanceTimersByTimeAsync(0);
  held.settings!();
  await vi.advanceTimersByTimeAsync(0);
  expect(state.settings.hdr).toBe(false);
  expect(state.settings.peakNits).toBe(1350);
});

it('waits for Battery API (up to 500ms timeout) before starting the first overlay', async () => {
  const v = addVideo();
  await start(true, () => new Promise(() => {}));
  await vi.advanceTimersByTimeAsync(499);
  expect(made).toEqual([]);
  await vi.advanceTimersByTimeAsync(1);
  expect(made).toEqual([v]);
});
