// @vitest-environment happy-dom
// Content script lifecycle: 30s idle GPU release, orphan teardown, takeover spoofing defense, pagehide/pageshow, and storage/power updates.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { RuntimeMessage } from '../src/shared/types';

const scanner = vi.hoisted(() => ({
  applyAllSettings: vi.fn(),
  destroyAll: vi.fn(),
  onMutations: vi.fn(),
  onScroll: vi.fn(),
  scan: vi.fn(),
  startScanner: vi.fn(),
  stopScanner: vi.fn(),
  watchShadowRoots: vi.fn(),
}));
vi.mock('../src/content/scanner', () => scanner);
vi.mock('../src/content/applysettings', () => ({ applyAllSettings: scanner.applyAllSettings }));
const gpuStatus = vi.hoisted(() => ({ adapterInfo: null, error: '' }));
const device = vi.hoisted(() => ({ held: true, releaseGPU: vi.fn() }));
vi.mock('../src/content/gpu', () => ({
  gpuStatus,
  holdsGPU: () => device.held,
  releaseGPU: () => {
    device.held = false;
    device.releaseGPU();
  },
}));

type Listener = (...args: any[]) => unknown;
const event = () => {
  const listeners: Listener[] = [];
  return { addListener: (l: Listener) => listeners.push(l), fire: (...a: unknown[]) => listeners.map((l) => l(...a)) };
};
function fakeChrome(stored: Record<string, unknown>) {
  const answers: Record<string, unknown> = {
    'uhdr-get-display': { display: { id: 9, name: 'Side' }, topHost: 'top.example' },
    'uhdr-get-companion': undefined,
  };
  return {
    runtime: {
      id: 'ext' as string | undefined,
      lastError: undefined,
      onMessage: event(),
      sendMessage: vi.fn((msg: { type: string }, cb?: (r: unknown) => void) => cb?.(answers[msg.type])),
    },
    storage: {
      local: { get: (key: string, cb: (r: Record<string, unknown>) => void) => cb({ [key]: stored[key] }) },
      onChanged: event(),
    },
  };
}
let chrome: ReturnType<typeof fakeChrome>;

async function start(gpu: boolean, battery?: EventTarget & { charging: boolean }) {
  vi.stubGlobal('navigator', {
    userAgent: navigator.userAgent,
    gpu: gpu ? {} : undefined,
    ...(battery ? { getBattery: () => Promise.resolve(battery) } : {}),
  });
  const { startContent } = await import('../src/content/index');
  startContent();
  const { state } = await import('../src/content/state');
  await vi.advanceTimersByTimeAsync(0);
  return state;
}

beforeEach(() => {
  vi.resetModules();
  vi.useFakeTimers();
  Object.values(scanner).forEach((f) => f.mockClear());
  chrome = fakeChrome({ uhdr: { enabled: true, hdr: false } });
  vi.stubGlobal('chrome', chrome);
});
afterEach(() => {
  chrome.runtime.id = undefined;
  window.dispatchEvent(new Event('uhdr-takeover'));
  vi.useRealTimers();
  vi.unstubAllGlobals();
  globalThis.__uhdrStatus = undefined;
  globalThis.__uhdrReinjected = undefined;
});

describe('content script lifecycle', () => {
  it('releases GPU after 30s idle with zero overlays, and tears down when orphaned (runtime.id gone)', async () => {
    const { overlays } = await import('../src/content/state');
    await start(true);
    device.held = true;
    device.releaseGPU.mockClear();
    overlays.add({ status: () => ({ state: 'running' }) } as never);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(device.releaseGPU).not.toHaveBeenCalled();
    overlays.clear();
    await vi.advanceTimersByTimeAsync(32_000);
    expect(device.releaseGPU).toHaveBeenCalledOnce();

    chrome.runtime.id = undefined;
    await vi.advanceTimersByTimeAsync(2000);
    expect(scanner.destroyAll).toHaveBeenCalledWith('extension updated or removed');
    expect(globalThis.__uhdrStatus).toBeUndefined();
  });

  it('handles __uhdrReinjected takeover, blocks duplicate copy, and ignores spoofed uhdr-takeover while alive', async () => {
    await start(true);
    window.dispatchEvent(new Event('uhdr-takeover'));
    expect(scanner.destroyAll).not.toHaveBeenCalled();

    // Duplicate copy in same world while first is alive does not start
    vi.resetModules();
    const { startContent } = await import('../src/content/index');
    startContent();
    await vi.advanceTimersByTimeAsync(100);
    expect(scanner.startScanner).toHaveBeenCalledOnce();

    // Orphaned copy is replaced by a re-injected copy
    const oldChrome = chrome;
    vi.resetModules();
    chrome = fakeChrome({ uhdr: { enabled: true } });
    vi.stubGlobal('chrome', chrome);
    oldChrome.runtime.id = undefined;
    globalThis.__uhdrReinjected = true;
    await start(true);
    expect(scanner.destroyAll).toHaveBeenCalledWith('replaced by a newer copy');
    expect(scanner.stopScanner).toHaveBeenCalledOnce();
  });

  it('prefers live companion report over late storage load, ignores non-local storage, and manages pagehide/pageshow badges', async () => {
    let finishLoad!: () => void;
    const origGet = chrome.storage.local.get;
    chrome.storage.local.get = (key, cb) => {
      if (key === 'uhdr-companion-displays') finishLoad = () => cb({ [key]: [{ name: 'old' }] });
      else origGet(key, cb);
    };
    const live = [{ name: 'live' }];
    chrome.runtime.sendMessage.mockImplementation((msg, cb) => {
      if (msg.type === 'uhdr-get-companion') cb?.({ type: 'uhdr-companion', state: { ac: true, displays: live } });
    });
    const state = await start(true);
    finishLoad();
    await vi.advanceTimersByTimeAsync(0);
    expect(state.rememberedDisplays).toEqual(live);

    chrome.storage.onChanged.fire({ uhdr: { newValue: { enabled: false } } }, 'sync');
    expect(state.settings.enabled).toBe(true);
    chrome.storage.onChanged.fire({ uhdr: { newValue: { enabled: false } } }, 'local');
    expect(state.settings.enabled).toBe(false);

    await vi.advanceTimersByTimeAsync(2000);
    const badges = () =>
      chrome.runtime.sendMessage.mock.calls
        .filter(([m]) => m.type === 'uhdr-badge')
        .map(([m]) => (m as Extract<RuntimeMessage, { type: 'uhdr-badge' }>).badge);
    window.dispatchEvent(new Event('pagehide'));
    window.dispatchEvent(new Event('pageshow'));
    expect(badges().slice(-2)).toEqual([null, { kind: 'off', text: 'OFF' }]);
  });
});
