// @vitest-environment happy-dom
// The content script's start-up against a fake `chrome`: settings and display loading, the scan loop, and handing over to a newer copy.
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
  await vi.waitFor(() => expect(state.displayId).toBe('9'));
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
  // Ends this test's copy the way an update does, so its window listeners do not answer in the next tests.
  chrome.runtime.id = undefined;
  window.dispatchEvent(new Event('uhdr-takeover'));
  vi.useRealTimers();
  vi.unstubAllGlobals();
  globalThis.__uhdrStatus = undefined;
  globalThis.__uhdrReinjected = undefined;
});

describe('startContent', () => {
  it('keeps the companion report when the remembered displays load after it', async () => {
    let finishLoad!: () => void;
    const get = chrome.storage.local.get;
    chrome.storage.local.get = (key, cb) => {
      if (key === 'uhdr-companion-displays') finishLoad = () => cb({ [key]: [{ name: 'old' }] });
      else get(key, cb);
    };
    const live = [{ name: 'live' }];
    chrome.runtime.sendMessage.mockImplementation((msg, cb) => {
      if (msg.type === 'uhdr-get-companion') cb?.({ type: 'uhdr-companion', state: { ac: true, displays: live } });
    });
    vi.stubGlobal('navigator', { userAgent: navigator.userAgent });
    const { startContent } = await import('../src/content/index');
    const { state } = await import('../src/content/state');
    startContent();
    finishLoad();
    await vi.advanceTimersByTimeAsync(0);
    expect(state.rememberedDisplays).toEqual(live);
  });

  it('loads the stored settings and the display, and publishes the status function', async () => {
    const state = await start(true);
    expect(state.settings.hdr).toBe(false);
    expect(state.displayName).toBe('Side');
    expect(typeof globalThis.__uhdrStatus).toBe('function');
    expect(scanner.startScanner).toHaveBeenCalledOnce();
  });

  it('notes a missing WebGPU and does not scan', async () => {
    await start(false);
    expect(gpuStatus.error).toMatch(/WebGPU/);
    expect(scanner.startScanner).not.toHaveBeenCalled();
  });

  it('a page without overlays gives its GPU device back after 30 seconds, and keeps it while one runs', async () => {
    const { overlays } = await import('../src/content/state');
    await start(true);
    device.held = true;
    device.releaseGPU.mockClear();
    overlays.add({ status: () => ({ state: 'running' }) } as never);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(device.releaseGPU).not.toHaveBeenCalled();
    overlays.clear(); // the last video went
    await vi.advanceTimersByTimeAsync(28_000);
    expect(device.releaseGPU).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(4000);
    expect(device.releaseGPU).toHaveBeenCalledOnce();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(device.releaseGPU).toHaveBeenCalledOnce(); // nothing held any more
  });

  it('scans periodically and stops once the extension is gone', async () => {
    await start(true);
    scanner.scan.mockClear();
    await vi.advanceTimersByTimeAsync(2000);
    expect(scanner.scan).toHaveBeenCalledOnce();
    chrome.runtime.id = undefined;
    await vi.advanceTimersByTimeAsync(2000);
    expect(scanner.destroyAll).toHaveBeenCalledWith('extension updated or removed');
    expect(device.releaseGPU).toHaveBeenCalled(); // the orphaned copy holds no GPU device
    expect(globalThis.__uhdrStatus).toBeUndefined();
    await vi.advanceTimersByTimeAsync(4000);
    expect(scanner.scan).toHaveBeenCalledOnce();
  });

  it('a re-injected copy takes over from the orphaned one, which stops scanning and watching videos', async () => {
    await start(true);
    const oldChrome = chrome;
    vi.resetModules();
    chrome = fakeChrome({ uhdr: { enabled: true } });
    vi.stubGlobal('chrome', chrome);
    oldChrome.runtime.id = undefined; // the old copy's extension context is gone
    globalThis.__uhdrReinjected = true;
    await start(true);
    expect(scanner.destroyAll).toHaveBeenCalledWith('replaced by a newer copy');
    expect(scanner.stopScanner).toHaveBeenCalledOnce();
  });

  it('a second copy injected into the same world while the first runs does not start', async () => {
    await start(true);
    vi.resetModules();
    const { startContent } = await import('../src/content/index');
    startContent();
    await vi.advanceTimersByTimeAsync(100);
    expect(scanner.startScanner).toHaveBeenCalledOnce();
    expect(scanner.destroyAll).not.toHaveBeenCalled();
  });

  it('an ordinary page load announces nothing, and an announcement cannot stop a working copy', async () => {
    const heard = vi.fn();
    window.addEventListener('uhdr-takeover', heard);
    await start(true);
    expect(heard).not.toHaveBeenCalled();
    window.dispatchEvent(new Event('uhdr-takeover')); // a page pretending to be a newer copy
    expect(scanner.destroyAll).not.toHaveBeenCalled();
    expect(scanner.stopScanner).not.toHaveBeenCalled();
    window.removeEventListener('uhdr-takeover', heard);
  });
});

describe('updates from the extension', () => {
  it('reports its badge again when a restarted background asks', async () => {
    chrome = fakeChrome({ uhdr: { enabled: false } });
    vi.stubGlobal('chrome', chrome);
    await start(true);
    await vi.advanceTimersByTimeAsync(2000);
    const badges = () => chrome.runtime.sendMessage.mock.calls.filter(([m]) => m.type === 'uhdr-badge');
    expect(badges()).toHaveLength(1); // 'OFF', sent once
    await vi.advanceTimersByTimeAsync(2000);
    expect(badges()).toHaveLength(1); // unchanged: not sent again
    chrome.runtime.onMessage.fire({ type: 'uhdr-report-badge' });
    expect(badges()).toHaveLength(2);
    expect(badges()[1]![0]).toEqual({ type: 'uhdr-badge', badge: { kind: 'off', text: 'OFF' } });
  });

  it('withdraws its badge when the frame goes away, and reports it again when it comes back', async () => {
    chrome = fakeChrome({ uhdr: { enabled: false } });
    vi.stubGlobal('chrome', chrome);
    await start(true);
    await vi.advanceTimersByTimeAsync(2000);
    const badges = () =>
      chrome.runtime.sendMessage.mock.calls
        .filter(([m]) => m.type === 'uhdr-badge')
        .map(([m]) => (m as Extract<RuntimeMessage, { type: 'uhdr-badge' }>).badge);
    expect(badges()).toEqual([{ kind: 'off', text: 'OFF' }]);
    window.dispatchEvent(new Event('pagehide'));
    window.dispatchEvent(new Event('pagehide')); // once
    expect(badges()).toEqual([{ kind: 'off', text: 'OFF' }, null]);
    window.dispatchEvent(new Event('pageshow'));
    expect(badges()).toEqual([{ kind: 'off', text: 'OFF' }, null, { kind: 'off', text: 'OFF' }]);
  });

  it("takes the top page's host from the background, for frames that cannot read their ancestors", async () => {
    const state = await start(true);
    expect(state.topHost).toBe('top.example');
  });

  it('applies changed settings from local storage only', async () => {
    const state = await start(true);
    scanner.applyAllSettings.mockClear();
    chrome.storage.onChanged.fire({ uhdr: { newValue: { enabled: false } } }, 'local');
    expect(state.settings.enabled).toBe(false);
    expect(scanner.applyAllSettings).toHaveBeenCalledOnce();
    chrome.storage.onChanged.fire({ uhdr: { newValue: { enabled: true } } }, 'sync');
    expect(state.settings.enabled).toBe(false); // other storage areas are not ours
  });

  it('follows display moves, ignoring the display it is already on', async () => {
    const state = await start(true);
    scanner.applyAllSettings.mockClear();
    chrome.runtime.onMessage.fire({ type: 'uhdr-display', display: { id: '9', name: 'Side' } });
    expect(scanner.applyAllSettings).not.toHaveBeenCalled();
    chrome.runtime.onMessage.fire({ type: 'uhdr-display', display: { id: '1', name: 'Main' } });
    expect(state.displayId).toBe('1');
    expect(scanner.applyAllSettings).toHaveBeenCalledOnce();
    chrome.runtime.onMessage.fire({ type: 'uhdr-display', display: { id: '1', name: 'Main 2', isPrimary: true } });
    expect(state.displayName).toBe('Main 2'); // the same monitor renamed (Auto peak matches by name)
    expect(state.displayPrimary).toBe(true);
    expect(scanner.applyAllSettings).toHaveBeenCalledTimes(2);
  });

  it('takes the companion state and forgets remembered displays on disconnect', async () => {
    const state = await start(true);
    chrome.runtime.onMessage.fire({ type: 'uhdr-companion', state: { ac: false, displays: [] } });
    expect(state.powerFromApp).toBe('battery');
    state.rememberedDisplays = [{ id: 'a', name: '', primary: true, hdr: true, peakNits: 800, sdrWhiteNits: 200 }];
    chrome.storage.onChanged.fire({ 'uhdr-companion-displays': { newValue: undefined } }, 'local');
    expect(state.rememberedDisplays).toEqual([]);
  });

  it('re-applies the settings on a plug or unplug, so the battery settings can tear the overlays down and bring them back', async () => {
    const battery = Object.assign(new EventTarget(), { charging: true });
    chrome = fakeChrome({ uhdr: { enabled: true, batteryHdr: false, batteryVsr: false } });
    vi.stubGlobal('chrome', chrome);
    const state = await start(true, battery);
    await vi.waitFor(() => expect(state.power).toBe('plugged'));
    scanner.applyAllSettings.mockClear();
    battery.charging = false;
    battery.dispatchEvent(new Event('chargingchange'));
    expect(state.settings.enabled).toBe(false);
    expect(scanner.applyAllSettings).toHaveBeenCalledOnce();
    battery.dispatchEvent(new Event('chargingchange')); // no change
    expect(scanner.applyAllSettings).toHaveBeenCalledOnce();
    battery.charging = true;
    battery.dispatchEvent(new Event('chargingchange'));
    expect(state.settings.enabled).toBe(true);
    expect(scanner.applyAllSettings).toHaveBeenCalledTimes(2);
  });
});
