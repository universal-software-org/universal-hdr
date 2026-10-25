// @vitest-environment happy-dom
// The content script's start-up against a fake `chrome`: settings and display loading, the scan loop, and handing over to a newer copy.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const scanner = vi.hoisted(() => ({
  applyAllSettings: vi.fn(),
  destroyAll: vi.fn(),
  onMutations: vi.fn(),
  scan: vi.fn(),
  watchShadowRoots: vi.fn(),
}));
vi.mock('../src/content/scanner', () => scanner);
const gpuStatus = vi.hoisted(() => ({ adapterInfo: null, error: '' }));
vi.mock('../src/content/gpu', () => ({ gpuStatus }));

type Listener = (...args: any[]) => unknown;
const event = () => {
  const listeners: Listener[] = [];
  return { addListener: (l: Listener) => listeners.push(l), fire: (...a: unknown[]) => listeners.map((l) => l(...a)) };
};

function fakeChrome(stored: Record<string, unknown>) {
  const answers: Record<string, unknown> = {
    'uhdr-get-display': { display: { id: 9, name: 'Side' } },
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
  vi.useRealTimers();
  vi.unstubAllGlobals();
  document.documentElement.removeAttribute('data-uhdr-owner');
  globalThis.__uhdrStatus = undefined;
});

describe('startContent', () => {
  it('loads the stored settings and the display, and publishes the status function', async () => {
    const state = await start(true);
    expect(state.settings.hdr).toBe(false);
    expect(state.displayName).toBe('Side');
    expect(typeof globalThis.__uhdrStatus).toBe('function');
    expect(scanner.scan).toHaveBeenCalled();
  });

  it('notes a missing WebGPU and does not scan', async () => {
    await start(false);
    expect(gpuStatus.error).toMatch(/WebGPU/);
    expect(scanner.scan).not.toHaveBeenCalled();
  });

  it('scans periodically and stops once the extension is gone', async () => {
    await start(true);
    scanner.scan.mockClear();
    await vi.advanceTimersByTimeAsync(2000);
    expect(scanner.scan).toHaveBeenCalledOnce();
    chrome.runtime.id = undefined;
    await vi.advanceTimersByTimeAsync(2000);
    expect(scanner.destroyAll).toHaveBeenCalledWith('extension updated or removed');
    expect(globalThis.__uhdrStatus).toBeUndefined();
    await vi.advanceTimersByTimeAsync(4000);
    expect(scanner.scan).toHaveBeenCalledOnce();
  });

  it('hands over to a newer copy in the same page', async () => {
    await start(true);
    vi.resetModules();
    await start(true);
    expect(scanner.destroyAll).toHaveBeenCalledWith('replaced by a newer copy');
  });
});

describe('updates from the extension', () => {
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
    chrome = fakeChrome({ uhdr: { enabled: true, batteryEnabled: false } });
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
