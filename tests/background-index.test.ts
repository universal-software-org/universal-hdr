// Service worker coordination: display push debounce/cancel, badge lifecycle, companion connect, permission removal, and update re-injection.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { COMPANION_HOST } from '../src/shared/companion';

type Listener = (...args: any[]) => unknown;
const event = () => {
  const listeners: Listener[] = [];
  return { addListener: (l: Listener) => listeners.push(l), fire: (...a: unknown[]) => listeners.map((l) => l(...a)) };
};
const MAIN = { id: '1', name: 'Main', isPrimary: true, bounds: { left: 0, top: 0, width: 1920, height: 1080 } };
const SIDE = { id: '2', name: 'Side', isPrimary: false, bounds: { left: 1920, top: 0, width: 1920, height: 1080 } };

function fakeChrome() {
  const win = { id: 5, state: 'normal', left: 100, top: 100, width: 800, height: 600 };
  return {
    win,
    hasNative: false,
    action: { setBadgeText: vi.fn(), setBadgeBackgroundColor: vi.fn(), setBadgeTextColor: vi.fn() },
    tabs: {
      onRemoved: event(),
      onUpdated: event(),
      onAttached: event(),
      query: vi.fn(async () => [{ id: 11, url: 'https://a.example/' }, { id: 12, url: 'chrome://settings' }, {}]),
      sendMessage: vi.fn(async (_tabId: number, _msg: { type: string }) => {}),
    },
    runtime: {
      lastError: undefined,
      onMessage: event(),
      onInstalled: event(),
      sendMessage: vi.fn(async () => {}),
      getManifest: () => ({ content_scripts: [{ js: ['content-scripts/content.js'] }] }),
    },
    storage: { local: { set: vi.fn(async () => {}), remove: vi.fn(async () => {}) } },
    permissions: { contains: vi.fn(async () => chrome.hasNative), onAdded: event(), onRemoved: event() },
    windows: {
      onBoundsChanged: event(),
      onRemoved: event(),
      getAll: vi.fn(async () => [win]),
      get: vi.fn(async () => win),
    },
    system: { display: { getInfo: vi.fn(async () => [MAIN, SIDE]), onDisplayChanged: event() } },
    scripting: { executeScript: vi.fn(async (_a: { target: { tabId: number } }) => [{ frameId: 0, result: false }]) },
  };
}
let chrome: ReturnType<typeof fakeChrome>;
const send = (msg: unknown, sender: object = {}) => {
  let resolve!: (v: unknown) => void;
  const reply = new Promise((r) => (resolve = r));
  const [sync] = chrome.runtime.onMessage.fire(msg, sender, resolve);
  return { sync, reply };
};
const displayPushes = () => chrome.tabs.sendMessage.mock.calls.filter(([, m]) => m.type === 'uhdr-display');

beforeEach(async () => {
  vi.resetModules();
  chrome = fakeChrome();
  vi.stubGlobal('chrome', chrome);
  const { startBackground } = await import('../src/background/index');
  startBackground();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe('background coordination', () => {
  it('debounces window bounds changes, dedupes unchanged displays, and cancels on window close', async () => {
    vi.useFakeTimers();
    chrome.windows.onBoundsChanged.fire({ id: 5 });
    chrome.windows.onBoundsChanged.fire({ id: 5 });
    await vi.advanceTimersByTimeAsync(300);
    expect(displayPushes().map(([id]) => id)).toEqual([11, 12]);

    chrome.windows.onBoundsChanged.fire({ id: 5 });
    await vi.advanceTimersByTimeAsync(300);
    expect(displayPushes()).toHaveLength(2);

    chrome.win.left = 2500;
    chrome.windows.onBoundsChanged.fire({ id: 5 });
    await vi.advanceTimersByTimeAsync(300);
    expect(displayPushes().at(-1)![1]).toEqual({ type: 'uhdr-display', display: SIDE });

    chrome.windows.onBoundsChanged.fire({ id: 5 });
    chrome.windows.onRemoved.fire(5);
    await vi.advanceTimersByTimeAsync(500);
    expect(displayPushes()).toHaveLength(4);
  });

  it('re-polls badges on startup, connects companion on nativeMessaging grant, clears badges, and forgets displays on remove', async () => {
    await vi.waitFor(() => expect(chrome.tabs.sendMessage).toHaveBeenCalledWith(11, { type: 'uhdr-report-badge' }));
    const connectNative = vi.fn(() => ({ onMessage: event(), onDisconnect: event(), disconnect: vi.fn() }));
    Object.assign(chrome.runtime, { connectNative });
    chrome.hasNative = true;
    chrome.permissions.onAdded.fire({ permissions: ['nativeMessaging'] });
    await vi.waitFor(() => expect(connectNative).toHaveBeenCalledWith(COMPANION_HOST));

    const hdr = { kind: 'hdr', text: 'HDR' };
    const lastBadge = (tabId: number) =>
      chrome.action.setBadgeText.mock.calls.filter(([d]) => d.tabId === tabId).at(-1)?.[0];
    send({ type: 'uhdr-badge', badge: hdr }, { tab: { id: 3 }, frameId: 0 });
    chrome.tabs.onUpdated.fire(3, { status: 'loading' });
    send({ type: 'uhdr-badge', badge: null }, { tab: { id: 3 }, frameId: 1 });
    expect(lastBadge(3)).toEqual({ tabId: 3, text: '' });
    chrome.tabs.onUpdated.fire(3, { status: 'complete' });
    expect(chrome.tabs.sendMessage).toHaveBeenCalledWith(3, { type: 'uhdr-report-badge' });

    send({ type: 'uhdr-badge', badge: hdr }, { tab: { id: 4 }, frameId: 0 });
    chrome.tabs.onRemoved.fire(4);
    send({ type: 'uhdr-badge', badge: null }, { tab: { id: 4 }, frameId: 1 });
    expect(lastBadge(4)).toEqual({ tabId: 4, text: '' });

    chrome.permissions.onRemoved.fire({ permissions: ['nativeMessaging'] });
    expect(chrome.storage.local.remove).toHaveBeenCalledWith('uhdr-companion-displays');
  });

  it('marks frames __uhdrReinjected before injecting into web tabs on update, skipped on chrome_update and Firefox', async () => {
    chrome.runtime.onInstalled.fire({ reason: 'chrome_update' });
    expect(chrome.scripting.executeScript).not.toHaveBeenCalled();

    chrome.runtime.onInstalled.fire({ reason: 'update' });
    await vi.waitFor(() => expect(chrome.scripting.executeScript).toHaveBeenCalledTimes(2));
    const [first, second] = chrome.scripting.executeScript.mock.calls.map(([a]) => a) as unknown as [
      { func: () => void },
      { files: string[]; target: { tabId: number } },
    ];
    first.func();
    expect((globalThis as { __uhdrReinjected?: boolean }).__uhdrReinjected).toBe(true);
    expect(second.files).toEqual(['content-scripts/content.js']);
    expect(chrome.scripting.executeScript.mock.calls.some(([a]) => a.target.tabId === 12)).toBe(false);

    vi.resetModules();
    vi.stubEnv('FIREFOX', true as never);
    chrome = fakeChrome();
    vi.stubGlobal('chrome', chrome);
    await import('../src/background/index');
    chrome.runtime.onInstalled.fire({ reason: 'update' });
    await Promise.resolve();
    expect(chrome.scripting.executeScript).not.toHaveBeenCalled();
  });
});
