// The service worker against a fake `chrome`: message routing, display pushes to tabs, the companion permission and re-injection on update.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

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
    permissions: {
      contains: vi.fn(async () => chrome.hasNative),
      onAdded: event(),
      onRemoved: event(),
    },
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

/** Sends a runtime message as the given sender; resolves with what the listener answered. */
function send(msg: unknown, sender: object = {}): { sync: unknown; reply: Promise<unknown> } {
  let resolve!: (v: unknown) => void;
  const reply = new Promise((r) => (resolve = r));
  const [sync] = chrome.runtime.onMessage.fire(msg, sender, resolve);
  return { sync, reply };
}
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
});

describe('runtime messages', () => {
  it('answers the companion state at once, with why it is off', async () => {
    await vi.waitFor(() => expect(chrome.runtime.sendMessage).toHaveBeenCalled()); // the note from startBackground
    const { sync, reply } = send({ type: 'uhdr-get-companion' });
    expect(sync).toBe(false);
    expect(await reply).toMatchObject({
      type: 'uhdr-companion',
      status: 'off',
      detail: 'the extension does not have the nativeMessaging permission',
    });
  });

  it("sets the tab's badge from a frame's report", () => {
    send({ type: 'uhdr-badge', badge: { kind: 'hdr', text: 'MAX' } }, { tab: { id: 3 }, frameId: 0 });
    expect(chrome.action.setBadgeText).toHaveBeenCalledWith({ tabId: 3, text: 'MAX' });
  });

  it('resolves the display of the sender window asynchronously', async () => {
    const { sync, reply } = send({ type: 'uhdr-get-display' }, { tab: { id: 11, windowId: 5 } });
    expect(sync).toBe(true);
    expect(await reply).toEqual({ display: MAIN });
  });

  it('ignores unknown messages', () => {
    expect(send({ type: 'nope' }).sync).toBe(false);
    expect(send(null).sync).toBe(false);
  });
});

describe('display pushes', () => {
  it('tells the tabs of a moved window once it settles, and only when the display changed', async () => {
    vi.useFakeTimers();
    chrome.windows.onBoundsChanged.fire({ id: 5 });
    chrome.windows.onBoundsChanged.fire({ id: 5 }); // debounced into one
    await vi.advanceTimersByTimeAsync(300);
    expect(displayPushes().map(([id]) => id)).toEqual([11, 12]);

    chrome.windows.onBoundsChanged.fire({ id: 5 });
    await vi.advanceTimersByTimeAsync(300);
    expect(displayPushes()).toHaveLength(2); // same display

    chrome.win.left = 2500;
    chrome.windows.onBoundsChanged.fire({ id: 5 });
    await vi.advanceTimersByTimeAsync(300);
    expect(displayPushes().at(-1)![1]).toEqual({ type: 'uhdr-display', display: SIDE });
  });

  it('pushes again to every window when the display layout changes', async () => {
    chrome.system.display.onDisplayChanged.fire();
    await vi.waitFor(() => expect(displayPushes()).toHaveLength(2));
  });

  it('tells a tab dragged into another window', async () => {
    chrome.tabs.onAttached.fire(42, { newWindowId: 5 });
    await vi.waitFor(() => expect(displayPushes()).toEqual([[42, { type: 'uhdr-display', display: MAIN }]]));
  });
});

describe('the companion permission', () => {
  it('forgets the remembered displays when the permission is removed', async () => {
    chrome.permissions.onRemoved.fire({ permissions: ['nativeMessaging'] });
    expect(chrome.storage.local.remove).toHaveBeenCalledWith('uhdr-companion-displays');
  });

  it('says when the browser has no native messaging', async () => {
    chrome.hasNative = true;
    chrome.permissions.onAdded.fire({ permissions: ['nativeMessaging'] });
    await vi.waitFor(() =>
      expect(chrome.runtime.sendMessage).toHaveBeenLastCalledWith(
        expect.objectContaining({ detail: 'the browser does not offer native messaging here' }),
      ),
    );
  });
});

describe('install and update', () => {
  it('injects the content script into open web pages without an old copy', async () => {
    chrome.runtime.onInstalled.fire({ reason: 'update' });
    await vi.waitFor(() =>
      expect(chrome.scripting.executeScript).toHaveBeenCalledWith({
        target: { tabId: 11, allFrames: true },
        files: ['content-scripts/content.js'],
      }),
    );
    expect(chrome.scripting.executeScript.mock.calls.some(([a]) => a.target.tabId === 12)).toBe(false);
  });

  it('injects only into the frames an old copy does not own', async () => {
    chrome.scripting.executeScript.mockResolvedValueOnce([
      { frameId: 0, result: true },
      { frameId: 3, result: false },
    ]);
    chrome.runtime.onInstalled.fire({ reason: 'install' });
    await vi.waitFor(() =>
      expect(chrome.scripting.executeScript).toHaveBeenCalledWith({
        target: { tabId: 11, frameIds: [3] },
        files: ['content-scripts/content.js'],
      }),
    );
  });

  it('does nothing on a browser update', () => {
    chrome.runtime.onInstalled.fire({ reason: 'chrome_update' });
    expect(chrome.scripting.executeScript).not.toHaveBeenCalled();
  });
});
