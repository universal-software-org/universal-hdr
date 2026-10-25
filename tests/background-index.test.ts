// The service worker against a fake `chrome`: message routing, display pushes to tabs, the companion permission and re-injection on update.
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
    expect(await reply).toEqual({ display: MAIN, topHost: '' });
    const fromPage = send(
      { type: 'uhdr-get-display' },
      { tab: { id: 11, windowId: 5, url: 'https://www.example.com/v' } },
    );
    expect(await fromPage.reply).toEqual({ display: MAIN, topHost: 'www.example.com' });
  });

  it('sends the shaders and weights the content script leaves out', () => {
    const { sync, reply } = send({ type: 'uhdr-get-assets' }, { tab: { id: 11, windowId: 5 } });
    expect(sync).toBe(false);
    return reply.then((res) => {
      const { wgsl, weights } = res as { wgsl: string; weights: Record<string, string> };
      expect(wgsl).toContain('fn vs_main');
      expect(Object.keys(weights).length).toBeGreaterThan(0);
    });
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

describe('the companion app', () => {
  /** A native port the test drives: `post` delivers a message from the app, `drop` disconnects it. */
  function connectNative() {
    const onMessage = event();
    const onDisconnect = event();
    const port = { onMessage, onDisconnect, disconnect: vi.fn() };
    const connect = vi.fn(() => port);
    Object.assign(chrome.runtime, { connectNative: connect });
    return { connect, post: (m: unknown) => onMessage.fire(m) };
  }
  const report = {
    v: 1,
    ac: false,
    displays: [{ id: '1', name: 'Dell', primary: true, hdr: true, peakNits: 600, sdrWhiteNits: 240 }],
  };

  it("connects once the permission is granted, remembers the app's monitors and tells every tab and the popup", async () => {
    const app = connectNative();
    chrome.hasNative = true;
    chrome.permissions.onAdded.fire({ permissions: ['nativeMessaging'] });
    await vi.waitFor(() => expect(app.connect).toHaveBeenCalledWith(COMPANION_HOST));
    app.post(report);
    expect(chrome.storage.local.set).toHaveBeenCalledWith({ 'uhdr-companion-displays': report.displays });
    await vi.waitFor(() =>
      expect(chrome.tabs.sendMessage).toHaveBeenCalledWith(
        11,
        expect.objectContaining({
          type: 'uhdr-companion',
          status: 'connected',
          state: { ac: false, displays: report.displays },
        }),
      ),
    );
    expect(chrome.runtime.sendMessage).toHaveBeenLastCalledWith(expect.objectContaining({ status: 'connected' }));
    // The same monitors again are not written again.
    app.post({ ...report, ac: true });
    expect(chrome.storage.local.set).toHaveBeenCalledOnce();
    const { sync, reply } = send({ type: 'uhdr-get-companion' });
    expect(sync).toBe(false); // answered at once
    expect(await reply).toMatchObject({ status: 'connected', state: { ac: true } });
  });

  it('says why when the permission cannot be read', async () => {
    chrome.permissions.contains.mockRejectedValueOnce(new Error('no'));
    chrome.permissions.onAdded.fire({ permissions: ['nativeMessaging'] });
    await vi.waitFor(() =>
      expect(chrome.runtime.sendMessage).toHaveBeenLastCalledWith(
        expect.objectContaining({ detail: 'could not read the permission: no' }),
      ),
    );
  });

  it('ignores permission changes that are not about native messaging', () => {
    const calls = chrome.permissions.contains.mock.calls.length;
    chrome.permissions.onAdded.fire({ permissions: ['tabs'] });
    chrome.permissions.onRemoved.fire({ permissions: ['tabs'] });
    expect(chrome.permissions.contains.mock.calls.length).toBe(calls);
    expect(chrome.storage.local.remove).not.toHaveBeenCalled();
  });
});

describe('start-up', () => {
  it('asks every tab to report its badge again, since a restarted worker has none', async () => {
    await vi.waitFor(() => expect(chrome.tabs.sendMessage).toHaveBeenCalledWith(11, { type: 'uhdr-report-badge' }));
  });
});

describe('tabs and windows', () => {
  it('asks the frames of a loaded tab for their badges, which an in-page navigation would otherwise leave forgotten', () => {
    chrome.tabs.sendMessage.mockClear();
    chrome.tabs.onUpdated.fire(3, { status: 'loading' });
    expect(chrome.tabs.sendMessage).not.toHaveBeenCalled();
    chrome.tabs.onUpdated.fire(3, { status: 'complete' });
    expect(chrome.tabs.sendMessage).toHaveBeenCalledWith(3, { type: 'uhdr-report-badge' });
  });

  it("forgets a tab's frames when it navigates or closes, so an old frame's badge no longer counts", () => {
    const hdr = { kind: 'hdr', text: 'HDR' };
    const badgeOf = (tabId: number) =>
      chrome.action.setBadgeText.mock.calls.filter(([d]) => d.tabId === tabId).at(-1)?.[0];
    send({ type: 'uhdr-badge', badge: hdr }, { tab: { id: 3 }, frameId: 0 });
    chrome.tabs.onUpdated.fire(3, { title: 'x' }); // not a navigation
    send({ type: 'uhdr-badge', badge: null }, { tab: { id: 3 }, frameId: 1 });
    expect(badgeOf(3)).toEqual({ tabId: 3, text: 'HDR' });
    chrome.tabs.onUpdated.fire(3, { status: 'loading' });
    send({ type: 'uhdr-badge', badge: null }, { tab: { id: 3 }, frameId: 1 });
    expect(badgeOf(3)).toEqual({ tabId: 3, text: '' });
    send({ type: 'uhdr-badge', badge: hdr }, { tab: { id: 4 }, frameId: 0 });
    chrome.tabs.onRemoved.fire(4);
    send({ type: 'uhdr-badge', badge: null }, { tab: { id: 4 }, frameId: 1 });
    expect(badgeOf(4)).toEqual({ tabId: 4, text: '' });
    const calls = chrome.action.setBadgeText.mock.calls.length;
    send({ type: 'uhdr-badge', badge: hdr }); // no tab: ignored
    expect(chrome.action.setBadgeText.mock.calls.length).toBe(calls);
  });

  it('a closed window cancels its pending push', async () => {
    vi.useFakeTimers();
    chrome.windows.onBoundsChanged.fire({ id: 5 });
    chrome.windows.onRemoved.fire(5);
    await vi.advanceTimersByTimeAsync(1000);
    expect(displayPushes()).toEqual([]);
  });
});

describe('install and update', () => {
  it('marks each frame as re-injected and finds the copies that cannot be taken over', async () => {
    chrome.runtime.onInstalled.fire({ reason: 'update' });
    await vi.waitFor(() => expect(chrome.scripting.executeScript).toHaveBeenCalled());
    const check = (chrome.scripting.executeScript.mock.calls[0]![0] as unknown as { func: () => boolean }).func;
    /** A frame: the old global, the owner id of the 2026-10-18 copies on <html>, and the marker of the overlay canvas. */
    const frame = (loaded: boolean, owner: boolean, canvas: '1' | '2' | null) => {
      vi.stubGlobal('window', { __uhdrLoaded: loaded });
      vi.stubGlobal('document', {
        documentElement: { hasAttribute: () => owner },
        querySelector: (sel: string) =>
          canvas === '1' || (canvas === '2' && !sel.includes(':not([data-uhdr="2"])')) ? {} : null,
      });
      return check();
    };
    expect(frame(true, false, null)).toBe(true); // the oldest copies
    expect(frame(false, false, '1')).toBe(true); // an overlay of a copy without the takeover
    expect(frame(false, true, '1')).toBe(false); // the 2026-10-18 copies take over by the owner id
    expect(frame(false, false, '2')).toBe(false); // the current copies
    expect(frame(false, false, null)).toBe(false);
    expect((globalThis as { __uhdrReinjected?: boolean }).__uhdrReinjected).toBe(true);
  });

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

  it('injects nothing in Firefox, which injects the content scripts into open tabs itself', async () => {
    vi.resetModules();
    vi.stubEnv('FIREFOX', true as never);
    chrome = fakeChrome();
    vi.stubGlobal('chrome', chrome);
    await import('../src/background/index');
    chrome.runtime.onInstalled.fire({ reason: 'update' });
    await new Promise((r) => setTimeout(r, 0));
    expect(chrome.scripting.executeScript).not.toHaveBeenCalled();
    vi.unstubAllEnvs();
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
