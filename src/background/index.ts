// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Resolves which display a browser window is on and tells content scripts, so they
// can apply a per-monitor settings profile. Content scripts cannot use
// chrome.system.display themselves. All listeners are registered at top level so the
// MV3 service worker is woken for them; startBackground() (called from src/entrypoints/background.ts) does the rest.
import WGSL from 'virtual:wgsl';
import WEIGHTS from 'virtual:ai-weights';
import type { ResolvedDisplay, RuntimeMessage, RuntimeReplies } from '../shared/types';
import { TabBadges } from './badge';
import { REMEMBERED_DISPLAYS_KEY } from '../shared/companion';
import type { CompanionState } from '../shared/companion';
import { Companion } from './companion';
import { safeResolve } from './display';

const DEBOUNCE_MS = 250;

const lastDisplayByWindow = new Map<number, string>(); // windowId -> display id
const boundsTimers = new Map<number, ReturnType<typeof setTimeout>>(); // windowId -> timeout

function resolveFor(windowId: number | null | undefined): Promise<ResolvedDisplay | null> {
  return safeResolve(windowId, chrome);
}

async function pushToWindow(windowId: number, force: boolean): Promise<void> {
  const display = await resolveFor(windowId);
  if (!display) return;
  if (!force && lastDisplayByWindow.get(windowId) === display.id) return;
  lastDisplayByWindow.set(windowId, display.id);

  let tabs: chrome.tabs.Tab[] = [];
  try {
    tabs = await chrome.tabs.query({ windowId });
  } catch {
    return;
  }
  for (const tab of tabs) {
    if (tab.id === undefined) continue;
    // Sent to all frames of the tab; "no receiver" rejections are expected and ignored.
    chrome.tabs.sendMessage(tab.id, { type: 'uhdr-display', display } satisfies RuntimeMessage).catch(() => {});
  }
}

async function pushAllWindows(): Promise<void> {
  let wins: chrome.windows.Window[] = [];
  try {
    wins = await chrome.windows.getAll();
  } catch {
    return;
  }
  for (const w of wins) {
    if (w.id !== undefined) void pushToWindow(w.id, false);
  }
}

// Toolbar badge: colour = HDR state, text = the tier that runs (see src/shared/badge.ts). Frames report, the best one is shown.
const badges = new TabBadges(chrome.action);
chrome.tabs.onRemoved.addListener((tabId) => badges.forget(tabId));
chrome.tabs.onUpdated.addListener((tabId, change) => {
  if (change.status === 'loading') badges.forget(tabId); // a navigation: the old frames are gone, the new ones report again
});

// Optional companion app (nativeMessaging is an optional permission, so connectNative may be absent until the popup asks for it).
/** Why the companion link is not running, when the background decided that (not the connection's own error). */
let companionNote = '';
/** The host name of a tab's URL ('' when there is none or it is not a URL). */
function hostOf(url: string | undefined): string {
  try {
    return url ? new URL(url).hostname : '';
  } catch {
    return '';
  }
}

function companionMessage(): RuntimeReplies['uhdr-get-companion'] {
  return {
    type: 'uhdr-companion',
    state: companion.state,
    status: companion.status,
    detail: companion.error || companionNote,
  };
}
let rememberedJson = '';
/** Keeps the displays of the last report, so Auto can start from them next time (power is not kept: a stale plugged-in state would be wrong). */
function rememberDisplays(state: CompanionState): void {
  const json = JSON.stringify(state.displays);
  if (json === rememberedJson) return;
  rememberedJson = json;
  void chrome.storage.local.set({ [REMEMBERED_DISPLAYS_KEY]: state.displays });
}
/** Tells every tab and an open popup what the link says now. */
function broadcastCompanion(): void {
  void chrome.tabs.query({}).then(
    (tabs) => {
      for (const tab of tabs) {
        if (tab.id !== undefined) chrome.tabs.sendMessage(tab.id, companionMessage()).catch(() => {});
      }
    },
    () => {},
  );
  chrome.runtime.sendMessage(companionMessage()).catch(() => {});
}
const companion = new Companion({
  connect: (host) => chrome.runtime.connectNative(host),
  onChange: () => {
    if (companion.state) rememberDisplays(companion.state);
    broadcastCompanion();
  },
  lastError: () => chrome.runtime.lastError?.message,
});
/** The note is part of what the popup shows but not of the link's own state, so a change of it alone is announced here. */
function setCompanionNote(note: string): void {
  if (note === companionNote) return;
  companionNote = note;
  broadcastCompanion();
}
function syncCompanion(): void {
  chrome.permissions.contains({ permissions: ['nativeMessaging'] }).then(
    (has) => {
      const api = typeof chrome.runtime.connectNative === 'function';
      setCompanionNote(
        !has
          ? 'the extension does not have the nativeMessaging permission'
          : !api
            ? 'the browser does not offer native messaging here'
            : '',
      );
      if (has && api) companion.start();
      else companion.stop();
    },
    (e) => {
      setCompanionNote(`could not read the permission: ${e instanceof Error ? e.message : String(e)}`);
      companion.stop();
    },
  );
}
chrome.permissions.onAdded.addListener((p) => {
  if (p.permissions?.includes('nativeMessaging')) syncCompanion();
});
chrome.permissions.onRemoved.addListener((p) => {
  if (!p.permissions?.includes('nativeMessaging')) return;
  companion.stop(); // first, so a late report cannot write the key again
  rememberedJson = '';
  void chrome.storage.local.remove(REMEMBERED_DISPLAYS_KEY); // disconnected on purpose: do not keep using numbers nothing refreshes
  syncCompanion();
});

chrome.runtime.onMessage.addListener((msg: RuntimeMessage | null | undefined, sender, sendResponse) => {
  if (msg && msg.type === 'uhdr-get-assets') {
    sendResponse({ wgsl: WGSL, weights: WEIGHTS } satisfies RuntimeReplies['uhdr-get-assets']);
    return false;
  }
  if (msg && msg.type === 'uhdr-get-companion') {
    sendResponse(companionMessage() satisfies RuntimeReplies['uhdr-get-companion']);
    return false;
  }
  if (msg && msg.type === 'uhdr-badge') {
    if (sender.tab?.id !== undefined) badges.report(sender.tab.id, sender.frameId ?? 0, msg.badge);
    return false;
  }
  if (!msg || msg.type !== 'uhdr-get-display') return false;
  const windowId = sender && sender.tab ? sender.tab.windowId : msg.windowId;
  if (sender && sender.tab && windowId !== undefined) lastDisplayByWindow.delete(windowId);
  void resolveFor(windowId).then((display) => {
    if (display && sender && sender.tab && windowId !== undefined) lastDisplayByWindow.set(windowId, display.id);
    sendResponse({ display, topHost: hostOf(sender?.tab?.url) } satisfies RuntimeReplies['uhdr-get-display']);
  });
  return true; // async response
});

chrome.windows.onBoundsChanged.addListener((win) => {
  if (!win || win.id === undefined) return;
  const id = win.id;
  clearTimeout(boundsTimers.get(id));
  boundsTimers.set(
    id,
    setTimeout(() => {
      boundsTimers.delete(id);
      void pushToWindow(id, false);
    }, DEBOUNCE_MS),
  );
});

chrome.windows.onRemoved.addListener((windowId) => {
  lastDisplayByWindow.delete(windowId);
  clearTimeout(boundsTimers.get(windowId));
  boundsTimers.delete(windowId);
});

// A tab dragged into another window (possibly on another monitor) gets no bounds event
// for its new window, so tell that tab directly.
chrome.tabs.onAttached.addListener((tabId, info) => {
  void resolveFor(info.newWindowId).then((display) => {
    if (!display) return;
    chrome.tabs.sendMessage(tabId, { type: 'uhdr-display', display } satisfies RuntimeMessage).catch(() => {});
  });
});

// system.display is an optional permission (requested from the popup's per-monitor profile checkbox), so the
// API is absent until it is granted: listen now if present, otherwise as soon as it is added.
let watchingDisplays = false;
function watchDisplays(): void {
  if (watchingDisplays || !chrome.system || !chrome.system.display) return;
  watchingDisplays = true;
  chrome.system.display.onDisplayChanged.addListener(() => {
    // Display layout changed: ids/bounds may differ, so re-push to every window.
    lastDisplayByWindow.clear();
    void pushAllWindows();
  });
}
chrome.permissions.onAdded.addListener((p) => {
  if (p.permissions && p.permissions.includes('system.display')) {
    watchDisplays();
    void pushAllWindows();
  }
});

// An installed or updated extension is not injected into pages that are already open (the old copy there is orphaned and dead): inject the
// content script now so the user does not have to reload every tab. The first script marks the page's world as re-injected, so the new copy
// announces itself and the old one stops (see src/content/index.ts). Copies from before that announcement existed cannot be taken over (they keep
// scanning and would add a second overlay), so those frames are skipped and still need one reload. They are recognised by `window.__uhdrLoaded`
// (no current copy sets it) or, if that world is not shared with this one, by an overlay canvas without a takeover-aware owner: no
// `data-uhdr-owner` on <html> (the copies of 2026-10-18 to 10-24) and not marked data-uhdr="2" (the copies since).
chrome.runtime.onInstalled.addListener((details) => {
  if (details.reason !== 'install' && details.reason !== 'update') return;
  const file = chrome.runtime.getManifest().content_scripts?.[0]?.js?.[0];
  if (!file) return;
  void chrome.tabs
    .query({})
    .then((tabs) => {
      for (const tab of tabs) {
        if (tab.id === undefined || !tab.url || !/^(https?|file):/.test(tab.url)) continue;
        const tabId = tab.id;
        const target = { tabId, allFrames: true };
        // Restricted pages (Web Store, chrome://, file URLs without access) reject: expected.
        chrome.scripting
          .executeScript({ target, func: markReinjected })
          .then((results) => {
            const legacyFrames = new Set(results.filter((r) => r.result).map((r) => r.frameId));
            if (legacyFrames.size === 0) return chrome.scripting.executeScript({ target, files: [file] });
            // Inject only into the frames that have no legacy copy.
            const frameIds = results.filter((r) => !r.result).map((r) => r.frameId);
            return frameIds.length
              ? chrome.scripting.executeScript({ target: { tabId, frameIds }, files: [file] })
              : undefined;
          })
          .catch(() => {});
      }
    })
    .catch(() => {});
});

/** Runs in each frame before the re-injection: marks this world as re-injected and says whether a legacy copy runs there. */
export function markReinjected(): boolean {
  (globalThis as { __uhdrReinjected?: boolean }).__uhdrReinjected = true;
  return (
    !!(window as unknown as { __uhdrLoaded?: boolean }).__uhdrLoaded ||
    (!document.documentElement.hasAttribute('data-uhdr-owner') &&
      !!document.querySelector('canvas[data-uhdr]:not([data-uhdr="2"])'))
  );
}

/** The start-up work that is not a listener: connect the companion, watch displays if their permissions are already granted, collect the badges. */
export function startBackground(): void {
  syncCompanion();
  watchDisplays();
  // A (re)started worker has no badges: the frames report only changes, so ask every tab for its badge again.
  void chrome.tabs.query({}).then(
    (tabs) => {
      for (const tab of tabs) {
        if (tab.id !== undefined)
          chrome.tabs.sendMessage(tab.id, { type: 'uhdr-report-badge' } satisfies RuntimeMessage).catch(() => {});
      }
    },
    () => {},
  );
}
