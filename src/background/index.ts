// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Resolves which display a browser window is on and tells content scripts, so they
// can apply a per-monitor settings profile. Content scripts cannot use
// chrome.system.display themselves. All listeners are registered at top level so the
// MV3 service worker is woken for them.
import type { ResolvedDisplay, RuntimeMessage } from '../shared/types';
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
  } catch (_) {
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
  } catch (_) {
    return;
  }
  for (const w of wins) {
    if (w.id !== undefined) void pushToWindow(w.id, false);
  }
}

chrome.runtime.onMessage.addListener((msg: RuntimeMessage | null | undefined, sender, sendResponse) => {
  if (!msg || msg.type !== 'uhdr-get-display') return false;
  const windowId = sender && sender.tab ? sender.tab.windowId : msg.windowId;
  if (sender && sender.tab && windowId !== undefined) lastDisplayByWindow.delete(windowId);
  void resolveFor(windowId).then((display) => {
    if (display && sender && sender.tab && windowId !== undefined) lastDisplayByWindow.set(windowId, display.id);
    sendResponse({ display });
  });
  return true; // async response
});

chrome.windows.onBoundsChanged.addListener((win) => {
  if (!win || win.id === undefined) return;
  const id = win.id;
  clearTimeout(boundsTimers.get(id));
  boundsTimers.set(id, setTimeout(() => {
    boundsTimers.delete(id);
    void pushToWindow(id, false);
  }, DEBOUNCE_MS));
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
watchDisplays();
chrome.permissions.onAdded.addListener((p) => {
  if (p.permissions && p.permissions.includes('system.display')) {
    watchDisplays();
    void pushAllWindows();
  }
});
