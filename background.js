'use strict';

// Resolves which display a browser window is on and tells content scripts, so they
// can apply a per-monitor settings profile. Content scripts cannot use
// chrome.system.display themselves. All listeners are registered at top level so the
// MV3 service worker is woken for them.

const DEBOUNCE_MS = 250;

const lastDisplayByWindow = new Map(); // windowId -> display id
const boundsTimers = new Map();        // windowId -> timeout

function distToRect(x, y, b) {
  const dx = Math.max(b.left - x, 0, x - (b.left + b.width));
  const dy = Math.max(b.top - y, 0, y - (b.top + b.height));
  return dx * dx + dy * dy;
}

async function resolveDisplay(windowId) {
  const win = await chrome.windows.get(windowId);
  // Minimized windows report off-screen/stale bounds on some platforms; don't guess.
  if (!win || win.state === 'minimized') return null;
  const displays = await chrome.system.display.getInfo();
  if (!displays || !displays.length) return null;

  const cx = (win.left || 0) + (win.width || 0) / 2;
  const cy = (win.top || 0) + (win.height || 0) / 2;

  let best = null;
  let bestDist = Infinity;
  for (const d of displays) {
    const dist = distToRect(cx, cy, d.bounds);
    if (dist < bestDist) {
      bestDist = dist;
      best = d;
      if (dist === 0) break;
    }
  }
  if (!best) return null;
  return { id: best.id, name: best.name || '', isPrimary: !!best.isPrimary, bounds: best.bounds };
}

async function safeResolve(windowId) {
  try {
    if (!chrome.system || !chrome.system.display) return null;
    if (windowId === undefined || windowId === null || windowId < 0) return null;
    return await resolveDisplay(windowId);
  } catch (_) {
    return null;
  }
}

async function pushToWindow(windowId, force) {
  const display = await safeResolve(windowId);
  if (!display) return;
  if (!force && lastDisplayByWindow.get(windowId) === display.id) return;
  lastDisplayByWindow.set(windowId, display.id);

  let tabs = [];
  try {
    tabs = await chrome.tabs.query({ windowId });
  } catch (_) {
    return;
  }
  for (const tab of tabs) {
    if (tab.id === undefined) continue;
    // Sent to all frames of the tab; "no receiver" rejections are expected and ignored.
    chrome.tabs.sendMessage(tab.id, { type: 'uhdr-display', display }).catch(() => {});
  }
}

async function pushAllWindows() {
  let wins = [];
  try {
    wins = await chrome.windows.getAll();
  } catch (_) {
    return;
  }
  for (const w of wins) {
    if (w.id !== undefined) pushToWindow(w.id, false);
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || msg.type !== 'uhdr-get-display') return false;
  const windowId = sender && sender.tab ? sender.tab.windowId : msg.windowId;
  if (sender && sender.tab && windowId !== undefined) lastDisplayByWindow.delete(windowId);
  safeResolve(windowId).then((display) => {
    if (display && sender && sender.tab) lastDisplayByWindow.set(windowId, display.id);
    sendResponse({ display });
  });
  return true; // async response
});

chrome.windows.onBoundsChanged.addListener((win) => {
  if (!win || win.id === undefined) return;
  clearTimeout(boundsTimers.get(win.id));
  boundsTimers.set(win.id, setTimeout(() => {
    boundsTimers.delete(win.id);
    pushToWindow(win.id, false);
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
  safeResolve(info.newWindowId).then((display) => {
    if (!display) return;
    chrome.tabs.sendMessage(tabId, { type: 'uhdr-display', display }).catch(() => {});
  });
});

if (chrome.system && chrome.system.display) {
  chrome.system.display.onDisplayChanged.addListener(() => {
    // Display layout changed: ids/bounds may differ, so re-push to every window.
    lastDisplayByWindow.clear();
    pushAllWindows();
  });
}
