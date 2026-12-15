// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { badgeFor, sameBadge, type Badge } from '../shared/badge';
import { REMEMBERED_DISPLAYS_KEY, parseRememberedDisplays } from '../shared/companion';
import type { CompanionDisplay, CompanionState } from '../shared/companion';
import type { RuntimeMessage, RuntimeReplies, StatusFrame } from '../shared/types';
import { gpuStatus, holdsGPU, releaseGPU } from './gpu';
import { applyAllSettings } from './applysettings';
import { destroyAll, onMutations, onScroll, scan, startScanner, stopScanner, watchShadowRoots } from './scanner';
import {
  SCAN_INTERVAL_MS,
  SETTINGS_KEY,
  applyCompanionState,
  forgetRememberedDisplays,
  setDisplay,
  setStoredSettings,
  knowsTopHost,
  overlays,
  recomputeSettings,
  setTopHost,
  state,
  watchPower,
} from './state';
import { answerPings } from './claim';
import { restoreLeftovers } from './placement';
import { buildStatus } from './status';

declare global {
  // Read by the popup through chrome.scripting.executeScript.
  // eslint-disable-next-line no-var
  var __uhdrStatus: (() => StatusFrame) | undefined;
  // Set by the background worker just before it injects this script into a page that was already open (src/background/reinject.ts).
  // eslint-disable-next-line no-var
  var __uhdrReinjected: boolean | undefined;
  /** Set by the running copy in this world: another one injected into the same world (twice by mistake) does not start. */
  // eslint-disable-next-line no-var
  var __uhdrRunning: (() => boolean) | undefined;
}

// Lifecycle
// After the extension is updated or reloaded, the copy already running in a page is orphaned (its chrome.* calls throw) and Chrome does not inject
// the new one into open pages; the background worker does that (src/background/reinject.ts). Such a re-injected copy announces itself with an event
// on the window (the DOM is shared between copies even if their JS worlds are not), and every older copy whose extension is gone then removes its
// overlays and stops at once. A copy also stops by itself once it notices that its extension is gone (the next scan).
// Firefox instead destroys the old copy's world on an update, so it never runs again: a new copy removes what such a copy left behind
// (restoreLeftovers). A disable or uninstall in Firefox leaves the page as it was (a frozen canvas over a hidden video) until it is reloaded.
// An ordinary page load announces nothing and marks nothing (a page can still see an overlay once one runs: the canvas, the hidden video). A page
// that fires the event itself cannot switch a working copy off, because a copy only stops when its own extension context is gone.
const TAKEOVER_EVENT = 'uhdr-takeover';
/** How long a page without overlays keeps its GPU device. */
const GPU_IDLE_MS = 30_000;
/** How long the start waits for the Battery API's first answer (it normally comes within a few milliseconds). */
const POWER_WAIT_MS = 500;
const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms));
let stopped = false;
let scanTimer: ReturnType<typeof setInterval> | undefined;
let observer: MutationObserver | undefined;

function shutdown(reason: string): void {
  if (stopped) return;
  stopped = true;
  clearInterval(scanTimer);
  observer?.disconnect();
  document.removeEventListener('scroll', onScroll, true);
  stopScanner(); // also the videos still waiting to become eligible
  try {
    destroyAll(reason); // restores the videos and removes the canvases; must not stop the rest if one overlay throws
  } catch {
    /* orphaned context */
  }
  releaseGPU(); // an orphaned copy would otherwise keep its device until the tab is closed
  if (globalThis.__uhdrStatus === buildStatus) globalThis.__uhdrStatus = undefined;
}

let lastBadge: Badge | null | undefined; // undefined = nothing sent yet
let badgeRechecks: ReturnType<typeof setTimeout>[] = [];

/** Tells the background what the toolbar badge should show for this frame (only when it changed). */
function reportBadge(): void {
  if (stopped) return;
  const badge = badgeFor(buildStatus());
  if (lastBadge !== undefined && sameBadge(badge, lastBadge)) return;
  if (lastBadge === undefined && !badge) {
    lastBadge = badge;
    return;
  } // a page with no video and nothing to say stays quiet
  lastBadge = badge;
  sendBadge(badge);
}

function sendBadge(badge: Badge | null): void {
  try {
    chrome.runtime.sendMessage({ type: 'uhdr-badge', badge } satisfies RuntimeMessage, () => {
      void chrome.runtime.lastError;
    });
  } catch {
    /* extension context invalidated */
  }
}

/** A frame that goes away (a removed iframe, or into the back/forward cache) takes its badge with it; one that comes back reports anew. */
function withdrawBadge(): void {
  if (stopped || !lastBadge) return;
  lastBadge = undefined;
  sendBadge(null);
}

/**
 * This copy's runtime, taken at load. After an update the new copy may share the old copy's isolated world (Chrome keeps one per extension
 * and frame) or get a new one, so the global `chrome` may already be the new copy's: only the runtime captured here tells a copy whether its
 * own extension context is gone (no id).
 */
const ownRuntime: typeof chrome.runtime | undefined = (() => {
  try {
    return chrome.runtime;
  } catch {
    return undefined;
  }
})();

function extensionAlive(): boolean {
  try {
    return !!ownRuntime?.id;
  } catch {
    return false;
  }
}

function loadRememberedDisplays(): Promise<CompanionDisplay[]> {
  return new Promise((resolve) => {
    try {
      chrome.storage.local.get(REMEMBERED_DISPLAYS_KEY, (res) =>
        resolve(parseRememberedDisplays(res && res[REMEMBERED_DISPLAYS_KEY])),
      );
    } catch {
      resolve([]);
    }
  });
}

function loadSettings(): Promise<unknown> {
  return new Promise((resolve) => {
    try {
      chrome.storage.local.get(SETTINGS_KEY, (res) => {
        resolve(res && res[SETTINGS_KEY]);
      });
    } catch {
      resolve(null);
    }
  });
}

/** The companion app's AC/battery answer feeds the power state and its monitors feed Auto (see state.ts). */
function applyCompanion(s: CompanionState | null): void {
  applyCompanionState(s);
  applyAllSettings();
}

/** How long a frame that cannot read its ancestors waits for the background to name the tab's site before it looks for videos. */
const TOP_HOST_WAIT_MS = 1000;

async function boot(): Promise<void> {
  // The listeners come first, so a change made while the stored values load is not missed (and wins over what the load read).
  let settingsChanged = false;
  // Replaced by a companion report or a disconnect while the stored list loads: either is newer than what the load read.
  const rememberedBefore = state.rememberedDisplays;
  try {
    chrome.storage.onChanged.addListener((changes, area) => {
      if (stopped || area !== 'local') return;
      // Disconnect removes the remembered displays: stop using this page's copy of them.
      const remembered = changes[REMEMBERED_DISPLAYS_KEY];
      if (remembered && remembered.newValue === undefined) {
        forgetRememberedDisplays();
        applyAllSettings();
      }
      const change = changes[SETTINGS_KEY];
      if (!change) return;
      settingsChanged = true;
      setStoredSettings(change.newValue);
      applyAllSettings();
      reportBadge();
      // The overlays pick up the new settings on their next frame, so look again shortly (instead of waiting for the next scan); a slider
      // drag restarts the timers instead of stacking them.
      for (const t of badgeRechecks) clearTimeout(t);
      badgeRechecks = [150, 600].map((ms) => setTimeout(reportBadge, ms));
    });
  } catch {
    /* extension context invalidated */
  }

  // Per-monitor profiles: the background worker tells us which display we are on.
  // Everything falls back to the global profile if it is missing or unreachable.
  try {
    chrome.runtime.onMessage.addListener((msg: RuntimeMessage | null | undefined) => {
      if (stopped || !msg) return;
      if (msg.type === 'uhdr-companion') {
        applyCompanion(msg.state);
        return;
      }
      if (msg.type === 'uhdr-report-badge') {
        lastBadge = undefined;
        reportBadge();
        return;
      }
      if (msg.type !== 'uhdr-display') return;
      if (setDisplay(msg.display)) applyAllSettings();
    });
  } catch {
    /* extension context invalidated */
  }
  let topHostKnown!: () => void;
  const topHostAnswered = new Promise<void>((r) => (topHostKnown = r));
  try {
    chrome.runtime.sendMessage(
      { type: 'uhdr-get-display' } satisfies RuntimeMessage,
      (res: RuntimeReplies['uhdr-get-display'] | undefined) => {
        void chrome.runtime.lastError; // no background / no receiver
        topHostKnown();
        if (stopped || !res) return;
        const hostChanged = setTopHost(res.topHost);
        const displayChanged = !!res.display && setDisplay(res.display);
        if (hostChanged || displayChanged) applyAllSettings();
      },
    );
  } catch {
    /* extension context invalidated */
  }

  try {
    chrome.runtime.sendMessage(
      { type: 'uhdr-get-companion' } satisfies RuntimeMessage,
      (res: RuntimeReplies['uhdr-get-companion'] | undefined) => {
        void chrome.runtime.lastError;
        if (!stopped && res && res.type === 'uhdr-companion') applyCompanion(res.state);
      },
    );
  } catch {
    /* extension context invalidated */
  }

  const remembered = await loadRememberedDisplays();
  if (state.rememberedDisplays === rememberedBefore) state.rememberedDisplays = remembered;
  const stored = await loadSettings();
  if (!settingsChanged) setStoredSettings(stored);
  else recomputeSettings(); // the change's settings, now with the remembered displays (Auto peak)
  const powerRead = watchPower(() => {
    if (stopped) return;
    applyAllSettings(); // the battery settings can turn the extension off (tear down) or back on (scan again)
    reportBadge();
  });

  if (stopped) return; // replaced while loading the settings
  if (!navigator.gpu) {
    // The scanner stays idle: without WebGPU an overlay could only fail, and that is not an error of a video.
    gpuStatus.error = window.isSecureContext ? 'WebGPU not available' : 'WebGPU requires a secure context (HTTPS)';
    return;
  }
  // "Disable on this site" needs the tab's site; a frame that cannot read it (Firefox iframes) waits for the background to name it.
  if (!knowsTopHost()) await Promise.race([topHostAnswered, wait(TOP_HOST_WAIT_MS)]);
  // The first overlay picks the GPU for the page's lifetime (gpu.ts: the integrated one on battery), so the battery is read first.
  await Promise.race([powerRead, wait(POWER_WAIT_MS)]);
  if (stopped) return;

  const mutations = new MutationObserver(onMutations);
  observer = mutations;
  mutations.observe(document.documentElement, { childList: true, subtree: true });
  watchShadowRoots((root) => mutations.observe(root, { childList: true, subtree: true }));
  let lastOverlay = performance.now();
  scanTimer = setInterval(() => {
    if (!extensionAlive()) shutdown('extension updated or removed');
    else {
      scan();
      reportBadge();
      // The last video went (or the extension was turned off here): give the GPU back after a while, not on every short gap.
      if (overlays.size) lastOverlay = performance.now();
      else if (holdsGPU() && performance.now() - lastOverlay >= GPU_IDLE_MS) releaseGPU();
    }
  }, SCAN_INTERVAL_MS);
  document.addEventListener('scroll', onScroll, { capture: true, passive: true });
  startScanner();
  scan();
}

/** Takes over from any older copy in this page, then starts. Called from src/entrypoints/content.ts. */
export function startContent(): void {
  if (globalThis.__uhdrRunning?.()) return;
  globalThis.__uhdrRunning = () => !stopped && extensionAlive();
  answerPings(() => !stopped && extensionAlive()); // before restoreLeftovers and the first claim: another copy may ask at once
  window.addEventListener(TAKEOVER_EVENT, () => {
    if (!extensionAlive()) shutdown('replaced by a newer copy');
  });
  if (globalThis.__uhdrReinjected) window.dispatchEvent(new Event(TAKEOVER_EVENT));
  restoreLeftovers(document); // the older copies that heard the announcement have cleaned up; what remains has no owner
  globalThis.__uhdrStatus = buildStatus;
  window.addEventListener('pagehide', withdrawBadge);
  window.addEventListener('pageshow', reportBadge);
  void boot();
}
