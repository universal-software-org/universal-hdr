// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { badgeFor, sameBadge, type Badge } from '../shared/badge';
import { REMEMBERED_DISPLAYS_KEY, parseRememberedDisplays } from '../shared/companion';
import type { CompanionDisplay, CompanionState } from '../shared/companion';
import type { RuntimeMessage, StatusFrame } from '../shared/types';
import { gpuStatus } from './gpu';
import { applyAllSettings, destroyAll, onMutations, scan, watchShadowRoots } from './scanner';
import {
  SCAN_INTERVAL_MS,
  SETTINGS_KEY,
  applyCompanionState,
  forgetRememberedDisplays,
  setDisplay,
  setStoredSettings,
  state,
  watchPower,
} from './state';
import { buildStatus } from './status';

declare global {
  // Read by the popup through chrome.scripting.executeScript.
  // eslint-disable-next-line no-var
  var __uhdrStatus: (() => StatusFrame) | undefined;
}

// --- Lifecycle ------------------------------------------------------------------------------------------------------------------
// After the extension is updated or reloaded, the copy already running in a page is orphaned (its chrome.* calls throw) and Chrome does not inject
// the new one into open pages; the background worker does that (onInstalled). A newer copy takes over by writing its id on <html> and firing an event
// (the DOM is shared between copies even if their JS worlds are not); every older copy then removes its overlays and stops. A copy also stops by itself
// once it notices that its extension is gone, so a page never keeps a dead overlay.
const OWNER_ATTR = 'data-uhdr-owner';
const TAKEOVER_EVENT = 'uhdr-takeover';
const instanceId = Math.random().toString(36).slice(2);
let stopped = false;
let scanTimer: ReturnType<typeof setInterval> | undefined;
let observer: MutationObserver | undefined;

function shutdown(reason: string): void {
  if (stopped) return;
  stopped = true;
  clearInterval(scanTimer);
  observer?.disconnect();
  try {
    destroyAll(reason); // restores the videos and removes the canvases; must not stop the rest if one overlay throws
  } catch {
    /* orphaned context */
  }
  if (globalThis.__uhdrStatus === buildStatus) globalThis.__uhdrStatus = undefined;
}

let lastBadge: Badge | null | undefined; // undefined = nothing sent yet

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
  try {
    chrome.runtime.sendMessage({ type: 'uhdr-badge', badge } satisfies RuntimeMessage, () => {
      void chrome.runtime.lastError;
    });
  } catch {
    /* extension context invalidated */
  }
}

function extensionAlive(): boolean {
  try {
    return !!chrome.runtime.id;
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

function idOf(d: { id?: string | number | null } | null | undefined): string | null {
  return d && d.id !== undefined && d.id !== null ? String(d.id) : null;
}

async function boot(): Promise<void> {
  state.rememberedDisplays = await loadRememberedDisplays();
  setStoredSettings(await loadSettings());
  watchPower(() => {
    if (stopped) return;
    applyAllSettings(); // the battery settings can turn the extension off (tear down) or back on (scan again)
    reportBadge();
  });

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
      setStoredSettings(change.newValue);
      applyAllSettings();
      reportBadge();
      // The overlays pick up the new settings on their next frame, so look again shortly (instead of waiting for the next scan).
      for (const ms of [150, 600]) setTimeout(reportBadge, ms);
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
      if (msg.type !== 'uhdr-display') return;
      if (idOf(msg.display) === state.displayId) return;
      setDisplay(msg.display);
      applyAllSettings();
    });
  } catch {
    /* extension context invalidated */
  }
  try {
    chrome.runtime.sendMessage(
      { type: 'uhdr-get-display' } satisfies RuntimeMessage,
      (res: { display?: { id?: string | number | null; name?: string } | null } | undefined) => {
        void chrome.runtime.lastError; // no background / no receiver
        if (stopped || !res || !res.display) return;
        if (idOf(res.display) === state.displayId) return;
        setDisplay(res.display);
        applyAllSettings();
      },
    );
  } catch {
    /* extension context invalidated */
  }

  try {
    chrome.runtime.sendMessage(
      { type: 'uhdr-get-companion' } satisfies RuntimeMessage,
      (res: Extract<RuntimeMessage, { type: 'uhdr-companion' }> | undefined) => {
        void chrome.runtime.lastError;
        if (!stopped && res && res.type === 'uhdr-companion') applyCompanion(res.state);
      },
    );
  } catch {
    /* extension context invalidated */
  }

  if (!navigator.gpu) {
    gpuStatus.error = window.isSecureContext ? 'WebGPU not available' : 'WebGPU requires a secure context (HTTPS)';
    return;
  }

  const mutations = new MutationObserver(onMutations);
  observer = mutations;
  mutations.observe(document.documentElement, { childList: true, subtree: true });
  watchShadowRoots((root) => mutations.observe(root, { childList: true, subtree: true }));
  scanTimer = setInterval(() => {
    if (!extensionAlive()) shutdown('extension updated or removed');
    else {
      scan();
      reportBadge();
    }
  }, SCAN_INTERVAL_MS);
  scan();
}

/** Takes over from any older copy in this page, then starts. Called from src/entrypoints/content.ts. */
export function startContent(): void {
  document.documentElement.setAttribute(OWNER_ATTR, instanceId);
  window.addEventListener(TAKEOVER_EVENT, () => {
    if (document.documentElement.getAttribute(OWNER_ATTR) !== instanceId) shutdown('replaced by a newer copy');
  });
  window.dispatchEvent(new Event(TAKEOVER_EVENT));
  globalThis.__uhdrStatus = buildStatus;
  void boot();
}
