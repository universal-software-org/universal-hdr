// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import type { RuntimeMessage, StatusFrame } from '../shared/types';
import { gpuStatus } from './gpu';
import { applyAllSettings, onMutations, scan } from './scanner';
import {
  SCAN_INTERVAL_MS, SETTINGS_KEY, setDisplay, setStoredSettings, state,
} from './state';
import { buildStatus } from './status';

declare global {
  interface Window {
    __uhdrLoaded?: boolean;
  }
  // Read by the popup through chrome.scripting.executeScript.
  // eslint-disable-next-line no-var
  var __uhdrStatus: (() => StatusFrame) | undefined;
}

function loadSettings(): Promise<unknown> {
  return new Promise((resolve) => {
    try {
      chrome.storage.local.get(SETTINGS_KEY, (res) => {
        resolve(res && res[SETTINGS_KEY]);
      });
    } catch (_) {
      resolve(null);
    }
  });
}

function idOf(d: { id?: string | number | null } | null | undefined): string | null {
  return d && d.id !== undefined && d.id !== null ? String(d.id) : null;
}

async function boot(): Promise<void> {
  setStoredSettings(await loadSettings());

  try {
    chrome.storage.onChanged.addListener((changes, area) => {
      const change = changes[SETTINGS_KEY];
      if (area !== 'local' || !change) return;
      setStoredSettings(change.newValue);
      applyAllSettings();
    });
  } catch (_) { /* extension context invalidated */ }

  // Per-monitor profiles: the background worker tells us which display we are on.
  // Everything falls back to the global profile if it is missing or unreachable.
  try {
    chrome.runtime.onMessage.addListener((msg: RuntimeMessage | null | undefined) => {
      if (!msg || msg.type !== 'uhdr-display') return;
      if (idOf(msg.display) === state.displayId) return;
      setDisplay(msg.display);
      applyAllSettings();
    });
  } catch (_) { /* extension context invalidated */ }
  try {
    chrome.runtime.sendMessage({ type: 'uhdr-get-display' } satisfies RuntimeMessage, (res: { display?: { id?: string | number | null; name?: string } | null } | undefined) => {
      void chrome.runtime.lastError; // no background / no receiver
      if (!res || !res.display) return;
      if (idOf(res.display) === state.displayId) return;
      setDisplay(res.display);
      applyAllSettings();
    });
  } catch (_) { /* extension context invalidated */ }

  if (!navigator.gpu) {
    gpuStatus.error = window.isSecureContext ? 'WebGPU not available' : 'WebGPU requires a secure context (HTTPS)';
    return;
  }

  new MutationObserver(onMutations).observe(document.documentElement, { childList: true, subtree: true });
  setInterval(scan, SCAN_INTERVAL_MS);
  scan();
}

if (!window.__uhdrLoaded) {
  window.__uhdrLoaded = true;
  globalThis.__uhdrStatus = buildStatus;
  void boot();
}
