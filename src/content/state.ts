// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { SETTINGS_KEY, mergeSettings, resolveSettings } from '../shared/settings';
import type { Settings } from '../shared/types';
import type { Overlay } from './overlay';

export { SETTINGS_KEY };

export const MIN_W = 256;
export const MIN_H = 144;
export const MAX_DIM = 7680;
export const SCAN_INTERVAL_MS = 2000;
export const PLACE_CHECK_MS = 500;
export const CONTROLS_STRIP_PX = 48;
export const MAX_GPU_ERROR_LOGS = 10;

/** Per-frame mutable state of the content script. */
export const state = {
  settings: mergeSettings(null) as Settings, // effective (global + monitor profile)
  rawStore: mergeSettings(null) as Settings, // as stored
  displayId: null as string | null,
  displayName: '',
  profileActive: false,
};

export const overlays = new Set<Overlay>();
export const overlayByVideo = new WeakMap<HTMLVideoElement, Overlay>();
export const failedVideos = new WeakMap<HTMLVideoElement, string>(); // video -> reason (permanent until 'emptied')
export const watching = new WeakSet<HTMLVideoElement>();
export const failureLog: { key: string; src: string; reason: string }[] = [];
export const hdrQuery: MediaQueryList | null = typeof matchMedia === 'function' ? matchMedia('(dynamic-range: high)') : null;

export function logFailure(video: HTMLVideoElement | null, reason: string): void {
  const src = (video && (video.currentSrc || video.src)) || '(no src)';
  const key = src + '|' + reason;
  if (failureLog.some((f) => f.key === key)) return;
  failureLog.push({ key, src: src.slice(0, 160), reason });
  if (failureLog.length > 20) failureLog.shift();
}

export function setStoredSettings(raw: unknown): void {
  state.rawStore = mergeSettings(raw);
  recomputeSettings();
}

export function recomputeSettings(): void {
  const r = resolveSettings(state.rawStore, state.displayId);
  state.settings = r.settings;
  state.profileActive = r.profileActive;
}

export function setDisplay(d: { id?: string | number | null; name?: unknown } | null | undefined): void {
  if (d && d.id !== undefined && d.id !== null) {
    state.displayId = String(d.id);
    state.displayName = typeof d.name === 'string' ? d.name : '';
  } else {
    state.displayId = null;
    state.displayName = '';
  }
  recomputeSettings();
}

function topHostname(): string {
  try {
    const ao = location.ancestorOrigins;
    if (ao && ao.length) {
      const last = ao[ao.length - 1];
      if (last !== undefined) return new URL(last).hostname;
    }
  } catch (_) { /* ignore */ }
  return location.hostname;
}

export function siteDisabled(): boolean {
  const list = state.settings.disabledSites;
  if (!list.length) return false;
  return list.includes(location.hostname) || list.includes(topHostname());
}

export function isActive(): boolean {
  return !!state.settings.enabled && !siteDisabled();
}

