// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { SETTINGS_KEY, mergeSettings, resolveSettings } from '../shared/settings';
import type { Settings } from '../shared/types';
import type { PowerState } from './aimath';
import type { Overlay } from './overlay';

export { SETTINGS_KEY };

export const MIN_W = 256;
export const MIN_H = 144;
export const MAX_DIM = 7680;
export const SCAN_INTERVAL_MS = 2000;
export const PLACE_CHECK_MS = 500;
/** A playing video whose frame callback has been silent this long gets it re-armed (see Overlay.watchdog). */
export const FRAME_STALL_MS = 1500;
export const CONTROLS_STRIP_PX = 48;
export const MAX_GPU_ERROR_LOGS = 10;

/** Per-frame mutable state of the content script. */
export const state = {
  settings: mergeSettings(null) as Settings, // effective (global + monitor profile)
  rawStore: mergeSettings(null) as Settings, // as stored
  displayId: null as string | null,
  displayName: '',
  profileActive: false,
  /** Whether the machine runs on battery (navigator.getBattery); 'unknown' when the API is missing or has not answered yet. */
  power: 'unknown' as PowerState,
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


/** Starts following the battery state; every overlay re-renders on a change so Auto can switch model. No-op where the API is missing. */
export function watchPower(): void {
  const nav = navigator as Navigator & {
    getBattery?: () => Promise<{ charging: boolean; addEventListener(type: 'chargingchange', cb: () => void): void }>;
  };
  if (typeof nav.getBattery !== 'function') return;
  nav.getBattery().then((b) => {
    const update = () => {
      const next: PowerState = b.charging ? 'plugged' : 'battery';
      if (next === state.power) return;
      state.power = next;
      for (const ov of Array.from(overlays)) ov.applySettings();
    };
    b.addEventListener('chargingchange', update);
    update();
  }, () => { /* stays 'unknown' */ });
}
