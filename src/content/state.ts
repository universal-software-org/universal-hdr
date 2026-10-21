// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { SETTINGS_KEY, mergeSettings, resolveSettings } from '../shared/settings';
import { autoPeak, matchCompanionDisplay } from '../shared/companion';
import type { CompanionDisplay, CompanionState } from '../shared/companion';
import type { PagePower, PowerSource, Settings } from '../shared/types';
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
  displayPrimary: null as boolean | null,
  /** The companion app's last report, or null while it is not connected. */
  companion: null as CompanionState | null,
  /** Monitors from the companion's last report in an earlier session; Auto uses them until a live report arrives. */
  lastDisplays: [] as CompanionDisplay[],
  profileActive: false,
  /** Whether the machine runs on battery: the popup's override, else the companion app, else navigator.getBattery; 'unknown' when none answers. */
  power: 'unknown' as PowerState,
  /** The Battery API's answer ('unknown' where the API is missing, as in Brave and Firefox). */
  powerWeb: 'unknown' as PowerState,
  /** The companion app's answer ('unknown' while it is not connected). */
  powerApp: 'unknown' as PowerState,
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
  state.power = effectivePower(state.settings.powerSource, state.powerApp, state.powerWeb);
  if (state.settings.peakAuto) {
    const hint = state.displayId !== null ? { name: state.displayName, isPrimary: state.displayPrimary } : null;
    const auto = autoPeak(matchCompanionDisplay(state.companion?.displays ?? state.lastDisplays, hint));
    if (auto) state.settings = { ...state.settings, ...auto };
  }
}

/** The manual choice wins, then the companion app, then the Battery API. */
export function effectivePower(source: PowerSource, app: PowerState, web: PowerState): PowerState {
  if (source !== 'auto') return source;
  return app !== 'unknown' ? app : web;
}

export function setDisplay(d: { id?: string | number | null; name?: unknown; isPrimary?: unknown } | null | undefined): void {
  if (d && d.id !== undefined && d.id !== null) {
    state.displayId = String(d.id);
    state.displayName = typeof d.name === 'string' ? d.name : '';
    state.displayPrimary = typeof d.isPrimary === 'boolean' ? d.isPrimary : null;
  } else {
    state.displayId = null;
    state.displayName = '';
    state.displayPrimary = null;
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


/** The power state this page uses and where it comes from, for the popup's Status panel. */
export function describePower(): PagePower {
  const s = state.settings.powerSource;
  const source: PagePower['source'] =
    s !== 'auto' ? 'your setting' : state.powerApp !== 'unknown' ? 'companion app' : state.powerWeb !== 'unknown' ? 'browser' : 'none';
  return { state: state.power, source };
}

/** The companion app reported (or went away: null). Its monitors also become the remembered ones, so a later loss falls back to the latest report. */
export function applyCompanionState(s: CompanionState | null): void {
  state.companion = s;
  if (s) state.lastDisplays = s.displays;
  state.powerApp = s ? (s.ac ? 'plugged' : 'battery') : 'unknown';
  recomputeSettings(); // power and the monitor's peak / SDR white may have changed; callers re-render once afterwards
}

/** Disconnect: stop using remembered monitors. */
export function forgetLastDisplays(): void {
  state.lastDisplays = [];
  recomputeSettings();
}

/** Records what one detector reported and re-renders the overlays when the effective power state changed, so Auto can switch model. */
export function setPowerSource(from: 'web' | 'app', value: PowerState): void {
  if (from === 'web') state.powerWeb = value;
  else state.powerApp = value;
  const next = effectivePower(state.settings.powerSource, state.powerApp, state.powerWeb);
  if (next === state.power) return;
  state.power = next;
  for (const ov of Array.from(overlays)) ov.applySettings();
}

/** Starts following the battery state; every overlay re-renders on a change so Auto can switch model. No-op where the API is missing. */
export function watchPower(): void {
  const nav = navigator as Navigator & {
    getBattery?: () => Promise<{ charging: boolean; addEventListener(type: 'chargingchange', cb: () => void): void }>;
  };
  if (typeof nav.getBattery !== 'function') return;
  nav.getBattery().then((b) => {
    const update = () => setPowerSource('web', b.charging ? 'plugged' : 'battery');
    b.addEventListener('chargingchange', update);
    update();
  }, () => { /* stays 'unknown' */ });
}
