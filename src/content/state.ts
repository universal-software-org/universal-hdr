// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { SETTINGS_KEY, mergeSettings, resolveSettings } from '../shared/settings';
import { matchCompanionDisplay } from '../shared/companion';
import { autoPeak } from '../shared/presets';
import { applyPower, followBattery, powerOfAc, resolvePower } from '../shared/power';
import type { CompanionDisplay, CompanionState } from '../shared/companion';
import type { PagePower, PowerState } from '../shared/power';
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
  settings: mergeSettings(null), // effective (global + monitor profile, then the battery settings when on battery)
  rawStore: mergeSettings(null), // as stored
  displayId: null as string | null,
  displayName: '',
  displayPrimary: null as boolean | null,
  /** The companion app's last report, or null while it is not connected. */
  companion: null as CompanionState | null,
  /** Displays from the companion's last report, possibly from an earlier session; Auto uses them until a live report arrives. */
  rememberedDisplays: [] as CompanionDisplay[],
  profileActive: false,
  /** Whether the machine runs on battery: the popup's override, else the companion app, else navigator.getBattery; 'unknown' when none answers. */
  power: 'unknown' as PowerState,
  /** The Battery API's answer ('unknown' where the API is missing, as in Brave and Firefox). */
  powerFromBattery: 'unknown' as PowerState,
  /** The companion app's answer ('unknown' while it is not connected). */
  powerFromApp: 'unknown' as PowerState,
  /** Host name of the tab's page as the background worker sees it ('' until it answers), for frames that cannot read their ancestors. */
  topHost: '',
};

export const overlays = new Set<Overlay>();
export const overlayByVideo = new WeakMap<HTMLVideoElement, Overlay>();
export const failedVideos = new WeakMap<HTMLVideoElement, string>(); // video -> reason (permanent until 'emptied')
export const failureLog: { key: string; src: string; reason: string }[] = [];
export const hdrQuery: MediaQueryList | null =
  typeof matchMedia === 'function' ? matchMedia('(dynamic-range: high)') : null;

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
  state.power = currentPower().state;
  state.settings = applyPower(state.settings, state.power);
  if (state.settings.peakAuto) {
    const hint = state.displayId !== null ? { name: state.displayName, isPrimary: state.displayPrimary } : null;
    const auto = autoPeak(matchCompanionDisplay(state.companion?.displays ?? state.rememberedDisplays, hint));
    if (auto) state.settings = { ...state.settings, ...auto };
  }
}

/** Records the monitor the tab is on; returns whether it changed (its id, or the name and primary flag Auto peak matches it by). */
export function setDisplay(
  d: { id?: string | number | null; name?: unknown; isPrimary?: unknown } | null | undefined,
): boolean {
  const before = [state.displayId, state.displayName, state.displayPrimary].join('|');
  if (d && d.id !== undefined && d.id !== null) {
    state.displayId = String(d.id);
    state.displayName = typeof d.name === 'string' ? d.name : '';
    state.displayPrimary = typeof d.isPrimary === 'boolean' ? d.isPrimary : null;
  } else {
    state.displayId = null;
    state.displayName = '';
    state.displayPrimary = null;
  }
  if ([state.displayId, state.displayName, state.displayPrimary].join('|') === before) return false;
  recomputeSettings();
  return true;
}

/** The host of the top page: from the frame's ancestors where the browser lists them (not Firefox), else as the background reported it. */
function topHostname(): string {
  try {
    const ao = location.ancestorOrigins;
    if (ao && ao.length) {
      const last = ao[ao.length - 1];
      if (last !== undefined) return new URL(last).hostname;
    }
  } catch {
    /* ignore */
  }
  return window === window.top ? location.hostname : state.topHost;
}

/** Whether this frame can tell the top page's host by itself: the top frame, or a frame whose browser lists its ancestors (not Firefox). */
export function knowsTopHost(): boolean {
  try {
    return window === window.top || !!location.ancestorOrigins?.length;
  } catch {
    return false;
  }
}

/** Records the top page's host from the background; returns whether it changed. */
export function setTopHost(host: string): boolean {
  if (host === state.topHost) return false;
  state.topHost = host;
  return true;
}

/** "Disable on this site" covers the page and every frame in it (an embedded player too). */
export function siteDisabled(): boolean {
  const list = state.settings.disabledSites;
  if (!list.length) return false;
  return list.includes(location.hostname) || list.includes(topHostname());
}

export function isActive(): boolean {
  return !!state.settings.enabled && !siteDisabled();
}

/** Whether the extension was on for this page at the last [`noteActivity`]. */
let wasActive = false;

/** Records whether the extension is on now; true when that turns it on (it was off, or never looked at). */
export function noteActivity(): boolean {
  const active = isActive();
  const activated = active && !wasActive;
  wasActive = active;
  return activated;
}

/** Back to a fresh content script's view: the extension was not on (tests). */
export function forgetActivity(): void {
  wasActive = false;
}

/** The power state this page uses and which detector decided it. */
export function currentPower(): PagePower {
  return resolvePower(state.settings.powerSource, state.powerFromApp, state.powerFromBattery);
}

/** The companion app reported (or went away: null). Its monitors also become the remembered ones, so a later loss falls back to the latest report. */
export function applyCompanionState(s: CompanionState | null): void {
  state.companion = s;
  if (s) state.rememberedDisplays = s.displays;
  state.powerFromApp = powerOfAc(s?.ac ?? null);
  recomputeSettings(); // power and the monitor's peak / SDR white may have changed; callers re-render once afterwards
}

/** Disconnect: stop using the remembered displays. */
export function forgetRememberedDisplays(): void {
  state.rememberedDisplays = [];
  recomputeSettings();
}

/** The Battery API's answer. Returns whether the effective power state changed (the caller then re-applies the settings, so Auto and the battery settings follow). */
export function setBatteryPower(value: PowerState): boolean {
  const before = state.power;
  state.powerFromBattery = value;
  recomputeSettings();
  return state.power !== before;
}

/**
 * Starts following the Battery API; `onChange` runs after a plug or unplug changed the effective power state. Resolves once the battery was
 * read (or cannot be).
 */
export function watchPower(onChange: () => void): Promise<void> {
  return followBattery((value) => {
    if (setBatteryPower(value)) onChange();
  });
}
