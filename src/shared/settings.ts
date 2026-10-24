// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import type { PowerSource } from './power';
import type { DisplayRef, Profile, ProfileKey, Settings } from './types';

export const SETTINGS_KEY = 'uhdr';

export const DEFAULTS: Readonly<Settings> = Object.freeze({
  enabled: true,
  hdr: true,
  vsr: true,
  paperWhite: 203,
  peakNits: 1000,
  peakAuto: false,
  hdrStrength: 1.0,
  saturation: 1.0,
  blackFloor: 0,
  shadowGamma: 1,
  sharpness: 0.6,
  adaptive: 1.0,
  cleanup: 0.4,
  encoding: 'auto',
  preset: 'auto',
  powerSource: 'auto',
  batteryPreset: 'auto',
  batteryVsr: false,
  batteryHdr: true,
  batteryEnabled: true,
  disabledSites: [],
  profiles: {},
});

export const PROFILE_KEYS: readonly ProfileKey[] = [
  'paperWhite',
  'peakNits',
  'peakAuto',
  'hdrStrength',
  'saturation',
  'blackFloor',
  'shadowGamma',
  'sharpness',
  'adaptive',
  'cleanup',
  'hdr',
  'vsr',
  'encoding',
  'preset',
];

export const POWER_SOURCES: readonly PowerSource[] = ['auto', 'plugged', 'battery'];

type Id = string | number | null | undefined;

/** Merges stored settings over DEFAULTS and repairs the container fields. Never aliases DEFAULTS' containers. */
export function mergeSettings(raw: unknown): Settings {
  const stored = raw && typeof raw === 'object' ? (raw as Partial<Settings>) : {};
  const s: Settings = { ...DEFAULTS, ...stored };
  if (!POWER_SOURCES.includes(s.powerSource)) s.powerSource = 'auto';
  if (!Array.isArray(s.disabledSites)) s.disabledSites = [];
  else if (s.disabledSites === DEFAULTS.disabledSites) s.disabledSites = [];
  if (!s.profiles || typeof s.profiles !== 'object' || Array.isArray(s.profiles)) s.profiles = {};
  else if (s.profiles === DEFAULTS.profiles) s.profiles = {};
  return s;
}

function activeValues(p: unknown): Record<string, unknown> | null {
  if (!p || typeof p !== 'object') return null;
  const prof = p as Partial<Profile>;
  if (prof.enabled && prof.values && typeof prof.values === 'object') return prof.values;
  return null;
}

/** Effective settings = stored settings overlaid with the enabled per-monitor profile for displayId. */
export function resolveSettings(raw: unknown, displayId: Id): { settings: Settings; profileActive: boolean } {
  const base = mergeSettings(raw);
  const out: Settings = { ...base };
  const p = displayId !== null && displayId !== undefined ? base.profiles[String(displayId)] : null;
  const values = activeValues(p);
  if (!values) return { settings: out, profileActive: false };
  for (const k of PROFILE_KEYS) {
    if (values[k] !== undefined) (out as unknown as Record<string, unknown>)[k] = values[k]; // keyed write across heterogeneous fields
  }
  return { settings: out, profileActive: true };
}

// --- popup-side profile editing (operates on the stored settings object) -----------------

/** UI label for a monitor: its name (or 'Display <id>') plus 'primary' when known. */
export function displayLabel(d: DisplayRef): string {
  const name = d.name || `Display ${d.id}`;
  return d.detail ? `${name} (${d.detail})` : name;
}

/** Saved profiles as [id, profile] pairs, ordered by id. */
export function listProfiles(s: Settings): [string, Profile][] {
  return Object.entries(s.profiles)
    .filter((e): e is [string, Profile] => !!e[1] && typeof e[1] === 'object')
    .sort((a, b) => a[0].localeCompare(b[0], undefined, { numeric: true }));
}

/** Removes a saved profile entirely (its values are gone, unlike turning it off). */
export function deleteProfile(s: Settings, id: string): void {
  delete s.profiles[id];
}

export function currentProfile(s: Settings, display: DisplayRef | null): Profile | null {
  if (!display) return null;
  const p = s.profiles[String(display.id)];
  return p && typeof p === 'object' ? p : null;
}

export function isProfileActive(s: Settings, display: DisplayRef | null): boolean {
  return activeValues(currentProfile(s, display)) !== null;
}

/** Effective value as the content script would resolve it ('enabled' is always global). */
export function getValue<K extends keyof Settings>(s: Settings, display: DisplayRef | null, key: K): Settings[K] {
  if (key !== 'enabled' && isProfileActive(s, display)) {
    const v = (currentProfile(s, display)?.values as Record<string, unknown> | undefined)?.[key];
    if (v !== undefined) return v as Settings[K]; // profile values are keyed by the same names
  }
  return s[key];
}

/** Writes to the active monitor profile's values, otherwise to the global settings. 'enabled' is always global. */
export function setValue(s: Settings, display: DisplayRef | null, key: ProfileKey | 'enabled', v: unknown): void {
  if (key === 'enabled') s.enabled = v as boolean;
  else {
    const target = isProfileActive(s, display) ? (currentProfile(s, display) as Profile).values : s;
    (target as unknown as Record<string, unknown>)[key] = v; // keyed write across heterogeneous fields
  }
}

export function setProfileEnabled(s: Settings, display: DisplayRef | null, on: boolean): void {
  if (!display) return;
  const key = String(display.id);
  if (on) {
    const prev = currentProfile(s, display);
    if (prev && prev.values && typeof prev.values === 'object') {
      // Re-enable the values retained when the profile was last turned off.
      prev.enabled = true;
      prev.name = display.name || prev.name || '';
    } else {
      // Snapshot of what the user currently sees becomes the profile.
      const values: Record<string, unknown> = {};
      for (const k of PROFILE_KEYS) values[k] = getValue(s, display, k);
      s.profiles[key] = { name: display.name || '', enabled: true, values };
    }
  } else {
    const cur = currentProfile(s, display);
    if (cur) cur.enabled = false; // values retained for later
  }
}

/** Resets the active profile's values (profile active) or the global settings (keeping sites and profiles). */
export function resetToDefaults(s: Settings, display: DisplayRef | null): Settings {
  if (isProfileActive(s, display)) {
    const values: Record<string, unknown> = {};
    for (const k of PROFILE_KEYS) values[k] = DEFAULTS[k];
    (currentProfile(s, display) as Profile).values = values;
    return s;
  }
  return { ...DEFAULTS, disabledSites: s.disabledSites, profiles: s.profiles };
}

export function setSiteDisabled(s: Settings, host: string, off: boolean): void {
  if (!host) return;
  const set = new Set(s.disabledSites);
  if (off) set.add(host);
  else set.delete(host);
  s.disabledSites = Array.from(set);
}
