// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import type { PowerSource } from './power';
import type { DisplayRef, Preset, Profile, Settings } from './types';

export const SETTINGS_KEY = 'uhdr';

export const POWER_SOURCES: readonly PowerSource[] = ['auto', 'plugged', 'battery'];
export const PRESETS: readonly Preset[] = ['auto', 'low', 'lite', 'medium', 'high', 'max'];

/** The settings that are numbers (each one is a popup slider). */
export type NumericKey = {
  [K in keyof Settings]: Settings[K] extends number ? K : never;
}[keyof Settings];

type Range = { min: number; max: number; step: number };

/** How a setting is defined: its default, whether a monitor profile can override it, and what values it accepts. */
type SettingDef<T> = {
  default: T;
  /** A profile may carry its own value. */
  profile?: true;
  /** Numbers: the popup slider's range and step; stored values outside the range are clamped to it. */
  range?: Range;
  /** Choice settings: the values accepted. */
  choices?: readonly T[];
};

type Scalar = Exclude<keyof Settings, 'disabledSites' | 'profiles'>;

/**
 * Every setting once: DEFAULTS, PROFILE_KEYS, RANGES and the validation of stored values derive from this table. The shader inputs
 * (content/uniforms.ts) clamp a second time to wider limits, which only keep the shader's maths safe (a divisor, a pow() base): these
 * ranges are what the user can choose.
 */
const SETTING_DEFS = {
  enabled: { default: true },
  paperWhite: { default: 203, profile: true, range: { min: 80, max: 400, step: 1 } },
  peakNits: { default: 1000, profile: true, range: { min: 400, max: 4000, step: 50 } },
  peakAuto: { default: false, profile: true },
  hdrStrength: { default: 1.0, profile: true, range: { min: 0, max: 1, step: 0.01 } },
  saturation: { default: 1.0, profile: true, range: { min: 0.8, max: 1.5, step: 0.05 } },
  blackFloor: { default: 0, profile: true, range: { min: 0, max: 0.05, step: 0.004 } },
  shadowGamma: { default: 1, profile: true, range: { min: 0.9, max: 1.3, step: 0.01 } },
  sharpness: { default: 0.6, profile: true, range: { min: 0, max: 1, step: 0.01 } },
  adaptive: { default: 1.0, profile: true, range: { min: 0, max: 1, step: 0.05 } },
  hdr: { default: true, profile: true },
  vsr: { default: true, profile: true },
  preset: { default: 'auto', profile: true, choices: PRESETS },
  powerSource: { default: 'auto', choices: POWER_SOURCES },
  batteryVsr: { default: false },
  batteryHdr: { default: true },
} satisfies { [K in Scalar]: SettingDef<Settings[K]> };

/** The settings a monitor profile can override. */
export type ProfileKey = { [K in Scalar]: (typeof SETTING_DEFS)[K] extends { profile: true } ? K : never }[Scalar];

const SCALARS = Object.keys(SETTING_DEFS) as Scalar[];
const defOf = (key: keyof Settings): SettingDef<unknown> | undefined =>
  (SETTING_DEFS as Record<string, SettingDef<unknown>>)[key];

export const DEFAULTS: Readonly<Settings> = Object.freeze({
  ...(Object.fromEntries(SCALARS.map((k) => [k, SETTING_DEFS[k].default])) as Pick<Settings, Scalar>),
  disabledSites: [],
  profiles: {},
});

export const PROFILE_KEYS = SCALARS.filter((k): k is ProfileKey => 'profile' in SETTING_DEFS[k]);

/** The popup sliders' ranges. */
export const RANGES = Object.fromEntries(
  SCALARS.flatMap((k) => {
    const def: SettingDef<unknown> = SETTING_DEFS[k];
    return def.range ? [[k, def.range]] : [];
  }),
) as Readonly<Record<NumericKey, Range>>;

/**
 * `v` if it is a valid value of setting `key`, else undefined. Numbers must be finite and are clamped to RANGES, booleans must be
 * booleans and the choice settings one of their choices. Storage is only written by this extension, but by every version of it, so an
 * old or hand-edited value must not reach the shader.
 */
function validValue(key: keyof Settings, v: unknown): unknown {
  const def = defOf(key);
  if (!def) return v;
  if (def.range) {
    return typeof v === 'number' && Number.isFinite(v)
      ? Math.min(def.range.max, Math.max(def.range.min, v))
      : undefined;
  }
  if (def.choices) return def.choices.includes(v) ? v : undefined;
  if (typeof def.default === 'boolean') return typeof v === 'boolean' ? v : undefined;
  return v;
}

/** A profile's values with the invalid ones left out (the global setting then applies). */
export function validProfileValues(values: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const k of PROFILE_KEYS) {
    const v = validValue(k, values[k]);
    if (v !== undefined) out[k] = v;
  }
  return out;
}

type Id = string | number | null | undefined;

/** Merges stored settings over DEFAULTS, replacing invalid values with the default (see validValue). Never aliases DEFAULTS' containers. */
export function mergeSettings(raw: unknown): Settings {
  const stored = (raw && typeof raw === 'object' ? raw : {}) as Partial<Record<keyof Settings, unknown>>;
  const s: Settings = { ...DEFAULTS, disabledSites: [], profiles: {} }; // only known keys: anything else stored is dropped
  const fields = s as unknown as Record<string, unknown>;
  for (const k of Object.keys(DEFAULTS) as (keyof Settings)[]) {
    if (k === 'disabledSites' || k === 'profiles') continue;
    const v = validValue(k, stored[k]);
    if (v !== undefined) fields[k] = v;
  }
  // Older versions had a separate Run on battery switch (batteryEnabled); off, it reads as both battery switches off, which does the same.
  if ((stored as { batteryEnabled?: unknown }).batteryEnabled === false) {
    s.batteryHdr = false;
    s.batteryVsr = false;
  }
  if (Array.isArray(stored.disabledSites)) s.disabledSites = stored.disabledSites.filter((h) => typeof h === 'string');
  s.profiles = validProfiles(stored.profiles);
  return s;
}

/**
 * The profiles of `raw`, by display id, without the entries that are not objects. Their values and switch are checked where they are read
 * (resolveSettings, getValue); a name that is not a string (shown in the popup) becomes ''.
 */
function validProfiles(raw: unknown): Settings['profiles'] {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
  const out: Record<string, unknown> = {};
  for (const [id, p] of Object.entries(raw as Record<string, unknown>)) {
    if (!p || typeof p !== 'object') continue;
    out[id] = typeof (p as { name?: unknown }).name === 'string' ? p : { ...p, name: '' };
  }
  return out as Settings['profiles'];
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
  Object.assign(out, validProfileValues(values));
  return { settings: out, profileActive: true };
}

// popup-side profile editing (operates on the stored settings object)

/** UI label for a monitor: its name (or 'Display <id>') plus 'primary' when known. */
export function displayLabel(d: DisplayRef): string {
  const name = d.name || `Display ${d.id}`;
  return d.detail ? `${name} (${d.detail})` : name;
}

export function listProfiles(s: Settings): [string, Profile][] {
  return Object.entries(s.profiles)
    .filter((e): e is [string, Profile] => !!e[1] && typeof e[1] === 'object')
    .sort((a, b) => a[0].localeCompare(b[0], undefined, { numeric: true }));
}

// Convention for the helpers below: the `void` ones (deleteProfile, setValue, setProfileEnabled, setSiteDisabled) edit the draft they are
// given, which the popup's `update()` clones for them first; `resetToDefaults` returns the Settings to use because it may replace the whole
// object. `mergeSettings`/`resolveSettings` never touch their input.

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

/** Effective value as the content script would resolve it (a profile only overrides PROFILE_KEYS; the rest are global). */
export function getValue<K extends keyof Settings>(s: Settings, display: DisplayRef | null, key: K): Settings[K] {
  if ((PROFILE_KEYS as readonly string[]).includes(key) && isProfileActive(s, display)) {
    const raw = (currentProfile(s, display)?.values as Record<string, unknown> | undefined)?.[key];
    const v = validValue(key, raw); // as the content script reads it (validProfileValues)
    if (v !== undefined) return v as Settings[K]; // profile values are keyed by the same names
  }
  return s[key];
}

/** Writes to the active monitor profile's values, otherwise to the global settings. 'enabled' is always global. */
export function setValue(s: Settings, display: DisplayRef | null, key: ProfileKey | 'enabled', v: unknown): void {
  if (key === 'enabled') s.enabled = v as boolean;
  else {
    const target = isProfileActive(s, display) ? (currentProfile(s, display) as Profile).values : s;
    (target as unknown as Record<string, unknown>)[key] = v;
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
