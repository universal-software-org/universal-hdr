// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import type { DisplayRef, Profile, ProfileKey, Settings } from './types';

export const SETTINGS_KEY = 'uhdr';

export const DEFAULTS: Readonly<Settings> = Object.freeze({
  enabled: true,
  hdr: true,
  vsr: true,
  paperWhite: 203,
  peakNits: 1000,
  hdrStrength: 0.75,
  saturation: 1.12,
  blackFloor: 0.006,
  shadowGamma: 1.08,
  sharpness: 0.6,
  adaptive: 0.6,
  cleanup: 0.4,
  encoding: 'auto',
  upscaler: 'easu',
  disabledSites: [],
  profiles: {},
});

export const PROFILE_KEYS: readonly ProfileKey[] = [
  'paperWhite', 'peakNits', 'hdrStrength', 'saturation', 'blackFloor',
  'shadowGamma', 'sharpness', 'adaptive', 'cleanup', 'hdr', 'vsr', 'encoding', 'upscaler',
];

const NI = (): never => { throw new Error('not implemented'); };

export function mergeSettings(_raw: unknown): Settings { return NI(); }

export function resolveSettings(
  _raw: unknown,
  _displayId: string | number | null | undefined,
): { settings: Settings; profileActive: boolean } { return NI(); }

export function currentProfile(_s: Settings, _display: DisplayRef | null): Profile | null { return NI(); }
export function isProfileActive(_s: Settings, _display: DisplayRef | null): boolean { return NI(); }
export function getValue<K extends keyof Settings>(_s: Settings, _display: DisplayRef | null, _key: K): Settings[K] { return NI(); }
export function setValue(_s: Settings, _display: DisplayRef | null, _key: ProfileKey | 'enabled', _v: unknown): void { NI(); }
export function setProfileEnabled(_s: Settings, _display: DisplayRef | null, _on: boolean): void { NI(); }
export function resetToDefaults(_s: Settings, _display: DisplayRef | null): Settings { return NI(); }
export function setSiteDisabled(_s: Settings, _host: string, _off: boolean): void { NI(); }
