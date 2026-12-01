// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Whether the machine is plugged in, and which detector says so. One rule for the page and the popup.
import type { Settings } from './types';

export type PowerState = 'plugged' | 'battery' | 'unknown';

/** Where the power state comes from: 'auto' detects it (companion app, then the Battery API); the others force it. */
export type PowerSource = 'auto' | 'plugged' | 'battery';

/** The power state in use and whichever detector decided it. */
export interface PagePower {
  state: PowerState;
  source: 'setting' | 'app' | 'battery-api' | 'none';
}

/** The manual choice wins, then the companion app, then the Battery API. */
export function resolvePower(source: PowerSource, fromApp: PowerState, fromBattery: PowerState): PagePower {
  if (source !== 'auto') return { state: source, source: 'setting' };
  if (fromApp !== 'unknown') return { state: fromApp, source: 'app' };
  if (fromBattery !== 'unknown') return { state: fromBattery, source: 'battery-api' };
  return { state: 'unknown', source: 'none' };
}

/** Battery settings apply on battery and when nothing detected the state (a laptop that cannot be told from a desktop counts as one on battery). */
export const onBattery = (state: PowerState): boolean => state !== 'plugged';

/**
 * The upscaler preset forced on battery. What runs on battery is decided here (this preset and the battery switches), in `autotable.ts`
 * `POWER_GATES` (the tiers Auto may pick) and described in `popup/status.ts` `batteryEffect`; change them together.
 */
export const BATTERY_PRESET = 'low' as const satisfies Settings['preset'];

/**
 * The settings in effect for a power state: on battery the battery switches can turn parts off, and the upscaler is plain EASU. With HDR and
 * the upscaler both off, nothing is left worth a GPU pass, so the extension is off (on battery, turning both battery switches off means
 * "do not run on battery").
 */
export function applyPower(s: Settings, state: PowerState): Settings {
  const out = onBattery(state)
    ? { ...s, preset: BATTERY_PRESET, vsr: s.vsr && s.batteryVsr, hdr: s.hdr && s.batteryHdr }
    : s;
  return out.enabled && !out.hdr && !out.vsr ? { ...out, enabled: false } : out;
}

/** The companion app's AC flag as a power state (null: no report). */
export const powerOfAc = (ac: boolean | null): PowerState => (ac === null ? 'unknown' : ac ? 'plugged' : 'battery');

/** Whether the browser has the Battery API (Brave and Firefox do not). */
export function hasBatteryApi(): boolean {
  return typeof (navigator as Navigator & { getBattery?: unknown }).getBattery === 'function';
}

/**
 * Follows the Battery API, calling `onChange` once the battery is read and on every plug/unplug. Does nothing where the API is missing.
 * Resolves once the first answer was handled, or right away when there will be none.
 */
export function followBattery(onChange: (state: PowerState) => void): Promise<void> {
  const nav = navigator as Navigator & {
    getBattery?: () => Promise<{ charging: boolean; addEventListener(type: 'chargingchange', cb: () => void): void }>;
  };
  if (typeof nav.getBattery !== 'function') return Promise.resolve();
  return nav.getBattery().then(
    (b) => {
      const update = () => onChange(b.charging ? 'plugged' : 'battery');
      b.addEventListener('chargingchange', update);
      update();
    },
    () => {
      /* stays unknown */
    },
  );
}
