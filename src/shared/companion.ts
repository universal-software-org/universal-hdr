// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The optional companion app talks to the extension over native messaging. It reports whether the machine is plugged in (the Battery
// API is missing in Brave and Firefox) and, per display, the real peak luminance and SDR white level.
/** The wire protocol is described in docs/companion.md; universal-hdr-native `host::HOST_NAME` and `PROTOCOL_VERSION` must match these. */
export const COMPANION_HOST = 'com.universalhdr.companion';
export const COMPANION_VERSION = 1;
/** chrome.storage.local key holding the monitors from the companion's last report (the "remembered displays"), so Auto can start from them before it answers. */
export const REMEMBERED_DISPLAYS_KEY = 'uhdr-companion-displays';

export interface CompanionDisplay {
  id: string;
  name: string;
  primary: boolean;
  hdr: boolean;
  peakNits: number;
  sdrWhiteNits: number;
}

export interface CompanionState {
  ac: boolean;
  displays: CompanionDisplay[];
}

/** off: not enabled; connecting: waiting for the first message; connected; missing: the host is not installed or not registered. */
export type CompanionStatus = 'off' | 'connecting' | 'connected' | 'missing';

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

function parseDisplay(raw: unknown): CompanionDisplay | null {
  if (!raw || typeof raw !== 'object') return null;
  const d = raw as Record<string, unknown>;
  if (!isNum(d.peakNits) || d.peakNits <= 0 || !isNum(d.sdrWhiteNits) || d.sdrWhiteNits <= 0) return null;
  return {
    id: typeof d.id === 'string' || typeof d.id === 'number' ? String(d.id) : '',
    name: typeof d.name === 'string' ? d.name : '',
    primary: d.primary === true,
    hdr: d.hdr === true,
    peakNits: d.peakNits,
    sdrWhiteNits: d.sdrWhiteNits,
  };
}

/** A host message as the state it describes, or null when it is not a version-1 message. Bad display entries are dropped. */
export function parseCompanion(raw: unknown): CompanionState | null {
  if (!raw || typeof raw !== 'object') return null;
  const m = raw as Record<string, unknown>;
  if (m.v !== COMPANION_VERSION || typeof m.ac !== 'boolean') return null;
  const displays = Array.isArray(m.displays)
    ? m.displays.map(parseDisplay).filter((d): d is CompanionDisplay => d !== null)
    : [];
  return { ac: m.ac, displays };
}

/** The remembered monitors as read back from storage; anything that is not a valid display list is dropped. */
export function parseRememberedDisplays(raw: unknown): CompanionDisplay[] {
  if (!Array.isArray(raw)) return [];
  return raw.map(parseDisplay).filter((d): d is CompanionDisplay => d !== null);
}

/** What the browser knows about the monitor a window is on (the monitor's name and whether it is the primary one). */
export interface DisplayHint {
  name: string;
  isPrimary: boolean | null;
}

/**
 * The companion's entry for the monitor the browser reports. The browser's bounds are in scaled pixels and the app's may not be, so the
 * match is by name, then by being the primary monitor, then by being the only one. With no hint at all (no display access) it is the
 * primary monitor, which is where video is usually watched.
 */
export function matchCompanionDisplay(
  displays: readonly CompanionDisplay[],
  hint: DisplayHint | null,
): CompanionDisplay | null {
  if (!displays.length) return null;
  const primary = displays.find((d) => d.primary) ?? null;
  if (!hint) return primary ?? (displays.length === 1 ? displays[0]! : null);
  const name = hint.name.trim().toLowerCase();
  if (name) {
    const same = displays.filter((d) => d.name.trim().toLowerCase() === name);
    if (same.length === 1) return same[0]!;
    if (same.length > 1) return same.find((d) => d.primary === (hint.isPrimary === true)) ?? same[0]!;
  }
  if (hint.isPrimary === true && primary) return primary;
  return displays.length === 1 ? displays[0]! : null;
}
