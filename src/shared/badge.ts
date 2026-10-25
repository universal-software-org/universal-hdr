// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The toolbar badge: colour = HDR state, text = the upscaler tier that is running. Pure, so it is unit-testable.
import type { OverlayStatus, StatusFrame } from './types';

export type BadgeKind = 'hdr' | 'sdr' | 'bypass' | 'off' | 'error';

export interface Badge {
  kind: BadgeKind;
  /** At most 4 characters (what the toolbar badge can show). */
  text: string;
}

/**
 * Shown first when frames of one tab disagree: a working overlay wins over another frame's failure (a broken player in an ad iframe must not
 * turn a tab red whose main video runs fine), a failure over nothing working.
 */
const PRIORITY: readonly BadgeKind[] = ['hdr', 'sdr', 'bypass', 'error', 'off'];

export const BADGE_STYLE: Readonly<Record<BadgeKind, { color: string; textColor: string }>> = {
  hdr: { color: '#2e7d32', textColor: '#ffffff' }, // overlay running, HDR output active
  sdr: { color: '#f9a825', textColor: '#000000' }, // overlay running, SDR output
  bypass: { color: '#616161', textColor: '#ffffff' }, // the source is already HDR: shown as is
  off: { color: '#616161', textColor: '#ffffff' }, // disabled
  error: { color: '#c62828', textColor: '#ffffff' },
};

const TIER_TEXT: Readonly<Record<string, string>> = {
  low: 'LOW',
  lite: 'LITE',
  medium: 'MED',
  high: 'HIGH',
  max: 'MAX',
};

/** Badge text for a tier id (the tier that is running, see OverlayStatus.tier). */
export const tierText = (tier: string): string => TIER_TEXT[tier] ?? 'LOW';

/**
 * One overlay: the colour is the HDR state (grey when the HDR switch is off, like the whole extension being off) and the text is the tier that
 * runs ('OFF' when the Super Resolution switch is off).
 */
function overlayBadge(o: OverlayStatus): Badge {
  if (o.sourceHdr && o.state.startsWith('bypassed')) return { kind: 'bypass', text: 'HDR' };
  const text = o.vsrOn === false ? 'OFF' : tierText(o.tier);
  if (o.hdrOn === false) return { kind: 'off', text };
  return { kind: o.hdrAvailable ? 'hdr' : 'sdr', text };
}

/** The badge one frame asks for, or null when there is nothing to show (no video and nothing wrong). */
export function badgeFor(f: StatusFrame): Badge | null {
  if (!f.enabled || f.siteDisabled) return { kind: 'off', text: 'OFF' };
  if (f.overlays.length) return mergeBadges(f.overlays.map(overlayBadge));
  if (f.failures.length) return { kind: 'error', text: 'ERR' };
  return null;
}

/** The badge to show for several (frames of one tab or overlays of one frame): the highest priority wins, the first of equals. */
export function mergeBadges(list: ReadonlyArray<Badge | null | undefined>): Badge | null {
  let best: Badge | null = null;
  for (const b of list) {
    if (!b) continue;
    if (!best || PRIORITY.indexOf(b.kind) < PRIORITY.indexOf(best.kind)) best = b;
  }
  return best;
}

export const sameBadge = (a: Badge | null, b: Badge | null): boolean =>
  a === b || (!!a && !!b && a.kind === b.kind && a.text === b.text);
