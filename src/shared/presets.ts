// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { RANGES } from './settings';

/** ITU-recommended paper white (nits) by display peak brightness (nits): [peak, paperWhite]. */
export const PEAK_PRESETS: ReadonlyArray<readonly [number, number]> = [
  [400, 101],
  [600, 138],
  [800, 172],
  [1000, 203],
  [1500, 276],
  [2000, 343],
];

/** Index of the preset row matching both peak and paper white, or -1 (custom). */
export function matchingPreset(peak: number, paperWhite: number): number {
  return PEAK_PRESETS.findIndex((r) => r[0] === Math.round(peak) && r[1] === Math.round(paperWhite));
}

/**
 * ITU reference paper white for a display peak, in whole nits: BT.2408's diffuse white (75% HLG signal) through BT.2100's system gamma
 * for the peak, 1.2 + 0.42 * log10(peak / 1000). Defined for 400 to 2000 nits, so the peak is clamped to that. Gives the PEAK_PRESETS
 * rows at their peaks (101, 138, 172, 203, 276, 343) and a proper value in between (155 at 702 nits).
 */
export function referencePaperWhite(peak: number): number {
  const A = 0.17883277;
  const B = 0.28466892;
  const C = 0.55991073;
  const lw = Math.min(2000, Math.max(400, peak));
  const scene = (Math.exp((0.75 - C) / A) + B) / 12; // inverse HLG OETF at 75%
  const gamma = 1.2 + 0.42 * Math.log10(lw / 1000);
  return Math.round(lw * Math.pow(scene, gamma));
}

/** Luminance of a 50% grey: paperWhite * 0.5^(2.2 * shadowGamma). 44 nits for 203 nits at the default gamma 2.2. */
export function midGrayNits(paperWhite: number, shadowGamma: number): number {
  return paperWhite * Math.pow(0.5, 2.2 * shadowGamma);
}

/** Highlight headroom (peak / SDR white, at least 1x), as the shader computes it. */
export function headroom(paperWhite: number, peak: number): number {
  return Math.max(peak / Math.max(paperWhite, 80), 1);
}

/** Windows "SDR content brightness" slider position (0..100) whose SDR white (80 + 4 * slider nits) is closest to paperWhite. */
export function windowsSdrSlider(paperWhite: number): number {
  return Math.min(100, Math.max(0, Math.round((paperWhite - 80) / 4)));
}

/** Windows-only line under the paper white hint: which SDR brightness slider position makes the OS SDR white match the setting. */
export function windowsSdrHint(paperWhite: number): string {
  const n = windowsSdrSlider(paperWhite);
  return `Windows: set SDR content brightness to ${n} (SDR white ${80 + 4 * n} nits) so it matches. If they differ, highlights clip or look dim.`;
}

/** One-line readout under the paper white slider. */
export function paperWhiteHint(paperWhite: number, peak: number, shadowGamma: number): string {
  const ref = referencePaperWhite(peak);
  const mid = `mid-gray ${Math.round(midGrayNits(paperWhite, shadowGamma))} nits`;
  const room = `headroom ${headroom(paperWhite, peak).toFixed(1)}x`;
  return Math.abs(paperWhite - ref) <= 1
    ? `${mid}, ${room} (ITU reference for ${Math.round(peak)} nits peak)`
    : `${mid}, ${room} (custom; ITU reference for ${Math.round(peak)} nits peak is ${ref})`;
}

/** The sliders' ranges (RANGES in settings.ts); keep in sync with universal-hdr-native `settings::PEAK_NITS` / `settings::PAPER_WHITE`. */
export const PEAK_RANGE = { min: RANGES.peakNits.min, max: RANGES.peakNits.max } as const;
export const PAPER_WHITE_RANGE = { min: RANGES.paperWhite.min, max: RANGES.paperWhite.max } as const;

/** The lowest SDR white level Windows reports (its SDR content brightness slider at 0). Keep in sync with universal-hdr-native `settings::WINDOWS_MIN_SDR_WHITE`. */
export const WINDOWS_MIN_SDR_WHITE = 80;
/** A reported level this close to the minimum counts as the minimum (it is a float and may carry rounding). Keep in sync with universal-hdr-native `settings::MIN_SDR_WHITE_TOLERANCE`. */
const MIN_SDR_WHITE_TOLERANCE = 0.5;

/**
 * Peak and SDR white to use for a monitor that reports HDR, kept inside the sliders' ranges; null when it is not showing HDR.
 * A white level at Windows' minimum is not trusted: on laptops whose brightness keys drive the backlight and not that setting it never
 * moves off 80, and 80 nits of paper white would be dim, so the reference white for the peak is used instead.
 * Keep in sync with universal-hdr-native `settings::auto_values`.
 */
export function autoPeak(
  d: { hdr: boolean; peakNits: number; sdrWhiteNits: number } | null,
): { peakNits: number; paperWhite: number } | null {
  if (!d || !d.hdr) return null;
  const clamp = (v: number, r: { min: number; max: number }) => Math.min(r.max, Math.max(r.min, Math.round(v)));
  const peakNits = clamp(d.peakNits, PEAK_RANGE);
  const white =
    d.sdrWhiteNits <= WINDOWS_MIN_SDR_WHITE + MIN_SDR_WHITE_TOLERANCE ? referencePaperWhite(peakNits) : d.sdrWhiteNits;
  return { peakNits, paperWhite: clamp(white, PAPER_WHITE_RANGE) };
}
