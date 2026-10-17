// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
/** ITU-recommended paper white (nits) by display peak brightness (nits): [peak, paperWhite]. */
export const PEAK_PRESETS: ReadonlyArray<readonly [number, number]> =
  [[400, 101], [600, 138], [800, 172], [1000, 203], [1500, 276], [2000, 343]];

/** Index of the preset row matching both peak and paper white, or -1 (custom). */
export function matchingPreset(peak: number, paperWhite: number): number {
  return PEAK_PRESETS.findIndex((r) => r[0] === Math.round(peak) && r[1] === Math.round(paperWhite));
}

/** Reference paper white for a display peak: the nearest preset row (ties go to the lower peak). */
export function referencePaperWhite(peak: number): number {
  let best = PEAK_PRESETS[0]!;
  for (const row of PEAK_PRESETS) if (Math.abs(row[0] - peak) < Math.abs(best[0] - peak)) best = row;
  return best[1];
}

/** Luminance of a 50% grey: paperWhite * 0.5^(2.2 * shadowGamma). 44 nits for 203 nits at the default gamma 2.2. */
export function midGrayNits(paperWhite: number, shadowGamma: number): number {
  return paperWhite * Math.pow(0.5, 2.2 * shadowGamma);
}

/** Highlight headroom (peak / SDR white, at least 1x), as the shader computes it. */
export function headroom(paperWhite: number, peak: number): number {
  return Math.max(peak / Math.max(paperWhite, 80), 1);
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
