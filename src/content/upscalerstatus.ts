// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The popup's text about which upscaler runs and why: pure, so unit-testable.
import type { Preset, UpscalerNote } from '../shared/types';
import { AI_MIN_SCALE } from './aimodels';
import type { Resolved } from './aimath';

/**
 * The status line for the upscaler: the preset that runs (Low / Medium / High / Max; plain EASU is called Low, like the dropdown), and for Auto why.
 * AI wanted but not running yet shows "(loading, EASU for now)" for Auto; a failed load or a fixed preset below the scale limit shows plain EASU (the note explains).
 */
export function upscalerStatus(r: Resolved | null, preset: Preset | string, aiRan: boolean, aiError: boolean): string {
  const tier = r ? r.tier[0]!.toUpperCase() + r.tier.slice(1) : '';
  let what = 'EASU';
  if (aiRan && r) what = tier;
  else if (r?.upscaler === 'easu') what = 'Low (EASU)';
  else if (r && preset === 'auto' && !aiError) what = `${tier} (loading, EASU for now)`;
  return preset === 'auto' && r?.reason ? `${what} - Auto: ${r.reason}` : what;
}

/**
 * Why a fixed upscaler preset is selected but not running, or why Auto's AI pick is not (its build failed); null when it runs or plain EASU
 * is what was asked for. `ran`: the AI or Lite pass ran last frame; `buildError`: why the wanted upscaler's pipelines could not be built.
 */
export function upscalerNote(
  r: Resolved | null,
  preset: Preset | string,
  vsr: boolean,
  ran: boolean,
  buildError: string | null,
): UpscalerNote | null {
  const auto = preset === 'auto';
  if (ran || !r || (r.upscaler === 'easu' && (auto || preset === 'low'))) return null;
  if (buildError) return { text: `AI unavailable, using EASU: ${buildError}`, severity: 'error' };
  if (auto) return null;
  if (!vsr) return { text: 'AI needs upscaling turned on', severity: 'warn' };
  return {
    text: `AI only runs when the video is upscaled by more than ${AI_MIN_SCALE}x (using EASU now)`,
    severity: 'warn',
  };
}
