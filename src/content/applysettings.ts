// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Fanning a settings change out to the overlays, which is not scanning: the scanner only finds videos.
import { destroyAll, scan } from './scanner';
import { isActive, noteActivity, overlays } from './state';

/**
 * Brings every overlay up to date with the settings in `state`. Turning off removes the overlays, turning (back) on looks for videos; any other
 * change only re-applies the settings (a slider drag changes them many times a second, which must not rescan the page each time).
 */
export function applyAllSettings(): void {
  const activated = noteActivity();
  if (!isActive()) {
    destroyAll('disabled');
    return;
  }
  for (const ov of Array.from(overlays)) ov.applySettings();
  if (activated) scan(); // does nothing until the scanner is started
}
