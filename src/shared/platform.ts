// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
export type Platform = 'windows' | 'mac' | 'linux' | 'chromeos' | 'other';

/** Classifies a navigator platform / userAgentData.platform string. */
export function parsePlatform(raw: string | undefined | null): Platform {
  const s = (raw || '').toLowerCase();
  if (s.includes('win')) return 'windows';
  if (s.includes('mac') || s.includes('iphone') || s.includes('ipad')) return 'mac';
  if (s.includes('cros') || s.includes('chrome os') || s.includes('chromeos')) return 'chromeos';
  if (s.includes('linux') || s.includes('x11')) return 'linux';
  return 'other';
}

export function detectPlatform(): Platform {
  const nav =
    typeof navigator === 'undefined' ? null : (navigator as Navigator & { userAgentData?: { platform?: string } });
  return parsePlatform(nav?.userAgentData?.platform || nav?.platform);
}

/** Windows and macOS are tested; the rest depend on the browser build and compositor. */
export function platformNote(p: Platform): string | null {
  return p === 'windows' || p === 'mac' ? null : 'untested platform - HDR output depends on the browser and compositor';
}
