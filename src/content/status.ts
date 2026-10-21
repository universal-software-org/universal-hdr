// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import type { StatusFrame } from '../shared/types';
import { detectPlatform } from '../shared/platform';
import { gpuStatus } from './gpu';
import { describePower, failureLog, hdrQuery, overlays, siteDisabled, state } from './state';

/** Builds the status object read by the popup (through chrome.scripting.executeScript). */
export function buildStatus(): StatusFrame {
  const list = Array.from(overlays)
    .filter((o) => !o.destroyed && !o.starting)
    .map((o) => o.status());
  return {
    frame: location.href,
    supported: !!navigator.gpu,
    secureContext: window.isSecureContext,
    platform: detectPlatform(),
    enabled: !!state.settings.enabled,
    display: state.displayId === null ? null : { id: state.displayId, name: state.displayName },
    profileActive: state.profileActive,
    siteDisabled: siteDisabled(),
    gpu: gpuStatus.adapterInfo,
    gpuError: gpuStatus.error,
    hdrAvailable: list.length ? list.some((o) => o.hdrAvailable) : (hdrQuery ? hdrQuery.matches : false),
    displayHdr: hdrQuery ? hdrQuery.matches : false,
    power: describePower(),
    overlays: list,
    failures: failureLog.map((f) => ({ src: f.src, reason: f.reason })),
  };
}
