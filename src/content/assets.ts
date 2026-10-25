// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The WGSL and the AI weights. They are most of the code's size, and the content script runs in every frame of every page, so they are not in
// it: the background worker has them (virtual:wgsl / virtual:ai-weights) and sends them to a frame the first time it sets up the GPU.
import type { RuntimeMessage, RuntimeReplies } from '../shared/types';

export type Assets = RuntimeReplies['uhdr-get-assets'];

let assets: Assets | null = null;
let pending: Promise<Assets> | null = null;

/** The assets, asked from the background once (a failed ask is tried again on the next call). */
export function loadAssets(): Promise<Assets> {
  if (assets) return Promise.resolve(assets);
  if (pending) return pending;
  const ask = new Promise<Assets>((resolve, reject) => {
    const fail = (why: string): void => reject(new Error('Could not load the shaders: ' + why));
    try {
      chrome.runtime.sendMessage({ type: 'uhdr-get-assets' } satisfies RuntimeMessage, (res?: Assets) => {
        const err = chrome.runtime.lastError;
        if (err || !res || typeof res.wgsl !== 'string') return fail(err?.message ?? 'no answer from the extension');
        assets = res;
        resolve(res);
      });
    } catch (err) {
      fail(err instanceof Error ? err.message : String(err)); // extension context invalidated
    }
  });
  pending = ask;
  // A failure is not kept (the executor above can fail before `pending` is set, so this is where it is cleared).
  ask.catch(() => {
    if (pending === ask) pending = null;
  });
  return ask;
}

/** The assets once loaded (getGPU loads them before anything that needs them runs). */
export function loadedAssets(): Assets {
  if (!assets) throw new Error('shaders not loaded');
  return assets;
}

/** Hands the assets in directly, where there is no background worker (tools/ai-browser-check, tests). */
export function provideAssets(a: Assets): void {
  assets = a;
  pending = null;
}
