// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The one check of whether a WebGPU canvas can show HDR here, shared by the GPU setup (src/content/gpu.ts) and the popup's support probe.

/** What a scratch canvas on `device` can do: `float` it takes an rgba16float configuration, `extended` it keeps extended tone mapping. */
export interface CanvasProbe {
  /** No 'webgpu' context at all. */
  noContext: boolean;
  float: boolean;
  extended: boolean;
}

/** Configures a scratch canvas as the overlay does and reads back what stuck. */
export function probeHdrCanvas(device: GPUDevice): CanvasProbe {
  const ctx = document.createElement('canvas').getContext('webgpu');
  if (!ctx) return { noContext: true, float: false, extended: false };
  try {
    // Firefox throws on rgba16float canvases (bug 1834395).
    ctx.configure({ device, format: 'rgba16float', toneMapping: { mode: 'extended' }, alphaMode: 'opaque' });
  } catch {
    return { noContext: false, float: false, extended: false };
  }
  // A browser without getConfiguration is trusted, as in the overlay.
  const conf = typeof ctx.getConfiguration === 'function' ? ctx.getConfiguration() : null;
  ctx.unconfigure();
  return { noContext: false, float: true, extended: !conf || conf.toneMapping?.mode === 'extended' };
}
