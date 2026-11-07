// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// What this browser can do at all, probed from the popup with the checks the overlay makes (src/content/gpu.ts and overlay.ts), so the
// popup can grey out a section that could never work here instead of offering settings that do nothing.

import { probeHdrCanvas } from '../shared/canvasprobe';

/** Per part: null where the browser can run it, else why not (shown under the section's heading). */
export interface BrowserSupport {
  hdr: string | null;
  vsr: string | null;
}

/** Assumed until the probe answers, so a slow GPU start does not fade the sections in and out. */
export const ASSUME_SUPPORTED: BrowserSupport = { hdr: null, vsr: null };

const NO_WEBGPU =
  'Not available in this browser: it has no WebGPU (or it is turned off), which this extension runs on.';
const NO_HDR_CANVAS =
  'Not available in this browser: it cannot draw HDR from WebGPU (a float canvas with extended tone mapping, as in Chrome and Edge). Videos stay SDR; upscaling still works.';

const both = (why: string): BrowserSupport => ({ hdr: why, vsr: why });

/** Asks for a GPU and configures a scratch HDR canvas on it, as the overlay would. */
export async function probeSupport(gpu: GPU | undefined = navigator.gpu): Promise<BrowserSupport> {
  if (!gpu) return both(NO_WEBGPU);
  let device: GPUDevice;
  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) return both(NO_WEBGPU);
    device = await adapter.requestDevice();
  } catch {
    return both(NO_WEBGPU);
  }
  try {
    const canvas = probeHdrCanvas(device);
    if (canvas.noContext) return both(NO_WEBGPU);
    return { hdr: canvas.float && canvas.extended ? null : NO_HDR_CANVAS, vsr: null };
  } finally {
    device.destroy();
  }
}
