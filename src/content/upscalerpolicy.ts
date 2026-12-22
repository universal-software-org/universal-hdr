// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Which upscaler a frame wants (preset -> model), with the hysteresis Auto needs between frames. Pure policy: building the pipelines the
// answer needs is the overlay's business.
import { resolvePreset } from './aimath';
import type { Resolved, Tier } from './aimath';
import { integratedGpu } from './autotable';
import { gpuStatus } from './gpu';
import type { Layout } from './uniforms';
import { state } from './state';

export class UpscalerPolicy {
  private lastScale = 0;
  /** What Auto picked last (hysteresis); forgotten when the source size changes. */
  private lastTier: Tier = 'low';
  private lastSrcKey = '';
  /** What the preset means right now, for the status. */
  resolved: Resolved | null = null;

  /** Works out what the preset means right now without mutating Auto's remembered hysteresis state. */
  peek(video: HTMLVideoElement, L: Layout, fps: number): Resolved {
    const settings = state.settings;
    const srcKey = `${video.videoWidth}x${video.videoHeight}`;
    const prevTier: Tier = srcKey === this.lastSrcKey ? this.lastTier : 'low';
    const cropU = L.u1 - L.u0;
    const cropV = L.v1 - L.v0;
    return resolvePreset(settings.preset, {
      vsr: settings.vsr,
      dstW: L.w,
      dstH: L.h,
      srcW: video.videoWidth,
      srcH: video.videoHeight,
      cropU,
      cropV,
      fps: video.paused ? 30 : fps,
      power: state.power,
      integratedGpu: integratedGpu(gpuStatus.adapterInfo),
      fastF16: gpuStatus.hasF16,
      prev: prevTier,
      prevScale: this.lastScale,
    });
  }

  /** Works out what the preset means for this frame and remembers it for the next. */
  resolve(video: HTMLVideoElement, L: Layout, fps: number): Resolved {
    const srcKey = `${video.videoWidth}x${video.videoHeight}`;
    if (srcKey !== this.lastSrcKey) {
      // a different video: Auto starts fresh instead of keeping the previous video's tier
      this.lastSrcKey = srcKey;
      this.lastTier = 'low';
    }
    const cropU = L.u1 - L.u0;
    const cropV = L.v1 - L.v0;
    const resolved = this.peek(video, L, fps);
    this.lastScale = Math.min(L.w / (video.videoWidth * cropU), L.h / (video.videoHeight * cropV));
    this.resolved = resolved;
    this.lastTier = resolved.tier;
    return resolved;
  }
}
