// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { errMessage } from '../shared/errors';
import type { OverlayStatus } from '../shared/types';
import type { AiGpu } from './ai';
import { MICRO_MODEL, aiModel, aiShape, aiWanted, resolvePreset, upscalerStatus } from './aimath';
import type { AiModel, Resolved, Tier } from './aimath';
import { emptyLayout, fitLayout } from './fit';
import { FramePump } from './framepump';
import { ensureAi, ensureMicro, getGPU } from './gpu';
import type { GpuState } from './gpu';
import type { GpuTimer } from './gputimer';
import { microPass } from './micro';
import { probeRequested } from './probe';
import type { MicroGpu } from './micro';
import { FrameResources, TONE_LUT_SIZE } from './resources';
import {
  CONTROLS_STRIP_PX,
  FRAME_STALL_MS,
  MAX_DIM,
  PLACE_CHECK_MS,
  failedVideos,
  hdrQuery,
  logFailure,
  overlayByVideo,
  overlays,
  state,
} from './state';
import { UNIFORM_FLOATS, U, packUniforms, resolveSrgbEncoding } from './uniforms';
import type { Layout } from './uniforms';

const CLEAR_BLACK = { r: 0, g: 0, b: 0, a: 1 };
/** A second device loss within this long destroys the overlay (a GPU that keeps failing); a later one is recovered from like the first. */
export const DEVICE_LOSS_WINDOW_MS = 60_000;

/** What upscales a frame. */
type Upscale = { kind: 'easu' } | { kind: 'micro'; micro: MicroGpu } | { kind: 'ai'; ai: AiGpu; model: AiModel };

export class Overlay {
  readonly video: HTMLVideoElement;
  readonly canvas: HTMLCanvasElement;
  ctx: GPUCanvasContext | null = null;
  /** The GPU objects of this overlay on the current device (null before the first init and after a device loss or destroy). */
  res: FrameResources | null = null;
  readonly uniforms = new Float32Array(UNIFORM_FLOATS);
  resetPrev = true; // ignore prevTex on the next clean pass
  resetStats = true; // snap scene stats on the next analysis
  cleanRanLast = false;
  statsRanLast = false;
  statsDt = 0; // seconds between the last two scene analyses (frame-rate independent stats smoothing)
  statsStamp = 0;
  aiRanLast = false;
  microRanLast = false; // the Lite (MicroSR) pass replaced EASU last frame
  /** Model, size and media time of the frame whose network output is in `res.ai`. */
  aiKey = '';
  lastScale = 0;
  lastTier: Tier = 'low'; // what Auto picked last (hysteresis); forgotten when the source size changes
  lastSrcKey = '';
  resolved: Resolved | null = null; // what the preset means right now, for the status
  aiFailed = false; // building the AI pipelines failed: stay on EASU until the settings change
  aiError: string | null = null; // the reason, shown in the popup status

  destroyed = false;
  starting = true;
  suspended = false; // native video fullscreen
  visible = true;
  /** When the GPU device was last lost (0 = never): a second loss soon after gives up instead of looping on a failing GPU. */
  lastDeviceLoss = 0;
  hdrAvailable = false;
  toneModeOk = false;
  encodeSrgb = false;

  readonly pump: FramePump;
  hdrProbeFails = 0;
  lastFrameStamp = performance.now(); // when onFrame last ran (the watchdog re-arms the callback if it stops)
  frames = 0;
  fps = 0;
  fpsStamp = performance.now();

  savedOpacity = '';
  savedPriority = '';
  videoHidden = false;

  lastVW = 0;
  lastVH = 0;
  cssW = 0; // video content-box size in CSS pixels
  cssH = 0;
  styleKey = '';
  resyncPending = false;
  placeStamp = 0;
  hover = false; // pointer over a video with native controls
  clipBottom = 0; // CSS px of canvas clipped to reveal native controls
  readonly layout: Layout = emptyLayout({ x: 0, y: 0, w: 0, h: 0, u0: 0, v0: 0, u1: 1, v1: 1 });

  sourceHdr = false;
  // Native HDR (PQ / HLG) source: the browser already plays it as HDR, so the overlay steps aside (video shown, canvas hidden)
  // instead of upscaling the browser's tone-mapped SDR version of it.
  sourceBypass = false;
  sourceTransfer: string | null = null;
  hdrProbeCount = 0;
  hdrProbeSrc: string | undefined = undefined;

  resizeObserver: ResizeObserver | null = null;
  intersectionObserver: IntersectionObserver | null = null;
  styleObserver: MutationObserver | null = null;

  constructor(video: HTMLVideoElement) {
    this.video = video;
    this.pump = new FramePump(
      video,
      () => this.onFrame(),
      () => this.visible,
    );
    this.canvas = document.createElement('canvas');
    this.canvas.setAttribute('data-uhdr', '1');
  }

  // --- lifecycle ---------------------------------------------------------

  async start(): Promise<void> {
    const video = this.video;
    try {
      if (typeof video.requestVideoFrameCallback !== 'function') {
        this.destroy('requestVideoFrameCallback unsupported', true);
        return;
      }
      if (video.mediaKeys) {
        this.destroy('DRM-protected (EME)', true);
        return;
      }
      if (!video.parentNode) {
        this.destroy('video has no parent', false);
        return;
      }

      this.ctx = this.canvas.getContext('webgpu');
      if (!this.ctx) {
        this.destroy('webgpu canvas context unavailable', true);
        return;
      }

      this.applyCanvasStyle();
      video.after(this.canvas);
      const dpr = window.devicePixelRatio || 1;
      this.canvas.width = Math.max(1, Math.min(MAX_DIM, Math.round(this.cssW * dpr)));
      this.canvas.height = Math.max(1, Math.min(MAX_DIM, Math.round(this.cssH * dpr)));

      await this.initGPU();
      if (this.destroyed) return;

      this.attachObservers();
      this.starting = false;
      this.updateControlsMode();
      this.updateLayout();
      this.writeUniforms();
      this.pump.arm();
      this.renderOnce();
    } catch (err) {
      if (this.destroyed) return;
      const msg = errMessage(err);
      console.warn('[Universal HDR] overlay start failed:', msg);
      this.destroy('init error: ' + msg, true);
    }
  }

  async initGPU(): Promise<void> {
    const g = await getGPU();
    if (this.destroyed) return;
    const device = g.device;
    const ctx = this.ctx;
    // Unreachable while not destroyed; the old code threw here (null.configure), which start() /
    // onDeviceLost() turn into destroy(). Throw too, so the video is never left hidden.
    if (!ctx) throw new Error('canvas context missing');

    try {
      ctx.unconfigure();
    } catch {
      /* ignore */
    }

    // 'srgb-linear' (scRGB) is preferred, but some Chromium builds (e.g. Brave) don't ship it
    // as a canvas PredefinedColorSpace yet. Fall back to 'srgb' and sRGB-encode in the shader;
    // the extended transfer curve still carries values above 1.0 into HDR headroom.
    const probe = probeRequested();
    // The pixel probe copies out of the canvas texture.
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | (probe ? GPUTextureUsage.COPY_SRC : 0);
    if (g.canvasFormat !== 'rgba16float') {
      // No float canvas (Firefox): plain 8-bit sRGB output, no HDR headroom.
      ctx.configure({ device, format: g.canvasFormat, usage, alphaMode: 'opaque', colorSpace: 'srgb' });
      this.encodeSrgb = true;
    } else {
      const baseConfig = {
        device,
        format: 'rgba16float',
        usage,
        toneMapping: { mode: 'extended' },
        alphaMode: 'opaque',
      } as const;
      try {
        // 'srgb-linear' is not in the DOM typings' PredefinedColorSpace yet (that is why the fallback exists).
        ctx.configure({ ...baseConfig, colorSpace: 'srgb-linear' as PredefinedColorSpace });
        this.encodeSrgb = false;
      } catch (err) {
        if (!(err instanceof TypeError)) throw err;
        ctx.configure({ ...baseConfig, colorSpace: 'srgb' });
        this.encodeSrgb = true;
      }
    }

    let toneOk = g.canvasFormat === 'rgba16float';
    if (toneOk && typeof ctx.getConfiguration === 'function') {
      const conf = ctx.getConfiguration();
      toneOk = !!(conf && conf.toneMapping && conf.toneMapping.mode === 'extended');
    }
    this.toneModeOk = toneOk;
    this.refreshHdrAvailable();

    this.res?.destroy();
    this.res = null;
    this.res = new FrameResources(g, probe);
    this.resetPrev = true;
    this.resetStats = true;
    this.cleanRanLast = false;
    this.statsRanLast = false;
    this.aiRanLast = false;
    this.microRanLast = false;
  }

  refreshHdrAvailable(): void {
    const displayHdr = hdrQuery ? hdrQuery.matches : true;
    this.hdrAvailable = this.toneModeOk && displayHdr;
  }

  onHdrChange = (): void => {
    this.refreshHdrAvailable();
    this.applySettings();
  };

  // The canvas covers the video's content box (where the video actually paints),
  // in the same containing block: absolute for in-flow/absolute videos, fixed for fixed ones.
  applyCanvasStyle(): void {
    const video = this.video;
    const cs = getComputedStyle(video);
    const pl = parseFloat(cs.paddingLeft) || 0;
    const pr = parseFloat(cs.paddingRight) || 0;
    const pt = parseFloat(cs.paddingTop) || 0;
    const pb = parseFloat(cs.paddingBottom) || 0;
    const insetX = video.clientLeft + pl;
    const insetY = video.clientTop + pt;
    this.cssW = Math.max(0, video.clientWidth - pl - pr);
    this.cssH = Math.max(0, video.clientHeight - pt - pb);

    let origin = cs.transformOrigin;
    if (cs.transform !== 'none' && (insetX || insetY)) {
      const parts = origin.trim().split(/\s+/).map(parseFloat);
      if (parts.length >= 2 && parts.every(Number.isFinite)) {
        parts[0] = (parts[0] as number) - insetX;
        parts[1] = (parts[1] as number) - insetY;
        origin = parts.map((n) => n + 'px').join(' ');
      }
    }

    const props: [string, string][] = [
      ['position', cs.position === 'fixed' ? 'fixed' : 'absolute'],
      ['pointer-events', 'none'],
      ['margin', '0'],
      ['border', '0'],
      ['padding', '0'],
      ['max-width', 'none'],
      ['max-height', 'none'],
      ['min-width', '0'],
      ['min-height', '0'],
      ['box-sizing', 'content-box'],
      ['left', video.offsetLeft + insetX + 'px'],
      ['top', video.offsetTop + insetY + 'px'],
      ['right', 'auto'],
      ['bottom', 'auto'],
      ['width', this.cssW + 'px'],
      ['height', this.cssH + 'px'],
      ['z-index', cs.zIndex],
      ['transform', cs.transform],
      ['transform-origin', origin],
      ['border-radius', cs.borderRadius],
      ['display', cs.display === 'none' || this.sourceBypass ? 'none' : 'block'],
      ['visibility', cs.visibility === 'hidden' ? 'hidden' : 'visible'],
      ['clip-path', this.clipBottom > 0 ? `inset(0px 0px ${this.clipBottom}px 0px)` : 'none'],
    ];
    const s = this.canvas.style;
    // Skip redundant writes (this runs periodically); re-apply if the site wiped our style.
    const key = props.map((p) => p[1]).join('|');
    if (key === this.styleKey && s.getPropertyValue('position')) return;
    this.styleKey = key;
    for (const [name, value] of props) s.setProperty(name, value, 'important');
  }

  ensurePlaced(): void {
    if (this.destroyed || this.starting) return;
    if (!this.canvas.isConnected || this.canvas.previousSibling !== this.video) {
      if (this.video.parentNode) this.video.after(this.canvas);
    }
    this.applyCanvasStyle();
  }

  hideVideo(): void {
    const st = this.video.style;
    if (!this.videoHidden) {
      this.savedOpacity = st.getPropertyValue('opacity');
      this.savedPriority = st.getPropertyPriority('opacity');
      this.videoHidden = true;
    }
    st.setProperty('opacity', '0', 'important');
  }

  restoreVideo(): void {
    if (!this.videoHidden) return;
    const st = this.video.style;
    if (this.savedOpacity) st.setProperty('opacity', this.savedOpacity, this.savedPriority);
    else st.removeProperty('opacity');
    this.videoHidden = false;
  }

  attachObservers(): void {
    const video = this.video;

    this.resizeObserver = new ResizeObserver((entries) => {
      if (this.destroyed) return;
      const entry = entries[entries.length - 1];
      if (!entry) return;
      let w: number;
      let h: number;
      const dp = entry.devicePixelContentBoxSize && entry.devicePixelContentBoxSize[0];
      if (dp) {
        w = dp.inlineSize;
        h = dp.blockSize;
      } else {
        const dpr = window.devicePixelRatio || 1;
        w = entry.contentRect.width * dpr;
        h = entry.contentRect.height * dpr;
      }
      w = Math.max(1, Math.min(MAX_DIM, Math.round(w)));
      h = Math.max(1, Math.min(MAX_DIM, Math.round(h)));
      if (this.canvas.width !== w) this.canvas.width = w;
      if (this.canvas.height !== h) this.canvas.height = h;
      this.applyCanvasStyle();
      this.updateLayout();
      this.writeUniforms();
      this.renderOnce();
    });
    try {
      this.resizeObserver.observe(video, { box: 'device-pixel-content-box' });
    } catch {
      this.resizeObserver.observe(video);
    }

    this.intersectionObserver = new IntersectionObserver((entries) => {
      const last = entries[entries.length - 1];
      if (!last) return;
      const was = this.visible;
      this.visible = last.isIntersecting;
      if (!this.visible && was) {
        this.pump.cancel(); // see FramePump: nothing may stay pending on an offscreen video
      } else if (this.visible && !was) {
        this.pump.arm();
        this.lastFrameStamp = performance.now(); // give the callback time to resume before the watchdog looks
        this.renderOnce();
      }
    });
    this.intersectionObserver.observe(video);

    this.styleObserver = new MutationObserver(() => {
      if (this.destroyed || this.suspended || !this.videoHidden) return;
      const st = video.style;
      const cur = st.getPropertyValue('opacity');
      const prio = st.getPropertyPriority('opacity');
      if (cur !== '0' || prio !== 'important') {
        // The site changed the inline opacity: remember its value for restore, then re-hide.
        // Our own re-hide produces '0 !important', so the next callback is a no-op (no loop).
        this.savedOpacity = cur;
        this.savedPriority = prio;
        st.setProperty('opacity', '0', 'important');
      }
    });
    this.styleObserver.observe(video, { attributes: true, attributeFilter: ['style'] });

    video.addEventListener('seeked', this.onSeekedLike);
    video.addEventListener('pause', this.onSeekedLike);
    video.addEventListener('loadeddata', this.onSeekedLike);
    video.addEventListener('emptied', this.onSeekedLike);
    video.addEventListener('loadstart', this.onSourceChange);
    video.addEventListener('loadedmetadata', this.onSourceChange);
    video.addEventListener('playing', this.onSourceChange);
    video.addEventListener('encrypted', this.onEncrypted);
    video.addEventListener('pointerenter', this.onPointer);
    video.addEventListener('pointerleave', this.onPointer);
    video.addEventListener('play', this.onPlayState);
    video.addEventListener('pause', this.onPlayState);
    document.addEventListener('fullscreenchange', this.onFullscreen);
    if (hdrQuery) hdrQuery.addEventListener('change', this.onHdrChange);
  }

  detachObservers(): void {
    const video = this.video;
    if (this.resizeObserver) this.resizeObserver.disconnect();
    if (this.intersectionObserver) this.intersectionObserver.disconnect();
    if (this.styleObserver) this.styleObserver.disconnect();
    this.resizeObserver = null;
    this.intersectionObserver = null;
    this.styleObserver = null;
    video.removeEventListener('seeked', this.onSeekedLike);
    video.removeEventListener('pause', this.onSeekedLike);
    video.removeEventListener('loadeddata', this.onSeekedLike);
    video.removeEventListener('emptied', this.onSeekedLike);
    video.removeEventListener('loadstart', this.onSourceChange);
    video.removeEventListener('loadedmetadata', this.onSourceChange);
    video.removeEventListener('playing', this.onSourceChange);
    video.removeEventListener('encrypted', this.onEncrypted);
    video.removeEventListener('pointerenter', this.onPointer);
    video.removeEventListener('pointerleave', this.onPointer);
    video.removeEventListener('play', this.onPlayState);
    video.removeEventListener('pause', this.onPlayState);
    document.removeEventListener('fullscreenchange', this.onFullscreen);
    if (hdrQuery) hdrQuery.removeEventListener('change', this.onHdrChange);
  }

  onSeekedLike = (): void => {
    this.resetPrev = true;
    this.resetStats = true;
    this.renderOnce();
  };

  onEncrypted = (): void => {
    this.destroy('DRM-protected (EME)', true);
  };

  onPointer = (ev: Event): void => {
    this.hover = ev.type === 'pointerenter';
    this.updateControlsMode();
  };

  onPlayState = (): void => {
    this.updateControlsMode();
  };

  // Native <video controls> are painted by the video itself, so opacity 0 would make them
  // invisible. While hovered or paused, show the video and clip the canvas off the bottom strip.
  updateControlsMode(): void {
    if (this.destroyed || this.starting || this.suspended || this.sourceBypass) return;
    const video = this.video;
    const show = video.controls && (this.hover || video.paused);
    const clip = show ? Math.min(CONTROLS_STRIP_PX, Math.floor(this.cssH)) : 0;
    if (show) this.restoreVideo();
    else this.hideVideo();
    if (clip !== this.clipBottom) {
      this.clipBottom = clip;
      this.applyCanvasStyle();
    }
  }

  onFullscreen = (): void => {
    if (this.destroyed || this.starting) return;
    // webkitFullscreenElement is the legacy prefixed property, absent from the DOM typings.
    const doc = document as Document & { webkitFullscreenElement?: Element | null };
    const fsEl = document.fullscreenElement || doc.webkitFullscreenElement || null;
    if (fsEl === this.video) {
      this.suspended = true;
      this.restoreVideo();
    } else if (this.suspended) {
      this.suspended = false;
      this.updateControlsMode();
      this.applyCanvasStyle();
      this.updateLayout();
      this.writeUniforms();
      this.renderOnce();
    }
  };

  /** The shared device was lost (gpu.ts): drop this overlay's objects on it and start again on a new device, unless it keeps happening. */
  onDeviceLost(): void {
    if (this.destroyed) return;
    const now = performance.now();
    const again = this.lastDeviceLoss > 0 && now - this.lastDeviceLoss < DEVICE_LOSS_WINDOW_MS;
    this.lastDeviceLoss = now;
    if (again) {
      this.destroy('GPU device lost twice within a minute', true);
      return;
    }
    this.res?.destroy(); // a no-op on the lost device, but it leaves nothing behind that refers to it
    this.res = null;
    this.aiFailed = false;
    this.aiError = null;
    this.initGPU().then(
      () => {
        if (this.destroyed) return;
        this.writeUniforms();
        this.renderOnce();
      },
      (err: unknown) => {
        this.destroy('GPU re-init failed: ' + errMessage(err), true);
      },
    );
  }

  destroy(reason: string, permanent: boolean): void {
    if (this.destroyed) return;
    this.destroyed = true;
    const video = this.video;
    this.pump.cancel();
    this.detachObservers();
    this.restoreVideo();
    try {
      this.ctx?.unconfigure();
    } catch {
      /* ignore */
    }
    this.res?.destroy();
    this.res = null;
    this.ctx = null;
    if (this.canvas.parentNode) this.canvas.remove();
    overlays.delete(this);
    overlayByVideo.delete(video);
    if (permanent) {
      failedVideos.set(video, reason);
      logFailure(video, reason);
      video.addEventListener('emptied', () => failedVideos.delete(video), { once: true });
    }
  }

  // --- layout ------------------------------------------------------------

  updateLayout(): void {
    const cs = getComputedStyle(this.video);
    fitLayout(
      {
        bw: this.canvas.width,
        bh: this.canvas.height,
        vw: this.video.videoWidth,
        vh: this.video.videoHeight,
        cssW: this.cssW,
        cssH: this.cssH,
        fit: cs.objectFit || 'fill',
        position: cs.objectPosition,
      },
      this.layout,
    );
  }

  // Uniform packing lives in uniforms.ts (see packUniforms for the buffer layout).
  writeUniforms(): void {
    const res = this.res;
    if (!res) return;
    packUniforms(
      {
        layout: this.layout,
        settings: state.settings,
        sourceHdr: this.sourceHdr,
        hdrAvailable: this.hdrAvailable,
        canvasSrgbFallback: this.encodeSrgb,
        resetPrev: this.resetPrev,
        resetStats: this.resetStats,
        statsDt: this.statsDt,
      },
      this.uniforms,
    );
    res.g.device.queue.writeBuffer(res.uniformBuffer, 0, this.uniforms);
  }

  useSrgbEncoding(): boolean {
    return resolveSrgbEncoding(state.settings.encoding, this.encodeSrgb);
  }

  applySettings(): void {
    if (this.destroyed || this.starting) return;
    this.aiFailed = false; // a settings change is the retry point after a failed AI pipeline build
    this.aiError = null;
    this.writeUniforms();
    this.renderOnce();
  }

  // --- rendering ---------------------------------------------------------

  /**
   * (Re-)registers the per-frame callback. A site that swaps the video's source (YouTube moving to the next video in the same tab) can leave the
   * callback dead in some browsers, which freezes the canvas (black) while the hidden video keeps playing its audio.
   */
  rearmFrameCallback(): void {
    if (this.destroyed || this.starting) return;
    this.pump.arm();
  }

  /** The source changed (a new video loads into this element): start from clean per-video state and make sure frames keep coming. */
  onSourceChange = (): void => {
    if (this.destroyed || this.starting) return;
    this.hdrProbeCount = 0;
    this.hdrProbeSrc = ''; // probe the new source's colour space on its first frame
    this.resetPrev = true;
    this.resetStats = true;
    this.rearmFrameCallback();
    this.resyncPending = true; // redo placement and the canvas on the new video's first frame, once the site has laid it out
    this.renderOnce();
  };

  /**
   * What a resize does, without needing one: recreate the canvas's drawing buffer, recompute the placement and layout, and draw. A video switch inside one element
   * can leave the canvas stale (wrong place or an old buffer) until the video is resized, which shows as black video with audio.
   */
  resync(): void {
    if (this.destroyed || this.starting) return;
    // oxlint-disable-next-line no-self-assign -- assigning width resets the drawing buffer
    this.canvas.width = this.canvas.width;
    this.styleKey = '';
    this.ensurePlaced();
    this.updateLayout();
    this.writeUniforms();
    this.renderOnce();
  }

  /**
   * Called from the page scan (every couple of seconds): a playing video whose frame callback has been silent for a while gets it re-armed and
   * redrawn, so a stalled overlay recovers by itself instead of needing the extension toggled.
   */
  watchdog(): void {
    // Offscreen (scrolled away) the browser stops delivering frame callbacks on purpose, so silence there is not a stall: leave the page alone.
    if (this.destroyed || this.starting || this.suspended || document.hidden || !this.visible) return;
    const video = this.video;
    if (video.paused || video.ended || video.readyState < 2 || !video.videoWidth) return;
    if (performance.now() - this.lastFrameStamp < FRAME_STALL_MS) return;
    console.warn('[Universal HDR] video frame callbacks stalled; re-arming');
    this.lastFrameStamp = performance.now();
    this.rearmFrameCallback();
    this.resetPrev = true;
    this.resetStats = true;
    this.resync();
  }

  onFrame(): void {
    if (this.destroyed) return;
    this.pump.next(); // no-op offscreen: the visibility observer restarts it
    this.frames += 1;
    const now = performance.now();
    this.lastFrameStamp = now;
    if (this.resyncPending) {
      this.resyncPending = false;
      this.resync();
    }
    if (now - this.fpsStamp >= 1000) {
      this.fps = Math.round((this.frames * 1000) / (now - this.fpsStamp));
      this.frames = 0;
      this.fpsStamp = now;
    }
    if (now - this.placeStamp >= PLACE_CHECK_MS) {
      // Catches position-only moves that ResizeObserver does not report.
      this.placeStamp = now;
      this.ensurePlaced();
    }
    this.render();
  }

  renderOnce(): void {
    if (this.destroyed || this.starting) return;
    this.render();
  }

  render(): void {
    try {
      this.draw();
    } catch (err) {
      const msg = errMessage(err);
      console.warn('[Universal HDR] render failed:', msg);
      this.destroy('render error: ' + msg, true);
    }
  }

  /** No frame is drawn (paused drawing, offscreen, bypassed): the previous frame and the scene stats go stale, so the next frame starts fresh. */
  private skipFrame(): void {
    this.cleanRanLast = false;
    this.statsRanLast = false;
    this.aiRanLast = false;
    this.microRanLast = false;
  }

  draw(): void {
    if (this.destroyed || this.starting) return;
    if (this.suspended || !this.visible) {
      this.skipFrame();
      return;
    }
    const video = this.video;
    const res = this.res;
    if (!res || !this.ctx) return;

    if (video.mediaKeys) {
      this.destroy('DRM-protected (EME)', true);
      return;
    }
    if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;

    // Recompute layout when the video's intrinsic size changes.
    if (this.lastVW !== video.videoWidth || this.lastVH !== video.videoHeight) {
      this.lastVW = video.videoWidth;
      this.lastVH = video.videoHeight;
      this.updateLayout();
      this.writeUniforms();
    }

    this.detectSourceHdr(video);
    if (this.sourceBypass) {
      this.skipFrame();
      return;
    }

    let canvasTexture: GPUTexture;
    let canvasView: GPUTextureView;
    try {
      canvasTexture = this.ctx.getCurrentTexture();
      canvasView = canvasTexture.createView();
    } catch (err) {
      this.destroy('canvas error: ' + errMessage(err), true);
      return;
    }

    const g = res.g;
    const device = g.device;
    const L = this.layout;
    const encoder = device.createCommandEncoder({ label: 'uhdr-frame' });

    if (L.w <= 0 || L.h <= 0) {
      encoder
        .beginRenderPass({
          colorAttachments: [{ view: canvasView, loadOp: 'clear', storeOp: 'store', clearValue: CLEAR_BLACK }],
        })
        .end();
      device.queue.submit([encoder.finish()]);
      return;
    }

    let external: GPUExternalTexture;
    try {
      external = device.importExternalTexture({ source: video });
    } catch (err) {
      const name = err && (err as { name?: unknown }).name;
      if (name === 'SecurityError') this.destroy('cross-origin video (no CORS)', true);
      else this.destroy('importExternalTexture failed: ' + errMessage(err), true);
      return;
    }

    const mid = res.ensureMid(L.w, L.h);
    const { cleanActive, adaptActive } = this.prepareStages(res);
    const timer = g.timer && g.timer.free ? g.timer : null;
    // The external texture is only valid within this task: the passes that read it get fresh bind groups every frame.
    const source = cleanActive ? this.encodeClean(encoder, res, external, timer) : res.dummyView;
    const up = this.chooseUpscaler(g);
    this.encodeUpscale(encoder, res, up, mid.view, external, source, cleanActive);
    this.encodeToneLut(encoder, res);
    if (adaptActive) {
      const cp = encoder.beginComputePass({ label: 'uhdr-analyze' });
      cp.setBindGroup(0, mid.bindGroupCompute);
      cp.setPipeline(g.histPipeline);
      cp.dispatchWorkgroups(1);
      cp.setPipeline(g.statsPipeline);
      cp.dispatchWorkgroups(1);
      cp.end();
    }
    const passB = encoder.beginRenderPass({
      colorAttachments: [{ view: canvasView, loadOp: 'clear', storeOp: 'store', clearValue: CLEAR_BLACK }],
      ...(timer ? { timestampWrites: timer.writes('final') } : {}),
    });
    passB.setPipeline(g.finalPipeline);
    passB.setBindGroup(0, mid.bindGroupFinal);
    passB.draw(3);
    passB.end();

    timer?.resolve(encoder);
    const probed = res.probe?.copy(encoder, canvasTexture, L) ?? false;
    device.queue.submit([encoder.finish()]);
    timer?.read(cleanActive);
    if (probed) res.probe?.read();

    if (cleanActive) {
      res.cleanIdx = res.cleanIdx === 0 ? 1 : 0; // this frame's output becomes next frame's prev
      this.resetPrev = false;
    }
    if (adaptActive) this.resetStats = false;
    this.cleanRanLast = cleanActive;
    this.statsRanLast = adaptActive;
    this.aiRanLast = up.kind === 'ai';
    this.microRanLast = up.kind === 'micro';
  }

  /**
   * Which optional stages run this frame, following the uniforms actually uploaded (the shader's single source of truth), and the
   * bookkeeping they need first: clean-up textures at source size, the reset flags and the time since the last scene analysis.
   */
  private prepareStages(res: FrameResources): { cleanActive: boolean; adaptActive: boolean } {
    const u = this.uniforms;
    const video = this.video;
    const cleanActive = (u[U.CLEANUP] as number) > 0;
    const adaptActive =
      (u[U.ADAPTIVE] as number) > 0 && (u[U.HDR] as number) > 0.5 && (u[U.HDR_AVAILABLE] as number) > 0.5;
    if (cleanActive) {
      // Fresh textures hold no previous frame, and neither do kept ones after skipped frames.
      if (res.ensureClean(video.videoWidth, video.videoHeight) || !this.cleanRanLast) this.resetPrev = true;
    } else if (res.clean) {
      res.releaseClean();
    }
    if (adaptActive) {
      if (!this.statsRanLast) this.resetStats = true;
      const t = performance.now();
      this.statsDt = this.statsRanLast && this.statsStamp > 0 ? Math.min((t - this.statsStamp) / 1000, 0.25) : 0;
      this.statsStamp = t;
    }
    // Re-upload when the reset flags changed or (adaptive on) every analysis, since the frame interval changes.
    if (adaptActive || u[U.RESET_PREV] !== (this.resetPrev ? 1 : 0) || u[U.RESET_STATS] !== (this.resetStats ? 1 : 0))
      this.writeUniforms();
    return { cleanActive, adaptActive };
  }

  /** Pass 0, source clean-up: writes this frame's cleaned source (read by the upscale) from the video and the previous cleaned frame. */
  private encodeClean(
    encoder: GPUCommandEncoder,
    res: FrameResources,
    external: GPUExternalTexture,
    timer: GpuTimer | null,
  ): GPUTextureView {
    const clean = res.clean;
    if (!clean) throw new Error('clean textures missing'); // prepareStages created them
    const cur = clean.views[res.cleanIdx];
    const prev = clean.views[res.cleanIdx === 0 ? 1 : 0];
    const g = res.g;
    const bindGroup = g.device.createBindGroup({
      label: 'uhdr-clean-bg',
      layout: g.layoutClean,
      entries: [
        { binding: 0, resource: { buffer: res.uniformBuffer } },
        { binding: 2, resource: external },
        { binding: 6, resource: prev },
      ],
    });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: cur, loadOp: 'clear', storeOp: 'store', clearValue: CLEAR_BLACK }],
      ...(timer ? { timestampWrites: timer.writes('clean') } : {}),
    });
    pass.setPipeline(g.cleanPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    return cur;
  }

  /**
   * What upscales this frame (preset -> model, see resolvePreset). The AI and Lite pipelines are built lazily, once per device: until
   * they exist, or when building them failed, plain EASU runs. Only while upscaling by more than 1.3x (aiWanted).
   */
  private chooseUpscaler(g: GpuState): Upscale {
    const video = this.video;
    const L = this.layout;
    const settings = state.settings;
    const srcKey = `${video.videoWidth}x${video.videoHeight}`;
    if (srcKey !== this.lastSrcKey) {
      // a different video: Auto starts fresh instead of keeping the previous video's tier
      this.lastSrcKey = srcKey;
      this.lastTier = 'low';
    }
    const cropU = L.u1 - L.u0;
    const cropV = L.v1 - L.v0;
    const resolved = resolvePreset(settings.preset, {
      vsr: settings.vsr,
      dstW: L.w,
      dstH: L.h,
      srcW: video.videoWidth,
      srcH: video.videoHeight,
      cropU,
      cropV,
      fps: video.paused ? 30 : this.fps,
      power: state.power,
      prev: this.lastTier,
      prevScale: this.lastScale,
    });
    this.lastScale = Math.min(L.w / (video.videoWidth * cropU), L.h / (video.videoHeight * cropV));
    this.resolved = resolved;
    this.lastTier = resolved.tier;
    if (!aiWanted(resolved.upscaler, settings.vsr, L.w, L.h, video.videoWidth, video.videoHeight, cropU, cropV))
      return { kind: 'easu' };
    if (resolved.upscaler === 'micro') {
      const micro = g.micro.get(MICRO_MODEL.hid);
      if (micro) return { kind: 'micro', micro };
      if (!g.microPending.has(MICRO_MODEL.hid)) this.build('MicroSR', () => ensureMicro(g, MICRO_MODEL));
      return { kind: 'easu' };
    }
    const model = aiModel(resolved.model);
    const ai = g.ai.get(aiShape(model));
    if (ai) return { kind: 'ai', ai, model };
    if (!g.aiPending.has(aiShape(model))) this.build('AI', () => ensureAi(g, model));
    return { kind: 'easu' };
  }

  /** Starts a lazy pipeline build (unless one already failed for this overlay) and draws again once it is ready. */
  private build(what: string, start: () => Promise<void>): void {
    if (this.aiFailed) return;
    start().then(
      () => this.renderOnce(),
      (err: unknown) => {
        this.aiFailed = true;
        this.aiError = errMessage(err);
        console.warn(`[Universal HDR] ${what} upscaler unavailable:`, this.aiError);
      },
    );
  }

  /** The upscale into the destination-size target: the AI network plus its resample, the Lite pass, or EASU. */
  private encodeUpscale(
    encoder: GPUCommandEncoder,
    res: FrameResources,
    up: Upscale,
    target: GPUTextureView,
    external: GPUExternalTexture,
    source: GPUTextureView,
    cleanActive: boolean,
  ): void {
    const g = res.g;
    const video = this.video;
    if (up.kind !== 'ai' && res.ai.ready) res.ai.release();
    if (up.kind === 'ai') {
      // The network output only depends on the frame, the model and the clean-up output, not on the tone uniforms: a re-render of the same
      // frame (paused video: settings, resize, seek to the same time) keeps it and only redoes the resample and the final pass.
      // Clean-up writes a new texture every draw, so it never skips.
      const aiKey = `${up.model.id}|${video.videoWidth}x${video.videoHeight}|${video.currentTime}`;
      if (cleanActive || !this.aiRanLast || !res.ai.ready || aiKey !== this.aiKey) {
        res.ai.encode(
          encoder,
          g,
          up.ai,
          up.model,
          res.uniformBuffer,
          external,
          source,
          video.videoWidth,
          video.videoHeight,
        );
        this.aiKey = aiKey;
      }
      res.ai.resample(encoder, g, up.ai, target, res.uniformBuffer, external, source);
      return;
    }
    if (up.kind === 'micro') {
      microPass(encoder, g, up.micro, target, res.uniformBuffer, external, source);
      return;
    }
    const bindGroup = g.device.createBindGroup({
      label: 'uhdr-easu-bg',
      layout: g.layoutEasu,
      entries: [
        { binding: 0, resource: { buffer: res.uniformBuffer } },
        { binding: 1, resource: g.sampler },
        { binding: 2, resource: external },
        { binding: 5, resource: source },
      ],
    });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: CLEAR_BLACK }],
    });
    pass.setPipeline(g.easuPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
  }

  /** Tone-map LUT: rebuilt only when what it depends on changes (saturation, strength, HDR flag), not with the per-frame scene adaptation. */
  private encodeToneLut(encoder: GPUCommandEncoder, res: FrameResources): void {
    const u = this.uniforms;
    const key = `${u[U.SATURATION]}|${u[U.HDR_STRENGTH]}|${(u[U.HDR] as number) > 0.5 && (u[U.HDR_AVAILABLE] as number) > 0.5}`;
    if (key === res.toneLutKey) return;
    const pass = encoder.beginComputePass({ label: 'uhdr-tonelut' });
    pass.setPipeline(res.g.toneLutPipeline);
    pass.setBindGroup(0, res.toneLutBindGroup);
    const groups = Math.ceil(TONE_LUT_SIZE / 4);
    pass.dispatchWorkgroups(groups, groups, groups);
    pass.end();
    res.toneLutKey = key;
  }

  // Detects a native HDR source (PQ / HLG transfer) via the decoded frame's color space.
  // Re-checked on size change and every ~2s of frames (cheap; VideoFrame wraps the decoded frame).
  detectSourceHdr(video: HTMLVideoElement): void {
    this.hdrProbeCount += 1;
    if (this.hdrProbeCount % 120 !== 1 && this.hdrProbeSrc === video.currentSrc) return;
    if (typeof VideoFrame !== 'function') return;
    let frame: VideoFrame | undefined;
    try {
      frame = new VideoFrame(video);
      this.hdrProbeSrc = video.currentSrc; // remembered only once the probe worked, so a failed one is retried on the next frame
      // DOM typings omit the HDR transfers 'pq' / 'hlg', so widen to string.
      const t = (frame.colorSpace && frame.colorSpace.transfer) as string | null | undefined;
      const hdr = t === 'pq' || t === 'hlg';
      this.sourceTransfer = t || null;
      if (hdr !== this.sourceHdr) {
        this.sourceHdr = hdr;
        this.setSourceBypass(hdr);
        this.writeUniforms();
      }
      this.hdrProbeFails = 0;
    } catch {
      // No frame yet (a source just changed) or an unsupported source (e.g. tainted): keep the previous answer; after a few tries stop asking until the next re-probe.
      if (++this.hdrProbeFails >= 5) this.hdrProbeSrc = video.currentSrc;
    } finally {
      if (frame) frame.close();
    }
  }

  setSourceBypass(on: boolean): void {
    if (on === this.sourceBypass) return;
    this.sourceBypass = on;
    if (on) {
      this.restoreVideo();
      this.applyCanvasStyle();
    } else if (!this.suspended) {
      this.updateControlsMode();
      this.applyCanvasStyle();
      this.updateLayout();
      this.renderOnce();
    } else {
      this.applyCanvasStyle();
    }
  }

  /** Why a fixed AI preset is selected but not running (or Auto's AI failed); null when it runs or is not selected. */
  private upscalerNote(): string | null {
    const r = this.resolved;
    const auto = state.settings.preset === 'auto';
    if (
      this.aiRanLast ||
      this.microRanLast ||
      !r ||
      (r.upscaler === 'easu' && (auto || state.settings.preset === 'low'))
    )
      return null;
    if (this.aiError) return `AI unavailable, using EASU: ${this.aiError}`;
    if (auto) return null;
    if (!state.settings.vsr) return 'AI needs upscaling turned on';
    return 'AI only runs when the video is upscaled by more than 1.3x (using EASU now)';
  }

  /** The status line for the upscaler (see upscalerStatus). */
  private upscalerLabel(): string {
    return upscalerStatus(this.resolved, state.settings.preset, this.aiRanLast || this.microRanLast, !!this.aiError);
  }

  status(): OverlayStatus {
    let st = 'running';
    if (this.suspended) st = 'suspended (video fullscreen)';
    else if (this.sourceBypass) st = 'bypassed (native HDR source)';
    else if (!this.visible) st = 'offscreen';
    else if (this.video.paused) st = 'paused';
    return {
      w: this.canvas.width,
      h: this.canvas.height,
      srcW: this.video.videoWidth,
      srcH: this.video.videoHeight,
      fps: this.video.paused ? 0 : this.fps,
      state: st,
      hdrAvailable: this.hdrAvailable,
      toneMapping: this.toneModeOk,
      sourceHdr: this.sourceHdr,
      sourceTransfer: this.sourceTransfer || null,
      colorSpace: this.encodeSrgb ? 'srgb (fallback)' : 'srgb-linear',
      encoding: this.useSrgbEncoding() ? 'sRGB curve' : 'linear',
      upscalerNote: this.upscalerNote(),
      upscaler: this.upscalerLabel(),
      hdrOn: !!state.settings.hdr,
      vsrOn: !!state.settings.vsr,
      tier: this.resolved && (this.aiRanLast || this.microRanLast) ? this.resolved.tier : 'low',
      adaptive: this.uniforms[U.ADAPTIVE] as number,
      cleanup: this.uniforms[U.CLEANUP] as number,
      ...(this.res?.probe ? { probe: this.res.probe.values } : {}),
    };
  }
}
