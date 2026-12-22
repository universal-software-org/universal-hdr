// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { errMessage } from '../shared/errors';
import type { OverlayStatus } from '../shared/types';
import { aiFits } from './ai';
import type { AiGpu } from './ai';
import { MICRO_MODEL, aiModel } from './aimodels';
import { aiWanted } from './aimath';
import { UpscalerPolicy } from './upscalerpolicy';
import { upscalerNote, upscalerStatus } from './upscalerstatus';
import type { AiModel } from './aimodels';
import { cappedCanvasSize, emptyLayout, fitLayout } from './fit';
import { FramePump } from './framepump';
import { aiBuildKey, ensureAi, ensureMicro, getGPU, microBuildKey } from './gpu';
import type { GpuState } from './gpu';
import type { GpuTimer } from './gputimer';
import { microPass } from './micro';
import { B } from './bindings';
import { fullscreenPass, CLEAR_BLACK } from './pass';
import { probeRequested } from './probe';
import type { MicroGpu } from './micro';
import { COPY_ID, releaseVideo } from './claim';
import { CanvasPlacement, VideoHider, removeStaleCanvases } from './placement';
import { FrameResources, TONE_LUT_SIZE } from './resources';
import { SourceProbe } from './sourceprobe';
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
import { UNIFORM_FLOATS, U, packUniforms } from './uniforms';
import type { Layout } from './uniforms';

/** Frames in a row whose video frame could not be imported (Chromium's player had none to hand out) before giving up. */
const MAX_MISSED_IMPORTS = 120;
/** Frames submitted and not yet finished by the GPU that hold the next one back: a GPU slower than the video drops frames instead of queueing them. */
const MAX_FRAMES_IN_FLIGHT = 2;
/** A second device loss within this long destroys the overlay (a GPU that keeps failing); a later one is recovered from like the first. */
export const DEVICE_LOSS_WINDOW_MS = 60_000;
/** Minimum interval between Adaptive HDR scene analyses (smoothing tau is 200 ms, so ~10 Hz is indistinguishable while skipping most compute passes). */
const STATS_INTERVAL_MS = 100;

/** Where an overlay is in its life: being set up (start), drawing, or gone for good (destroy). */
type Phase = 'starting' | 'running' | 'destroyed';

/** What the previous frames did, which decides what the next one may reuse and what the shader must start afresh. */
class FrameHistory {
  /** The scene analysis ran last frame, so its smoothed stats are current. */
  statsRan = false;
  aiRan = false;
  /** The Lite (MicroSR) pass replaced EASU last frame. */
  microRan = false;
  /** The shader snaps the scene stats on the next analysis instead of smoothing. */
  resetStats = true;
  /** Seconds between the last two scene analyses (frame-rate independent smoothing), and when the last one ran. */
  statsDt = 0;
  statsStamp = 0;
  /** Model, size and media time of the frame whose network output is in the AI feature maps. */
  aiKey = '';

  /** No frame was drawn: what the last one left behind is stale. */
  skipped(): void {
    this.statsRan = false;
    this.aiRan = false;
    this.microRan = false;
  }

  /** A new source, a seek, a new device or freed textures: nothing from earlier frames applies. */
  restart(): void {
    this.skipped();
    this.resetStats = true;
    this.aiKey = '';
  }
}

/** What upscales a frame. */
type Upscale = { kind: 'easu' } | { kind: 'micro'; micro: MicroGpu } | { kind: 'ai'; ai: AiGpu; model: AiModel };

export class Overlay {
  readonly video: HTMLVideoElement;
  readonly canvas: HTMLCanvasElement;
  private ctx: GPUCanvasContext | null = null;
  /** The GPU objects of this overlay on the current device (null before the first init and after a device loss or destroy). */
  private res: FrameResources | null = null;
  /** Submitted frames the GPU has not finished (see MAX_FRAMES_IN_FLIGHT); zeroed when the device is replaced. */
  private inFlight = 0;
  private readonly uniforms = new Float32Array(UNIFORM_FLOATS);
  private readonly hist = new FrameHistory();
  private readonly policy = new UpscalerPolicy();
  /** The lazy build (buildKey) of the upscaler the last frame wanted, '' for EASU: its failure is the status note. */
  private wantedBuild = '';
  /** The last frame wanted the AI upscaler, but the video is beyond the device's limits for it (aiFits). */
  private tooLarge = false;

  private phase: Phase = 'starting';
  /** A frame has been drawn since start: until then the video stays visible (its poster or first frame) and the canvas hidden. */
  private hasPicture = false;
  /** Frames in a row whose import found no current video frame. */
  private missedImports = 0;
  private suspended = false; // native video fullscreen
  private visible = true;
  /** When the GPU device was last lost (0 = never): a second loss soon after gives up instead of looping on a failing GPU. */
  private lastDeviceLoss = 0;
  private hdrAvailable = false;
  private toneModeOk = false;
  private encodeSrgb = false;

  private readonly pump: FramePump;
  private lastFrameStamp = performance.now(); // when onFrame last ran (the watchdog re-arms the callback if it stops)
  private lastFrameMediaTime = -1; // the video's currentTime then
  private lastFrameKey = ''; // and its playingKey()
  private frames = 0;
  private fps = 0;
  private fpsStamp = performance.now();

  private readonly placement: CanvasPlacement;
  private readonly hider: VideoHider;
  private readonly source = new SourceProbe();

  private lastVW = 0;
  private lastVH = 0;
  /** Full device-pixel size of the video's box; without VSR the canvas backing store is capped to native video resolution. */
  private displayW = 1;
  private displayH = 1;
  /** Deferred canvas backing-store resize, applied right before getCurrentTexture() so a skipped draw never flashes black. */
  private pendingW = 0;
  private pendingH = 0;
  /** A draw was skipped while in-flight frames were full; retry once the GPU finishes one. */
  private needsRedraw = false;
  private resyncPending = false;
  private placeStamp = 0;
  private hover = false; // pointer over a video with native controls
  private readonly layout: Layout = emptyLayout({ x: 0, y: 0, w: 0, h: 0, u0: 0, v0: 0, u1: 1, v1: 1 });

  // Native HDR (PQ / HLG) source: the browser already plays it as HDR, so the overlay steps aside (video shown, canvas hidden)
  // instead of upscaling the browser's tone-mapped SDR version of it.
  private sourceBypass = false;

  private resizeObserver: ResizeObserver | null = null;
  private intersectionObserver: IntersectionObserver | null = null;

  get destroyed(): boolean {
    return this.phase === 'destroyed';
  }

  get starting(): boolean {
    return this.phase === 'starting';
  }

  constructor(video: HTMLVideoElement) {
    this.video = video;
    this.pump = new FramePump(
      video,
      () => this.onFrame(),
      () => this.visible,
    );
    this.canvas = document.createElement('canvas');
    this.canvas.setAttribute('data-uhdr', COPY_ID); // found by restoreLeftovers; the id tells another copy whose it is
    this.hider = new VideoHider(video, () => this.placement.apply(this.showsPicture()));
    this.placement = new CanvasPlacement(video, this.canvas, this.hider);
  }

  /** Nothing from earlier frames applies any more: what FrameHistory keeps, and the frame the AI upscaler compares with. */
  private restartHistory(): void {
    this.hist.restart();
    this.res?.ai.resetTemporal();
  }

  // lifecycle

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
      removeStaleCanvases(video);
      video.after(this.canvas);
      const dpr = window.devicePixelRatio || 1;
      this.displayW = Math.max(1, Math.min(MAX_DIM, Math.round(this.placement.cssW * dpr)));
      this.displayH = Math.max(1, Math.min(MAX_DIM, Math.round(this.placement.cssH * dpr)));
      const [initW, initH] = this.targetCanvasSize();
      this.canvas.width = initW;
      this.canvas.height = initH;

      await this.initGPU();
      if (this.destroyed) return;

      this.attachObservers();
      this.phase = 'running';
      this.present();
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
    // The context only goes away in destroy(), checked above; throwing makes the caller destroy the overlay, so the video is never left hidden.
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
    this.restartHistory();
  }

  refreshHdrAvailable(): void {
    const displayHdr = hdrQuery ? hdrQuery.matches : true;
    this.hdrAvailable = this.toneModeOk && displayHdr;
  }

  onHdrChange = (): void => {
    this.refreshHdrAvailable();
    this.applySettings();
  };

  private applyCanvasStyle(): void {
    this.placement.apply(this.showsPicture());
  }

  ensurePlaced(): void {
    if (this.destroyed || this.starting) return;
    this.placement.keepPlaced(this.showsPicture());
  }

  attachObservers(): void {
    const video = this.video;

    this.resizeObserver = new ResizeObserver((entries) => this.onResize(entries));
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
        this.res?.releaseFrameSized(); // its GPU memory, until it is back on screen
        this.restartHistory(); // nothing of the freed frames carries over
      } else if (this.visible && !was) {
        this.pump.arm();
        this.lastFrameStamp = performance.now(); // give the callback time to resume before the watchdog looks
        this.renderOnce();
      }
    });
    this.intersectionObserver.observe(video);

    this.hider.watch();

    for (const [target, type, handler] of this.eventBindings()) target.addEventListener(type, handler);
  }

  /** The video's box changed: the canvas follows its size in device pixels. */
  private onResize(entries: ResizeObserverEntry[]): void {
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
    this.displayW = Math.max(1, Math.min(MAX_DIM, Math.round(w)));
    this.displayH = Math.max(1, Math.min(MAX_DIM, Math.round(h)));
    this.queueCanvasSize();
    this.applyCanvasStyle();
    this.updateLayout();
    this.writeUniforms();
    this.renderOnce();
  }

  /**
   * Desired canvas backing-store size: full display device pixels when upscaling (VSR on), or capped to native video
   * pixel density per CSS `object-fit` when VSR is off so the compositor handles display scaling in hardware.
   */
  private targetCanvasSize(): [number, number] {
    if (state.settings.vsr || !this.video.videoWidth || !this.video.videoHeight) return [this.displayW, this.displayH];
    const fit = getComputedStyle(this.video).objectFit || 'fill';
    return cappedCanvasSize({
      dispW: this.displayW,
      dispH: this.displayH,
      vw: this.video.videoWidth,
      vh: this.video.videoHeight,
      cssW: this.placement.cssW,
      cssH: this.placement.cssH,
      fit,
    });
  }

  /** Schedules a backing-store resize to be applied right before drawing, avoiding a blank flash if the draw is skipped. */
  private queueCanvasSize(): boolean {
    const [w, h] = this.targetCanvasSize();
    if (this.canvas.width === w && this.canvas.height === h) {
      this.pendingW = 0;
      this.pendingH = 0;
      return false;
    }
    this.pendingW = w;
    this.pendingH = h;
    return true;
  }

  /** Applies a queued backing-store resize once we know a frame is actually going to be drawn. */
  private flushCanvasSize(): boolean {
    if (!this.pendingW || !this.pendingH) return false;
    const w = this.pendingW;
    const h = this.pendingH;
    this.pendingW = 0;
    this.pendingH = 0;
    if (this.canvas.width === w && this.canvas.height === h) return false;
    this.canvas.width = w;
    this.canvas.height = h;
    return true;
  }

  /** Every event listener the overlay keeps while attached: one list, so attach and detach cannot drift apart. */
  private eventBindings(): [EventTarget, string, EventListener][] {
    const video = this.video;
    const bindings: [EventTarget, string, EventListener][] = [
      [video, 'seeked', this.onSeekedLike],
      [video, 'pause', this.onSeekedLike],
      [video, 'loadeddata', this.onSeekedLike],
      [video, 'emptied', this.onSeekedLike],
      [video, 'loadstart', this.onSourceChange],
      [video, 'loadedmetadata', this.onSourceChange],
      [video, 'playing', this.onPlaying],
      [video, 'encrypted', this.onEncrypted],
      [video, 'pointerenter', this.onPointer],
      [video, 'pointerleave', this.onPointer],
      [video, 'play', this.onPlayState],
      [video, 'pause', this.onPlayState],
      [document, 'fullscreenchange', this.onFullscreen],
    ];
    if (hdrQuery) bindings.push([hdrQuery, 'change', this.onHdrChange]);
    return bindings;
  }

  detachObservers(): void {
    if (this.resizeObserver) this.resizeObserver.disconnect();
    if (this.intersectionObserver) this.intersectionObserver.disconnect();
    this.hider.unwatch();
    this.resizeObserver = null;
    this.intersectionObserver = null;
    for (const [target, type, handler] of this.eventBindings()) target.removeEventListener(type, handler);
  }

  onSeekedLike = (): void => {
    this.restartHistory();
    this.renderOnce();
  };

  onEncrypted = (): void => {
    this.destroy('DRM-protected (EME)', true);
  };

  onPointer = (ev: Event): void => {
    this.hover = ev.type === 'pointerenter';
    this.present();
  };

  onPlayState = (): void => {
    this.present();
  };

  /**
   * Whether the canvas shows the picture: not before the first frame is drawn (the video shows its poster), in native fullscreen (the
   * browser shows the video itself) or for a native HDR source (the browser plays it as HDR).
   */
  private showsPicture(): boolean {
    return this.phase === 'running' && this.hasPicture && !this.suspended && !this.sourceBypass;
  }

  /**
   * The one place that decides what is seen, from the state above: the canvas, or the video, or both for native controls. The video's own
   * <video controls> are painted by the video, so opacity 0 would hide them: while hovered or paused the video shows and the canvas is clipped
   * off the bottom strip.
   */
  private present(): void {
    if (this.destroyed) return;
    const picture = this.showsPicture();
    const controls = picture && this.video.controls && (this.hover || this.video.paused);
    if (picture && !controls) this.hider.hide();
    else this.hider.restore();
    this.placement.clipBottom = controls ? Math.min(CONTROLS_STRIP_PX, Math.floor(this.placement.cssH)) : 0;
    this.applyCanvasStyle(); // writes only what changed
  }

  onFullscreen = (): void => {
    if (this.destroyed || this.starting) return;
    // The video's own root: for a video in a shadow root the document reports the shadow host instead. webkitFullscreenElement is the legacy
    // prefixed property, absent from the DOM typings.
    const root = this.video.getRootNode() as (Document | ShadowRoot) & { webkitFullscreenElement?: Element | null };
    const fsEl = root.fullscreenElement || root.webkitFullscreenElement || null;
    if (fsEl === this.video) {
      this.suspended = true;
      this.present();
    } else if (this.suspended) {
      this.suspended = false;
      this.present();
      this.updateLayout();
      this.writeUniforms();
      this.renderOnce();
    }
  };

  /** The shared device was lost (gpu.ts): drop this overlay's objects on it and start again on a new device, unless it keeps happening. */
  onDeviceLost(): void {
    if (this.destroyed || this.starting) return; // a starting overlay's own initGPU sees the loss (gpu.ts rejects a device lost during setup)
    const now = performance.now();
    const again = this.lastDeviceLoss > 0 && now - this.lastDeviceLoss < DEVICE_LOSS_WINDOW_MS;
    this.lastDeviceLoss = now;
    if (again) {
      this.destroy('GPU device lost twice within a minute', true);
      return;
    }
    this.res?.destroy(); // a no-op on the lost device, but it leaves nothing behind that refers to it
    this.res = null;
    this.inFlight = 0;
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
    this.phase = 'destroyed';
    const video = this.video;
    this.pump.cancel();
    this.detachObservers();
    this.hider.restore();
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
    releaseVideo(video);
    if (permanent) {
      failedVideos.set(video, reason);
      logFailure(video, reason);
      video.addEventListener('emptied', () => failedVideos.delete(video), { once: true });
    }
  }

  // layout

  updateLayout(): void {
    const cs = getComputedStyle(this.video);
    fitLayout(
      {
        bw: this.pendingW || this.canvas.width,
        bh: this.pendingH || this.canvas.height,
        vw: this.video.videoWidth,
        vh: this.video.videoHeight,
        cssW: this.placement.cssW,
        cssH: this.placement.cssH,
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
        sourceHdr: this.source.hdr,
        hdrAvailable: this.hdrAvailable,
        canvasSrgbFallback: this.encodeSrgb,
        resetStats: this.hist.resetStats,
        statsDt: this.hist.statsDt,
      },
      this.uniforms,
    );
    res.g.device.queue.writeBuffer(res.uniformBuffer, 0, this.uniforms);
  }

  applySettings(): void {
    if (this.destroyed || this.starting) return;
    if (this.queueCanvasSize()) this.updateLayout();
    this.writeUniforms();
    this.renderOnce();
  }

  // rendering

  /**
   * (Re-)registers the per-frame callback. A site that swaps the video's source (YouTube moving to the next video in the same tab) can leave the
   * callback dead in some browsers, which freezes the canvas (black) while the hidden video keeps playing its audio.
   */
  rearmFrameCallback(): void {
    if (this.destroyed || this.starting) return;
    this.pump.arm();
  }

  /**
   * Playback (re)started: after a pause or a stall only the frame callback needs re-arming (the history and the adaptive stats carry on), but
   * a stream switched inside the element without a load (MSE: an ad, then the programme) is a new source.
   */
  onPlaying = (): void => {
    if (this.destroyed || this.starting) return;
    if (this.playingKey() !== this.lastFrameKey) {
      this.onSourceChange();
      return;
    }
    this.rearmFrameCallback();
    this.renderOnce();
  };

  /** What tells one stream from another at a `playing` event. */
  private playingKey(): string {
    const v = this.video;
    return `${v.currentSrc}|${v.videoWidth}x${v.videoHeight}`;
  }

  /** The source changed (a new video loads into this element): start from clean per-video state and make sure frames keep coming. */
  onSourceChange = (): void => {
    if (this.destroyed || this.starting) return;
    this.source.reset(); // look at the new source's colour space on its first frame
    this.restartHistory();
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
    this.placement.invalidate();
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
    // The video did not move since the last frame (buffering at HAVE_CURRENT_DATA, or a slide show of a frame every few seconds): no frame
    // was missed.
    if (video.currentTime === this.lastFrameMediaTime) return;
    console.warn('[Universal HDR] video frame callbacks stalled; re-arming');
    this.lastFrameStamp = performance.now();
    this.rearmFrameCallback();
    this.restartHistory();
    this.resync();
  }

  onFrame(): void {
    if (this.destroyed) return;
    this.pump.next(); // no-op offscreen: the visibility observer restarts it
    this.frames += 1;
    const now = performance.now();
    this.lastFrameStamp = now;
    this.lastFrameMediaTime = this.video.currentTime;
    this.lastFrameKey = this.playingKey();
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

  draw(): void {
    if (this.destroyed || this.starting) return;
    if (this.suspended || !this.visible) {
      this.hist.skipped(); // the previous frame and the scene stats go stale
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
      this.queueCanvasSize();
      this.updateLayout();
      this.writeUniforms();
    }

    this.detectSourceHdr(video);
    if (this.sourceBypass) {
      this.hist.skipped(); // the previous frame and the scene stats go stale
      return;
    }

    // The GPU is behind: this frame is dropped, and what the last drawn frame left behind (previous frame, network output) still holds.
    // Only retry once the GPU catches up if a resize is waiting (e.g. VSR toggle on a paused video).
    if (this.inFlight >= MAX_FRAMES_IN_FLIGHT) {
      if (this.pendingW) this.needsRedraw = true;
      return;
    }

    const g = res.g;
    const device = g.device;
    const L = this.layout;

    // Imported before the canvas is resized or its texture is taken: a frame skipped here leaves the last picture up instead of a blank canvas.
    let external: GPUExternalTexture | null = null;
    if (L.w > 0 && L.h > 0) {
      const imported = this.importVideoFrame(device);
      if (imported === 'abort') return;
      external = imported;
    }

    if (this.flushCanvasSize()) {
      this.updateLayout();
      this.writeUniforms();
    }
    this.needsRedraw = false;

    let canvasTexture: GPUTexture;
    let canvasView: GPUTextureView;
    try {
      canvasTexture = this.ctx.getCurrentTexture();
      canvasView = canvasTexture.createView();
    } catch (err) {
      this.destroy('canvas error: ' + errMessage(err), true);
      return;
    }

    if (!external) {
      const encoder = device.createCommandEncoder({ label: 'uhdr-frame' });
      encoder
        .beginRenderPass({
          colorAttachments: [{ view: canvasView, loadOp: 'clear', storeOp: 'store', clearValue: CLEAR_BLACK }],
        })
        .end();
      device.queue.submit([encoder.finish()]);
      return;
    }

    const { adaptActive, up } = this.encodeFrame(res, external, canvasTexture, canvasView);

    if (adaptActive) this.hist.resetStats = false;
    if (!this.hasPicture) {
      this.hasPicture = true;
      this.present();
    }
    this.hist.statsRan = adaptActive;
    this.hist.aiRan = up.kind === 'ai';
    this.hist.microRan = up.kind === 'micro';
  }

  /** Records and submits one frame: direct single-pass HDR when VSR is off, or upscale + final pass when VSR is on. */
  private encodeFrame(
    res: FrameResources,
    external: GPUExternalTexture,
    canvasTexture: GPUTexture,
    canvasView: GPUTextureView,
  ): { adaptActive: boolean; up: Upscale } {
    const g = res.g;
    const device = g.device;
    const L = this.layout;
    const encoder = device.createCommandEncoder({ label: 'uhdr-frame' });
    const { adaptActive, runStats } = this.prepareStages();
    const timer = g.timer && g.timer.free ? g.timer : null;
    const direct = !state.settings.vsr;
    let up: Upscale = { kind: 'easu' };

    if (direct) {
      res.releaseMid();
      res.micro.release();
      if (res.ai.ready) res.ai.release();
      this.wantedBuild = '';
      this.tooLarge = false;
      this.encodeToneLut(encoder, res);
      if (runStats) this.encodeThumbStats(encoder, res, external);
      const finalBg = device.createBindGroup({
        label: 'uhdr-final-direct-bg',
        layout: g.layoutFinalDirect,
        entries: [
          { binding: B.UNIFORMS, resource: { buffer: res.uniformBuffer } },
          { binding: B.SAMPLER, resource: g.sampler },
          { binding: B.EXTERNAL, resource: external },
          { binding: B.STATS, resource: { buffer: res.statsBuffer } },
          { binding: B.TONE_LUT, resource: res.toneLutView },
        ],
      });
      fullscreenPass(encoder, {
        targets: [canvasView],
        pipeline: g.finalDirectPipeline,
        bindGroup: finalBg,
        timestampWrites: timer?.writes('final'),
      });
    } else {
      up = this.chooseUpscaler(g);
      if (up.kind === 'ai') {
        // No destination-size texture: the final pass upscales as it draws.
        res.releaseMid();
        res.micro.release();
        this.encodeNetwork(encoder, res, up, external, timer);
        this.encodeToneLut(encoder, res);
        // The scene analysis reads the source thumbnail, as on the direct path.
        if (runStats) this.encodeThumbStats(encoder, res, external);
        res.ai.final(encoder, g, up.ai, canvasView, res, timer?.writes('final'));
      } else if (up.kind === 'micro' && up.micro.fast) {
        // Only the luma is upscaled into a texture, a quarter of the bytes of `mid`; the final pass adds the chroma as it draws.
        res.releaseMid();
        if (res.ai.ready) res.ai.release();
        const { videoWidth: w, videoHeight: h } = this.video;
        res.micro.encode(encoder, g, up.micro.fast, external, res.uniformBuffer, w, h, L.w, L.h, timer);
        this.encodeToneLut(encoder, res);
        if (runStats) this.encodeThumbStats(encoder, res, external);
        res.micro.final(encoder, g, up.micro.fast, canvasView, res, timer?.writes('final'));
      } else {
        res.micro.release();
        const mid = res.ensureMid(L.w, L.h);
        this.encodeUpscale(encoder, res, up, mid.view, external, timer);
        this.encodeToneLut(encoder, res);
        if (runStats) this.encodeStats(encoder, res, mid.bindGroupCompute);
        fullscreenPass(encoder, {
          targets: [canvasView],
          pipeline: g.finalPipeline,
          bindGroup: mid.bindGroupFinal,
          timestampWrites: timer?.writes('final'),
        });
      }
    }

    timer?.resolve(encoder);
    const probed = res.probe?.copy(encoder, canvasTexture, L) ?? false;
    device.queue.submit([encoder.finish()]);
    this.trackSubmitted(device);
    timer?.read();
    if (probed) res.probe?.read();
    return { adaptActive, up };
  }

  /**
   * The video's current frame as an external texture. 'abort' when this frame is not drawn: the overlay was destroyed for a failure that
   * will not pass, or Chromium has no frame yet and a later one usually does.
   */
  private importVideoFrame(device: GPUDevice): GPUExternalTexture | 'abort' {
    try {
      const external = device.importExternalTexture({ source: this.video });
      this.missedImports = 0;
      return external;
    } catch (err) {
      const name = err && (err as { name?: unknown }).name;
      if (name === 'SecurityError') {
        this.destroy('cross-origin video (no CORS)', true);
        return 'abort';
      }
      // Chromium throws OperationError while its player holds no current frame ("doesn't have back resource"), seen on
      // Gemini's videos; a later frame usually has one.
      if (name === 'OperationError' && ++this.missedImports < MAX_MISSED_IMPORTS) {
        this.hist.skipped();
        return 'abort';
      }
      this.destroy('importExternalTexture failed: ' + errMessage(err), true);
      return 'abort';
    }
  }

  private trackSubmitted(device: GPUDevice): void {
    this.inFlight += 1;
    const done = (): void => {
      if (this.res?.g.device !== device) return;
      this.inFlight = Math.max(0, this.inFlight - 1);
      if (this.needsRedraw && !this.destroyed) {
        this.needsRedraw = false;
        this.renderOnce();
      }
    };
    device.queue.onSubmittedWorkDone().then(done, done);
  }

  /**
   * Whether the scene analysis is active and due on this frame, following the uniforms actually uploaded (the shader's single source of
   * truth), and the bookkeeping it needs first: the reset flag and the time since the last analysis.
   */
  private prepareStages(): { adaptActive: boolean; runStats: boolean } {
    const u = this.uniforms;
    const adaptActive =
      (u[U.ADAPTIVE] as number) > 0 && (u[U.HDR] as number) > 0.5 && (u[U.HDR_AVAILABLE] as number) > 0.5;
    if (adaptActive) {
      if (!this.hist.statsRan) this.hist.resetStats = true;
      const t = performance.now();
      const runStats = this.hist.resetStats || !this.hist.statsRan || t - this.hist.statsStamp >= STATS_INTERVAL_MS;
      if (runStats) {
        this.hist.statsDt =
          this.hist.statsRan && this.hist.statsStamp > 0 ? Math.min((t - this.hist.statsStamp) / 1000, 0.25) : 0;
        this.hist.statsStamp = t;
        this.writeUniforms();
      } else if (u[U.RESET_STATS] !== 0) {
        this.writeUniforms();
      }
      return { adaptActive: true, runStats };
    }
    if (u[U.RESET_STATS] !== (this.hist.resetStats ? 1 : 0)) this.writeUniforms();
    return { adaptActive: false, runStats: false };
  }

  /**
   * What upscales this frame (preset -> model, see resolvePreset). The AI and Lite pipelines are built lazily, once per device: until
   * they exist, or when building them failed, plain EASU runs. Only while upscaling by more than 1.3x (aiWanted).
   */
  private chooseUpscaler(g: GpuState): Upscale {
    const video = this.video;
    const L = this.layout;
    const settings = state.settings;
    const cropU = L.u1 - L.u0;
    const cropV = L.v1 - L.v0;
    const resolved = this.policy.resolve(video, L, this.fps);
    this.wantedBuild = '';
    this.tooLarge = false;
    if (!aiWanted(resolved.upscaler, settings.vsr, L.w, L.h, video.videoWidth, video.videoHeight, cropU, cropV))
      return { kind: 'easu' };
    if (resolved.upscaler === 'micro') {
      const micro = g.micro.get(MICRO_MODEL.hid);
      if (micro) return { kind: 'micro', micro };
      this.build(g, microBuildKey(MICRO_MODEL), 'MicroSR', () => ensureMicro(g, MICRO_MODEL));
      return { kind: 'easu' };
    }
    const model = aiModel(resolved.model);
    const ai = g.ai.get(model.id);
    if (ai) {
      this.tooLarge = !aiFits(g.device.limits, ai, video.videoWidth, video.videoHeight);
      return this.tooLarge ? { kind: 'easu' } : { kind: 'ai', ai, model };
    }
    this.build(g, aiBuildKey(model), 'AI', () => ensureAi(g, model));
    return { kind: 'easu' };
  }

  /**
   * Starts an upscaler's lazy pipeline build, unless it is in progress or failed on this device (gpu.ts keeps both, for every overlay), and
   * draws again when it is ready. Until then the frame uses EASU.
   */
  private build(g: GpuState, key: string, what: string, start: () => Promise<void>): void {
    this.wantedBuild = key;
    if (g.builds.has(key) || g.buildFailures.has(key)) return;
    start().then(
      () => this.renderOnce(),
      (err: unknown) => {
        if (this.res?.g === g) console.warn(`[Universal HDR] ${what} upscaler unavailable:`, errMessage(err));
      },
    );
  }

  /** Why the upscaler the last frame wanted cannot run on this device: its build failed, or the video is beyond the limits. */
  private buildError(): string | null {
    if (this.tooLarge) return 'the video is too large for the GPU';
    return (this.wantedBuild && this.res?.g.buildFailures.get(this.wantedBuild)) || null;
  }

  /** The scene analysis of the picture `picture` binds (the upscaled target or the source thumbnail) into the smoothed stats. */
  private encodeStats(encoder: GPUCommandEncoder, res: FrameResources, picture: GPUBindGroup): void {
    const cp = encoder.beginComputePass({ label: 'uhdr-analyze' });
    cp.setBindGroup(0, picture);
    cp.setPipeline(res.g.histPipeline);
    cp.dispatchWorkgroups(1);
    cp.setBindGroup(0, res.statsBindGroup);
    cp.setPipeline(res.g.statsPipeline);
    cp.dispatchWorkgroups(1);
    cp.end();
  }

  /** The scene analysis without an upscaled target: of a 128x72 thumbnail of the source, drawn first. */
  private encodeThumbStats(encoder: GPUCommandEncoder, res: FrameResources, external: GPUExternalTexture): void {
    const g = res.g;
    const thumb = res.ensureThumb();
    const bindGroup = g.device.createBindGroup({
      label: 'uhdr-thumb-bg',
      layout: g.layoutEasu,
      entries: [
        { binding: B.UNIFORMS, resource: { buffer: res.uniformBuffer } },
        { binding: B.SAMPLER, resource: g.sampler },
        { binding: B.EXTERNAL, resource: external },
      ],
    });
    fullscreenPass(encoder, { targets: [thumb.view], pipeline: g.thumbPipeline, bindGroup });
    this.encodeStats(encoder, res, thumb.bindGroupCompute);
  }

  /** The AI upscaler's prepass and network for this frame, unless their output is already there. */
  private encodeNetwork(
    encoder: GPUCommandEncoder,
    res: FrameResources,
    up: Extract<Upscale, { kind: 'ai' }>,
    external: GPUExternalTexture,
    timer: GpuTimer | null,
  ): void {
    const video = this.video;
    // The network output only depends on the frame and the model, not on the tone uniforms: a re-render of the same
    // frame (paused video: settings, resize, seek to the same time) keeps it and only redoes the final pass.
    const aiKey = `${up.model.id}|${video.videoWidth}x${video.videoHeight}|${video.currentTime}`;
    if (this.hist.aiRan && res.ai.ready && aiKey === this.hist.aiKey) return;
    res.ai.encode(encoder, res.g, up.ai, external, video.videoWidth, video.videoHeight, timer);
    this.hist.aiKey = aiKey;
  }

  /** The upscale into the destination-size target: the Lite pass or EASU. */
  private encodeUpscale(
    encoder: GPUCommandEncoder,
    res: FrameResources,
    up: Exclude<Upscale, { kind: 'ai' }>,
    target: GPUTextureView,
    external: GPUExternalTexture,
    timer: GpuTimer | null,
  ): void {
    const g = res.g;
    if (res.ai.ready) res.ai.release();
    if (up.kind === 'micro' && up.micro.fragment) {
      microPass(encoder, g, up.micro.fragment, target, res.uniformBuffer, external, timer?.writes('resample'));
      return;
    }
    const bindGroup = g.device.createBindGroup({
      label: 'uhdr-easu-bg',
      layout: g.layoutEasu,
      entries: [
        { binding: B.UNIFORMS, resource: { buffer: res.uniformBuffer } },
        { binding: B.SAMPLER, resource: g.sampler },
        { binding: B.EXTERNAL, resource: external },
      ],
    });
    fullscreenPass(encoder, {
      targets: [target],
      pipeline: g.easuPipeline,
      bindGroup,
      timestampWrites: timer?.writes('resample'),
    });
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

  /** A native HDR source is shown by the browser itself (bypass); the transfer also goes into the uniforms. */
  private detectSourceHdr(video: HTMLVideoElement): void {
    if (!this.source.check(video)) return;
    this.setSourceBypass(this.source.hdr);
    this.writeUniforms();
  }

  setSourceBypass(on: boolean): void {
    if (on === this.sourceBypass) return;
    this.sourceBypass = on;
    this.present();
    if (!on && !this.suspended) {
      this.updateLayout();
      this.renderOnce();
    }
  }

  status(): OverlayStatus {
    const ran = this.hist.aiRan || this.hist.microRan;
    const resolved = state.settings.vsr ? this.policy.resolved : this.policy.peek(this.video, this.layout, this.fps);
    const note = upscalerNote(resolved, state.settings.preset, state.settings.vsr, ran, this.buildError());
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
      sourceHdr: this.source.hdr,
      sourceTransfer: this.source.transfer,
      colorSpace: this.encodeSrgb ? 'srgb (fallback)' : 'srgb-linear',
      encoding: this.encodeSrgb ? 'sRGB curve' : 'linear',
      upscalerNote: note,
      upscaler: upscalerStatus(resolved, state.settings.preset, ran, !!this.buildError()),
      hdrOn: !!state.settings.hdr,
      vsrOn: !!state.settings.vsr,
      tier: resolved && (this.hist.aiRan || this.hist.microRan) ? resolved.tier : 'low',
      adaptive: this.uniforms[U.ADAPTIVE] as number,
      ...(this.res?.probe ? { probe: this.res.probe.values } : {}),
    };
  }
}
