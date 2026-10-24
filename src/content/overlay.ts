// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { errMessage } from '../shared/errors';
import type { OverlayStatus } from '../shared/types';
import { AiTextures } from './ai';
import { MICRO_MODEL, aiModel, aiShape, aiWanted, resolvePreset, upscalerStatus } from './aimath';
import type { Resolved, Tier } from './aimath';
import { FramePump } from './framepump';
import { ensureAi, ensureMicro, getGPU } from './gpu';
import type { GpuState } from './gpu';
import { microPass } from './micro';
import { parseObjectPosition, positionOffset } from './position';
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
/** Nodes per side of the tone-map LUT (the error against the exact math is measured by tools/lut-harness.mjs). */
const TONE_LUT_SIZE = 65;

export class Overlay {
  readonly video: HTMLVideoElement;
  readonly canvas: HTMLCanvasElement;
  ctx: GPUCanvasContext | null = null;
  gpu: GpuState | null = null;
  uniformBuffer: GPUBuffer | null = null;
  readonly uniforms = new Float32Array(UNIFORM_FLOATS);
  midTexture: GPUTexture | null = null;
  midView: GPUTextureView | null = null;
  midW = 0;
  midH = 0;
  bindGroupFinal: GPUBindGroup | null = null;
  bindGroupCompute: GPUBindGroup | null = null;
  histBuffer: GPUBuffer | null = null;
  statsBuffer: GPUBuffer | null = null;
  dummyTex: GPUTexture | null = null; // 1x1 stand-in for cleanTex when clean-up is off
  dummyView: GPUTextureView | null = null;
  toneLut: GPUTexture | null = null; // tone-map LUT (cs_tone_lut), rebuilt when toneLutKey changes
  toneLutView: GPUTextureView | null = null;
  toneLutBg: GPUBindGroup | null = null;
  toneLutKey = '';
  cleanTex: [GPUTexture | null, GPUTexture | null] = [null, null]; // ping-pong source-resolution textures
  cleanView: [GPUTextureView | null, GPUTextureView | null] = [null, null];
  cleanW = 0;
  cleanH = 0;
  cleanIdx = 0; // index written this frame; the other holds the previous frame
  resetPrev = true; // ignore prevTex on the next clean pass
  resetStats = true; // snap scene stats on the next analysis
  cleanRanLast = false;
  statsRanLast = false;
  statsDt = 0; // seconds between the last two scene analyses (frame-rate independent stats smoothing)
  statsStamp = 0;
  aiTex = new AiTextures(); // AI upscaler feature maps (empty unless the AI upscaler is running)
  aiRanLast = false;
  microRanLast = false; // the Lite (MicroSR) pass replaced EASU last frame
  /** Model, size and media time of the frame whose network output is in `aiTex`. */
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
  lostCount = 0;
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
  readonly layout: Layout = { x: 0, y: 0, w: 0, h: 0, u0: 0, v0: 0, u1: 1, v1: 1 };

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
    this.gpu = g;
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
    if (g.canvasFormat !== 'rgba16float') {
      // No float canvas (Firefox): plain 8-bit sRGB output, no HDR headroom.
      ctx.configure({ device, format: g.canvasFormat, alphaMode: 'opaque', colorSpace: 'srgb' });
      this.encodeSrgb = true;
    } else {
      const baseConfig = {
        device,
        format: 'rgba16float',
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

    this.uniformBuffer = device.createBuffer({
      label: 'uhdr-uniforms',
      size: UNIFORM_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.histBuffer = device.createBuffer({
      label: 'uhdr-hist',
      size: 64 * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.statsBuffer = device.createBuffer({
      label: 'uhdr-stats',
      size: 32,
      usage: GPUBufferUsage.STORAGE,
    });
    this.dummyTex = device.createTexture({
      label: 'uhdr-dummy',
      size: [1, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.dummyView = this.dummyTex.createView();
    this.toneLut = device.createTexture({
      label: 'uhdr-tonelut',
      size: [TONE_LUT_SIZE, TONE_LUT_SIZE, TONE_LUT_SIZE],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.toneLutView = this.toneLut.createView();
    this.toneLutBg = device.createBindGroup({
      label: 'uhdr-tonelut-bg',
      layout: g.layoutToneLut,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 11, resource: this.toneLutView },
      ],
    });
    this.toneLutKey = '';
    this.releaseClean();
    this.aiTex.release();
    this.midTexture = null;
    this.midView = null;
    this.bindGroupFinal = null;
    this.bindGroupCompute = null;
    this.midW = 0;
    this.midH = 0;
    this.resetPrev = true;
    this.resetStats = true;
    this.cleanRanLast = false;
    this.statsRanLast = false;
  }

  releaseClean(): void {
    for (const i of [0, 1] as const) {
      try {
        this.cleanTex[i]?.destroy();
      } catch {
        /* ignore */
      }
      this.cleanTex[i] = null;
      this.cleanView[i] = null;
    }
    this.cleanW = 0;
    this.cleanH = 0;
    this.cleanIdx = 0;
  }

  ensureClean(g: GpuState, w: number, h: number): void {
    if (this.cleanTex[0] && this.cleanW === w && this.cleanH === h) return;
    this.releaseClean();
    for (const i of [0, 1] as const) {
      const tex = g.device.createTexture({
        label: 'uhdr-clean' + i,
        size: [w, h],
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.cleanTex[i] = tex;
      this.cleanView[i] = tex.createView();
    }
    this.cleanW = w;
    this.cleanH = h;
    this.resetPrev = true; // fresh textures hold no previous frame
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

  onDeviceLost(): void {
    if (this.destroyed) return;
    this.lostCount += 1;
    if (this.lostCount > 1) {
      this.destroy('GPU device lost', true);
      return;
    }
    this.gpu = null;
    this.uniformBuffer = null;
    this.midTexture = null;
    this.midView = null;
    this.bindGroupFinal = null;
    this.bindGroupCompute = null;
    this.histBuffer = null;
    this.statsBuffer = null;
    this.dummyTex = null;
    this.dummyView = null;
    this.toneLut = null;
    this.toneLutView = null;
    this.toneLutBg = null;
    this.cleanTex = [null, null];
    this.cleanView = [null, null];
    this.cleanW = 0;
    this.cleanH = 0;
    this.aiTex = new AiTextures(); // the old device's textures are gone with it
    this.aiRanLast = false;
    this.microRanLast = false;
    this.aiFailed = false;
    this.aiError = null;
    this.midW = 0;
    this.midH = 0;
    this.resetPrev = true;
    this.resetStats = true;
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
      if (this.ctx) this.ctx.unconfigure();
    } catch {
      /* ignore */
    }
    try {
      if (this.midTexture) this.midTexture.destroy();
    } catch {
      /* ignore */
    }
    try {
      if (this.uniformBuffer) this.uniformBuffer.destroy();
      if (this.histBuffer) this.histBuffer.destroy();
      if (this.statsBuffer) this.statsBuffer.destroy();
      if (this.dummyTex) this.dummyTex.destroy();
      if (this.toneLut) this.toneLut.destroy();
    } catch {
      /* ignore */
    }
    this.releaseClean();
    this.aiTex.release();
    this.histBuffer = null;
    this.statsBuffer = null;
    this.dummyTex = null;
    this.dummyView = null;
    this.toneLut = null;
    this.toneLutView = null;
    this.toneLutBg = null;
    this.bindGroupCompute = null;
    this.midTexture = null;
    this.midView = null;
    this.uniformBuffer = null;
    this.bindGroupFinal = null;
    this.gpu = null;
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
    const video = this.video;
    const bw = this.canvas.width;
    const bh = this.canvas.height;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const L = this.layout;
    if (!vw || !vh || !bw || !bh) {
      L.x = 0;
      L.y = 0;
      L.w = 0;
      L.h = 0;
      L.u0 = 0;
      L.v0 = 0;
      L.u1 = 1;
      L.v1 = 1;
      return;
    }
    const cs = getComputedStyle(video);
    const fit = cs.objectFit || 'fill';
    const [px, py] = parseObjectPosition(cs.objectPosition);
    const cssW = Math.max(1, this.cssW);
    const cssH = Math.max(1, this.cssH);
    const kx = bw / cssW;
    const ky = bh / cssH;

    let dw: number;
    let dh: number;
    const sContain = Math.min(bw / vw, bh / vh);
    const sCover = Math.max(bw / vw, bh / vh);
    switch (fit) {
      case 'contain':
        dw = vw * sContain;
        dh = vh * sContain;
        break;
      case 'cover':
        dw = vw * sCover;
        dh = vh * sCover;
        break;
      case 'none':
        dw = vw * kx;
        dh = vh * ky;
        break;
      case 'scale-down': {
        const s = Math.min(sContain, kx);
        dw = vw * s;
        dh = vh * s;
        break;
      }
      default: // fill
        dw = bw;
        dh = bh;
    }

    const ox = positionOffset(px, bw - dw, kx);
    const oy = positionOffset(py, bh - dh, ky);

    const x0 = Math.round(Math.max(ox, 0));
    const y0 = Math.round(Math.max(oy, 0));
    const x1 = Math.round(Math.min(ox + dw, bw));
    const y1 = Math.round(Math.min(oy + dh, bh));
    if (x1 <= x0 || y1 <= y0 || dw <= 0 || dh <= 0) {
      L.x = 0;
      L.y = 0;
      L.w = 0;
      L.h = 0;
      L.u0 = 0;
      L.v0 = 0;
      L.u1 = 1;
      L.v1 = 1;
      return;
    }
    L.x = x0;
    L.y = y0;
    L.w = x1 - x0;
    L.h = y1 - y0;
    L.u0 = Math.min(1, Math.max(0, (x0 - ox) / dw));
    L.v0 = Math.min(1, Math.max(0, (y0 - oy) / dh));
    L.u1 = Math.min(1, Math.max(0, (x1 - ox) / dw));
    L.v1 = Math.min(1, Math.max(0, (y1 - oy) / dh));
  }

  // Uniform packing lives in uniforms.ts (see packUniforms for the buffer layout).
  writeUniforms(): void {
    if (!this.uniformBuffer || !this.gpu) return;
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
    this.gpu.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniforms);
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

  ensureMid(g: GpuState, w: number, h: number): void {
    if (this.midTexture && this.midW === w && this.midH === h) return;
    const uniformBuffer = this.uniformBuffer;
    const statsBuffer = this.statsBuffer;
    const histBuffer = this.histBuffer;
    const toneLutView = this.toneLutView;
    // Invariant (all created together in initGPU). The old code threw from createBindGroup here.
    if (!uniformBuffer || !statsBuffer || !histBuffer || !toneLutView) throw new Error('GPU buffers missing');
    if (this.midTexture) {
      try {
        this.midTexture.destroy();
      } catch {
        /* ignore */
      }
    }
    this.midTexture = g.device.createTexture({
      label: 'uhdr-mid',
      size: [w, h],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.midView = this.midTexture.createView();
    this.midW = w;
    this.midH = h;
    this.bindGroupFinal = g.device.createBindGroup({
      label: 'uhdr-final-bg',
      layout: g.layoutFinal,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: g.sampler },
        { binding: 3, resource: this.midView },
        { binding: 4, resource: { buffer: statsBuffer } },
        { binding: 10, resource: toneLutView },
      ],
    });
    this.bindGroupCompute = g.device.createBindGroup({
      label: 'uhdr-compute-bg',
      layout: g.layoutCompute,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 3, resource: this.midView },
        { binding: 7, resource: { buffer: histBuffer } },
        { binding: 8, resource: { buffer: statsBuffer } },
      ],
    });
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

  draw(): void {
    if (this.destroyed || this.starting) return;
    if (this.suspended || !this.visible) {
      // Frames are skipped: prevTex and the scene stats go stale, so reset both on resume.
      this.cleanRanLast = false;
      this.statsRanLast = false;
      this.aiRanLast = false;
      this.microRanLast = false;
      return;
    }
    const video = this.video;
    const g = this.gpu;
    if (!g || !this.ctx || !this.uniformBuffer) return;

    if (video.mediaKeys) {
      this.destroy('DRM-protected (EME)', true);
      return;
    }
    if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;

    const device = g.device;
    const L = this.layout;

    // Recompute layout when the video's intrinsic size changes.
    if (this.lastVW !== video.videoWidth || this.lastVH !== video.videoHeight) {
      this.lastVW = video.videoWidth;
      this.lastVH = video.videoHeight;
      this.updateLayout();
      this.writeUniforms();
    }

    this.detectSourceHdr(video);
    if (this.sourceBypass) {
      this.cleanRanLast = false;
      this.statsRanLast = false;
      this.aiRanLast = false;
      this.microRanLast = false;
      return;
    }

    let canvasView: GPUTextureView;
    try {
      canvasView = this.ctx.getCurrentTexture().createView();
    } catch (err) {
      this.destroy('canvas error: ' + errMessage(err), true);
      return;
    }

    const encoder = device.createCommandEncoder({ label: 'uhdr-frame' });
    const timer = g.timer && g.timer.free ? g.timer : null;

    if (L.w <= 0 || L.h <= 0) {
      const clear = encoder.beginRenderPass({
        colorAttachments: [{ view: canvasView, loadOp: 'clear', storeOp: 'store', clearValue: CLEAR_BLACK }],
      });
      clear.end();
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

    this.ensureMid(g, L.w, L.h);
    const midView = this.midView;
    const bindGroupFinal = this.bindGroupFinal;
    const bindGroupCompute = this.bindGroupCompute;
    const dummyView = this.dummyView;
    // Invariants; the old code threw (WebGPU TypeError on a null resource), so render() destroys the
    // overlay and restores the video instead of leaving it hidden behind a frozen canvas.
    if (!midView || !bindGroupFinal || !bindGroupCompute || !dummyView) throw new Error('GPU resources missing');

    // Optional stages follow the uniforms actually uploaded (single source of truth for the shader).
    const u = this.uniforms;
    const cleanActive = (u[U.CLEANUP] as number) > 0;
    const adaptActive =
      (u[U.ADAPTIVE] as number) > 0 && (u[U.HDR] as number) > 0.5 && (u[U.HDR_AVAILABLE] as number) > 0.5;
    const cur = this.cleanIdx;
    if (cleanActive) {
      this.ensureClean(g, video.videoWidth, video.videoHeight);
      if (!this.cleanRanLast) this.resetPrev = true; // prev is stale after being skipped
    } else if (this.cleanTex[0]) {
      this.releaseClean();
    }
    if (adaptActive && !this.statsRanLast) this.resetStats = true;
    if (adaptActive) {
      const t = performance.now();
      this.statsDt = this.statsRanLast && this.statsStamp > 0 ? Math.min((t - this.statsStamp) / 1000, 0.25) : 0;
      this.statsStamp = t;
    }
    // Re-upload when the reset flags changed or (adaptive on) every analysis, since the frame interval changes.
    if (adaptActive || u[U.RESET_PREV] !== (this.resetPrev ? 1 : 0) || u[U.RESET_STATS] !== (this.resetStats ? 1 : 0))
      this.writeUniforms();
    const curIdx = cleanActive ? this.cleanIdx : cur;
    const prevIdx = 1 - curIdx;
    const curView = this.cleanView[curIdx as 0 | 1];
    const prevView = this.cleanView[prevIdx as 0 | 1];

    // The external texture is only valid within this task: fresh bind group every frame.
    const easuClean = cleanActive ? curView : dummyView;
    if (!easuClean) throw new Error('clean texture missing');
    const bindGroupEasu = device.createBindGroup({
      label: 'uhdr-easu-bg',
      layout: g.layoutEasu,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: g.sampler },
        { binding: 2, resource: external },
        { binding: 5, resource: easuClean },
      ],
    });

    if (cleanActive) {
      if (!curView || !prevView) throw new Error('clean textures missing');
      const bindGroupClean = device.createBindGroup({
        label: 'uhdr-clean-bg',
        layout: g.layoutClean,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 2, resource: external },
          { binding: 6, resource: prevView },
        ],
      });
      const pass0 = encoder.beginRenderPass({
        colorAttachments: [{ view: curView, loadOp: 'clear', storeOp: 'store', clearValue: CLEAR_BLACK }],
        ...(timer ? { timestampWrites: timer.writes('clean') } : {}),
      });
      pass0.setPipeline(g.cleanPipeline);
      pass0.setBindGroup(0, bindGroupClean);
      pass0.draw(3);
      pass0.end();
    }

    // AI upscaler (preset -> model, see resolvePreset): only while upscaling by more than 1.3x. The pipelines are built lazily; until they exist (or if that failed) the
    // normal EASU pass below runs.
    let aiActive = false;
    const srcKey = `${video.videoWidth}x${video.videoHeight}`;
    if (srcKey !== this.lastSrcKey) {
      // a different video: Auto starts fresh instead of keeping the previous video's tier
      this.lastSrcKey = srcKey;
      this.lastTier = 'low';
    }
    const resolved = resolvePreset(state.settings.preset, {
      vsr: state.settings.vsr,
      dstW: L.w,
      dstH: L.h,
      srcW: video.videoWidth,
      srcH: video.videoHeight,
      cropU: L.u1 - L.u0,
      cropV: L.v1 - L.v0,
      fps: video.paused ? 30 : this.fps,
      power: state.power,
      prev: this.lastTier,
      prevScale: this.lastScale,
    });
    this.lastScale = Math.min(L.w / (video.videoWidth * (L.u1 - L.u0)), L.h / (video.videoHeight * (L.v1 - L.v0)));
    this.resolved = resolved;
    this.lastTier = resolved.tier;
    const model = aiModel(resolved.model);
    const ai = g.ai.get(aiShape(model));
    // Lite (MicroSR) replaces the EASU pass itself, with no feature maps; the same scale limit and failure handling as the AI presets.
    let microActive = false;
    const micro = g.micro.get(MICRO_MODEL.hid);
    if (
      aiWanted(
        resolved.upscaler,
        state.settings.vsr,
        L.w,
        L.h,
        video.videoWidth,
        video.videoHeight,
        L.u1 - L.u0,
        L.v1 - L.v0,
      )
    ) {
      if (resolved.upscaler === 'micro') {
        if (micro) microActive = true;
        else if (!g.microPending.has(MICRO_MODEL.hid) && !this.aiFailed) {
          ensureMicro(g, MICRO_MODEL).then(
            () => this.renderOnce(),
            (err: unknown) => {
              this.aiFailed = true;
              this.aiError = errMessage(err);
              console.warn('[Universal HDR] MicroSR upscaler unavailable:', this.aiError);
            },
          );
        }
      } else if (ai) aiActive = true;
      else if (!g.aiPending.has(aiShape(model)) && !this.aiFailed) {
        ensureAi(g, model).then(
          () => this.renderOnce(),
          (err: unknown) => {
            this.aiFailed = true;
            this.aiError = errMessage(err);
            console.warn('[Universal HDR] AI upscaler unavailable:', this.aiError);
          },
        );
      }
    }
    if (!aiActive && this.aiTex.ready) this.aiTex.release();

    if (aiActive && ai) {
      // The network output only depends on the frame, the model and the clean-up output, not on the tone uniforms: a re-render of the same
      // frame (paused video: settings, resize, seek to the same time) keeps it and only redoes the resample and the final pass.
      // Clean-up writes a new texture every draw, so it never skips.
      const aiKey = `${model.id}|${video.videoWidth}x${video.videoHeight}|${video.currentTime}`;
      if (cleanActive || !this.aiRanLast || !this.aiTex.ready || aiKey !== this.aiKey) {
        this.aiTex.encode(
          encoder,
          g,
          ai,
          model,
          this.uniformBuffer,
          external,
          easuClean,
          video.videoWidth,
          video.videoHeight,
        );
        this.aiKey = aiKey;
      }
      this.aiTex.resample(encoder, g, ai, midView, this.uniformBuffer, external, easuClean);
    } else if (microActive && micro) {
      microPass(encoder, g, micro, midView, this.uniformBuffer, external, easuClean);
    } else {
      const passA = encoder.beginRenderPass({
        colorAttachments: [{ view: midView, loadOp: 'clear', storeOp: 'store', clearValue: CLEAR_BLACK }],
      });
      passA.setPipeline(g.easuPipeline);
      passA.setBindGroup(0, bindGroupEasu);
      passA.draw(3);
      passA.end();
    }

    // Tone-map LUT: rebuilt only when what it depends on changes (saturation, strength, HDR flag), not with the per-frame scene adaptation.
    const toneKey = `${u[U.SATURATION]}|${u[U.HDR_STRENGTH]}|${(u[U.HDR] as number) > 0.5 && (u[U.HDR_AVAILABLE] as number) > 0.5}`;
    if (this.toneLutBg && toneKey !== this.toneLutKey) {
      const lp = encoder.beginComputePass({ label: 'uhdr-tonelut' });
      lp.setPipeline(g.toneLutPipeline);
      lp.setBindGroup(0, this.toneLutBg);
      const groups = Math.ceil(TONE_LUT_SIZE / 4);
      lp.dispatchWorkgroups(groups, groups, groups);
      lp.end();
      this.toneLutKey = toneKey;
    }

    if (adaptActive) {
      const cp = encoder.beginComputePass({ label: 'uhdr-analyze' });
      cp.setBindGroup(0, bindGroupCompute);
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
    passB.setBindGroup(0, bindGroupFinal);
    passB.draw(3);
    passB.end();

    timer?.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    timer?.read(cleanActive);

    if (cleanActive) {
      this.cleanIdx = prevIdx; // this frame's output becomes next frame's prev
      this.resetPrev = false;
    }
    if (adaptActive) this.resetStats = false;
    this.cleanRanLast = cleanActive;
    this.statsRanLast = adaptActive;
    this.aiRanLast = aiActive;
    this.microRanLast = microActive;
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
    };
  }
}
