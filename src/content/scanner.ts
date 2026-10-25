// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { Overlay } from './overlay';
import { MIN_H, MIN_W, failedVideos, isActive, overlayByVideo, overlays } from './state';

// --- Video detection ---------------------------------------------------------------

function eligible(video: HTMLVideoElement): boolean {
  if (!video.isConnected) return false;
  if (video.readyState < 1) return false;
  const w = video.clientWidth;
  const h = video.clientHeight;
  return w >= MIN_W && h >= MIN_H;
}

/**
 * 'idle' until the content script starts the scanner (only where WebGPU exists), 'stopped' for good once this copy of the content script
 * shuts down. Nothing looks for videos or starts an overlay unless it is 'running'.
 */
let phase: 'idle' | 'running' | 'stopped' = 'idle';
/** The listeners on videos that are waiting to become eligible, so a scan can drop the ones that left the page and stopScanner the rest. */
const waiting = new Map<HTMLVideoElement, AbortController>();

function stopWaiting(video: HTMLVideoElement): void {
  waiting.get(video)?.abort();
  waiting.delete(video);
}

export function consider(video: Element): void {
  if (phase !== 'running' || !isActive()) return;
  if (!(video instanceof HTMLVideoElement)) return;
  if (overlayByVideo.has(video) || failedVideos.has(video)) return;
  if (!eligible(video)) {
    if (!waiting.has(video)) {
      const listeners = new AbortController();
      waiting.set(video, listeners);
      const recheck = (): void => {
        stopWaiting(video);
        consider(video);
      };
      for (const type of ['loadedmetadata', 'resize', 'playing'])
        video.addEventListener(type, recheck, { signal: listeners.signal });
    }
    return;
  }
  stopWaiting(video); // eligible by now without one of its events (a scan found it): it is not waited for any more
  const ov = new Overlay(video);
  overlayByVideo.set(video, ov);
  overlays.add(ov);
  void ov.start();
}

// Videos inside open shadow roots are invisible to document.querySelectorAll and to a MutationObserver on the document. Finding the roots
// takes a walk over every element, which is the expensive part of a scan on a big page, so it runs only every SHADOW_WALK_EVERY scans; a
// root once found is searched on every scan and watched for added videos (`watchShadowRoots`), so only a new root waits for the next walk.
const SHADOW_WALK_EVERY = 5;
// A page that has shown no video for IDLE_AFTER scans (most pages, and every frame of them) walks only every IDLE_WALK_EVERY scans.
const IDLE_AFTER = 15;
const IDLE_WALK_EVERY = 30;
const MAX_SHADOW_DEPTH = 8;
const shadowRoots = new Set<ShadowRoot>();
let scans = 0;
let emptyScans = 0; // scans in a row that found no video
let observeRoot: ((root: ShadowRoot) => void) | null = null;

/** Makes newly found shadow roots observed (the content script hands in its MutationObserver). */
export function watchShadowRoots(observe: (root: ShadowRoot) => void): void {
  observeRoot = observe;
  for (const root of shadowRoots) observe(root);
}

function findShadowRoots(root: ParentNode, depth: number): void {
  if (depth > MAX_SHADOW_DEPTH) return;
  const all = root.querySelectorAll('*');
  for (let i = 0; i < all.length; i++) {
    const sr = all[i]?.shadowRoot;
    if (!sr) continue;
    if (!shadowRoots.has(sr)) {
      shadowRoots.add(sr);
      observeRoot?.(sr);
    }
    findShadowRoots(sr, depth + 1);
  }
}

/** Every video in the document and in the known shadow roots; walks for new roots every SHADOW_WALK_EVERY calls (IDLE_WALK_EVERY when idle). */
function collectVideos(): HTMLVideoElement[] {
  for (const sr of shadowRoots) if (!sr.host.isConnected) shadowRoots.delete(sr);
  if (scans++ % (emptyScans >= IDLE_AFTER ? IDLE_WALK_EVERY : SHADOW_WALK_EVERY) === 0) findShadowRoots(document, 0);
  const out = Array.from(document.querySelectorAll('video'));
  for (const sr of shadowRoots) sr.querySelectorAll('video').forEach((v) => out.push(v));
  emptyScans = out.length ? 0 : emptyScans + 1;
  return out;
}

export function scan(): void {
  if (phase !== 'running') return;
  // A video removed before it became eligible is let go (it is looked at afresh if it comes back).
  for (const v of Array.from(waiting.keys())) if (!v.isConnected) stopWaiting(v);
  for (const ov of Array.from(overlays)) {
    if (!ov.video.isConnected) ov.destroy('video removed', false);
    else {
      ov.ensurePlaced();
      ov.watchdog();
    }
  }
  if (!isActive()) return;
  for (const v of collectVideos()) consider(v);
}

/** Allows looking for videos from now on (the content script calls this once WebGPU is known to exist, then scans). */
export function startScanner(): void {
  if (phase !== 'idle') return;
  phase = 'running';
  wasActive = isActive();
}

/** This copy of the content script stops for good: no more scans, and the videos waiting to become eligible are no longer watched. */
export function stopScanner(): void {
  phase = 'stopped';
  for (const v of Array.from(waiting.keys())) stopWaiting(v);
}

/** Back to the state of a fresh content script, not yet started (tests). */
export function resetScanner(): void {
  stopScanner();
  phase = 'idle';
  wasActive = false;
  shadowRoots.clear();
  scans = 0;
  emptyScans = 0;
  observeRoot = null;
}

export function destroyAll(reason: string): void {
  for (const ov of Array.from(overlays)) ov.destroy(reason, false);
}

export function onMutations(records: MutationRecord[]): void {
  if (phase !== 'running') return;
  let removed = false;
  for (const m of records) {
    if (m.removedNodes.length) removed = true;
    for (const n of m.addedNodes) {
      if (n.nodeType !== 1) continue;
      const el = n as Element;
      if (el.localName === 'video') consider(el);
      else if (el.querySelectorAll) el.querySelectorAll('video').forEach(consider);
    }
  }
  if (removed) {
    for (const ov of Array.from(overlays)) {
      if (!ov.video.isConnected) ov.destroy('video removed', false);
    }
  }
}

let scrolledPanes = new Set<Element>();
let placeRequested = false;

/**
 * A scroll event (listened to in the capture phase, so it covers every element). A pane that scrolls moves its videos, but not a canvas whose
 * containing block is outside the pane: those overlays are placed again on the next frame instead of at the next periodic check. A scroll
 * of the document moves both, except a sticky video (its canvas cannot stick the same way: it is placed absolutely).
 */
export function onScroll(e: Event): void {
  if (phase !== 'running' || !overlays.size) return;
  const pane = e.target instanceof Element ? e.target : document.documentElement;
  if (!placeRequested) requestAnimationFrame(placeScrolled);
  placeRequested = true;
  scrolledPanes.add(pane);
}

function placeScrolled(): void {
  const root = document.documentElement;
  const page = scrolledPanes.delete(root);
  const panes = Array.from(scrolledPanes);
  scrolledPanes = new Set();
  placeRequested = false;
  for (const ov of overlays) {
    const inPane = panes.some((p) => within(p, ov.video));
    if (inPane || (page && getComputedStyle(ov.video).position === 'sticky')) ov.ensurePlaced();
  }
}

/** Whether `node` is inside `pane`, also through shadow roots (a scroll in a shadow root reaches the document with its host as the target). */
function within(pane: Element, node: Node): boolean {
  for (
    let n: Node | null = node;
    n;
    n = n.getRootNode() instanceof ShadowRoot ? (n.getRootNode() as ShadowRoot).host : null
  )
    if (pane.contains(n)) return true;
  return false;
}

// --- Settings sync -----------------------------------------------------------------

/** Whether the extension was on for this page at the last applyAllSettings. */
let wasActive = false;

/**
 * Brings every overlay up to date with the settings in `state`. Turning off removes the overlays, turning (back) on looks for videos; any other
 * change only re-applies the settings (a slider drag changes them many times a second, which must not rescan the page each time).
 */
export function applyAllSettings(): void {
  const active = isActive();
  const activated = active && !wasActive;
  wasActive = active;
  if (!active) {
    destroyAll('disabled');
    return;
  }
  for (const ov of Array.from(overlays)) ov.applySettings();
  if (activated) scan(); // does nothing until the scanner is started
}
