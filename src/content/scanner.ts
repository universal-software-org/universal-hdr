// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { claimVideo } from './claim';
import { Overlay } from './overlay';
import { ScrollPlacer } from './scrollplacer';
import { ShadowRoots } from './shadowroots';
import { MIN_H, MIN_W, failedVideos, forgetActivity, isActive, noteActivity, overlayByVideo, overlays } from './state';

// Video detection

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
  if (!claimVideo(video)) return; // another installed copy drives it; a later scan asks again, in case that copy goes away
  const ov = new Overlay(video);
  overlayByVideo.set(video, ov);
  overlays.add(ov);
  void ov.start();
}

const shadowRoots = new ShadowRoots();
const scrolls = new ScrollPlacer();

/** Makes newly found shadow roots observed (the content script hands in its MutationObserver). */
export const watchShadowRoots = (observe: (root: ShadowRoot) => void): void => shadowRoots.watch(observe);

/** A scroll event; see ScrollPlacer. */
export function onScroll(e: Event): void {
  if (phase === 'running') scrolls.onScroll(e);
}

/** Destroys the overlays whose video has left the page. */
function destroyDisconnected(): void {
  for (const ov of Array.from(overlays)) if (!ov.video.isConnected) ov.destroy('video removed', false);
}

export function scan(): void {
  if (phase !== 'running') return;
  // A video removed before it became eligible is let go (it is looked at afresh if it comes back).
  for (const v of Array.from(waiting.keys())) if (!v.isConnected) stopWaiting(v);
  destroyDisconnected();
  for (const ov of Array.from(overlays)) {
    ov.ensurePlaced();
    ov.watchdog();
  }
  if (!isActive()) return;
  for (const v of shadowRoots.collectVideos()) consider(v);
}

/** Allows looking for videos from now on (the content script calls this once WebGPU is known to exist, then scans). */
export function startScanner(): void {
  if (phase !== 'idle') return;
  phase = 'running';
  noteActivity();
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
  forgetActivity();
  shadowRoots.reset();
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
  if (removed) destroyDisconnected();
}
