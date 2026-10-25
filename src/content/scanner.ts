// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { Overlay } from './overlay';
import { MIN_H, MIN_W, failedVideos, isActive, overlayByVideo, overlays, watching } from './state';

// --- Video detection ---------------------------------------------------------------

function eligible(video: HTMLVideoElement): boolean {
  if (!video.isConnected) return false;
  if (video.readyState < 1) return false;
  const w = video.clientWidth;
  const h = video.clientHeight;
  return w >= MIN_W && h >= MIN_H;
}

export function consider(video: Element): void {
  if (!isActive()) return;
  if (!(video instanceof HTMLVideoElement)) return;
  if (overlayByVideo.has(video) || failedVideos.has(video)) return;
  if (!eligible(video)) {
    if (!watching.has(video)) {
      watching.add(video);
      const recheck = (): void => {
        video.removeEventListener('loadedmetadata', recheck);
        video.removeEventListener('resize', recheck);
        video.removeEventListener('playing', recheck);
        watching.delete(video);
        consider(video);
      };
      video.addEventListener('loadedmetadata', recheck, { once: true });
      video.addEventListener('resize', recheck, { once: true });
      video.addEventListener('playing', recheck, { once: true });
    }
    return;
  }
  const ov = new Overlay(video);
  overlayByVideo.set(video, ov);
  overlays.add(ov);
  void ov.start();
}

// Videos inside open shadow roots are invisible to document.querySelectorAll and to a MutationObserver on the document. Finding the roots
// takes a walk over every element, which is the expensive part of a scan on a big page, so it runs only every SHADOW_WALK_EVERY scans; a
// root once found is searched on every scan and watched for added videos (`watchShadowRoots`), so only a new root waits for the next walk.
const SHADOW_WALK_EVERY = 5;
const MAX_SHADOW_DEPTH = 8;
const shadowRoots = new Set<ShadowRoot>();
let scans = 0;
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

/** Every video in the document and in the known shadow roots; walks for new roots every SHADOW_WALK_EVERY calls. */
function collectVideos(): HTMLVideoElement[] {
  for (const sr of shadowRoots) if (!sr.host.isConnected) shadowRoots.delete(sr);
  if (scans++ % SHADOW_WALK_EVERY === 0) findShadowRoots(document, 0);
  const out = Array.from(document.querySelectorAll('video'));
  for (const sr of shadowRoots) sr.querySelectorAll('video').forEach((v) => out.push(v));
  return out;
}

export function scan(): void {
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

/** Forgets the shadow roots and starts the walk count over (tests). */
export function resetShadowRoots(): void {
  shadowRoots.clear();
  scans = 0;
  observeRoot = null;
}

export function destroyAll(reason: string): void {
  for (const ov of Array.from(overlays)) ov.destroy(reason, false);
}

export function onMutations(records: MutationRecord[]): void {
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

// --- Settings sync -----------------------------------------------------------------

export function applyAllSettings(): void {
  if (!isActive()) {
    destroyAll('disabled');
    return;
  }
  for (const ov of Array.from(overlays)) ov.applySettings();
  scan();
}
