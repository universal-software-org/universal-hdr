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

function collectVideos(root: ParentNode, out: HTMLVideoElement[], depth: number): void {
  if (depth > 8) return;
  root.querySelectorAll('video').forEach((v) => out.push(v));
  const all = root.querySelectorAll('*');
  for (let i = 0; i < all.length; i++) {
    const sr = all[i]?.shadowRoot;
    if (sr) collectVideos(sr, out, depth + 1);
  }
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
  const found: HTMLVideoElement[] = [];
  collectVideos(document, found, 0);
  for (const v of found) consider(v);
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
