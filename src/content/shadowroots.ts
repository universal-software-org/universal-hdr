// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Videos inside open shadow roots are invisible to document.querySelectorAll and to a MutationObserver on the document. Finding the roots
// takes a walk over every element, which is the expensive part of a scan on a big page, so it runs only every SHADOW_WALK_EVERY scans; a
// root once found is searched on every scan and watched for added videos (`watch`), so only a new root waits for the next walk.
const SHADOW_WALK_EVERY = 5;
// A page that has shown no video for IDLE_AFTER scans (most pages, and every frame of them) walks only every IDLE_WALK_EVERY scans.
const IDLE_AFTER = 15;
const IDLE_WALK_EVERY = 30;
const MAX_SHADOW_DEPTH = 8;

/** The open shadow roots of the page, found by walking it now and then, and the videos in them. */
export class ShadowRoots {
  private readonly roots = new Set<ShadowRoot>();
  private scans = 0;
  /** Scans in a row that found no video. */
  private emptyScans = 0;
  private observeRoot: ((root: ShadowRoot) => void) | null = null;

  /** Makes newly found shadow roots observed (the content script hands in its MutationObserver). */
  watch(observe: (root: ShadowRoot) => void): void {
    this.observeRoot = observe;
    for (const root of this.roots) observe(root);
  }

  private find(root: ParentNode, depth: number): void {
    if (depth > MAX_SHADOW_DEPTH) return;
    const all = root.querySelectorAll('*');
    for (let i = 0; i < all.length; i++) {
      const sr = all[i]?.shadowRoot;
      if (!sr) continue;
      if (!this.roots.has(sr)) {
        this.roots.add(sr);
        this.observeRoot?.(sr);
      }
      this.find(sr, depth + 1);
    }
  }

  /** Every video in the document and in the known shadow roots; walks for new roots every SHADOW_WALK_EVERY calls (IDLE_WALK_EVERY when idle). */
  collectVideos(): HTMLVideoElement[] {
    for (const sr of this.roots) if (!sr.host.isConnected) this.roots.delete(sr);
    if (this.scans++ % (this.emptyScans >= IDLE_AFTER ? IDLE_WALK_EVERY : SHADOW_WALK_EVERY) === 0)
      this.find(document, 0);
    const out = Array.from(document.querySelectorAll('video'));
    for (const sr of this.roots) sr.querySelectorAll('video').forEach((v) => out.push(v));
    this.emptyScans = out.length ? 0 : this.emptyScans + 1;
    return out;
  }

  reset(): void {
    this.roots.clear();
    this.scans = 0;
    this.emptyScans = 0;
    this.observeRoot = null;
  }
}
