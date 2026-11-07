// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { overlays } from './state';

/** Overlays placed again when a pane scrolls (see `onScroll`). */
export class ScrollPlacer {
  private panes = new Set<Element>();
  private requested = false;

  /**
   * A scroll event (listened to in the capture phase, so it covers every element). A pane that scrolls moves its videos, but not a canvas whose
   * containing block is outside the pane: those overlays are placed again on the next frame instead of at the next periodic check. A scroll
   * of the document moves both, except a sticky video (its canvas cannot stick the same way: it is placed absolutely).
   */
  onScroll(e: Event): void {
    if (!overlays.size) return;
    const pane = e.target instanceof Element ? e.target : document.documentElement;
    if (!this.requested) requestAnimationFrame(() => this.place());
    this.requested = true;
    this.panes.add(pane);
  }

  private place(): void {
    const root = document.documentElement;
    const page = this.panes.delete(root);
    const panes = Array.from(this.panes);
    this.panes = new Set();
    this.requested = false;
    for (const ov of overlays) {
      const inPane = panes.some((p) => within(p, ov.video));
      if (inPane || (page && getComputedStyle(ov.video).position === 'sticky')) ov.ensurePlaced();
    }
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
