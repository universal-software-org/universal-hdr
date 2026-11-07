// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Where the overlay's canvas sits and what happens to the video under it: the canvas covers the video's content box, and the video is made
// transparent while the canvas shows the picture (and given its own opacity back afterwards).
import { canvasOfOther, ownedByOther } from './claim';

type StyleSource = Pick<
  CSSStyleDeclaration,
  'position' | 'zIndex' | 'transform' | 'borderRadius' | 'filter' | 'display' | 'visibility'
>;

/**
 * The properties the canvas gets (all `!important`) for a video with computed style `cs`: the list is the contract with every site's CSS.
 * Pure, so it is tested without a DOM. `box` is the canvas's CSS box in its containing block; `extra` what the caller works out: the opacity
 * the picture shows, the transform origin (shifted by the video's inset), whether the canvas is hidden, and how much to clip off its bottom.
 */
export function canvasStyleFor(
  cs: StyleSource,
  box: { left: number; top: number; width: number; height: number },
  extra: { opacity: string; origin: string; hidden: boolean; clipBottom: number },
): [string, string][] {
  return [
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
    ['left', box.left + 'px'],
    ['top', box.top + 'px'],
    ['right', 'auto'],
    ['bottom', 'auto'],
    ['width', box.width + 'px'],
    ['height', box.height + 'px'],
    ['z-index', cs.zIndex],
    ['transform', cs.transform],
    ['transform-origin', extra.origin],
    ['border-radius', cs.borderRadius],
    ['opacity', extra.opacity],
    ['filter', cs.filter || 'none'],
    ['display', cs.display === 'none' || extra.hidden ? 'none' : 'block'],
    ['visibility', cs.visibility === 'hidden' ? 'hidden' : 'visible'],
    ['clip-path', extra.clipBottom > 0 ? `inset(0px 0px ${extra.clipBottom}px 0px)` : 'none'],
  ];
}

/** Puts a canvas exactly over a video's content box (where the video paints), in the same containing block. */
export class CanvasPlacement {
  /** The video's content box in CSS pixels, as of the last apply(). */
  cssW = 0;
  cssH = 0;
  /** CSS pixels of the canvas clipped off the bottom, to reveal the video's native controls. */
  clipBottom = 0;
  /** The style last written, so the periodic apply() writes nothing while nothing changed. */
  private styleKey = '';

  constructor(
    private readonly video: HTMLVideoElement,
    private readonly canvas: HTMLCanvasElement,
    /** The video's hider: while it hides the video, the opacity the site gives the video comes from it. */
    private readonly hider: VideoHider | null = null,
  ) {}

  /**
   * Positions and sizes the canvas from the video's computed style: absolute for in-flow and absolute videos, fixed for fixed ones.
   * `remeasure`: check where the canvas landed even if the style is unchanged (the periodic check; otherwise only after a write).
   */
  apply(showPicture: boolean, remeasure = false): void {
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

    // The site's own opacity (a hover preview kept at 0, a crossfade between players) applies to the picture, and so does its filter.
    const opacity = this.hider?.hidden ? this.hider.siteOpacity : cs.opacity;
    const props = canvasStyleFor(
      cs,
      { left: video.offsetLeft + insetX, top: video.offsetTop + insetY, width: this.cssW, height: this.cssH },
      { opacity, origin, hidden: !showPicture, clipBottom: this.clipBottom },
    );
    if (this.canvas.slot !== video.slot) this.canvas.slot = video.slot; // a slotted video (in a web component) needs its sibling in the same slot
    const s = this.canvas.style;
    // Skip redundant writes (this runs periodically); re-apply if the site wiped our style.
    const key = props.map((p) => p[1]).join('|');
    const unchanged = key === this.styleKey && !!s.getPropertyValue('position');
    if (!unchanged) {
      this.styleKey = key;
      for (const [name, value] of props) s.setProperty(name, value, 'important');
    }
    // the video's own transform: compared rects would be transformed
    if ((!unchanged || remeasure) && (!cs.transform || cs.transform === 'none')) this.correctOffset(insetX, insetY);
  }

  /**
   * offsetLeft / offsetTop count from the video's offsetParent, which is not always the canvas's containing block: a table cell is an
   * offsetParent but no containing block, a transformed ancestor a containing block but no offsetParent. Measures where the canvas landed and
   * moves it by the difference. Only where screen pixels are CSS pixels (no scaling ancestor), and not while the canvas is hidden.
   */
  private correctOffset(insetX: number, insetY: number): void {
    const c = this.canvas.getBoundingClientRect();
    if (!c.width || Math.abs(c.width - this.cssW) > 0.5) return;
    const v = this.video.getBoundingClientRect();
    const dx = v.left + insetX - c.left;
    const dy = v.top + insetY - c.top;
    if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5) return;
    const s = this.canvas.style;
    s.setProperty('left', parseFloat(s.getPropertyValue('left')) + dx + 'px', 'important');
    s.setProperty('top', parseFloat(s.getPropertyValue('top')) + dy + 'px', 'important');
  }

  /**
   * Puts the canvas back right after the video if the site moved or removed it, and applies the style, measuring where the canvas landed
   * even when the style is unchanged (an ancestor can move the containing block without changing the video's offsets).
   */
  keepPlaced(showPicture: boolean): void {
    if (!this.canvas.isConnected || this.canvas.previousSibling !== this.video) {
      if (this.video.parentNode) this.video.after(this.canvas);
    }
    this.apply(showPicture, true);
  }

  /** Makes the next apply() write the style even if it looks unchanged. */
  invalidate(): void {
    this.styleKey = '';
  }
}

/** On a hidden video: its own inline opacity and priority (JSON), so a copy whose world was destroyed (Firefox) can be cleaned up after. */
export const SAVED_OPACITY_ATTR = 'data-uhdr-opacity';

/**
 * Makes a video transparent (opacity 0 !important) and gives it its own opacity back. While hidden, a site that rewrites the inline opacity
 * (a player fading its video in) has its value remembered for the restore, and the video is hidden again. The value to restore is kept on the
 * element (SAVED_OPACITY_ATTR) as well, for restoreLeftovers.
 */
export class VideoHider {
  hidden = false;
  /** The computed opacity the video would have if it were not hidden (its own style and the site's stylesheets), as last measured. */
  siteOpacity = '1';
  private savedOpacity = '';
  private savedPriority = '';
  private observer: MutationObserver | null = null;

  /** `onSiteOpacity` runs when a style or class change of the site gave the hidden video another opacity. */
  constructor(
    private readonly video: HTMLVideoElement,
    private readonly onSiteOpacity: () => void = () => {},
  ) {}

  hide(): void {
    const st = this.video.style;
    if (!this.hidden) {
      // A copy that died without restoring (Firefox) left its own '0 !important' and the real value on the element.
      const left = readSaved(this.video);
      this.remember(
        left ? left[0] : st.getPropertyValue('opacity'),
        left ? left[1] : st.getPropertyPriority('opacity'),
      );
      if (left) restoreOpacity(this.video, left[0], left[1]);
      this.siteOpacity = getComputedStyle(this.video).opacity || '1';
      this.hidden = true;
    }
    st.setProperty('opacity', '0', 'important');
  }

  /** Reads the opacity the site gives the hidden video: its own inline value back for a moment, then hidden again (no repaint in between). */
  private measure(): void {
    const st = this.video.style;
    if (this.savedOpacity) st.setProperty('opacity', this.savedOpacity, this.savedPriority);
    else st.removeProperty('opacity');
    const opacity = getComputedStyle(this.video).opacity || '1';
    st.setProperty('opacity', '0', 'important');
    this.observer?.takeRecords(); // the two writes above are ours
    if (opacity === this.siteOpacity) return;
    this.siteOpacity = opacity;
    this.onSiteOpacity();
  }

  restore(): void {
    if (!this.hidden) return;
    restoreOpacity(this.video, this.savedOpacity, this.savedPriority);
    this.hidden = false;
  }

  private remember(opacity: string, priority: string): void {
    this.savedOpacity = opacity;
    this.savedPriority = priority;
    this.video.setAttribute(SAVED_OPACITY_ATTR, JSON.stringify([opacity, priority]));
  }

  /** Starts keeping the video hidden against the site's style writes, and following the opacity they (or a class change) give it. */
  watch(): void {
    this.observer ??= new MutationObserver(() => {
      if (!this.hidden) return;
      const st = this.video.style;
      const cur = st.getPropertyValue('opacity');
      const prio = st.getPropertyPriority('opacity');
      if (cur !== '0' || prio !== 'important') this.remember(cur, prio); // the site's new inline value, restored later
      this.measure();
    });
    this.observer.observe(this.video, { attributes: true, attributeFilter: ['style', 'class'] });
  }

  unwatch(): void {
    this.observer?.disconnect();
    this.observer = null;
  }
}

function readSaved(video: HTMLVideoElement): [string, string] | null {
  try {
    const v: unknown = JSON.parse(video.getAttribute(SAVED_OPACITY_ATTR) ?? 'null');
    return Array.isArray(v) && typeof v[0] === 'string' && typeof v[1] === 'string' ? [v[0], v[1]] : null;
  } catch {
    return null;
  }
}

function restoreOpacity(video: HTMLVideoElement, opacity: string, priority: string): void {
  if (opacity) video.style.setProperty('opacity', opacity, priority);
  else video.style.removeProperty('opacity');
  video.removeAttribute(SAVED_OPACITY_ATTR);
}

/**
 * Removes the overlay canvases right after `video` (a video has one overlay, so any there is a leftover): what restoreLeftovers misses in
 * shadow roots, which would otherwise stay over the new canvas, later in tree order.
 */
export function removeStaleCanvases(video: HTMLVideoElement): void {
  for (
    let n = video.nextElementSibling;
    n instanceof HTMLCanvasElement && n.hasAttribute('data-uhdr') && !canvasOfOther(n);
    n = video.nextElementSibling
  )
    n.remove();
}

/**
 * Removes what a copy of the content script left behind when its world was destroyed without it running again (Firefox destroys the old
 * copy's sandbox on an update): its canvases, and the opacity of the videos it hid. Called by a copy that starts, before it makes overlays
 * of its own, so every overlay canvas in the document is a leftover. Shadow roots are not searched: there an overlay that starts removes
 * the canvas next to its video (removeStaleCanvases), and its VideoHider takes the saved opacity.
 */
export function restoreLeftovers(doc: Document): void {
  // What another installed copy that is alive has made is not a leftover (claim.ts).
  for (const canvas of doc.querySelectorAll('canvas[data-uhdr]')) if (!canvasOfOther(canvas)) canvas.remove();
  for (const video of doc.querySelectorAll<HTMLVideoElement>(`video[${SAVED_OPACITY_ATTR}]`)) {
    if (ownedByOther(video)) continue;
    const saved = readSaved(video);
    restoreOpacity(video, saved ? saved[0] : '', saved ? saved[1] : '');
  }
}
