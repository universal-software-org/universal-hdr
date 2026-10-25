// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Where the overlay's canvas sits and what happens to the video under it: the canvas covers the video's content box, and the video is made
// transparent while the canvas shows the picture (and given its own opacity back afterwards).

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
  ) {}

  /** Positions and sizes the canvas from the video's computed style: absolute for in-flow and absolute videos, fixed for fixed ones. */
  apply(showPicture: boolean): void {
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
      ['display', cs.display === 'none' || !showPicture ? 'none' : 'block'],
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

  /** Puts the canvas back right after the video if the site moved or removed it, and applies the style. */
  keepPlaced(showPicture: boolean): void {
    if (!this.canvas.isConnected || this.canvas.previousSibling !== this.video) {
      if (this.video.parentNode) this.video.after(this.canvas);
    }
    this.apply(showPicture);
  }

  /** Makes the next apply() write the style even if it looks unchanged. */
  invalidate(): void {
    this.styleKey = '';
  }
}

/**
 * Makes a video transparent (opacity 0 !important) and gives it its own opacity back. While hidden, a site that rewrites the inline opacity
 * (a player fading its video in) has its value remembered for the restore, and the video is hidden again.
 */
export class VideoHider {
  hidden = false;
  private savedOpacity = '';
  private savedPriority = '';
  private observer: MutationObserver | null = null;

  constructor(private readonly video: HTMLVideoElement) {}

  hide(): void {
    const st = this.video.style;
    if (!this.hidden) {
      this.savedOpacity = st.getPropertyValue('opacity');
      this.savedPriority = st.getPropertyPriority('opacity');
      this.hidden = true;
    }
    st.setProperty('opacity', '0', 'important');
  }

  restore(): void {
    if (!this.hidden) return;
    const st = this.video.style;
    if (this.savedOpacity) st.setProperty('opacity', this.savedOpacity, this.savedPriority);
    else st.removeProperty('opacity');
    this.hidden = false;
  }

  /** Starts keeping the video hidden against the site's style writes. */
  watch(): void {
    this.observer ??= new MutationObserver(() => {
      if (!this.hidden) return;
      const st = this.video.style;
      const cur = st.getPropertyValue('opacity');
      const prio = st.getPropertyPriority('opacity');
      if (cur !== '0' || prio !== 'important') {
        // Our own re-hide produces '0 !important', so the next callback is a no-op (no loop).
        this.savedOpacity = cur;
        this.savedPriority = prio;
        st.setProperty('opacity', '0', 'important');
      }
    });
    this.observer.observe(this.video, { attributes: true, attributeFilter: ['style'] });
  }

  unwatch(): void {
    this.observer?.disconnect();
    this.observer = null;
  }
}
