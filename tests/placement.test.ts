// @vitest-environment happy-dom
// The canvas over the video's content box, and the video hidden under it with its own opacity given back.
import { afterEach, describe, expect, it } from 'vitest';
import {
  CanvasPlacement,
  SAVED_OPACITY_ATTR,
  VideoHider,
  removeStaleCanvases,
  restoreLeftovers,
} from '../src/content/placement';

/** A <video> with a layout (happy-dom does none): 640x360 with 10px padding at (20, 30), inside a positioned parent. */
function setup(style = 'padding: 10px;') {
  const parent = document.createElement('div');
  const video = document.createElement('video');
  video.setAttribute('style', style);
  const box = { clientWidth: 660, clientHeight: 380, clientLeft: 2, clientTop: 3, offsetLeft: 20, offsetTop: 30 };
  for (const [k, v] of Object.entries(box)) Object.defineProperty(video, k, { configurable: true, get: () => v });
  const canvas = document.createElement('canvas');
  parent.append(video);
  video.after(canvas);
  document.body.append(parent);
  return { video, canvas, placement: new CanvasPlacement(video, canvas) };
}

const css = (el: HTMLElement, name: string) => [el.style.getPropertyValue(name), el.style.getPropertyPriority(name)];

afterEach(() => {
  document.body.innerHTML = '';
});

describe('CanvasPlacement', () => {
  it('covers the content box (inside border and padding), important, and shows only with a picture', () => {
    const { canvas, placement } = setup();
    placement.apply(true);
    expect([placement.cssW, placement.cssH]).toEqual([640, 360]);
    expect(css(canvas, 'left')).toEqual(['32px', 'important']); // offset 20 + border 2 + padding 10
    expect(css(canvas, 'top')).toEqual(['43px', 'important']);
    expect(css(canvas, 'width')).toEqual(['640px', 'important']);
    expect(css(canvas, 'position')).toEqual(['absolute', 'important']);
    expect(css(canvas, 'display')[0]).toBe('block');
    placement.apply(false);
    expect(css(canvas, 'display')[0]).toBe('none');
  });

  it('follows a fixed video, its transform (origin moved to the content box) and the clip for native controls', () => {
    const { canvas, placement } = setup(
      'padding: 10px; position: fixed; transform: scale(2); transform-origin: 50px 60px;',
    );
    placement.clipBottom = 48;
    placement.apply(true);
    expect(css(canvas, 'position')[0]).toBe('fixed');
    expect(css(canvas, 'transform')[0]).toBe('scale(2)');
    expect(css(canvas, 'transform-origin')[0]).toBe('38px 47px');
    expect(css(canvas, 'clip-path')[0]).toBe('inset(0px 0px 48px 0px)');
  });

  it('writes nothing while nothing changed, but again once the site wiped the style or after invalidate', () => {
    const { canvas, placement } = setup();
    placement.apply(true);
    canvas.style.setProperty('width', '1px', 'important'); // not noticed: the key is unchanged and position is set
    placement.apply(true);
    expect(css(canvas, 'width')[0]).toBe('1px');
    placement.invalidate();
    placement.apply(true);
    expect(css(canvas, 'width')[0]).toBe('640px');
    canvas.removeAttribute('style');
    placement.apply(true);
    expect(css(canvas, 'width')[0]).toBe('640px');
  });

  it('moves the canvas by what it is off when its containing block is not the offsetParent (a table cell)', () => {
    const { video, canvas, placement } = setup();
    const rect = (left: number, top: number, width: number) => ({ left, top, width }) as DOMRect;
    video.getBoundingClientRect = () => rect(100, 200, 664);
    // Placed at left 32 / top 43 from the offsetParent, it lands 15px right and 7px low of the video's content box (100 + 12, 200 + 13).
    canvas.getBoundingClientRect = () => rect(127, 220, 640);
    placement.apply(true);
    expect(css(canvas, 'left')).toEqual(['17px', 'important']);
    expect(css(canvas, 'top')).toEqual(['36px', 'important']);
    canvas.getBoundingClientRect = () => rect(127, 220, 1280); // scaled by an ancestor: screen pixels are not CSS pixels, left alone
    placement.invalidate();
    placement.apply(true);
    expect(css(canvas, 'left')[0]).toBe('32px');
  });

  it('the periodic check measures again with an unchanged style, as an ancestor can move the containing block alone', () => {
    const { video, canvas, placement } = setup();
    const rect = (left: number, top: number, width: number) => ({ left, top, width }) as DOMRect;
    video.getBoundingClientRect = () => rect(100, 200, 664);
    canvas.getBoundingClientRect = () => rect(112, 213, 640); // in place
    placement.apply(true);
    canvas.getBoundingClientRect = () => rect(122, 213, 640); // the containing block moved 10px right; the offsets did not change
    placement.apply(true);
    expect(css(canvas, 'left')[0]).toBe('32px'); // an ordinary apply does not measure an unchanged style
    placement.keepPlaced(true);
    expect(css(canvas, 'left')[0]).toBe('22px');
  });

  it('puts the canvas back right after the video when the site moves or removes it', () => {
    const { video, canvas, placement } = setup();
    document.body.append(canvas);
    placement.keepPlaced(true);
    expect(video.nextSibling).toBe(canvas);
    canvas.remove();
    placement.keepPlaced(true);
    expect(video.nextSibling).toBe(canvas);
  });
});

describe("the site's look of the video", () => {
  it('the canvas has the opacity and filter the site gives the video, also while the video is hidden', () => {
    const style = document.createElement('style');
    style.textContent = 'video.preview { opacity: 0 } video.fading { opacity: 0.4 }';
    document.head.append(style);
    const { video, canvas } = setup('filter: blur(2px)');
    video.className = 'preview'; // a hover preview the site keeps invisible
    const hider = new VideoHider(video);
    const placement = new CanvasPlacement(video, canvas, hider);
    hider.hide();
    placement.apply(true);
    expect(css(canvas, 'opacity')).toEqual(['0', 'important']);
    expect(css(canvas, 'filter')).toEqual(['blur(2px)', 'important']);
    hider.restore();
    video.className = 'fading';
    placement.apply(true);
    expect(canvas.style.getPropertyValue('opacity')).toBe('0.4'); // not hidden: read directly
    style.remove();
  });

  it('a hidden video whose class or inline opacity the site changes: the new opacity is measured and passed on', async () => {
    const style = document.createElement('style');
    style.textContent = 'video.out { opacity: 0.25 }';
    document.head.append(style);
    const { video, canvas } = setup('');
    let changes = 0;
    const hider = new VideoHider(video, () => changes++);
    const placement = new CanvasPlacement(video, canvas, hider);
    hider.watch();
    hider.hide();
    expect(hider.siteOpacity).toBe('1');
    video.className = 'out'; // a crossfade to another player
    await Promise.resolve();
    expect(hider.siteOpacity).toBe('0.25');
    expect(changes).toBe(1);
    expect(css(video, 'opacity')).toEqual(['0', 'important']); // still hidden
    video.style.setProperty('opacity', '0.6');
    await Promise.resolve();
    expect(hider.siteOpacity).toBe('0.6');
    await Promise.resolve();
    expect(changes).toBe(2); // the measuring writes do not call back again
    placement.apply(true);
    expect(canvas.style.getPropertyValue('opacity')).toBe('0.6');
    hider.restore();
    expect(video.style.getPropertyValue('opacity')).toBe('0.6');
    hider.unwatch();
    style.remove();
  });

  it('a slotted video has its canvas in the same slot', () => {
    const { video, canvas, placement } = setup();
    video.slot = 'media';
    placement.apply(true);
    expect(canvas.slot).toBe('media');
  });
});

describe('VideoHider', () => {
  it('hides the video and gives back its own opacity, priority included', () => {
    const { video } = setup('opacity: 0.5 !important');
    const hider = new VideoHider(video);
    hider.hide();
    hider.hide();
    expect(css(video, 'opacity')).toEqual(['0', 'important']);
    hider.restore();
    expect(css(video, 'opacity')).toEqual(['0.5', 'important']);
    hider.restore();
    const plain = new VideoHider(setup('').video);
    plain.hide();
    plain.restore();
    expect(video.style.getPropertyValue('opacity')).toBe('0.5');
  });

  it('while watching, a site that rewrites the opacity has it remembered and the video hidden again', async () => {
    const { video } = setup('');
    const hider = new VideoHider(video);
    hider.watch();
    hider.hide();
    video.style.setProperty('opacity', '0.8'); // a player fading its video in
    await Promise.resolve();
    expect(css(video, 'opacity')).toEqual(['0', 'important']);
    hider.restore();
    expect(video.style.getPropertyValue('opacity')).toBe('0.8');
    video.style.setProperty('opacity', '0.3'); // not hidden: left alone
    await Promise.resolve();
    expect(video.style.getPropertyValue('opacity')).toBe('0.3');
    hider.unwatch();
    hider.hide();
    video.style.setProperty('opacity', '1');
    await Promise.resolve();
    expect(video.style.getPropertyValue('opacity')).toBe('1'); // no longer watched
  });
});

describe('leftovers of a copy whose world was destroyed (Firefox update)', () => {
  /** What such a copy leaves: its canvas after the video, and the video hidden with its own opacity on the element. */
  function leftover(style: string, saved: string | null) {
    const { video, canvas } = setup(style);
    canvas.setAttribute('data-uhdr', '');
    if (saved !== null) video.setAttribute(SAVED_OPACITY_ATTR, saved);
    return { video, canvas };
  }

  it('the saved opacity is on the element while hidden, and gone after the restore', () => {
    const { video } = setup('opacity: 0.5');
    const hider = new VideoHider(video);
    hider.hide();
    expect(video.getAttribute(SAVED_OPACITY_ATTR)).toBe('["0.5",""]');
    hider.restore();
    expect(video.hasAttribute(SAVED_OPACITY_ATTR)).toBe(false);
  });

  it('a new hider takes the saved value, not the leftover 0 !important', () => {
    const { video } = leftover('opacity: 0 !important', '["0.7","important"]');
    const hider = new VideoHider(video);
    hider.hide();
    hider.restore();
    expect(css(video, 'opacity')).toEqual(['0.7', 'important']);
  });

  it('removeStaleCanvases removes the overlay canvases right after the video, and nothing else', () => {
    const { video, canvas } = setup(); // canvas: a leftover overlay canvas
    canvas.setAttribute('data-uhdr', '');
    const second = document.createElement('canvas');
    second.setAttribute('data-uhdr', '');
    const sites = document.createElement('canvas'); // the site's own
    canvas.after(second, sites);
    removeStaleCanvases(video);
    expect(video.nextElementSibling).toBe(sites);
  });

  it('restoreLeftovers removes the canvases and gives the videos their opacity back', () => {
    const a = leftover('opacity: 0 !important', '["",""]');
    const b = leftover('opacity: 0 !important', 'not json');
    const c = leftover('opacity: 0.9', null); // not hidden: left alone
    restoreLeftovers(document);
    expect(document.querySelectorAll('canvas[data-uhdr]')).toHaveLength(0);
    for (const v of [a.video, b.video]) {
      expect(v.style.getPropertyValue('opacity')).toBe('');
      expect(v.hasAttribute(SAVED_OPACITY_ATTR)).toBe(false);
    }
    expect(c.video.style.getPropertyValue('opacity')).toBe('0.9');
  });
});
