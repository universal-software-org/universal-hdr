// @vitest-environment happy-dom
// CanvasPlacement content-box/drift/transform math, VideoHider opacity/MutationObserver, and leftover cleanup.
import { afterEach, describe, expect, it } from 'vitest';
import {
  CanvasPlacement,
  SAVED_OPACITY_ATTR,
  VideoHider,
  removeStaleCanvases,
  restoreLeftovers,
} from '../src/content/placement';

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
  it('covers content box with !important, follows fixed/transform-origin/clip-path/slot, and recovers from style wipe', () => {
    const { video, canvas, placement } = setup(
      'padding: 10px; position: fixed; transform: scale(2); transform-origin: 50px 60px;',
    );
    video.slot = 'media';
    placement.clipBottom = 48;
    placement.apply(true);
    expect([placement.cssW, placement.cssH]).toEqual([640, 360]);
    expect(css(canvas, 'left')).toEqual(['32px', 'important']);
    expect(css(canvas, 'top')).toEqual(['43px', 'important']);
    expect(css(canvas, 'transform-origin')[0]).toBe('38px 47px');
    expect(css(canvas, 'clip-path')[0]).toBe('inset(0px 0px 48px 0px)');
    expect(canvas.slot).toBe('media');

    placement.apply(false);
    expect(css(canvas, 'display')[0]).toBe('none');
    canvas.removeAttribute('style');
    placement.apply(true);
    expect(css(canvas, 'width')[0]).toBe('640px');
  });

  it('corrects containing-block drift, bails out under ancestor scale, and re-attaches moved/removed canvas', () => {
    const { video, canvas, placement } = setup();
    const rect = (left: number, top: number, width: number) => ({ left, top, width }) as DOMRect;
    video.getBoundingClientRect = () => rect(100, 200, 664);
    canvas.getBoundingClientRect = () => rect(127, 220, 640);
    placement.apply(true);
    expect(css(canvas, 'left')).toEqual(['17px', 'important']);
    expect(css(canvas, 'top')).toEqual(['36px', 'important']);

    canvas.getBoundingClientRect = () => rect(127, 220, 1280); // ancestor-scaled: bail out
    placement.invalidate();
    placement.apply(true);
    expect(css(canvas, 'left')[0]).toBe('32px');

    canvas.remove();
    placement.keepPlaced(true);
    expect(video.nextSibling).toBe(canvas);
  });
});

describe('VideoHider & leftover cleanup', () => {
  it('propagates site class/inline opacity while hidden, preserves !important priority, and cleans up after unwatch', async () => {
    const style = document.createElement('style');
    style.textContent = 'video.out { opacity: 0.25 }';
    document.head.append(style);
    const { video, canvas } = setup('opacity: 0.5 !important; filter: blur(2px)');
    let changes = 0;
    const hider = new VideoHider(video, () => changes++);
    const placement = new CanvasPlacement(video, canvas, hider);
    hider.watch();
    hider.hide();
    expect(css(video, 'opacity')).toEqual(['0', 'important']);
    expect(video.getAttribute(SAVED_OPACITY_ATTR)).toBe('["0.5","important"]');

    video.style.setProperty('opacity', '0.6');
    await Promise.resolve();
    expect(hider.siteOpacity).toBe('0.6');
    expect(css(video, 'opacity')).toEqual(['0', 'important']);
    placement.apply(true);
    expect(canvas.style.getPropertyValue('opacity')).toBe('0.6');
    expect(css(canvas, 'filter')).toEqual(['blur(2px)', 'important']);

    hider.restore();
    expect(video.style.getPropertyValue('opacity')).toBe('0.6');
    expect(video.hasAttribute(SAVED_OPACITY_ATTR)).toBe(false);
    expect(changes).toBeGreaterThanOrEqual(1);
    hider.unwatch();
    style.remove();
  });

  it('recovers saved opacity across worlds and removes only stale uhdr canvases', () => {
    const { video, canvas } = setup('opacity: 0 !important');
    video.setAttribute(SAVED_OPACITY_ATTR, '["0.7","important"]');
    const hider = new VideoHider(video);
    hider.hide();
    hider.restore();
    expect(css(video, 'opacity')).toEqual(['0.7', 'important']);

    canvas.setAttribute('data-uhdr', '');
    const sites = document.createElement('canvas');
    canvas.after(sites);
    removeStaleCanvases(video);
    expect(video.nextElementSibling).toBe(sites);

    const le = setup('opacity: 0 !important');
    le.canvas.setAttribute('data-uhdr', '');
    le.video.setAttribute(SAVED_OPACITY_ATTR, 'not json');
    restoreLeftovers(document);
    expect(document.querySelectorAll('canvas[data-uhdr]')).toHaveLength(0);
    expect(le.video.style.getPropertyValue('opacity')).toBe('');
  });
});
