// @vitest-environment happy-dom
// The canvas over the video's content box, and the video hidden under it with its own opacity given back.
import { afterEach, describe, expect, it } from 'vitest';
import { CanvasPlacement, VideoHider } from '../src/content/placement';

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
