import { describe, expect, it } from 'vitest';

import { canvasStyleFor } from '../src/content/placement';

const cs = {
  position: 'static',
  zIndex: '3',
  transform: 'none',
  borderRadius: '4px',
  filter: '',
  display: 'inline-block',
  visibility: 'visible',
};
const box = { left: 10, top: 20, width: 640, height: 360 };
const extra = { opacity: '0.5', origin: '320px 180px', hidden: false, clipBottom: 0 };
const props = (over: Partial<typeof cs> = {}, e: Partial<typeof extra> = {}) =>
  new Map(canvasStyleFor({ ...cs, ...over }, box, { ...extra, ...e }));

describe('canvasStyleFor', () => {
  it('places the canvas over the video with the site’s own opacity, filter and corners', () => {
    const p = props();
    expect(p.get('position')).toBe('absolute');
    expect([p.get('left'), p.get('top'), p.get('width'), p.get('height')]).toEqual(['10px', '20px', '640px', '360px']);
    expect([p.get('opacity'), p.get('filter'), p.get('border-radius'), p.get('z-index')]).toEqual([
      '0.5',
      'none',
      '4px',
      '3',
    ]);
    expect(p.get('pointer-events')).toBe('none');
  });
  it('follows a fixed video with a fixed canvas', () => {
    expect(props({ position: 'fixed' }).get('position')).toBe('fixed');
  });
  it('hides the canvas when the video is hidden or no picture is shown', () => {
    expect(props({ display: 'none' }).get('display')).toBe('none');
    expect(props({}, { hidden: true }).get('display')).toBe('none');
    expect(props({ visibility: 'hidden' }).get('visibility')).toBe('hidden');
    expect(props().get('display')).toBe('block');
  });
  it('clips the bottom only when asked', () => {
    expect(props().get('clip-path')).toBe('none');
    expect(props({}, { clipBottom: 6 }).get('clip-path')).toBe('inset(0px 0px 6px 0px)');
  });
});
