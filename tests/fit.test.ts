import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { cappedCanvasSize, emptyLayout, fitLayout } from '../src/content/fit';
import type { FitInput } from '../src/content/fit';
import type { Layout } from '../src/content/uniforms';

const blank = (): Layout => emptyLayout({ x: 9, y: 9, w: 9, h: 9, u0: 9, v0: 9, u1: 9, v1: 9 });
const EMPTY = { x: 0, y: 0, w: 0, h: 0, u0: 0, v0: 0, u1: 1, v1: 1 };

/** A 1920x1080 canvas over a 960x540 CSS box (dpr 2), showing a video of the given size. */
const fit = (vw: number, vh: number, more: Partial<FitInput> = {}): Layout =>
  fitLayout({ bw: 1920, bh: 1080, vw, vh, cssW: 960, cssH: 540, fit: 'fill', position: '50% 50%', ...more }, blank());

describe('fitLayout', () => {
  it.each([
    ['no video size', { vw: 0 }],
    ['no canvas size', { bw: 0 }],
  ])('is empty with %s', (_, more) => {
    expect(
      fitLayout({ bw: 100, bh: 100, vw: 10, vh: 10, cssW: 1, cssH: 1, fit: 'fill', position: '', ...more }, blank()),
    ).toEqual(EMPTY);
  });

  it('fill stretches over the whole canvas, also an unknown fit', () => {
    const want = { x: 0, y: 0, w: 1920, h: 1080, u0: 0, v0: 0, u1: 1, v1: 1 };
    expect(fit(640, 480)).toEqual(want);
    expect(fit(640, 480, { fit: 'stretch' })).toEqual(want);
  });

  it('contain letterboxes a 4:3 video in the middle', () => {
    expect(fit(640, 480, { fit: 'contain' })).toEqual({ x: 240, y: 0, w: 1440, h: 1080, u0: 0, v0: 0, u1: 1, v1: 1 });
  });

  it('contain follows object-position', () => {
    expect(fit(640, 480, { fit: 'contain', position: 'left top' }).x).toBe(0);
    expect(fit(640, 480, { fit: 'contain', position: 'right top' }).x).toBe(480);
    expect(fit(640, 480, { fit: 'contain', position: '10px 0px' }).x).toBe(20); // CSS px times dpr
  });

  it('cover crops the overflowing source and shows its middle', () => {
    const L = fit(640, 480, { fit: 'cover' });
    expect(L).toMatchObject({ x: 0, y: 0, w: 1920, h: 1080, u0: 0, u1: 1 });
    expect(L.v0).toBeCloseTo(0.125);
    expect(L.v1).toBeCloseTo(0.875);
  });

  it('none shows the video at its CSS size (scaled by dpr), cropped when larger', () => {
    expect(fit(320, 180, { fit: 'none' })).toEqual({ x: 640, y: 360, w: 640, h: 360, u0: 0, v0: 0, u1: 1, v1: 1 });
    const big = fit(1920, 1080, { fit: 'none' });
    expect(big).toMatchObject({ x: 0, y: 0, w: 1920, h: 1080 });
    expect(big.u0).toBeCloseTo(0.25);
    expect(big.u1).toBeCloseTo(0.75);
  });

  it('scale-down is none for a small video and contain for a big one', () => {
    expect(fit(320, 180, { fit: 'scale-down' })).toEqual(fit(320, 180, { fit: 'none' }));
    expect(fit(3840, 2160, { fit: 'scale-down' })).toEqual(fit(3840, 2160, { fit: 'contain' }));
  });

  it('is empty when object-position moves the picture off the canvas', () => {
    expect(fit(320, 180, { fit: 'none', position: '5000px 0px' })).toEqual(EMPTY);
  });

  it('a calc() position is centered', () => {
    expect(fit(640, 480, { fit: 'contain', position: 'calc(10% + 5px) 0%' }).x).toBe(240);
  });
});

describe('fitLayout, for any canvas, video and CSS', () => {
  const size = fc.integer({ min: 1, max: 8000 });
  const token = fc.oneof(
    fc.constantFrom('left', 'right', 'top', 'bottom', 'center', 'bogus'),
    fc.integer({ min: -200, max: 300 }).map((n) => `${n}%`),
    fc.integer({ min: -5000, max: 5000 }).map((n) => `${n}px`),
  );
  const input = fc.record({
    bw: size,
    bh: size,
    vw: size,
    vh: size,
    cssW: size,
    cssH: size,
    fit: fc.constantFrom('fill', 'contain', 'cover', 'none', 'scale-down'),
    position: fc.tuple(token, token).map((t) => t.join(' ')),
  });

  it('draws whole pixels inside the canvas and shows a part of the source, or nothing', () => {
    fc.assert(
      fc.property(input, (i) => {
        const L = fitLayout(i, blank());
        if (L.w === 0) {
          expect(L).toEqual(EMPTY);
          return;
        }
        expect([L.x, L.y, L.w, L.h].every(Number.isInteger)).toBe(true);
        expect(L.x >= 0 && L.y >= 0 && L.w > 0 && L.h > 0 && L.x + L.w <= i.bw && L.y + L.h <= i.bh).toBe(true);
        expect(0 <= L.u0 && L.u0 <= L.u1 && L.u1 <= 1 && 0 <= L.v0 && L.v0 <= L.v1 && L.v1 <= 1).toBe(true);
      }),
      { numRuns: 2000 },
    );
  });

  it('contain and cover keep the aspect ratio, to the pixel', () => {
    fc.assert(
      fc.property(input, fc.constantFrom('contain', 'cover'), (i, mode) => {
        const L = fitLayout({ ...i, fit: mode }, blank());
        if (L.w === 0) return;
        const s = (mode === 'contain' ? Math.min : Math.max)(i.bw / i.vw, i.bh / i.vh);
        // the source part shown, at the one scale of both axes, is the rectangle drawn (rounding moves each edge by half a pixel)
        expect(Math.abs((L.u1 - L.u0) * i.vw * s - L.w)).toBeLessThanOrEqual(1 + 1e-6);
        expect(Math.abs((L.v1 - L.v0) * i.vh * s - L.h)).toBeLessThanOrEqual(1 + 1e-6);
      }),
      { numRuns: 2000 },
    );
  });
});

describe('cappedCanvasSize', () => {
  it.each([
    ['contain', 1920, 1080, 1920, 800, 1920, 1080, [1920, 1080], [1920, 800]],
    ['contain', 1920, 1080, 1080, 1920, 1920, 1080, [1920, 1080], [608, 1080]],
    ['contain', 3840, 2160, 1440, 1080, 3840, 2160, [1920, 1080], [1440, 1080]],
    ['contain', 2721, 1531, 1920, 1080, 1088, 612, [1920, 1080], [1920, 1080]],
    ['scale-down', 1920, 1080, 640, 360, 1920, 1080, [1920, 1080], [640, 360]],
    ['scale-down', 1920, 1080, 640, 360, 960, 540, [960, 540], [640, 360]],
    ['none', 1920, 1080, 640, 360, 1920, 1080, [1920, 1080], [640, 360]],
    ['none', 1920, 1080, 640, 360, 960, 540, [960, 540], [640, 360]],
    ['fill', 1920, 1080, 1920, 800, 1920, 1080, [1920, 800], [1920, 800]],
    ['cover', 1920, 1080, 1920, 800, 1920, 1080, [1422, 800], [1422, 800]],
  ] as const)(
    '%s %dx%d with src %dx%d (css %dx%d) never shrinks the picture below native',
    (mode, dispW, dispH, vw, vh, cssW, cssH, wantCanvas, wantPic) => {
      const [bw, bh] = cappedCanvasSize({ dispW, dispH, vw, vh, cssW, cssH, fit: mode });
      expect([bw, bh]).toEqual(wantCanvas);
      const L = fitLayout({ bw, bh, vw, vh, cssW, cssH, fit: mode, position: '50% 50%' }, blank());
      expect([L.w, L.h]).toEqual(wantPic);
    },
  );
});
