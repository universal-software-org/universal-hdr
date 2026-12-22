import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { cappedCanvasSize, emptyLayout, fitLayout } from '../src/content/fit';
import type { Layout } from '../src/content/uniforms';

const blank = (): Layout => emptyLayout({ x: 9, y: 9, w: 9, h: 9, u0: 9, v0: 9, u1: 9, v1: 9 });
const EMPTY = { x: 0, y: 0, w: 0, h: 0, u0: 0, v0: 0, u1: 1, v1: 1 };

describe('fitLayout & cappedCanvasSize properties', () => {
  const size = fc.integer({ min: 1, max: 8000 });
  const token = fc.oneof(
    fc.constantFrom('left', 'right', 'top', 'bottom', 'center', 'bogus', 'calc(10% + 5px)'),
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

  it('draws integer pixels inside canvas with valid UVs and preserves contain/cover aspect ratio', () => {
    expect(fitLayout({ bw: 0, bh: 100, vw: 10, vh: 10, cssW: 1, cssH: 1, fit: 'fill', position: '' }, blank())).toEqual(
      EMPTY,
    );
    expect(
      fitLayout(
        { bw: 1920, bh: 1080, vw: 640, vh: 480, cssW: 960, cssH: 540, fit: 'contain', position: '50% 50%' },
        blank(),
      ),
    ).toEqual({ x: 240, y: 0, w: 1440, h: 1080, u0: 0, v0: 0, u1: 1, v1: 1 });
    expect(
      fitLayout(
        { bw: 1920, bh: 1080, vw: 640, vh: 480, cssW: 960, cssH: 540, fit: 'contain', position: 'right bottom' },
        blank(),
      ).x,
    ).toBe(480);
    expect(
      fitLayout(
        { bw: 1080, bh: 1920, vw: 640, vh: 480, cssW: 540, cssH: 960, fit: 'contain', position: 'left bottom' },
        blank(),
      ),
    ).toEqual({ x: 0, y: 1110, w: 1080, h: 810, u0: 0, v0: 0, u1: 1, v1: 1 });
    expect(
      fitLayout(
        { bw: 1920, bh: 1080, vw: 320, vh: 180, cssW: 960, cssH: 540, fit: 'none', position: '50% 50%' },
        blank(),
      ),
    ).toEqual({ x: 640, y: 360, w: 640, h: 360, u0: 0, v0: 0, u1: 1, v1: 1 });
    expect(
      fitLayout(
        { bw: 1920, bh: 1080, vw: 640, vh: 480, cssW: 960, cssH: 540, fit: 'contain', position: '10px 0px' },
        blank(),
      ).x,
    ).toBe(20);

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
        if (i.fit === 'contain' || i.fit === 'cover') {
          const s = (i.fit === 'contain' ? Math.min : Math.max)(i.bw / i.vw, i.bh / i.vh);
          expect(Math.abs((L.u1 - L.u0) * i.vw * s - L.w)).toBeLessThanOrEqual(1 + 1e-6);
          expect(Math.abs((L.v1 - L.v0) * i.vh * s - L.h)).toBeLessThanOrEqual(1 + 1e-6);
        }
      }),
      { numRuns: 500 },
    );
  });

  it('cappedCanvasSize never shrinks the picture below native resolution', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 64, max: 3840 }),
        fc.integer({ min: 64, max: 2160 }),
        fc.integer({ min: 64, max: 3840 }),
        fc.integer({ min: 64, max: 2160 }),
        fc.constantFrom('fill', 'contain', 'cover', 'none', 'scale-down'),
        (dispW, dispH, vw, vh, fit) => {
          const [bw, bh] = cappedCanvasSize({ dispW, dispH, vw, vh, cssW: dispW, cssH: dispH, fit });
          expect(bw).toBeLessThanOrEqual(dispW);
          expect(bh).toBeLessThanOrEqual(dispH);
          const full = fitLayout(
            { bw: dispW, bh: dispH, vw, vh, cssW: dispW, cssH: dispH, fit, position: '50% 50%' },
            blank(),
          );
          const capped = fitLayout({ bw, bh, vw, vh, cssW: dispW, cssH: dispH, fit, position: '50% 50%' }, blank());
          const visW = Math.round(vw * (full.u1 - full.u0));
          const visH = Math.round(vh * (full.v1 - full.v0));
          expect(capped.w).toBeGreaterThanOrEqual(Math.min(full.w, visW) - 1);
          expect(capped.h).toBeGreaterThanOrEqual(Math.min(full.h, visH) - 1);
        },
      ),
      { numRuns: 300 },
    );
  });
});
