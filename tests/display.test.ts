import { describe, expect, it, vi } from 'vitest';
import { distToRect, resolveDisplay, safeResolve } from '../src/background/display';
import type { ChromeLike, DisplayLike, WindowLike } from '../src/background/display';

const B = { left: 100, top: 50, width: 200, height: 100 }; // x 100..300, y 50..150

describe('distToRect', () => {
  it('is 0 inside, on the edge and on corners', () => {
    expect(distToRect(150, 100, B)).toBe(0);
    expect(distToRect(100, 50, B)).toBe(0);
    expect(distToRect(300, 150, B)).toBe(0);
  });
  it('returns squared distance horizontally', () => {
    expect(distToRect(90, 100, B)).toBe(100);
    expect(distToRect(310, 100, B)).toBe(100);
  });
  it('returns squared distance vertically', () => {
    expect(distToRect(150, 40, B)).toBe(100);
    expect(distToRect(150, 160, B)).toBe(100);
  });
  it('is dx^2 + dy^2 diagonally', () => {
    expect(distToRect(97, 46, B)).toBe(9 + 16);
    expect(distToRect(304, 153, B)).toBe(16 + 9);
  });
  it('handles negative-origin displays', () => {
    const left = { left: -1920, top: 0, width: 1920, height: 1080 };
    expect(distToRect(-100, 500, left)).toBe(0);
    expect(distToRect(10, 500, left)).toBe(100);
  });
});

const D1: DisplayLike = {
  id: '1',
  name: 'Main',
  isPrimary: true,
  bounds: { left: 0, top: 0, width: 1920, height: 1080 },
};
const D2: DisplayLike = {
  id: '2',
  name: 'Side',
  isPrimary: false,
  bounds: { left: 1920, top: 0, width: 1920, height: 1080 },
};

function fake(
  win: WindowLike | undefined,
  displays: DisplayLike[] | undefined,
): ChromeLike & { calls: { get: ReturnType<typeof vi.fn>; getInfo: ReturnType<typeof vi.fn> } } {
  const get = vi.fn(async () => win);
  const getInfo = vi.fn(async () => displays as DisplayLike[]);
  return { windows: { get }, system: { display: { getInfo } }, calls: { get, getInfo } };
}

describe('resolveDisplay', () => {
  it('minimized window -> null without querying displays', async () => {
    const c = fake({ state: 'minimized', left: 0, top: 0, width: 100, height: 100 }, [D1]);
    expect(await resolveDisplay(1, c)).toBeNull();
    expect(c.calls.getInfo).not.toHaveBeenCalled();
  });
  it('missing window -> null', async () => {
    expect(await resolveDisplay(1, fake(undefined, [D1]))).toBeNull();
  });
  it('no displays (empty / undefined) -> null', async () => {
    expect(await resolveDisplay(1, fake({ left: 0, top: 0, width: 10, height: 10 }, []))).toBeNull();
    expect(await resolveDisplay(1, fake({ left: 0, top: 0, width: 10, height: 10 }, undefined))).toBeNull();
  });
  it('passes the window id through', async () => {
    const c = fake({ left: 0, top: 0, width: 10, height: 10 }, [D1]);
    await resolveDisplay(42, c);
    expect(c.calls.get).toHaveBeenCalledWith(42);
  });
  it('window centre inside a display picks it and returns the shaped result', async () => {
    const r = await resolveDisplay(
      1,
      fake({ state: 'normal', left: 2000, top: 100, width: 800, height: 600 }, [D1, D2]),
    );
    expect(r).toEqual({ id: '2', name: 'Side', isPrimary: false, bounds: D2.bounds });
  });
  it('inside-bounds short-circuits: first display containing the centre wins (overlap)', async () => {
    const overlapping: DisplayLike = {
      id: '3',
      name: 'Overlap',
      bounds: { left: 0, top: 0, width: 5000, height: 5000 },
    };
    const r = await resolveDisplay(1, fake({ left: 100, top: 100, width: 100, height: 100 }, [D1, overlapping]));
    expect(r?.id).toBe('1');
  });
  it('centre outside every display picks the nearest', async () => {
    // centre at x=4400 -> nearer to D2 (right edge 3840) than D1
    const r = await resolveDisplay(1, fake({ left: 4300, top: 100, width: 200, height: 100 }, [D1, D2]));
    expect(r?.id).toBe('2');
    // centre at x=-500 -> D1
    const r2 = await resolveDisplay(1, fake({ left: -600, top: 100, width: 200, height: 100 }, [D2, D1]));
    expect(r2?.id).toBe('1');
  });
  it('tie on distance keeps the first', async () => {
    const A: DisplayLike = { id: 'a', bounds: { left: 0, top: 0, width: 100, height: 100 } };
    const Bd: DisplayLike = { id: 'b', bounds: { left: 200, top: 0, width: 100, height: 100 } };
    const r = await resolveDisplay(1, fake({ left: 150, top: 0, width: 0, height: 100 }, [A, Bd]));
    expect(r?.id).toBe('a');
  });
  it("missing name -> '' and missing isPrimary -> false", async () => {
    const d: DisplayLike = { id: '9', bounds: D1.bounds };
    const r = await resolveDisplay(1, fake({ left: 0, top: 0, width: 10, height: 10 }, [d]));
    expect(r).toEqual({ id: '9', name: '', isPrimary: false, bounds: D1.bounds });
  });
  it('missing window geometry defaults to 0 (centre at origin)', async () => {
    const r = await resolveDisplay(1, fake({}, [D2, D1]));
    expect(r?.id).toBe('1');
  });
});

describe('safeResolve', () => {
  const win = { left: 0, top: 0, width: 10, height: 10 };
  it('resolves normally', async () => {
    expect((await safeResolve(1, fake(win, [D1])))?.id).toBe('1');
  });
  it.each([undefined, null, -1])('invalid window id %s -> null', async (id) => {
    const c = fake(win, [D1]);
    expect(await safeResolve(id, c)).toBeNull();
    expect(c.calls.get).not.toHaveBeenCalled();
  });
  it('windowId 0 is valid', async () => {
    expect((await safeResolve(0, fake(win, [D1])))?.id).toBe('1');
  });
  it('missing system.display -> null', async () => {
    expect(await safeResolve(1, { windows: { get: async () => win } })).toBeNull();
    expect(await safeResolve(1, { windows: { get: async () => win }, system: {} })).toBeNull();
  });
  it('swallows errors from chrome APIs', async () => {
    const c: ChromeLike = {
      windows: {
        get: async () => {
          throw new Error('No window with id');
        },
      },
      system: { display: { getInfo: async () => [D1] } },
    };
    expect(await safeResolve(1, c)).toBeNull();
  });
});
