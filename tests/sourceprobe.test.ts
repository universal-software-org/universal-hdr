// @vitest-environment happy-dom
// Native HDR source detection from the decoded frame's transfer: when it looks, when it gives up on a source, and what it reports.
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { SourceProbe } from '../src/content/sourceprobe';

let transfer: string | null;
let fail: boolean;
let made: number;
const closed: unknown[] = [];

beforeEach(() => {
  transfer = 'bt709';
  fail = false;
  made = 0;
  closed.length = 0;
  vi.stubGlobal(
    'VideoFrame',
    class {
      colorSpace = { transfer };
      constructor() {
        made++;
        if (fail) throw new DOMException('no frame', 'InvalidStateError');
      }
      close() {
        closed.push(this);
      }
    },
  );
});
afterEach(() => vi.unstubAllGlobals());

function video(src = 'https://example.test/a.mp4'): HTMLVideoElement {
  const v = document.createElement('video');
  Object.defineProperty(v, 'currentSrc', { configurable: true, get: () => src });
  return v;
}

it('looks on the first frame and then every 120 frames, and says when HDR changes', () => {
  const p = new SourceProbe();
  const v = video();
  expect(p.check(v)).toBe(false); // SDR, as before
  expect([p.hdr, p.transfer]).toEqual([false, 'bt709']);
  transfer = 'pq';
  for (let i = 2; i <= 120; i++) expect(p.check(v)).toBe(false);
  expect(made).toBe(1);
  expect(p.check(v)).toBe(true); // frame 121
  expect([p.hdr, p.transfer]).toEqual([true, 'pq']);
  expect(closed).toHaveLength(2); // every frame it made is closed
});

it('a new source is looked at on its next frame', () => {
  const p = new SourceProbe();
  p.check(video());
  transfer = 'hlg';
  expect(p.check(video('https://example.test/b.mp4'))).toBe(true);
  transfer = 'bt709';
  p.reset();
  expect(p.check(video('https://example.test/b.mp4'))).toBe(true);
  expect(p.hdr).toBe(false);
});

it('keeps trying a source without a frame yet, and gives up on it after five failures', () => {
  const p = new SourceProbe();
  const v = video();
  fail = true;
  for (let i = 0; i < 5; i++) expect(p.check(v)).toBe(false);
  expect(made).toBe(5);
  fail = false;
  p.check(v); // given up until the re-probe
  expect(made).toBe(5);
});

it('does nothing where VideoFrame does not exist', () => {
  vi.stubGlobal('VideoFrame', undefined);
  expect(new SourceProbe().check(video())).toBe(false);
});
