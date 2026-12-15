// @vitest-environment happy-dom
// Keeps formal/claim.qnt honest: three copies of the real claim.ts on one DOM, driven through the model's actions in random order,
// with the model's invariants checked after each.
import fc from 'fast-check';
import { beforeAll, expect, it, vi } from 'vitest';

type Claim = typeof import('../src/content/claim');
type Status = 'running' | 'orphaned' | 'stopped' | 'destroyed';

const copies: { claim: Claim; status: Status; drives: Set<number> }[] = [];
let videos: HTMLVideoElement[] = [];

beforeAll(async () => {
  for (let i = 0; i < 3; i++) {
    vi.resetModules(); // each copy is its own JS world
    const claim = await import('../src/content/claim');
    const copy = { claim, status: 'running' as Status, drives: new Set<number>() };
    claim.answerPings(() => copy.status === 'running');
    copies.push(copy);
  }
});

const action = fc.record({
  kind: fc.constantFrom('claim', 'claim', 'claim', 'release', 'orphan', 'shutdown', 'destroyWorld'),
  c: fc.nat(2),
  v: fc.nat(1),
});

it('keeps one working driver per video, backed by its claim, and no stale claim blocks', () => {
  fc.assert(
    fc.property(fc.array(action, { maxLength: 40 }), (actions) => {
      for (const copy of copies) Object.assign(copy, { status: 'running', drives: new Set() });
      videos = [document.createElement('video'), document.createElement('video')];
      document.body.replaceChildren(...videos);

      for (const { kind, c, v } of actions) {
        const copy = copies[c]!;
        const video = videos[v]!;
        const runs = copy.status === 'running' || copy.status === 'orphaned';
        if (kind === 'claim' && runs && !copy.drives.has(v)) {
          const taken = copies.some((o) => o !== copy && o.status === 'running' && o.drives.has(v));
          expect(copy.claim.claimVideo(video)).toBe(!taken);
          if (!taken) copy.drives.add(v);
        } else if (kind === 'release' && runs && copy.drives.delete(v)) {
          copy.claim.releaseVideo(video);
        } else if (kind === 'orphan' && copy.status === 'running') {
          copy.status = 'orphaned';
        } else if (kind === 'shutdown' && copy.status === 'orphaned') {
          copy.status = 'stopped';
          for (const d of copy.drives) copy.claim.releaseVideo(videos[d]!);
          copy.drives.clear();
        } else if (kind === 'destroyWorld' && runs) {
          copy.status = 'destroyed';
        }
        videos.forEach((el, i) => {
          const live = copies.filter((o) => o.status === 'running' && o.drives.has(i));
          expect(live.length).toBeLessThanOrEqual(1);
          for (const o of live) expect(el.getAttribute(o.claim.OWNER_ATTR)).toBe(o.claim.COPY_ID);
        });
      }
    }),
    { numRuns: 500 },
  );
});
