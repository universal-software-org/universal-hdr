import fc from 'fast-check';
import { describe, expect, it, vi } from 'vitest';
import { TabBadges } from '../src/background/badge';
import { BADGE_STYLE, badgeFor, mergeBadges, sameBadge, tierText, type Badge } from '../src/shared/badge';
import type { OverlayStatus, StatusFrame } from '../src/shared/types';

const overlay = (over: Partial<OverlayStatus> = {}): OverlayStatus => ({
  w: 1920,
  h: 1080,
  srcW: 1280,
  srcH: 720,
  fps: 30,
  state: 'running',
  hdrAvailable: true,
  toneMapping: true,
  sourceHdr: false,
  sourceTransfer: null,
  colorSpace: 'srgb-linear',
  encoding: 'linear',
  upscaler: 'EASU',
  tier: 'low',
  hdrOn: true,
  vsrOn: true,
  upscalerNote: null,
  adaptive: 0.6,
  ...over,
});
const frame = (over: Partial<StatusFrame> = {}): StatusFrame => ({
  frame: 'https://example.com/',
  supported: true,
  secureContext: true,
  platform: 'Windows',
  enabled: true,
  display: null,
  profileActive: false,
  siteDisabled: false,
  gpu: null,
  gpuError: null,
  hdrAvailable: true,
  displayHdr: true,
  power: { state: 'plugged', source: 'battery-api' },
  overlays: [overlay()],
  failures: [],
  ...over,
});

describe('badgeFor', () => {
  it('HDR output running: green kind with the running tier', () => {
    for (const [tier, text] of [
      ['low', 'LOW'],
      ['lite', 'LITE'],
      ['medium', 'MED'],
      ['high', 'HIGH'],
      ['max', 'MAX'],
    ] as const) {
      expect(badgeFor(frame({ overlays: [overlay({ tier })] }))).toEqual({ kind: 'hdr', text });
    }
  });
  it('SDR output: amber kind, paused / offscreen overlays still count', () => {
    expect(badgeFor(frame({ overlays: [overlay({ hdrAvailable: false, tier: 'medium' })] }))).toEqual({
      kind: 'sdr',
      text: 'MED',
    });
    expect(badgeFor(frame({ overlays: [overlay({ state: 'paused', tier: 'lite' })] }))).toEqual({
      kind: 'hdr',
      text: 'LITE',
    });
    expect(badgeFor(frame({ overlays: [overlay({ state: 'offscreen' })] }))?.kind).toBe('hdr');
  });
  it('the HDR switch off greys the colour, the Super Resolution switch off makes the text OFF (like the extension being off)', () => {
    expect(badgeFor(frame({ overlays: [overlay({ hdrOn: false, tier: 'medium' })] }))).toEqual({
      kind: 'off',
      text: 'MED',
    });
    expect(badgeFor(frame({ overlays: [overlay({ vsrOn: false, tier: 'medium' })] }))).toEqual({
      kind: 'hdr',
      text: 'OFF',
    });
    expect(badgeFor(frame({ overlays: [overlay({ hdrOn: false, vsrOn: false })] }))).toEqual({
      kind: 'off',
      text: 'OFF',
    });
    expect(badgeFor(frame({ overlays: [overlay({ hdrOn: true, vsrOn: false, hdrAvailable: false })] }))).toEqual({
      kind: 'sdr',
      text: 'OFF',
    });
  });
  it('a native HDR source that is bypassed: grey HDR', () => {
    expect(
      badgeFor(frame({ overlays: [overlay({ sourceHdr: true, state: 'bypassed (native HDR source)' })] })),
    ).toEqual({ kind: 'bypass', text: 'HDR' });
  });
  it('disabled globally or for the site: grey OFF, even with no video', () => {
    expect(badgeFor(frame({ enabled: false, overlays: [] }))).toEqual({ kind: 'off', text: 'OFF' });
    expect(badgeFor(frame({ siteDisabled: true }))).toEqual({ kind: 'off', text: 'OFF' });
  });
  it('no video and nothing wrong: null; failures without a running overlay: red', () => {
    expect(badgeFor(frame({ overlays: [] }))).toBeNull();
    expect(badgeFor(frame({ overlays: [], failures: [{ src: 'a.mp4', reason: 'GPU lost' }] }))).toEqual({
      kind: 'error',
      text: 'ERR',
    });
    expect(badgeFor(frame({ failures: [{ src: 'a.mp4', reason: 'x' }] }))?.kind).toBe('hdr'); // another video runs: show that
  });
  it('text fits the badge and every kind has colours', () => {
    for (const t of ['low', 'lite', 'medium', 'high', 'max', 'unknown'])
      expect(tierText(t).length).toBeLessThanOrEqual(4);
    expect(tierText('unknown')).toBe('LOW');
    for (const k of ['hdr', 'sdr', 'bypass', 'off', 'error'] as const)
      expect(BADGE_STYLE[k].color).toMatch(/^#[0-9a-f]{6}$/);
  });
});

describe('mergeBadges', () => {
  const b = (kind: Badge['kind'], text = 'X'): Badge => ({ kind, text });
  it('hdr beats sdr beats bypass beats error beats off; the first of equals wins; empty gives null', () => {
    expect(mergeBadges([b('error'), b('off'), b('bypass'), b('sdr'), b('hdr', 'A'), b('hdr', 'B')])).toEqual(
      b('hdr', 'A'),
    );
    expect(mergeBadges([b('off'), b('error'), b('off')])?.kind).toBe('error'); // a failure where nothing works
    expect(mergeBadges([b('off'), b('bypass')])?.kind).toBe('bypass');
    expect(mergeBadges([null, undefined])).toBeNull();
    expect(mergeBadges([])).toBeNull();
  });
  it('sameBadge compares kind and text', () => {
    expect(sameBadge(b('hdr', 'MED'), b('hdr', 'MED'))).toBe(true);
    expect(sameBadge(b('hdr', 'MED'), b('hdr', 'LOW'))).toBe(false);
    expect(sameBadge(null, null)).toBe(true);
    expect(sameBadge(null, b('off'))).toBe(false);
  });
});

describe('TabBadges (background)', () => {
  const fake = () => ({ setBadgeText: vi.fn(), setBadgeBackgroundColor: vi.fn(), setBadgeTextColor: vi.fn() });
  it("shows the best badge of a tab's frames and clears it when they have nothing", () => {
    const a = fake();
    const t = new TabBadges(a);
    t.report(7, 0, { kind: 'off', text: 'OFF' });
    t.report(7, 3, { kind: 'hdr', text: 'LITE' });
    expect(a.setBadgeText).toHaveBeenLastCalledWith({ tabId: 7, text: 'LITE' });
    expect(a.setBadgeBackgroundColor).toHaveBeenLastCalledWith({ tabId: 7, color: BADGE_STYLE.hdr.color });
    expect(a.setBadgeTextColor).toHaveBeenLastCalledWith({ tabId: 7, color: BADGE_STYLE.hdr.textColor });
    t.report(7, 3, null);
    expect(a.setBadgeText).toHaveBeenLastCalledWith({ tabId: 7, text: 'OFF' });
    t.report(7, 0, null);
    expect(a.setBadgeText).toHaveBeenLastCalledWith({ tabId: 7, text: '' });
  });
  it("keeps tabs apart and forgets a tab's frames", () => {
    const a = fake();
    const t = new TabBadges(a);
    t.report(1, 0, { kind: 'hdr', text: 'HIGH' });
    t.report(2, 0, { kind: 'sdr', text: 'LOW' });
    expect(a.setBadgeText).toHaveBeenLastCalledWith({ tabId: 2, text: 'LOW' });
    t.forget(1);
    t.report(1, 5, { kind: 'sdr', text: 'MED' });
    expect(a.setBadgeText).toHaveBeenLastCalledWith({ tabId: 1, text: 'MED' }); // the old HIGH frame is gone
  });
  it('survives a closed tab and an API without setBadgeTextColor', () => {
    const t = new TabBadges({
      setBadgeText: () => {
        throw new Error('No tab with id');
      },
      setBadgeBackgroundColor: vi.fn(),
    });
    expect(() => t.report(9, 0, { kind: 'hdr', text: 'LOW' })).not.toThrow();
    const u = new TabBadges({ setBadgeText: vi.fn(), setBadgeBackgroundColor: vi.fn() });
    expect(() => u.report(9, 0, { kind: 'hdr', text: 'LOW' })).not.toThrow();
  });
});

describe('mergeBadges, for any reports', () => {
  const badge = fc.record({
    kind: fc.constantFrom<Badge['kind']>('hdr', 'sdr', 'bypass', 'off', 'error'),
    text: fc.constantFrom('LOW', 'LITE', 'MED', 'HIGH', 'MAX', 'OFF', 'ERR', 'HDR'),
  });
  const reports = fc.array(fc.option(badge), { maxLength: 6 });

  it('the colour does not depend on the order of the frames, and the badge is one that was reported', () => {
    fc.assert(
      fc.property(
        reports.chain((list) => fc.tuple(fc.constant(list), fc.shuffledSubarray(list, { minLength: list.length }))),
        ([list, shuffled]) => {
          const best = mergeBadges(list);
          expect(mergeBadges(shuffled)?.kind).toBe(best?.kind);
          if (best) expect(list).toContain(best);
        },
      ),
    );
  });

  it('merging the overlays of each frame first changes nothing', () => {
    fc.assert(
      fc.property(reports, reports, (a, b) => {
        expect(mergeBadges([mergeBadges(a), mergeBadges(b)])).toBe(mergeBadges([...a, ...b]));
      }),
    );
  });
});
