// Pure-Node shared & background contracts: presets, display geometry, badges, and uniform ABI packing.
import fc from 'fast-check';
import { describe, expect, it, vi } from 'vitest';
import { TabBadges } from '../src/background/badge';
import {
  distToRect,
  resolveDisplay,
  safeResolve,
  type ChromeLike,
  type DisplayLike,
  type WindowLike,
} from '../src/background/display';
import { U, UNIFORM_FLOATS, packUniforms, type UniformInputs, type UniformSettings } from '../src/content/uniforms';
import { BADGE_STYLE, badgeFor, mergeBadges, sameBadge, tierText, type Badge } from '../src/shared/badge';
import {
  PEAK_PRESETS,
  autoPeak,
  headroom,
  matchingPreset,
  midGrayNits,
  paperWhiteHint,
  referencePaperWhite,
  windowsSdrHint,
  windowsSdrSlider,
} from '../src/shared/presets';
import { DEFAULTS } from '../src/shared/settings';
import type { OverlayStatus, StatusFrame } from '../src/shared/types';

describe('presets, Windows slider & autoPeak', () => {
  it('referencePaperWhite and windowsSdrSlider are monotonic, clamped, and match PEAK_PRESETS', () => {
    for (const [peak, white] of PEAK_PRESETS) {
      expect(referencePaperWhite(peak)).toBe(white);
      expect(matchingPreset(peak, white)).toBeGreaterThanOrEqual(0);
    }
    expect(matchingPreset(1000, 250)).toBe(-1);
    expect(Math.round(midGrayNits(203, 1))).toBe(44);
    expect(headroom(400, 300)).toBe(1);
    expect(paperWhiteHint(250, 1000, 1)).toContain('custom');
    expect(windowsSdrHint(203)).toContain('to 31');

    fc.assert(
      fc.property(fc.integer({ min: 0, max: 5000 }), fc.integer({ min: 0, max: 5000 }), (a, b) => {
        const [lo, hi] = a <= b ? [a, b] : [b, a];
        expect(referencePaperWhite(lo)).toBeLessThanOrEqual(referencePaperWhite(hi));
        expect(windowsSdrSlider(lo)).toBeLessThanOrEqual(windowsSdrSlider(hi));
        expect(windowsSdrSlider(lo)).toBeGreaterThanOrEqual(0);
        expect(windowsSdrSlider(hi)).toBeLessThanOrEqual(100);
      }),
    );
  });

  it('autoPeak clamps to slider ranges, falls back at Windows 80-nit minimum, and returns null for SDR/missing', () => {
    expect(autoPeak({ hdr: true, peakNits: 9000, sdrWhiteNits: 900 })).toEqual({ peakNits: 4000, paperWhite: 400 });
    expect(autoPeak({ hdr: true, peakNits: 702.501, sdrWhiteNits: 80 })).toEqual({ peakNits: 703, paperWhite: 156 });
    expect(autoPeak({ hdr: true, peakNits: 1000, sdrWhiteNits: 80.4 })?.paperWhite).toBe(203);
    expect(autoPeak({ hdr: true, peakNits: 1000, sdrWhiteNits: 80.6 })?.paperWhite).toBe(81);
    expect(autoPeak({ hdr: false, peakNits: 1000, sdrWhiteNits: 203 })).toBeNull();
    expect(autoPeak(null)).toBeNull();
  });
});

describe('distToRect & display resolution', () => {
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
  const fake = (
    win: WindowLike | undefined,
    displays: DisplayLike[] | undefined,
  ): ChromeLike & { getInfo: ReturnType<typeof vi.fn> } => {
    const getInfo = vi.fn(async () => displays as DisplayLike[]);
    return { windows: { get: vi.fn(async () => win) }, system: { display: { getInfo } }, getInfo };
  };

  it('distToRect is 0 iff point is inside/on rect, else positive squared distance', () => {
    const c = fc.integer({ min: -4000, max: 4000 });
    const dim = fc.integer({ min: 1, max: 4000 });
    fc.assert(
      fc.property(c, c, c, c, dim, dim, (x, y, left, top, width, height) => {
        const d = distToRect(x, y, { left, top, width, height });
        expect(d >= 0).toBe(true);
        expect(d === 0).toBe(x >= left && x <= left + width && y >= top && y <= top + height);
      }),
    );
  });

  it('resolveDisplay & safeResolve pick containing/nearest display and guard invalid/minimized/error states', async () => {
    const min = fake({ state: 'minimized', left: 0, top: 0, width: 100, height: 100 }, [D1]);
    expect(await resolveDisplay(1, min)).toBeNull();
    expect(min.getInfo).not.toHaveBeenCalled();
    expect((await resolveDisplay(1, fake({ left: 2000, top: 100, width: 800, height: 600 }, [D1, D2])))?.id).toBe('2');
    expect((await resolveDisplay(1, fake({ left: 4300, top: 100, width: 200, height: 100 }, [D1, D2])))?.id).toBe('2');
    expect((await safeResolve(0, fake({ left: 0, top: 0, width: 10, height: 10 }, [D1])))?.id).toBe('1');
    for (const id of [undefined, null, -1])
      expect(await safeResolve(id, fake({ left: 0, top: 0, width: 10, height: 10 }, [D1]))).toBeNull();
    expect(
      await safeResolve(1, {
        windows: {
          get: async () => {
            throw new Error('gone');
          },
        },
        system: { display: { getInfo: async () => [D1] } },
      }),
    ).toBeNull();
  });
});

describe('badgeFor, mergeBadges properties & TabBadges', () => {
  const ov = (over: Partial<OverlayStatus> = {}): OverlayStatus => ({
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
  const fr = (over: Partial<StatusFrame> = {}): StatusFrame => ({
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
    overlays: [ov()],
    failures: [],
    ...over,
  });

  it('maps states, verifies mergeBadges order-independence/associativity/priority, and isolates TabBadges', () => {
    expect(badgeFor(fr({ overlays: [ov({ tier: 'max' })] }))).toEqual({ kind: 'hdr', text: 'MAX' });
    expect(badgeFor(fr({ overlays: [ov({ hdrAvailable: false, tier: 'medium' })] }))).toEqual({
      kind: 'sdr',
      text: 'MED',
    });
    expect(badgeFor(fr({ overlays: [ov({ hdrOn: false, vsrOn: false })] }))).toEqual({ kind: 'off', text: 'OFF' });
    expect(badgeFor(fr({ overlays: [ov({ sourceHdr: true, state: 'bypassed (native HDR source)' })] }))).toEqual({
      kind: 'bypass',
      text: 'HDR',
    });
    expect(badgeFor(fr({ enabled: false, overlays: [] }))).toEqual({ kind: 'off', text: 'OFF' });
    expect(badgeFor(fr({ siteDisabled: true }))).toEqual({ kind: 'off', text: 'OFF' });
    expect(badgeFor(fr({ overlays: [], failures: [{ src: 'a', reason: 'r' }] }))).toEqual({
      kind: 'error',
      text: 'ERR',
    });
    expect(badgeFor(fr({ overlays: [] }))).toBeNull();
    for (const t of ['low', 'lite', 'medium', 'high', 'max', 'unknown'])
      expect(tierText(t).length).toBeLessThanOrEqual(4);
    expect(sameBadge({ kind: 'hdr', text: 'MED' }, { kind: 'hdr', text: 'LOW' })).toBe(false);

    const order: Badge['kind'][] = ['hdr', 'sdr', 'bypass', 'error', 'off'];
    const badge = fc.record({
      kind: fc.constantFrom<Badge['kind']>(...order),
      text: fc.constantFrom('LOW', 'MAX', 'OFF', 'ERR', 'HDR'),
    });
    const reports = fc.array(fc.option(badge), { maxLength: 6 });
    fc.assert(
      fc.property(
        reports.chain((list) => fc.tuple(fc.constant(list), fc.shuffledSubarray(list, { minLength: list.length }))),
        reports,
        ([a, shuffled], b) => {
          const best = mergeBadges(a);
          expect(mergeBadges(shuffled)?.kind).toBe(best?.kind);
          if (best)
            for (const x of a) if (x) expect(order.indexOf(best.kind)).toBeLessThanOrEqual(order.indexOf(x.kind));
          expect(mergeBadges([mergeBadges(a), mergeBadges(b)])).toBe(mergeBadges([...a, ...b]));
        },
      ),
    );

    const api = { setBadgeText: vi.fn(), setBadgeBackgroundColor: vi.fn(), setBadgeTextColor: vi.fn() };
    const tb = new TabBadges(api);
    tb.report(1, 0, { kind: 'hdr', text: 'HIGH' });
    tb.report(1, 1, { kind: 'off', text: 'OFF' });
    expect(api.setBadgeText).toHaveBeenLastCalledWith({ tabId: 1, text: 'HIGH' });
    expect(api.setBadgeBackgroundColor).toHaveBeenLastCalledWith({ tabId: 1, color: BADGE_STYLE.hdr.color });
    tb.forget(1);
    tb.report(1, 5, { kind: 'sdr', text: 'MED' });
    expect(api.setBadgeText).toHaveBeenLastCalledWith({ tabId: 1, text: 'MED' });
  });
});

describe('packUniforms WGSL ABI', () => {
  const baseSettings = (over: Partial<Record<keyof UniformSettings, unknown>> = {}): UniformSettings =>
    ({ ...DEFAULTS, ...over }) as UniformSettings;
  const inputs = (over: Partial<UniformInputs> = {}): UniformInputs => ({
    layout: { x: 0, y: 0, w: 1920, h: 1080, u0: 0, v0: 0, u1: 1, v1: 1 },
    settings: baseSettings(),
    sourceHdr: false,
    hdrAvailable: true,
    canvasSrgbFallback: false,
    resetStats: true,
    ...over,
  });

  it('packs defaults and enforces clamping, boolean 0|1, native HDR override, and padding preservation', () => {
    expect(UNIFORM_FLOATS).toBe(28);
    expect(Array.from(packUniforms(inputs()))).toEqual(
      Array.from(
        new Float32Array([
          0, 0, 1, 1, 0, 0, 1920, 1080, 203, 1000, 1, 1, 1, 1, 1, 0.6, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1,
        ]),
      ),
    );
    const num = fc.oneof(
      fc.double({ noNaN: false }),
      fc.constantFrom(undefined, null, '0.1', 'bad', Infinity, -Infinity),
    );
    fc.assert(
      fc.property(
        fc.record({
          blackFloor: num,
          shadowGamma: num,
          adaptive: num,
          statsDt: fc.oneof(fc.double({ noNaN: false }), fc.constant(undefined)),
          hdr: fc.boolean(),
          vsr: fc.boolean(),
          sourceHdr: fc.boolean(),
          hdrAvailable: fc.boolean(),
          canvasSrgbFallback: fc.boolean(),
          resetStats: fc.boolean(),
        }),
        (r) => {
          const out = new Float32Array(28).fill(9);
          const u = packUniforms(
            inputs({
              settings: baseSettings(r),
              statsDt: r.statsDt,
              sourceHdr: r.sourceHdr,
              hdrAvailable: r.hdrAvailable,
              canvasSrgbFallback: r.canvasSrgbFallback,
              resetStats: r.resetStats,
            }),
            out,
          );
          expect(u).toBe(out);
          expect(u[U.BLACK_FLOOR]).toBeGreaterThanOrEqual(0);
          expect(u[U.BLACK_FLOOR]).toBeLessThanOrEqual(Math.fround(0.2));
          expect(u[U.SHADOW_GAMMA]).toBeGreaterThanOrEqual(0.5);
          expect(u[U.SHADOW_GAMMA]).toBeLessThanOrEqual(2);
          expect(u[U.ADAPTIVE]).toBeGreaterThanOrEqual(0);
          expect(u[U.ADAPTIVE]).toBeLessThanOrEqual(1);
          expect(u[U.STATS_DT]).toBeGreaterThanOrEqual(0);
          expect(u[U.STATS_DT]).toBeLessThanOrEqual(0.25);
          expect(u[U.HDR]).toBe(r.hdr && !r.sourceHdr ? 1 : 0);
          expect(out[18]).toBe(9);
          expect(out[19]).toBe(9);
        },
      ),
    );
  });
});
