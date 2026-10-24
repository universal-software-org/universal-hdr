import { describe, expect, it } from 'vitest';
import {
  PEAK_PRESETS,
  autoPeak,
  matchingPreset,
  headroom,
  midGrayNits,
  paperWhiteHint,
  referencePaperWhite,
  windowsSdrHint,
  windowsSdrSlider,
} from '../src/shared/presets';

describe('presets', () => {
  it('matches the ITU table', () => {
    expect(PEAK_PRESETS.map((r) => r[1])).toEqual([101, 138, 172, 203, 276, 343]);
  });
  it('matchingPreset needs both peak and paper white to match', () => {
    expect(matchingPreset(1000, 203)).toBe(3);
    expect(matchingPreset(1000, 250)).toBe(-1);
    expect(matchingPreset(1100, 203)).toBe(-1);
  });
  it('ITU reference white by peak', () => {
    expect(referencePaperWhite(1000)).toBe(203);
    for (const [peak, white] of PEAK_PRESETS) expect(referencePaperWhite(peak), `${peak} nits`).toBe(white); // the formula is where the table comes from
    expect(referencePaperWhite(450)).toBe(111);
    expect(referencePaperWhite(702.5)).toBe(155);
    expect(referencePaperWhite(1200)).toBe(233);
    expect(referencePaperWhite(4000)).toBe(343); // clamped to the 2000 nit end of the defined range
    expect(referencePaperWhite(100)).toBe(101); // and the 400 nit end
  });
  it('mid-gray follows the thread (44 nits at 203 / gamma 2.2)', () => {
    expect(Math.round(midGrayNits(203, 1))).toBe(44);
    expect(Math.round(midGrayNits(100, 2.4 / 2.2))).toBe(19);
  });
  it('headroom is peak over SDR white, at least 1x', () => {
    expect(headroom(203, 1000)).toBeCloseTo(4.93, 2);
    expect(headroom(300, 1000)).toBeCloseTo(3.33, 2);
    expect(headroom(400, 300)).toBe(1);
  });
  it('hint flags custom paper white', () => {
    expect(paperWhiteHint(203, 1000, 1)).toBe('mid-gray 44 nits, headroom 4.9x (ITU reference for 1000 nits peak)');
    expect(paperWhiteHint(250, 1000, 1)).toContain('custom');
  });
});

describe('Windows SDR brightness slider', () => {
  it('maps each preset paper white to the nearest slider step (SDR white = 80 + 4 * slider)', () => {
    expect(PEAK_PRESETS.map((r) => windowsSdrSlider(r[1]))).toEqual([5, 15, 23, 31, 49, 66]);
  });
  it('clamps to 0..100', () => {
    expect(windowsSdrSlider(10)).toBe(0);
    expect(windowsSdrSlider(900)).toBe(100);
  });
  it('the hint names the slider position and the nits it gives', () => {
    expect(windowsSdrHint(172)).toContain('to 23 (SDR white 172 nits)');
    expect(windowsSdrHint(203)).toContain('to 31 (SDR white 204 nits)');
  });
});

const monitor = (over: Partial<{ hdr: boolean; peakNits: number; sdrWhiteNits: number }>) => ({
  hdr: true,
  peakNits: 1000,
  sdrWhiteNits: 203,
  ...over,
});

describe('autoPeak', () => {
  it('uses the monitor numbers, clamped to the slider ranges', () => {
    expect(autoPeak(monitor({ peakNits: 1234.4, sdrWhiteNits: 240.6 }))).toEqual({ peakNits: 1234, paperWhite: 241 });
    expect(autoPeak(monitor({ peakNits: 9000, sdrWhiteNits: 900 }))).toEqual({ peakNits: 4000, paperWhite: 400 });
  });
  it('does not trust a white level at the Windows minimum and uses the reference white for the peak', () => {
    expect(autoPeak(monitor({ peakNits: 702, sdrWhiteNits: 80 }))).toEqual({ peakNits: 702, paperWhite: 155 });
    expect(autoPeak(monitor({ peakNits: 1000, sdrWhiteNits: 80 }))).toEqual({ peakNits: 1000, paperWhite: 203 });
    expect(autoPeak(monitor({ peakNits: 100, sdrWhiteNits: 20 }))).toEqual({ peakNits: 400, paperWhite: 101 });
    // EDID peaks are fractional (code 122 is 702.501): the reference white comes from the whole-nit peak, like universal-hdr-native
    expect(autoPeak(monitor({ peakNits: 702.501, sdrWhiteNits: 80 }))).toEqual({ peakNits: 703, paperWhite: 156 });
    expect(autoPeak(monitor({ peakNits: 1181.46, sdrWhiteNits: 80 }))).toEqual({ peakNits: 1181, paperWhite: 230 });
    expect(autoPeak(monitor({ peakNits: 1000, sdrWhiteNits: 81 }))).toEqual({ peakNits: 1000, paperWhite: 81 });
    expect(autoPeak(monitor({ peakNits: 1000, sdrWhiteNits: 80.4 }))?.paperWhite).toBe(203); // within the tolerance of the minimum
    expect(autoPeak(monitor({ peakNits: 1000, sdrWhiteNits: 80.6 }))?.paperWhite).toBe(81); // just past it
  });
  it('is null when the monitor is not in HDR mode or unknown', () => {
    expect(autoPeak(monitor({ hdr: false }))).toBeNull();
    expect(autoPeak(null)).toBeNull();
  });
});
