import { describe, expect, it } from 'vitest';
import { PEAK_PRESETS, matchingPreset, headroom, midGrayNits, paperWhiteHint, referencePaperWhite, windowsSdrHint, windowsSdrSlider } from '../src/shared/presets';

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
