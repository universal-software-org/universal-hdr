import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const wgsl = readFileSync(new URL('../shared/shaders.wgsl', import.meta.url), 'utf8');

/** Reference of the highlight luma curve in grade_and_tonemap (y = linear luma, 1 = SDR white; headroom = peak / SDR white). */
function highlightLuma(y: number, headroom: number, strength: number): number {
  const a1 = Math.min(2.3, headroom - 1);
  return (
    y * (1 + strength * (a1 * Math.pow(Math.max(y, 1e-6), 2.8) + (headroom - 1 - a1) * Math.pow(Math.max(y, 1e-6), 12)))
  );
}

describe('HDR highlight curve', () => {
  it('the shader has the same formula, and Adaptive HDR only ever eases it', () => {
    expect(wgsl).toContain('let a1 = min(2.3, maxHeadroom - 1.0);');
    expect(wgsl).toMatch(
      /yo = ys \* \(1\.0 \+ strength \* easing \* \(a1 \* pow\(yc, 2\.8\d*\) \+ \(maxHeadroom - 1\.0 - a1\) \* pow\(yc, 12\.0\d*\)\)\);/,
    );
    expect(wgsl).toContain('let easing = 1.0 - 0.5 * ad * smoothstep(0.15, 0.5, stats[1].y);');
  });
  it('the scene analysis counts flat, near-white, not strongly coloured cells (thresholds match the offline test)', () => {
    expect(wgsl).toContain('if (ymin >= 0.93 && ymax - ymin <= 0.02 && spread <= 0.3) {');
    expect(wgsl).toContain('/ 2304.0;');
  });
  it('the old scene-adaptive pieces are gone', () => {
    for (const old of ['hermite', 'peaky', 'spec', 'knee']) expect(wgsl).not.toMatch(new RegExp(`\\b${old}\\b`));
  });
  it('reaches the display peak at SDR white and leaves black alone', () => {
    expect(highlightLuma(1, 3.9, 1)).toBeCloseTo(3.9, 10);
    expect(highlightLuma(0, 3.9, 1)).toBe(0);
  });
  it('matches the fitted gains at 800 nits, SDR white 171: x1.1 at 34%, x1.4 at 55%, x2.0 at 75%, x4.4 near white', () => {
    const h = 800 / 171.25;
    const gain = (y: number) => highlightLuma(y, h, 1) / y;
    // The fit is within about 5% of the measured gains.
    for (const [y, g] of [
      [0.34, 1.11],
      [0.55, 1.38],
      [0.75, 1.97],
      [0.99, 4.4],
    ] as const)
      expect(Math.abs(gain(y) / g - 1)).toBeLessThan(0.06);
  });
  it('the mid-range expansion does not depend on the headroom', () => {
    expect(highlightLuma(0.5, 4.7, 1)).toBeCloseTo(highlightLuma(0.5, 3.9, 1), 1);
  });
  it('is monotonic and strength 0 is the identity', () => {
    let prev = -1;
    for (let i = 0; i <= 100; i++) {
      const v = highlightLuma(i / 100, 4, 1);
      expect(v).toBeGreaterThan(prev);
      prev = v;
    }
    expect(highlightLuma(0.7, 4, 0)).toBeCloseTo(0.7, 12);
  });
});
