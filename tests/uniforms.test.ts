import { describe, expect, it } from 'vitest';
import { DEFAULTS } from '../src/shared/settings';
import { U, UNIFORM_FLOATS, packUniforms, resolveSrgbEncoding } from '../src/content/uniforms';
import type { Layout, UniformInputs, UniformSettings } from '../src/content/uniforms';

const FULL: Layout = { x: 0, y: 0, w: 1920, h: 1080, u0: 0, v0: 0, u1: 1, v1: 1 };

function settings(over: Partial<Record<keyof UniformSettings, unknown>> = {}): UniformSettings {
  const base: UniformSettings = {
    paperWhite: DEFAULTS.paperWhite,
    peakNits: DEFAULTS.peakNits,
    hdrStrength: DEFAULTS.hdrStrength,
    saturation: DEFAULTS.saturation,
    vsr: DEFAULTS.vsr,
    hdr: DEFAULTS.hdr,
    sharpness: DEFAULTS.sharpness,
    encoding: DEFAULTS.encoding,
    blackFloor: DEFAULTS.blackFloor,
    shadowGamma: DEFAULTS.shadowGamma,
    adaptive: DEFAULTS.adaptive,
    cleanup: DEFAULTS.cleanup,
  };
  return { ...base, ...over } as UniformSettings;
}

function inputs(over: Partial<UniformInputs> = {}): UniformInputs {
  return {
    layout: FULL,
    settings: settings(),
    sourceHdr: false,
    hdrAvailable: true,
    canvasSrgbFallback: false,
    resetPrev: true,
    resetStats: true,
    ...over,
  };
}

/** Compares against a literal expected vector after float32 rounding of the literal. */
function expectVector(actual: Float32Array, expected: number[]): void {
  expect(expected).toHaveLength(28);
  expect(actual).toBeInstanceOf(Float32Array);
  expect(Array.from(actual)).toEqual(Array.from(new Float32Array(expected)));
}

describe('statsDt', () => {
  it('defaults to 0 (unknown), passes through, and clamps to 0..0.25 s', () => {
    expect(packUniforms(inputs())[U.STATS_DT]).toBe(0);
    expect(packUniforms(inputs({ statsDt: 0.016 }))[U.STATS_DT]).toBeCloseTo(0.016, 6);
    expect(packUniforms(inputs({ statsDt: 5 }))[U.STATS_DT]).toBe(0.25);
    expect(packUniforms(inputs({ statsDt: -1 }))[U.STATS_DT]).toBe(0);
    expect(packUniforms(inputs({ statsDt: NaN }))[U.STATS_DT]).toBe(0);
  });
});

describe('layout constants', () => {
  it('has 28 floats (7 x vec4)', () => {
    expect(UNIFORM_FLOATS).toBe(28);
    expect(packUniforms(inputs())).toHaveLength(28);
  });
  it('named indices match the documented layout', () => {
    expect({ ...U }).toEqual({
      SRC_RECT: 0,
      DST_RECT: 4,
      TONE: 8,
      FLAGS: 12,
      MISC: 16,
      GRADE: 20,
      ADAPT: 24,
      PAPER_WHITE: 8,
      PEAK_NITS: 9,
      HDR_STRENGTH: 10,
      SATURATION: 11,
      VSR: 12,
      HDR: 13,
      HDR_AVAILABLE: 14,
      SHARPNESS: 15,
      ENCODE_SRGB: 16,
      LANCZOS: 17,
      BLACK_FLOOR: 20,
      SHADOW_GAMMA: 21,
      STATS_DT: 22,
      ADAPTIVE: 24,
      CLEANUP: 25,
      RESET_PREV: 26,
      RESET_STATS: 27,
    });
  });
  it('group bases are 4 floats apart', () => {
    const bases = [U.SRC_RECT, U.DST_RECT, U.TONE, U.FLAGS, U.MISC, U.GRADE, U.ADAPT];
    bases.forEach((b, i) => expect(b).toBe(i * 4));
  });
  it('indices address the intended slots', () => {
    const u = packUniforms(
      inputs({
        layout: { x: 1, y: 2, w: 3, h: 4, u0: 0.5, v0: 0.25, u1: 0.75, v1: 1 },
        settings: settings({
          paperWhite: 11,
          peakNits: 12,
          hdrStrength: 0.5,
          saturation: 1.5,
          sharpness: 0.25,
          blackFloor: 0.1,
          shadowGamma: 1.5,
          adaptive: 0.5,
          cleanup: 0.75,
        }),
      }),
    );
    expect(u[U.SRC_RECT]).toBe(0.5);
    expect(u[U.SRC_RECT + 1]).toBe(0.25);
    expect(u[U.SRC_RECT + 2]).toBe(0.75);
    expect(u[U.SRC_RECT + 3]).toBe(1);
    expect([u[U.DST_RECT], u[U.DST_RECT + 1], u[U.DST_RECT + 2], u[U.DST_RECT + 3]]).toEqual([1, 2, 3, 4]);
    expect(u[U.PAPER_WHITE]).toBe(11);
    expect(u[U.PEAK_NITS]).toBe(12);
    expect(u[U.HDR_STRENGTH]).toBe(0.5);
    expect(u[U.SATURATION]).toBe(1.5);
    expect(u[U.SHARPNESS]).toBe(0.25);
    expect(u[U.BLACK_FLOOR]).toBeCloseTo(0.1, 6);
    expect(u[U.SHADOW_GAMMA]).toBe(1.5);
    expect(u[U.ADAPTIVE]).toBe(0.5);
    expect(u[U.CLEANUP]).toBe(0.75);
  });
});

describe('golden vectors', () => {
  it('1. defaults, HDR display available, both resets set', () => {
    expectVector(
      packUniforms(inputs()),
      [0, 0, 1, 1, 0, 0, 1920, 1080, 203, 1000, 1, 1, 1, 1, 1, 0.6, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0.4, 1, 1],
    );
  });

  it('2. hdr and vsr off, HDR unavailable, letterboxed layout, forced sRGB, no resets', () => {
    expectVector(
      packUniforms(
        inputs({
          layout: { x: 0, y: 140, w: 1920, h: 800, u0: 0, v0: 0, u1: 1, v1: 1 },
          settings: settings({ hdr: false, vsr: false, encoding: 'srgb' }),
          hdrAvailable: false,
          resetPrev: false,
          resetStats: false,
        }),
      ),
      [0, 0, 1, 1, 0, 140, 1920, 800, 203, 1000, 1, 1, 0, 0, 0, 0.6, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0.4, 0, 0],
    );
  });

  it('3. native HDR source disables the inverse tone map flag (u[13]) even if settings.hdr is on', () => {
    expectVector(
      packUniforms(
        inputs({
          layout: { x: 10, y: 20, w: 640, h: 360, u0: 0.25, v0: 0, u1: 0.75, v1: 1 },
          sourceHdr: true,
          canvasSrgbFallback: true,
          resetPrev: false,
        }),
      ),
      [0.25, 0, 0.75, 1, 10, 20, 640, 360, 203, 1000, 1, 1, 1, 0, 1, 0.6, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0.4, 0, 1],
    );
  });

  it('4. forced linear encoding despite fallback, custom tone/grade', () => {
    expectVector(
      packUniforms(
        inputs({
          settings: settings({
            encoding: 'linear',
            paperWhite: 300,
            peakNits: 1500,
            hdrStrength: 0.5,
            saturation: 1.2,
            sharpness: 0.8,
            blackFloor: 0.01,
            shadowGamma: 1.2,
            adaptive: 0,
            cleanup: 0.5,
          }),
          canvasSrgbFallback: true,
          resetStats: false,
        }),
      ),
      [0, 0, 1, 1, 0, 0, 1920, 1080, 300, 1500, 0.5, 1.2, 1, 1, 1, 0.8, 0, 0, 0, 0, 0.01, 1.2, 0, 0, 0, 0.5, 1, 0],
    );
  });

  it('5a. out-of-range high values clamp: blackFloor 0.2, shadowGamma 2, adaptive 1, negative cleanup 0', () => {
    expectVector(
      packUniforms(
        inputs({
          settings: settings({ blackFloor: 0.5, shadowGamma: 5, adaptive: 3, cleanup: -2 }),
        }),
      ),
      [0, 0, 1, 1, 0, 0, 1920, 1080, 203, 1000, 1, 1, 1, 1, 1, 0.6, 0, 0, 0, 0, 0.2, 2, 0, 0, 1, 0, 1, 1],
    );
  });

  it('5b. out-of-range low values clamp: blackFloor 0, shadowGamma 0.5, adaptive 0, cleanup 1', () => {
    expectVector(
      packUniforms(
        inputs({
          settings: settings({ blackFloor: -1, shadowGamma: 0.1, adaptive: -1, cleanup: 7 }),
        }),
      ),
      [0, 0, 1, 1, 0, 0, 1920, 1080, 203, 1000, 1, 1, 1, 1, 1, 0.6, 0, 0, 0, 0, 0, 0.5, 0, 0, 0, 1, 1, 1],
    );
  });

  it('5c. NaN grade/adaptive inputs fall back to DEFAULTS', () => {
    expectVector(
      packUniforms(
        inputs({
          settings: settings({ blackFloor: NaN, shadowGamma: NaN, adaptive: NaN, cleanup: NaN }),
        }),
      ),
      [0, 0, 1, 1, 0, 0, 1920, 1080, 203, 1000, 1, 1, 1, 1, 1, 0.6, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0.4, 1, 1],
    );
  });

  it('6. tiny cleanup (<= 0.001) is forced to exactly 0', () => {
    for (const cl of [0.001, 0.0005, 0, 1e-9]) {
      const u = packUniforms(inputs({ settings: settings({ cleanup: cl }) }));
      expectVector(
        u,
        [0, 0, 1, 1, 0, 0, 1920, 1080, 203, 1000, 1, 1, 1, 1, 1, 0.6, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1],
      );
    }
  });

  it('6b. cleanup just above the threshold is kept', () => {
    const u = packUniforms(inputs({ settings: settings({ cleanup: 0.002 }) }));
    expectVector(
      u,
      [0, 0, 1, 1, 0, 0, 1920, 1080, 203, 1000, 1, 1, 1, 1, 1, 0.6, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0.002, 1, 1],
    );
  });
});

describe('input coercion', () => {
  it.each([[Infinity], [-Infinity], [undefined], ['abc']])('non-finite grade input %s -> defaults', (v) => {
    const u = packUniforms(inputs({ settings: settings({ blackFloor: v, shadowGamma: v, adaptive: v, cleanup: v }) }));
    expect(u[U.BLACK_FLOOR]).toBeCloseTo(0, 6);
    expect(u[U.SHADOW_GAMMA]).toBeCloseTo(1, 6);
    expect(u[U.ADAPTIVE]).toBeCloseTo(1, 6);
    expect(u[U.CLEANUP]).toBeCloseTo(0.4, 6);
  });
  it('numeric strings are coerced with Number()', () => {
    const u = packUniforms(
      inputs({ settings: settings({ blackFloor: '0.1', shadowGamma: '1.5', adaptive: '0.5', cleanup: '0.5' }) }),
    );
    expect(u[U.BLACK_FLOOR]).toBeCloseTo(0.1, 6);
    expect(u[U.SHADOW_GAMMA]).toBe(1.5);
    expect(u[U.ADAPTIVE]).toBe(0.5);
    expect(u[U.CLEANUP]).toBe(0.5);
  });
  it('null coerces to 0 (Number(null)), which is finite and clamps to the lower bound', () => {
    const u = packUniforms(inputs({ settings: settings({ blackFloor: null, shadowGamma: null }) }));
    expect(u[U.BLACK_FLOOR]).toBe(0);
    expect(u[U.SHADOW_GAMMA]).toBe(0.5);
  });
  it('tone/sharpness values are passed through unclamped; undefined becomes NaN', () => {
    const u = packUniforms(inputs({ settings: settings({ paperWhite: 99999, peakNits: undefined, sharpness: -3 }) }));
    expect(u[U.PAPER_WHITE]).toBe(99999);
    expect(u[U.PEAK_NITS]).toBeNaN();
    expect(u[U.SHARPNESS]).toBe(-3);
  });
  it('flags are strictly 0/1', () => {
    const u = packUniforms(inputs({ settings: settings({ vsr: 1, hdr: 'yes' }) }));
    expect(u[U.VSR]).toBe(1);
    expect(u[U.HDR]).toBe(1);
    expect(u[U.LANCZOS]).toBe(0);
  });
  it('hdrAvailable only affects u[14]', () => {
    const a = packUniforms(inputs({ hdrAvailable: true }));
    const b = packUniforms(inputs({ hdrAvailable: false }));
    const diff = Array.from(a)
      .map((v, i) => (v !== b[i] ? i : -1))
      .filter((i) => i >= 0);
    expect(diff).toEqual([14]);
  });
});

describe('output buffer handling', () => {
  it('returns a fresh zeroed array when out is omitted; slots 18,19,22,23 are 0', () => {
    const a = packUniforms(inputs());
    const b = packUniforms(inputs());
    expect(a).not.toBe(b);
    for (const i of [18, 19, 22, 23]) expect(a[i]).toBe(0);
  });
  it('writes into and returns the supplied array, leaving unwritten slots untouched', () => {
    const out = new Float32Array(28).fill(9);
    const r = packUniforms(inputs(), out);
    expect(r).toBe(out);
    for (const i of [18, 19]) expect(out[i]).toBe(9);
    expect(out[0]).toBe(0);
    expect(out[8]).toBe(203);
  });
});

describe('resolveSrgbEncoding', () => {
  it.each([
    ['srgb', false, true],
    ['srgb', true, true],
    ['linear', false, false],
    ['linear', true, false],
    ['auto', false, false],
    ['auto', true, true],
    ['garbage', true, true],
    ['garbage', false, false],
  ])('encoding %s fallback %s -> %s', (enc, fb, want) => {
    expect(resolveSrgbEncoding(enc, fb)).toBe(want);
  });
});
