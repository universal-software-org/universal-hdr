import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  AI_HALF_U32S, AI_MAX_VEC4S, AI_MIN_SCALE, AI_MODELS, DEFAULT_AI_MODEL, PRESET_MODELS, aiModel, aiPasses, aiShape, aiVec4s, aiWanted, decodeWeights, packHalfWeights, resolvePreset, toHalfBits, upscalerStatus,
} from '../src/content/aimath';

const blobOf = (file: string) => readFileSync(new URL(`../shared/ai/${file}`, import.meta.url));

describe('AI models', () => {
  it('have unique ids, the default exists and unknown ids fall back to it', () => {
    expect(new Set(AI_MODELS.map((m) => m.id)).size).toBe(AI_MODELS.length);
    expect(aiModel(DEFAULT_AI_MODEL).id).toBe(DEFAULT_AI_MODEL);
    expect(aiModel('nope').id).toBe(DEFAULT_AI_MODEL);
    expect(aiModel('artcnn-ds').name).toBe('ArtCNN DS');
  });

  it('every blob has the size its shape implies and decodes exactly (padded to the shader array)', () => {
    for (const m of AI_MODELS) {
      const blob = blobOf(m.file);
      expect(blob.length, m.id).toBe(aiVec4s(m) * 16);
      const w = decodeWeights(blob.toString('base64'), m);
      expect(w.length).toBe(AI_MAX_VEC4S * 4);
      const ref = new Float32Array(blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength));
      expect(Array.from(w.slice(0, 64)), m.id).toEqual(Array.from(ref.slice(0, 64)));
      expect(w[ref.length - 1], m.id).toBe(ref[ref.length - 1]);
      expect(Array.from(w.slice(ref.length)).every((v) => v === 0), m.id).toBe(true);
    }
  });

  it('rejects a blob of the wrong size', () => {
    expect(() => decodeWeights(Buffer.from(new Uint8Array(100)).toString('base64'), aiModel('c1f8'))).toThrow(/expected/);
  });

  it('shader array size, shader entry points agree with the models', () => {
    const wgsl = readFileSync(new URL('../shared/shaders.wgsl', import.meta.url), 'utf8');
    expect(Math.max(...AI_MODELS.map(aiVec4s))).toBe(AI_MAX_VEC4S);
    expect(wgsl).toContain(`var<uniform> aiw: array<vec4<f32>, ${AI_MAX_VEC4S}>`);
    for (const m of AI_MODELS) {
      for (let k = 0; k < aiPasses(m); k++) expect(wgsl, `${m.id} l${k}`).toContain(`fn fs_ai_${aiShape(m)}_l${k}(`);
    }
  });
});

describe('fp16 weights', () => {
  const half = (x: number) => { const a = new Float16Array(1); a[0] = x; return new Uint16Array(a.buffer)[0]!; };

  it('toHalfBits matches the platform half-float rounding, including subnormals, ties, overflow and specials', () => {
    const values = [0, -0, 1, -1, 0.5, 0.1, 1 / 3, 65504, 65519.9, 65520, 70000, 6.1e-5, 6.0e-5, 5.96e-8, 2.98e-8, 2.99e-8, 1e-9, 1.0009765625, 1.00048828125, 1.0014648437, NaN, Infinity, -Infinity];
    let seed = 12345;
    const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32; };
    for (let i = 0; i < 20000; i++) values.push((rnd() - 0.5) * 2 * 10 ** (rnd() * 12 - 8));
    for (const v of values) {
      const got = toHalfBits(v), want = half(Math.fround(v)); // the weights are f32 values: no double rounding to compare
      if (Number.isNaN(v)) expect(got & 0x7c00).toBe(0x7c00);
      else expect(got, String(v)).toBe(want);
    }
  });

  it('packs two halves per word, low first, so vec4 i of the blob is at word 2i of the u32 array', () => {
    const w = new Float32Array(AI_MAX_VEC4S * 4);
    w[8] = 1; w[9] = -2; w[10] = 0.5; w[11] = 4; // vec4 2 = element 1, xy
    w[12] = 3; // vec4 3 = element 1, zw
    const p = packHalfWeights(w);
    expect(p.length).toBe(AI_HALF_U32S);
    expect(p[4]).toBe((half(1) | (half(-2) << 16)) >>> 0);
    expect(p[5]).toBe((half(0.5) | (half(4) << 16)) >>> 0);
    expect(p[6]).toBe(half(3));
  });

  it('the generated fp16 section has the same entry points as the fp32 one and an array that fits every blob', () => {
    const f32 = readFileSync(new URL('../shared/shaders.wgsl', import.meta.url), 'utf8');
    const f16 = readFileSync(new URL('../shared/shaders_ai_f16.wgsl', import.meta.url), 'utf8');
    expect(f16).toContain(`array<vec4<u32>, ${AI_HALF_U32S / 4}>`);
    for (const m of AI_MODELS) {
      for (let k = 0; k < aiPasses(m); k++) {
        expect(f16, `${m.id} l${k}`).toContain(`fn fs_ai_${aiShape(m)}_l${k}(`);
        expect(f32).toContain(`fn fs_ai_${aiShape(m)}_l${k}(`);
      }
    }
  });
});

describe('aiWanted', () => {
  const want = (up: string, vsr: boolean, dw: number, dh: number, sw = 1280, sh = 720, cu = 1, cv = 1) =>
    aiWanted(up, vsr, dw, dh, sw, sh, cu, cv);

  it('needs the AI upscaler and upscaling switched on', () => {
    expect(want('ai', true, 2560, 1440)).toBe(true);
    expect(want('easu', true, 2560, 1440)).toBe(false);
    expect(want('lanczos', true, 2560, 1440)).toBe(false);
    expect(want('ai', false, 2560, 1440)).toBe(false);
  });

  it('only runs above the minimum scale, in both directions', () => {
    expect(AI_MIN_SCALE).toBe(1.3);
    expect(want('ai', true, 1280, 720)).toBe(false); // 1:1
    expect(want('ai', true, 1664, 936)).toBe(false); // exactly 1.3x is not "more than"
    expect(want('ai', true, 1665, 937)).toBe(true);
    expect(want('ai', true, 3840, 800)).toBe(false); // wide but not tall: letterbox
  });

  it('measures the visible (cropped) part of the video', () => {
    // The middle quarter of a 1920x1080 video (960x540 visible) shown at 1500x800: 1.56x and 1.48x
    expect(want('ai', true, 1500, 800, 1920, 1080, 0.5, 0.5)).toBe(true);
    expect(want('ai', true, 1000, 800, 1920, 1080, 0.5, 0.5)).toBe(false);
    // Cropping only the width leaves the height unscaled, so no AI
    expect(want('ai', true, 1500, 1100, 1920, 1080, 0.5, 1)).toBe(false);
  });

  it('is false for degenerate sizes', () => {
    expect(want('ai', true, 100, 100, 0, 0)).toBe(false);
    expect(want('ai', true, 0, 0)).toBe(false);
  });
});

describe('presets', () => {
  it('every AI preset names a model in models.json, in cost order; Low is plain EASU', () => {
    expect(Object.keys(PRESET_MODELS).sort()).toEqual(['high', 'max', 'medium']);
    for (const id of Object.values(PRESET_MODELS)) expect(AI_MODELS.some((m) => m.id === id), id).toBe(true);
    const cost = (id: string) => aiVec4s(aiModel(id)) * aiPasses(aiModel(id));
    expect(cost(PRESET_MODELS.medium)).toBeLessThan(cost(PRESET_MODELS.high));
    expect(cost(PRESET_MODELS.high)).toBeLessThan(cost(PRESET_MODELS.max));
    expect(PRESET_MODELS.medium).toBe(DEFAULT_AI_MODEL);
    expect(PRESET_MODELS.max).toBe('artcnn-ds');
  });

  // 1080p -> 4K is 2x; fps decides the pixel rate (1920 x 1080 x 30 = 62 MP/s, x 60 = 124 MP/s)
  const inp = (over: Record<string, unknown> = {}) => ({
    vsr: true, dstW: 3840, dstH: 2160, srcW: 1920, srcH: 1080, fps: 30, power: 'plugged' as const, ...over,
  });
  const tier = (over: Record<string, unknown> = {}, prev?: 'low' | 'medium' | 'high' | 'max') =>
    resolvePreset('auto', { ...inp(over), prev } as never).tier;

  it('fixed presets ignore power and rate; low is EASU', () => {
    expect(resolvePreset('max', inp({ power: 'battery' }))).toMatchObject({ upscaler: 'ai', tier: 'max', model: PRESET_MODELS.max });
    expect(resolvePreset('medium', inp())).toMatchObject({ upscaler: 'ai', model: PRESET_MODELS.medium });
    expect(resolvePreset('high', inp())).toMatchObject({ upscaler: 'ai', model: PRESET_MODELS.high });
    expect(resolvePreset('low', inp())).toMatchObject({ upscaler: 'easu', tier: 'low' });
    expect(resolvePreset('off', inp())).toMatchObject({ upscaler: 'easu', tier: 'low' }); // a value saved by an older version
    expect(resolvePreset('nonsense', inp())).toMatchObject({ upscaler: 'easu' });
  });

  it('auto is Low (EASU) when upscaling is off, there is no size, or the picture is barely scaled', () => {
    expect(resolvePreset('auto', inp({ vsr: false })).reason).toMatch(/off/);
    expect(tier({ srcW: 0, srcH: 0 })).toBe('low');
    expect(tier({ dstW: 1920, dstH: 1080 })).toBe('low'); // 1:1
    expect(tier({ dstW: 2496, dstH: 1404 })).toBe('low'); // exactly 1.3x
    expect(resolvePreset('auto', inp({ dstW: 1920, dstH: 1080 })).reason).toMatch(/not upscaled/);
  });

  it('auto on battery: Medium below 2x, Low (EASU) from 2x up (the gain is small there, so skip AI to save power); unknown power state: Medium at any scale', () => {
    const bat = (o: Record<string, unknown>) => resolvePreset('auto', inp({ power: 'battery', ...o }));
    expect(bat({ dstW: 2721, dstH: 1530 })).toMatchObject({ tier: 'medium', upscaler: 'ai', reason: 'on battery' }); // 1.42x
    expect(bat({ dstW: 3839, dstH: 2159 })).toMatchObject({ tier: 'medium' }); // just under 2x
    expect(bat({})).toMatchObject({ tier: 'low', upscaler: 'easu' }); // exactly 2x
    expect(bat({ srcW: 640, srcH: 360 })).toMatchObject({ tier: 'low' }); // 6x
    expect(bat({}).reason).toMatch(/on battery at 2\.0x, skipping AI to save power/);
    expect(resolvePreset('auto', inp({ power: 'unknown' }))).toMatchObject({ tier: 'medium', reason: 'power state unknown' });
    expect(tier({ power: 'unknown', srcW: 640, srcH: 360 })).toBe('medium');
  });

  it('auto plugged in: High only for small sources (up to 720p30), Medium above that, never Max', () => {
    expect(tier({ srcW: 1280, srcH: 720, fps: 30 })).toBe('high'); // 28 MP/s
    expect(tier({ srcW: 1280, srcH: 720, fps: 60 })).toBe('medium'); // 55 MP/s
    expect(tier()).toBe('medium'); // 1080p30, 62 MP/s
    expect(tier({ fps: 60 })).toBe('medium'); // 1080p60, 124 MP/s
    expect(tier({ srcW: 320, srcH: 180, dstW: 3840, dstH: 2160, fps: 24 })).toBe('high'); // tiny video: still not Max
    expect(resolvePreset('auto', inp()).reason).toBe('plugged in, 2.0x, 62 MP/s');
  });

  it('auto is Low (EASU) from 1440p sources up, even when upscaled; fixed presets still run', () => {
    expect(resolvePreset('auto', inp({ srcW: 2560, srcH: 1440, dstW: 3840, dstH: 2160 }))).toMatchObject({ tier: 'low', upscaler: 'easu' });
    expect(resolvePreset('auto', inp({ srcW: 2560, srcH: 1440, dstW: 3840, dstH: 2160 })).reason).toMatch(/1440p/);
    expect(tier({ srcW: 2560, srcH: 1439, dstW: 3840, dstH: 2160 })).toBe('medium'); // just under 1440p: still AI (110 MP/s at 30 fps)
    expect(resolvePreset('max', inp({ srcW: 2560, srcH: 1440, dstW: 3840, dstH: 2160 }))).toMatchObject({ upscaler: 'ai', tier: 'max' });
  });

  it('auto picks by pixel rate from just above 1.3x (the gains are largest at small upscales); a paused video (fps 0) counts as 30 fps', () => {
    const small = { srcW: 1280, srcH: 720 };
    expect(tier({ ...small, dstW: 1792, dstH: 1008 })).toBe('high'); // 1.4x
    expect(tier({ dstW: 2560, dstH: 1440 })).toBe('medium'); // 1.33x
    expect(tier({ dstW: 2496, dstH: 1404 })).toBe('low'); // exactly 1.3x: not upscaled enough
    expect(tier({ dstW: 2721, dstH: 1530 })).toBe('medium'); // 1.42x, the status from the field
    expect(tier({ ...small, fps: 0 })).toBe('high');
  });

  it('auto keeps High a little past its rate limit (hysteresis) but not far past, and has none on the scale', () => {
    const small = { srcW: 1280, srcH: 720 };
    expect(tier({ ...small, fps: 33 })).toBe('medium'); // 30.4 MP/s, over the 30 limit
    expect(tier({ ...small, fps: 33 }, 'high')).toBe('high'); // a running High is kept (limit 34.5)
    expect(tier({ ...small, fps: 40 }, 'high')).toBe('medium'); // 36.9 MP/s: past the margin
    // the scale has no hysteresis: leaving fullscreen (2x -> 1.4x) gives what 1.4x gives, whatever ran before
    expect(tier({ ...small, dstW: 1792, dstH: 1008 }, 'high')).toBe(tier({ ...small, dstW: 1792, dstH: 1008 }));
  });
});

describe('upscaler status line', () => {
  const inputs = { vsr: true, dstW: 3840, dstH: 2160, srcW: 1920, srcH: 1080, fps: 30 } as const;
  const auto = (o: Partial<Parameters<typeof resolvePreset>[1]>) => resolvePreset('auto', { ...inputs, power: 'plugged', ...o });
  it('plain EASU is called Low, like the dropdown', () => {
    expect(upscalerStatus(resolvePreset('low', { ...inputs, power: 'plugged' }), 'low', false, false)).toBe('Low (EASU)');
  });
  it('auto on battery at 2x: Low (EASU) with the reason', () => {
    expect(upscalerStatus(auto({ power: 'battery' }), 'auto', false, false)).toBe('Low (EASU) - Auto: on battery at 2.0x, skipping AI to save power');
  });
  it('auto picked AI but it is not running yet: says it is loading, not that battery caused EASU', () => {
    expect(upscalerStatus(auto({ power: 'battery', dstW: 2721, dstH: 1530 }), 'auto', false, false)).toBe('Medium (loading, EASU for now) - Auto: on battery');
  });
  it('AI running shows the tier and for auto the reason', () => {
    expect(upscalerStatus(auto({ dstW: 2721, dstH: 1530 }), 'auto', true, false)).toMatch(/^Medium - Auto: plugged in, 1\.4x/);
    expect(upscalerStatus(resolvePreset('max', { ...inputs, power: 'plugged' }), 'max', true, false)).toBe('Max');
  });
  it('a failed AI load or a fixed AI preset that is not running shows plain EASU (the note says why)', () => {
    expect(upscalerStatus(auto({ power: 'battery', dstW: 2721, dstH: 1530 }), 'auto', false, true)).toBe('EASU - Auto: on battery');
    expect(upscalerStatus(resolvePreset('high', { ...inputs, power: 'plugged' }), 'high', false, false)).toBe('EASU');
  });
  it('no decision yet', () => expect(upscalerStatus(null, 'auto', false, false)).toBe('EASU'));
});
