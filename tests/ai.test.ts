import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  AI_MAX_VEC4S,
  AI_MIN_SCALE,
  MICRO_MODEL,
  decodeMicroWeights,
  microVec4s,
  AI_MODELS,
  DEFAULT_AI_MODEL,
  PRESET_MODELS,
  aiModel,
  aiPasses,
  aiShape,
  aiVec4s,
  decodeWeights,
} from '../src/content/aimodels';
import { aiWanted, resolvePreset } from '../src/content/aimath';
import { upscalerNote, upscalerStatus } from '../src/content/upscalerstatus';

const blobOf = (file: string) => readFileSync(new URL(`../shared/ai/${file}`, import.meta.url));

describe('AI models', () => {
  it('have unique ids, the default exists and unknown ids fall back to it', () => {
    expect(new Set(AI_MODELS.map((m) => m.id)).size).toBe(AI_MODELS.length);
    expect(aiModel(DEFAULT_AI_MODEL).id).toBe(DEFAULT_AI_MODEL);
    expect(aiModel('nope').id).toBe(DEFAULT_AI_MODEL);
    expect(aiModel('c4f16').name).toBe('TVSR-Max');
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
      expect(
        Array.from(w.slice(ref.length)).every((v) => v === 0),
        m.id,
      ).toBe(true);
    }
  });

  it('rejects a blob of the wrong size', () => {
    expect(() => decodeWeights(Buffer.from(new Uint8Array(100)).toString('base64'), aiModel('c1f8'))).toThrow(
      /expected/,
    );
  });

  it('shader array size, shader entry points agree with the models', () => {
    const wgsl = readFileSync(new URL('../shared/shaders_ai.wgsl', import.meta.url), 'utf8');
    expect(Math.max(...AI_MODELS.map(aiVec4s))).toBe(AI_MAX_VEC4S);
    expect(wgsl).toContain(`var<uniform> aiw: array<vec4<f32>, ${AI_MAX_VEC4S}>`);
    for (const m of AI_MODELS) {
      for (let k = 0; k < aiPasses(m); k++) expect(wgsl, `${m.id} l${k}`).toContain(`fn fs_ai_${aiShape(m)}_l${k}(`);
    }
  });
});

describe('MicroSR-1Pass', () => {
  const list = JSON.parse(readFileSync(new URL('../shared/ai/models.json', import.meta.url), 'utf8')) as {
    micro: { id: string; file: string; hid: number }[];
  };

  it('every blob has the size its width implies and fits the shader weights array', () => {
    expect(list.micro.length).toBeGreaterThan(0);
    for (const m of list.micro) {
      const g = m.hid / 4;
      const vec4s = 4 * g * g + 38 * g + 4; // L1 20g + g, L2 4g^2 + g, L3 16g + 4 (scripts/ai_ref.py micro_forward)
      expect(blobOf(m.file).length, m.id).toBe(vec4s * 16);
      expect(vec4s, m.id).toBeLessThanOrEqual(AI_MAX_VEC4S);
    }
  });

  it('the Lite preset runs the micro net in place of EASU, at the same scale limit as the AI presets', () => {
    const inp = { vsr: true, dstW: 2721, dstH: 1530, srcW: 1920, srcH: 1080, fps: 30, power: 'plugged' as const };
    expect(resolvePreset('lite', inp)).toMatchObject({
      upscaler: 'micro',
      tier: 'lite',
      model: MICRO_MODEL.id,
      reason: '',
    });
    expect(aiWanted('micro', true, 2721, 1530, 1920, 1080)).toBe(true); // 1.42x
    expect(aiWanted('micro', true, 2400, 1350, 1920, 1080)).toBe(false); // 1.25x
    expect(aiWanted('micro', false, 2721, 1530, 1920, 1080)).toBe(false);
    expect(upscalerStatus(resolvePreset('lite', inp), 'lite', true, false)).toBe('Lite');
  });

  it('decodes the bundled blob exactly, padded to the shader array, and rejects a wrong size', () => {
    const blob = blobOf(MICRO_MODEL.file);
    expect(blob.length).toBe(microVec4s(MICRO_MODEL) * 16);
    const w = decodeMicroWeights(blob.toString('base64'), MICRO_MODEL);
    const ref = new Float32Array(blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength));
    expect(w.length).toBe(AI_MAX_VEC4S * 4);
    expect(Array.from(w.slice(0, ref.length))).toEqual(Array.from(ref));
    expect(Array.from(w.slice(ref.length)).every((v) => v === 0)).toBe(true);
    expect(() => decodeMicroWeights(Buffer.from(new Uint8Array(100)).toString('base64'), MICRO_MODEL)).toThrow(
      /expected/,
    );
  });

  it('the shader has the upscale entry point of every width', () => {
    const wgsl = readFileSync(new URL('../shared/shaders_ai.wgsl', import.meta.url), 'utf8');
    for (const m of list.micro) expect(wgsl, m.id).toContain(`fn fs_easu_micro_${m.hid}(`);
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
    for (const id of Object.values(PRESET_MODELS))
      expect(
        AI_MODELS.some((m) => m.id === id),
        id,
      ).toBe(true);
    const cost = (id: string) => aiVec4s(aiModel(id)) * aiPasses(aiModel(id));
    expect(cost(PRESET_MODELS.medium)).toBeLessThan(cost(PRESET_MODELS.high));
    expect(cost(PRESET_MODELS.high)).toBeLessThan(cost(PRESET_MODELS.max));
    expect(PRESET_MODELS.medium).toBe(DEFAULT_AI_MODEL);
    expect(PRESET_MODELS.max).toBe('c4f16');
  });

  // 1080p -> 4K is 2x; fps decides the pixel rate (1920 x 1080 x 30 = 62 MP/s, x 60 = 124 MP/s)
  const inp = (over: Record<string, unknown> = {}) => ({
    vsr: true,
    dstW: 3840,
    dstH: 2160,
    srcW: 1920,
    srcH: 1080,
    fps: 30,
    power: 'plugged' as const,
    ...over,
  });
  const tier = (
    over: Record<string, unknown> = {},
    prev?: 'low' | 'lite' | 'medium' | 'high' | 'max',
    prevScale?: number,
  ) =>
    resolvePreset('auto', {
      ...inp(over),
      prev,
      prevScale:
        prevScale ??
        (prev
          ? Math.min(
              ((over.dstW as number) ?? 3840) / ((over.srcW as number) ?? 1920),
              ((over.dstH as number) ?? 2160) / ((over.srcH as number) ?? 1080),
            )
          : undefined),
    } as never).tier;

  it('fixed presets ignore power and rate; low is EASU', () => {
    expect(resolvePreset('max', inp({ power: 'battery' }))).toMatchObject({
      upscaler: 'ai',
      tier: 'max',
      model: PRESET_MODELS.max,
    });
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

  // The expected picks per source size / fps / scale, as in scripts/auto-map.mjs (scale = source to display)
  const pick = (power: 'plugged' | 'battery' | 'unknown', h: number, fps: number, scale: number) =>
    tier({
      power,
      srcW: Math.round((h * 16) / 9),
      srcH: h,
      dstW: Math.round(((h * 16) / 9) * scale),
      dstH: Math.round(h * scale),
      fps,
    });
  const row = (power: 'plugged' | 'battery' | 'unknown', h: number, scale: number) =>
    `${pick(power, h, 30, scale)}/${pick(power, h, 60, scale)}`;

  it('auto plugged in picks by quality per watt: High for small or slow sources, Medium for larger ones', () => {
    expect([480, 720, 1080, 1440].map((h) => row('plugged', h, 1.4))).toEqual([
      'high/high',
      'high/high',
      'high/medium',
      'medium/medium',
    ]);
    expect([480, 720, 1080].map((h) => row('plugged', h, 2))).toEqual(['high/high', 'high/medium', 'medium/medium']);
    expect([480, 720].map((h) => row('plugged', h, 3))).toEqual(['high/high', 'high/medium']);
    expect(row('plugged', 1440, 1.5)).toBe('medium/medium');
    expect(row('plugged', 1440, 2)).toBe('medium/medium'); // a 4K display: High on 1440p is not worth the power
    expect(tier({ srcW: 320, srcH: 180, dstW: 3840, dstH: 2160, fps: 24 })).toBe('high'); // tiny video: still not Max
    // With shader-f16, plugged-in integrated GPUs lift the Lite cap (Medium at 1080p, High at 720p30) while battery stays capped at Lite.
    expect(tier({ power: 'plugged', integratedGpu: true, fastF16: true, dstW: 2721, dstH: 1530, fps: 30 })).toBe(
      'medium',
    );
    expect(
      tier({ power: 'plugged', integratedGpu: true, fastF16: true, srcW: 1280, srcH: 720, dstW: 1792, dstH: 1008 }),
    ).toBe('high');
    expect(tier({ power: 'battery', integratedGpu: true, fastF16: true, dstW: 2721, dstH: 1530, fps: 30 })).toBe(
      'lite',
    );
  });

  it('auto on battery: Lite is the ceiling, Low once the work is not worth the battery', () => {
    expect([480, 720, 1080, 1440].map((h) => row('battery', h, 1.4))).toEqual([
      'lite/lite',
      'lite/lite',
      'lite/lite',
      'lite/low',
    ]);
    expect([480, 720, 1080].map((h) => row('battery', h, 2))).toEqual(['lite/lite', 'lite/lite', 'lite/low']);
    expect([480, 720].map((h) => row('battery', h, 3))).toEqual(['lite/low', 'low/low']);
    const r = resolvePreset('auto', inp({ power: 'battery', dstW: 2721, dstH: 1530 }));
    expect(r).toMatchObject({ tier: 'lite', upscaler: 'micro', model: MICRO_MODEL.id });
    expect(r.reason).toBe('on battery, 1.4x, 62 MP/s');
    expect(resolvePreset('auto', inp({ power: 'battery', fps: 60 })).reason).toMatch(
      /on battery, 2\.0x, 124 MP\/s: AI not worth the power/,
    );
  });

  it('auto with an unreadable power state is as frugal as on battery (Lite at most)', () => {
    for (const scale of [1.4, 2, 3]) {
      for (const h of [480, 720, 1080])
        expect(row('unknown', h, scale), `${h}p at ${scale}x`).toBe(row('battery', h, scale));
    }
    expect(row('unknown', 1080, 1.4)).toBe('lite/lite');
    expect(resolvePreset('auto', inp({ power: 'unknown', dstW: 2721, dstH: 1530 })).reason).toBe(
      'power unknown, 1.4x, 62 MP/s',
    );
  });

  it('auto plugged in on an integrated GPU keeps to the battery limits (Lite at most)', () => {
    for (const scale of [1.4, 2, 3]) {
      for (const h of [480, 720, 1080]) {
        const w = Math.round((h * 16) / 9);
        const igpu = (fps: number) =>
          resolvePreset('auto', {
            ...inp({ srcW: w, srcH: h, dstW: Math.round(w * scale), dstH: Math.round(h * scale), fps }),
            integratedGpu: true,
          }).tier;
        expect(`${igpu(30)}/${igpu(60)}`, `${h}p at ${scale}x`).toBe(row('battery', h, scale));
      }
    }
    expect(resolvePreset('auto', { ...inp({ dstW: 2721, dstH: 1530 }), integratedGpu: true }).reason).toBe(
      'plugged in, integrated GPU, 1.4x, 62 MP/s',
    );
    // on battery the reason stays the battery one
    expect(
      resolvePreset('auto', { ...inp({ power: 'battery', dstW: 2721, dstH: 1530 }), integratedGpu: true }).reason,
    ).toBe('on battery, 1.4x, 62 MP/s');
  });

  it('auto: whatever the power state, plain EASU at 1.3x or less, and a paused video (fps 0) counts as 30 fps', () => {
    for (const power of ['plugged', 'battery', 'unknown'] as const)
      expect(tier({ power, dstW: 2496, dstH: 1404 })).toBe('low');
    expect(tier({ dstW: 2560, dstH: 1440 })).toBe('high'); // 1.33x on 1080p30: just above the floor
    expect(tier({ srcW: 1280, srcH: 720, fps: 0 })).toBe('high');
    expect(tier({ srcW: 1280, srcH: 720, fps: 0 })).toBe(tier({ srcW: 1280, srcH: 720, fps: 30 }));
    expect(resolvePreset('auto', inp()).reason).toBe('plugged in, 2.0x, 62 MP/s');
  });

  it('fixed presets still run on 1440p sources', () => {
    expect(resolvePreset('max', inp({ srcW: 2560, srcH: 1440, dstW: 3840, dstH: 2160 }))).toMatchObject({
      upscaler: 'ai',
      tier: 'max',
    });
  });

  it('auto keeps a running tier a little past its limit (hysteresis) but not far past, and has none on the scale', () => {
    const small = { srcW: 1280, srcH: 720 };
    expect(tier({ ...small, fps: 40 })).toBe('medium'); // just over High's limit at 3x
    expect(tier({ ...small, fps: 40 }, 'high')).toBe('high'); // a running High is kept
    expect(tier({ ...small, fps: 60 }, 'high')).toBe('medium'); // far past
    // a changed scale starts fresh: leaving fullscreen (3x -> 1.4x) gives what 1.4x gives, whatever ran before
    expect(tier({ ...small, dstW: 1792, dstH: 1008 }, 'high', 3)).toBe(tier({ ...small, dstW: 1792, dstH: 1008 }));
    expect(tier({ dstW: 2721, dstH: 1530, fps: 60 }, 'high', 2)).toBe('medium'); // 1080p60 at 1.4x after a scale change: Medium, not a leftover High
  });
});

describe('upscaler status line', () => {
  const inputs = { vsr: true, dstW: 3840, dstH: 2160, srcW: 1920, srcH: 1080, fps: 30 } as const;
  const auto = (o: Partial<Parameters<typeof resolvePreset>[1]>) =>
    resolvePreset('auto', { ...inputs, power: 'plugged', ...o });
  it('plain EASU is called Low, like the dropdown', () => {
    expect(upscalerStatus(resolvePreset('low', { ...inputs, power: 'plugged' }), 'low', false, false)).toBe(
      'Low (EASU)',
    );
  });
  it('auto on battery at 2x: Low (EASU) with the reason', () => {
    expect(upscalerStatus(auto({ power: 'battery', fps: 60 }), 'auto', false, false)).toBe(
      'Low (EASU) - Auto: on battery, 2.0x, 124 MP/s: AI not worth the power',
    );
  });
  it('auto picked AI but it is not running yet: says it is loading, not that battery caused EASU', () => {
    expect(upscalerStatus(auto({ power: 'battery', dstW: 2721, dstH: 1530 }), 'auto', false, false)).toBe(
      'Lite (loading, EASU for now) - Auto: on battery, 1.4x, 62 MP/s',
    );
  });
  it('AI running shows the tier and for auto the reason', () => {
    expect(upscalerStatus(auto({ dstW: 2721, dstH: 1530 }), 'auto', true, false)).toBe(
      'High - Auto: plugged in, 1.4x, 62 MP/s',
    );
    expect(upscalerStatus(auto({}), 'auto', true, false)).toMatch(/^Medium - Auto: plugged in, 2\.0x/);
    expect(upscalerStatus(resolvePreset('max', { ...inputs, power: 'plugged' }), 'max', true, false)).toBe('Max');
  });
  it('a failed AI load or a fixed AI preset that is not running shows plain EASU (the note says why)', () => {
    expect(upscalerStatus(auto({ power: 'battery', dstW: 2721, dstH: 1530 }), 'auto', false, true)).toBe(
      'EASU - Auto: on battery, 1.4x, 62 MP/s',
    );
    expect(upscalerStatus(resolvePreset('high', { ...inputs, power: 'plugged' }), 'high', false, false)).toBe('EASU');
  });
  it('no decision yet', () => expect(upscalerStatus(null, 'auto', false, false)).toBe('EASU'));
});

describe('upscalerNote', () => {
  const inp = { vsr: true, dstW: 1920, dstH: 1080, srcW: 640, srcH: 360, fps: 30, power: 'plugged' as const };
  const high = resolvePreset('high', inp);
  it('says nothing while it runs, before anything was resolved, or for plain EASU asked for', () => {
    expect(upscalerNote(high, 'high', true, true, null)).toBeNull();
    expect(upscalerNote(null, 'high', true, false, null)).toBeNull();
    expect(upscalerNote(resolvePreset('low', inp), 'low', true, false, null)).toBeNull();
  });
  it('gives the build error first, then why a fixed preset waits; Auto only reports a failure', () => {
    expect(upscalerNote(high, 'high', true, false, 'out of memory')).toEqual({
      text: 'AI unavailable, using EASU: out of memory',
      severity: 'error',
    });
    expect(upscalerNote(high, 'high', false, false, null)).toEqual({
      text: 'AI needs upscaling turned on',
      severity: 'warn',
    });
    expect(upscalerNote(high, 'high', true, false, null)).toEqual({
      text: 'AI only runs when the video is upscaled by more than 1.3x (using EASU now)',
      severity: 'warn',
    });
    const auto = resolvePreset('auto', inp);
    expect(upscalerNote(auto, 'auto', true, false, null)).toBeNull();
  });
});
