import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  AI_MAX_VEC4S,
  AI_MIN_SCALE,
  AI_MODELS,
  DEFAULT_AI_MODEL,
  MICRO_MODEL,
  PRESET_MODELS,
  aiModel,
  aiPasses,
  aiShape,
  aiVec4s,
  decodeMicroWeights,
  decodeWeights,
  microVec4s,
} from '../src/content/aimodels';
import { aiWanted, resolvePreset } from '../src/content/aimath';
import { upscalerNote, upscalerStatus } from '../src/content/upscalerstatus';

const blobOf = (file: string) => readFileSync(new URL(`../shared/ai/${file}`, import.meta.url));
const wgsl = readFileSync(new URL('../shared/shaders_ai.wgsl', import.meta.url), 'utf8');
const modelList = JSON.parse(readFileSync(new URL('../shared/ai/models.json', import.meta.url), 'utf8')) as {
  micro: { id: string; file: string; hid: number }[];
};

describe('AI & MicroSR asset integrity', () => {
  it('every AI and MicroSR blob matches its shape, zero-pads to AI_MAX_VEC4S, and has WGSL entry points', () => {
    expect(new Set(AI_MODELS.map((m) => m.id)).size).toBe(AI_MODELS.length);
    expect(aiModel('nope').id).toBe(DEFAULT_AI_MODEL);
    expect(Math.max(...AI_MODELS.map(aiVec4s))).toBe(AI_MAX_VEC4S);

    for (const m of AI_MODELS) {
      const blob = blobOf(m.file);
      expect(blob.length, m.id).toBe(aiVec4s(m) * 16);
      const w = decodeWeights(blob.toString('base64'), m);
      expect(w.length).toBe(AI_MAX_VEC4S * 4);
      expect(
        w.slice(blob.length / 4).every((v) => v === 0),
        m.id,
      ).toBe(true);
      for (let k = 0; k < aiPasses(m); k++) expect(wgsl, `${m.id} l${k}`).toContain(`fn fs_ai_${aiShape(m)}_l${k}(`);
    }
    expect(() => decodeWeights(Buffer.from(new Uint8Array(100)).toString('base64'), aiModel('c1f8'))).toThrow(
      /expected/,
    );

    const mBlob = blobOf(MICRO_MODEL.file);
    expect(mBlob.length).toBe(microVec4s(MICRO_MODEL) * 16);
    const mw = decodeMicroWeights(mBlob.toString('base64'), MICRO_MODEL);
    expect(mw.length).toBe(AI_MAX_VEC4S * 4);
    expect(mw.slice(mBlob.length / 4).every((v) => v === 0)).toBe(true);
    expect(() => decodeMicroWeights(Buffer.from(new Uint8Array(100)).toString('base64'), MICRO_MODEL)).toThrow(
      /expected/,
    );
    for (const m of modelList.micro) expect(wgsl, m.id).toContain(`fn fs_easu_micro_${m.hid}(`);
  });

  it('presets reference real models in strictly increasing cost order', () => {
    expect(Object.keys(PRESET_MODELS).sort()).toEqual(['high', 'max', 'medium']);
    const cost = (id: string) => aiVec4s(aiModel(id)) * aiPasses(aiModel(id));
    expect(cost(PRESET_MODELS.medium)).toBeLessThan(cost(PRESET_MODELS.high));
    expect(cost(PRESET_MODELS.high)).toBeLessThan(cost(PRESET_MODELS.max));
  });
});

describe('aiWanted, fixed presets, upscalerStatus & upscalerNote', () => {
  const inp = { vsr: true, dstW: 3840, dstH: 2160, srcW: 1920, srcH: 1080, fps: 30, power: 'plugged' as const };

  it('aiWanted requires > 1.3x in both visible cropped axes', () => {
    expect(AI_MIN_SCALE).toBe(1.3);
    expect(aiWanted('ai', true, 1664, 936, 1280, 720)).toBe(false);
    expect(aiWanted('ai', true, 1665, 937, 1280, 720)).toBe(true);
    expect(aiWanted('micro', true, 1500, 800, 1920, 1080, 0.5, 0.5)).toBe(true);
    expect(aiWanted('ai', true, 1500, 1100, 1920, 1080, 0.5, 1)).toBe(false);
    expect(aiWanted('ai', false, 2560, 1440, 1280, 720)).toBe(false);
    expect(aiWanted('ai', true, 100, 100, 0, 0)).toBe(false);
  });

  it('fixed presets ignore power/rate and unknown presets fall back to EASU', () => {
    expect(resolvePreset('max', { ...inp, power: 'battery' })).toMatchObject({
      upscaler: 'ai',
      tier: 'max',
      model: PRESET_MODELS.max,
    });
    expect(resolvePreset('lite', inp)).toMatchObject({ upscaler: 'micro', tier: 'lite', model: MICRO_MODEL.id });
    expect(resolvePreset('off', inp)).toMatchObject({ upscaler: 'easu', tier: 'low' });
  });

  it('upscalerStatus & upscalerNote prioritize build error over fixed-preset warnings; Auto emits no non-error notes', () => {
    const high = resolvePreset('high', inp);
    const autoBat = resolvePreset('auto', { ...inp, power: 'battery', dstW: 2721, dstH: 1530 });
    expect(upscalerStatus(autoBat, 'auto', false, false)).toContain('Lite (loading, EASU for now)');
    expect(upscalerStatus(autoBat, 'auto', false, true)).toMatch(/^EASU - Auto:/);
    expect(upscalerStatus(high, 'high', true, false)).toBe('High');
    expect(upscalerStatus(null, 'auto', false, false)).toBe('EASU');

    expect(upscalerNote(high, 'high', true, true, null)).toBeNull();
    expect(upscalerNote(high, 'high', true, false, 'OOM')).toEqual({
      text: 'AI unavailable, using EASU: OOM',
      severity: 'error',
    });
    expect(upscalerNote(high, 'high', false, false, null)?.severity).toBe('warn');
    expect(upscalerNote(high, 'high', true, false, null)?.text).toContain('1.3x');
    expect(upscalerNote(autoBat, 'auto', true, false, null)).toBeNull();
  });
});
