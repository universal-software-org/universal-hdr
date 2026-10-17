import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { AI_MIN_SCALE, AI_WEIGHT_VEC4S, aiWanted, decodeWeights } from '../src/content/aimath';

const blob = readFileSync(new URL('../shared/ai/artcnn_c4f16.bin', import.meta.url));

describe('AI upscaler weights', () => {
  it('decodes the committed blob exactly', () => {
    const w = decodeWeights(blob.toString('base64'));
    expect(w.length).toBe(AI_WEIGHT_VEC4S * 4);
    const ref = new Float32Array(blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength));
    expect(Array.from(w.slice(0, 64))).toEqual(Array.from(ref.slice(0, 64)));
    expect(w[w.length - 1]).toBe(ref[ref.length - 1]);
  });

  it('rejects a blob of the wrong size', () => {
    expect(() => decodeWeights(Buffer.from(new Uint8Array(100)).toString('base64'))).toThrow(/expected/);
  });

  it('blob size, shader constants and the Rust constant agree', () => {
    const wgsl = readFileSync(new URL('../shared/shaders.wgsl', import.meta.url), 'utf8');
    expect(blob.length).toBe(AI_WEIGHT_VEC4S * 16);
    expect(wgsl).toContain(`var<uniform> aiw: array<vec4<f32>, ${AI_WEIGHT_VEC4S}>`);
    // Layout offsets in the shader: L0 = 40, five hidden layers of 580, then L6 = 145 vec4s.
    expect(40 + 5 * 580 + 145).toBe(AI_WEIGHT_VEC4S);
    expect(wgsl).toMatch(/AI_HID0: u32 = 40u/);
    expect(wgsl).toMatch(/AI_L6_W: u32 = 2940u/);
    expect(wgsl).toMatch(/AI_L6_B: u32 = 3084u/);
    expect(40 + 5 * 580).toBe(2940);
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
