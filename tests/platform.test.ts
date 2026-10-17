import { describe, expect, it } from 'vitest';
import { parsePlatform, platformNote } from '../src/shared/platform';
import { AUTO_HEADROOM_MAC, effectivePeak } from '../src/content/uniforms';

describe('parsePlatform', () => {
  it('classifies common navigator platform strings', () => {
    expect(parsePlatform('Windows')).toBe('windows');
    expect(parsePlatform('Win32')).toBe('windows');
    expect(parsePlatform('macOS')).toBe('mac');
    expect(parsePlatform('MacIntel')).toBe('mac');
    expect(parsePlatform('Linux x86_64')).toBe('linux');
    expect(parsePlatform('Chrome OS')).toBe('chromeos');
    expect(parsePlatform('')).toBe('other');
    expect(parsePlatform(undefined)).toBe('other');
  });
  it('only Windows has no caveat', () => {
    expect(platformNote('windows')).toBeNull();
    expect(platformNote('mac')).toContain('untested');
  });
});

describe('effectivePeak', () => {
  const st = { peakNits: 1000, paperWhite: 203 };
  it('manual mode always uses the peak slider', () => {
    expect(effectivePeak({ ...st, headroomMode: 'manual' }, 'mac')).toBe(1000);
  });
  it('auto mode caps headroom on macOS only', () => {
    expect(effectivePeak({ ...st, headroomMode: 'auto' }, 'mac')).toBe(203 * AUTO_HEADROOM_MAC);
    expect(effectivePeak({ ...st, headroomMode: 'auto' }, 'windows')).toBe(1000);
    expect(effectivePeak({ ...st, headroomMode: 'auto' }, undefined)).toBe(1000);
  });
});
