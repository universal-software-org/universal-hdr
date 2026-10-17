import { describe, expect, it } from 'vitest';
import { parsePlatform, platformNote } from '../src/shared/platform';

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
  it('Windows and macOS have no caveat', () => {
    expect(platformNote('windows')).toBeNull();
    expect(platformNote('mac')).toBeNull();
    expect(platformNote('linux')).toContain('untested');
  });
});
