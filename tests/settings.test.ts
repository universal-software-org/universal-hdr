import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import {
  DEFAULTS,
  POWER_SOURCES,
  PRESETS,
  PROFILE_KEYS,
  RANGES,
  SETTINGS_KEY,
  deleteProfile,
  displayLabel,
  getValue,
  listProfiles,
  mergeSettings,
  resetToDefaults,
  resolveSettings,
  setProfileEnabled,
  setSiteDisabled,
  setValue,
} from '../src/shared/settings';
import type { Settings } from '../src/shared/types';

const D = { id: 3, name: 'Dell' };

describe('mergeSettings & profile properties', () => {
  const keys = [...Object.keys(DEFAULTS), 'batteryEnabled'];
  const val = fc.oneof(fc.jsonValue(), fc.boolean(), fc.integer({ min: -10_000, max: 10_000 }));
  const stored = fc.oneof(fc.jsonValue(), fc.dictionary(fc.constantFrom(...keys), val, { maxKeys: keys.length }));

  it('produces valid schema/types/ranges and is idempotent across JSON storage for any input', () => {
    expect(SETTINGS_KEY).toBe('uhdr');
    expect(Object.isFrozen(DEFAULTS)).toBe(true);
    fc.assert(
      fc.property(stored, (raw) => {
        const s = mergeSettings(raw);
        expect(Object.keys(s).sort()).toEqual(Object.keys(DEFAULTS).sort());
        for (const [k, def] of Object.entries(DEFAULTS)) expect(typeof s[k as keyof Settings], k).toBe(typeof def);
        for (const [k, { min, max }] of Object.entries(RANGES)) {
          const v = s[k as keyof Settings] as number;
          expect(v >= min && v <= max, `${k}=${v}`).toBe(true);
        }
        expect(PRESETS).toContain(s.preset);
        expect(POWER_SOURCES).toContain(s.powerSource);
        expect(s.disabledSites.every((h) => typeof h === 'string')).toBe(true);
        expect(Object.values(s.profiles).every((p) => typeof p.name === 'string')).toBe(true);
        expect(mergeSettings(JSON.parse(JSON.stringify(s)))).toStrictEqual(s);
      }),
      { numRuns: 200 },
    );
  });

  it('popup getValue and content resolveSettings agree on every setting for any profile', () => {
    const skeys = Object.keys(DEFAULTS).filter((k) => k !== 'disabledSites' && k !== 'profiles') as (keyof Settings)[];
    const pval = fc.oneof(
      fc.boolean(),
      fc.integer({ min: -10_000, max: 10_000 }),
      fc.constantFrom(...PRESETS),
      fc.jsonValue(),
    );
    const values = fc.dictionary(fc.constantFrom(...skeys), pval, { maxKeys: skeys.length });
    const profile = fc.record({ name: fc.string(), enabled: fc.boolean(), values });
    fc.assert(
      fc.property(values, profile, fc.boolean(), (global, p, onDisplay) => {
        const s = mergeSettings({ ...global, profiles: { '1': p } });
        const display = { id: onDisplay ? '1' : '2', name: 'M' };
        const resolved = resolveSettings(s, display.id).settings;
        for (const k of skeys) expect(getValue(s, display, k), k).toBe(resolved[k]);
      }),
      { numRuns: 500, examples: [[{}, { name: '', enabled: true, values: { batteryHdr: false } }, true]] },
    );
  });
});

describe('migrations & mutations', () => {
  it('migrates legacy batteryEnabled: false to both battery switches off', () => {
    const s = mergeSettings({ batteryEnabled: false });
    expect(s.batteryHdr).toBe(false);
    expect(s.batteryVsr).toBe(false);
    expect(PROFILE_KEYS).not.toContain('batteryHdr');
    expect(PROFILE_KEYS).not.toContain('batteryVsr');
  });

  it('manages per-display profile lifecycle, setValue, resetToDefaults, sites, and labels', () => {
    const s = mergeSettings({ peakNits: 800, disabledSites: ['a.com'] });
    setProfileEnabled(s, D, true);
    expect(s.profiles['3']?.values.peakNits).toBe(800);
    setValue(s, D, 'peakNits', 1200);
    setValue(s, D, 'enabled', false);
    expect(s.profiles['3']?.values.peakNits).toBe(1200);
    expect(s.peakNits).toBe(800);
    expect(s.enabled).toBe(false);
    setProfileEnabled(s, D, false);
    setProfileEnabled(s, { id: 3, name: '' }, true);
    expect(s.profiles['3']?.name).toBe('Dell');
    expect(s.profiles['3']?.values.peakNits).toBe(1200);

    const rProf = resetToDefaults(s, D);
    expect(rProf.peakNits).toBe(800);
    expect(rProf.profiles['3']?.values.peakNits).toBe(DEFAULTS.peakNits);

    const rGlob = resetToDefaults(mergeSettings({ peakNits: 5, disabledSites: ['a.com'] }), null);
    expect(rGlob.peakNits).toBe(DEFAULTS.peakNits);
    expect(rGlob.disabledSites).toEqual(['a.com']);

    setSiteDisabled(s, 'b.com', true);
    setSiteDisabled(s, 'b.com', true);
    setSiteDisabled(s, '', true);
    setSiteDisabled(s, 'a.com', false);
    expect(s.disabledSites).toEqual(['b.com']);

    s.profiles['10'] = { name: 'b', enabled: false, values: {} };
    expect(listProfiles(s).map((e) => e[0])).toEqual(['3', '10']);
    deleteProfile(s, '3');
    expect(listProfiles(s).map((e) => e[0])).toEqual(['10']);
    expect(displayLabel({ id: 3, name: '', detail: 'primary' })).toBe('Display 3 (primary)');
  });
});
