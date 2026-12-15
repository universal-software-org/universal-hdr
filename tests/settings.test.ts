import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import {
  DEFAULTS,
  RANGES,
  POWER_SOURCES,
  PRESETS,
  PROFILE_KEYS,
  SETTINGS_KEY,
  currentProfile,
  deleteProfile,
  displayLabel,
  getValue,
  listProfiles,
  isProfileActive,
  mergeSettings,
  resetToDefaults,
  resolveSettings,
  setProfileEnabled,
  setSiteDisabled,
  setValue,
} from '../src/shared/settings';
import type { Settings } from '../src/shared/types';

// Literal copy of DEFAULTS from the old content.js / popup.js (they were identical).
const OLD_DEFAULTS = {
  enabled: true,
  hdr: true,
  vsr: true,
  paperWhite: 203,
  peakNits: 1000,
  peakAuto: false,
  hdrStrength: 1.0,
  saturation: 1.0,
  blackFloor: 0,
  shadowGamma: 1,
  sharpness: 0.6,
  adaptive: 1.0,
  preset: 'auto',
  powerSource: 'auto',
  batteryVsr: false,
  batteryHdr: true,
  disabledSites: [],
  profiles: {},
};

const OLD_PROFILE_KEYS = [
  'paperWhite',
  'peakNits',
  'peakAuto',
  'hdrStrength',
  'saturation',
  'blackFloor',
  'shadowGamma',
  'sharpness',
  'adaptive',
  'hdr',
  'vsr',
  'preset',
];

describe('constants', () => {
  it('storage key is uhdr', () => expect(SETTINGS_KEY).toBe('uhdr'));
  it('DEFAULTS equal the old values', () => expect(DEFAULTS).toEqual(OLD_DEFAULTS));
  it('DEFAULTS is frozen', () => expect(Object.isFrozen(DEFAULTS)).toBe(true));
  it('PROFILE_KEYS equal the old list, in order', () => expect([...PROFILE_KEYS]).toEqual(OLD_PROFILE_KEYS));
  it('every profile key exists in DEFAULTS', () => {
    for (const k of PROFILE_KEYS) expect(DEFAULTS).toHaveProperty(k);
  });
});

describe('mergeSettings', () => {
  it('the battery settings are global (never copied into a monitor profile) and upscaling is off on battery by default', () => {
    expect(DEFAULTS.batteryVsr).toBe(false);
    for (const k of ['batteryVsr', 'batteryHdr']) expect(PROFILE_KEYS as readonly string[], k).not.toContain(k);
  });
  it('an old Run on battery switch that was off becomes both battery switches off (nothing runs on battery)', () => {
    const s = mergeSettings({ batteryEnabled: false, batteryHdr: true, batteryVsr: true });
    expect(s).toMatchObject({ batteryHdr: false, batteryVsr: false });
    expect(s).not.toHaveProperty('batteryEnabled');
    expect(mergeSettings({ batteryEnabled: true, batteryHdr: false })).toMatchObject({
      batteryHdr: false,
      batteryVsr: false,
    });
    expect(mergeSettings({ batteryEnabled: true })).toMatchObject({ batteryHdr: true, batteryVsr: false });
  });
  it('repairs an unknown powerSource to auto and keeps a valid one', () => {
    expect(mergeSettings({ powerSource: 'solar' }).powerSource).toBe('auto');
    expect(mergeSettings({ powerSource: 'battery' }).powerSource).toBe('battery');
  });
  it.each([undefined, null, 5, 'str', true])('returns defaults for non-object %s', (raw) => {
    expect(mergeSettings(raw)).toEqual(OLD_DEFAULTS);
  });
  it('overlays stored values on defaults', () => {
    const s = mergeSettings({ peakNits: 600, enabled: false });
    expect(s.peakNits).toBe(600);
    expect(s.enabled).toBe(false);
    expect(s.paperWhite).toBe(203);
  });
  it('drops unknown keys, so they are not written back', () => {
    expect(Object.keys(mergeSettings({ foo: 1, hdr: false })).sort()).toEqual(Object.keys(DEFAULTS).sort());
  });
  it.each([null, 'a', 7, {}, true])('replaces non-array disabledSites (%s) with []', (v) => {
    expect(mergeSettings({ disabledSites: v }).disabledSites).toEqual([]);
  });
  it('profiles: a non-object one is dropped, a name that is not a string becomes empty', () => {
    expect(mergeSettings({ profiles: [1] }).profiles).toEqual({});
    const p = mergeSettings({ profiles: { '3': { name: { x: 1 }, enabled: true, values: {} }, '4': 'junk' } }).profiles;
    expect(p['3']).toEqual({ name: '', enabled: true, values: {} });
    expect(p['4']).toBeUndefined();
  });
  it('keeps array disabledSites, without the entries that are not host names', () => {
    expect(mergeSettings({ disabledSites: ['a.com'] }).disabledSites).toEqual(['a.com']);
    expect(mergeSettings({ disabledSites: ['a.com', 3, null, 'b.org'] }).disabledSites).toEqual(['a.com', 'b.org']);
  });
  it('clamps numbers to the slider ranges and replaces non-numbers with the default', () => {
    const s = mergeSettings({ peakNits: 99999, paperWhite: 1, saturation: '1.2', sharpness: NaN });
    expect(s.peakNits).toBe(RANGES.peakNits.max);
    expect(s.paperWhite).toBe(RANGES.paperWhite.min);
    expect(s.saturation).toBe(DEFAULTS.saturation);
    expect(s.sharpness).toBe(DEFAULTS.sharpness);
  });
  it('replaces non-booleans and unknown choices with the default', () => {
    const s = mergeSettings({ enabled: 0, hdr: 'yes', vsr: false, preset: 'ultra', peakAuto: true });
    expect(s).toMatchObject({ enabled: true, hdr: true, vsr: false, preset: 'auto', peakAuto: true });
  });
  it('every default is valid, and every range holds its default', () => {
    expect(mergeSettings(DEFAULTS)).toEqual(mergeSettings(null));
    for (const [k, r] of Object.entries(RANGES)) {
      const v = DEFAULTS[k as keyof typeof RANGES];
      expect(v, k).toBeGreaterThanOrEqual(r.min);
      expect(v, k).toBeLessThanOrEqual(r.max);
    }
  });
  it.each([null, [], 'x', 3, undefined])('replaces non-object profiles (%s) with {}', (v) => {
    expect(mergeSettings({ profiles: v }).profiles).toEqual({});
  });
  it('keeps object profiles', () => {
    const profiles = { '1': { name: 'A', enabled: true, values: { peakNits: 500 } } };
    expect(mergeSettings({ profiles }).profiles).toEqual(profiles);
  });
  it('never aliases the (frozen) default containers', () => {
    const s = mergeSettings(null);
    expect(s.disabledSites).not.toBe(DEFAULTS.disabledSites);
    expect(s.profiles).not.toBe(DEFAULTS.profiles);
    s.profiles['1'] = { name: '', enabled: true, values: {} };
    s.disabledSites.push('x');
    expect(DEFAULTS.profiles).toEqual({});
    expect(DEFAULTS.disabledSites).toEqual([]);
  });
});

function withProfile(id: string, p: unknown, extra: Record<string, unknown> = {}): Settings {
  return mergeSettings({ ...extra, profiles: { [id]: p } });
}

describe('resolveSettings', () => {
  it('no profile: returns the stored settings, inactive', () => {
    const r = resolveSettings(mergeSettings({ peakNits: 700 }), 1);
    expect(r.profileActive).toBe(false);
    expect(r.settings.peakNits).toBe(700);
  });
  it.each([null, undefined])('displayId %s -> inactive', (id) => {
    const raw = withProfile('1', { enabled: true, values: { peakNits: 555 } });
    expect(resolveSettings(raw, id).profileActive).toBe(false);
    expect(resolveSettings(raw, id).settings.peakNits).toBe(1000);
  });
  it('displayId number and string both match the string key', () => {
    const raw = withProfile('7', { enabled: true, values: { peakNits: 555 } });
    expect(resolveSettings(raw, 7).settings.peakNits).toBe(555);
    expect(resolveSettings(raw, '7').settings.peakNits).toBe(555);
    expect(resolveSettings(raw, 7).profileActive).toBe(true);
  });
  it('displayId 0 is a valid id', () => {
    const raw = withProfile('0', { enabled: true, values: { peakNits: 555 } });
    expect(resolveSettings(raw, 0).profileActive).toBe(true);
  });
  it('non-matching display id ignores the profile', () => {
    const raw = withProfile('7', { enabled: true, values: { peakNits: 555 } });
    expect(resolveSettings(raw, 8).profileActive).toBe(false);
  });
  it('disabled profile is ignored', () => {
    const raw = withProfile('7', { enabled: false, values: { peakNits: 555 } });
    const r = resolveSettings(raw, 7);
    expect(r.profileActive).toBe(false);
    expect(r.settings.peakNits).toBe(1000);
  });
  it.each([
    ['no values', { enabled: true }],
    ['null values', { enabled: true, values: null }],
    ['string values', { enabled: true, values: 'x' }],
    ['null profile', null],
    ['string profile', 'x'],
  ])('malformed profile (%s) is inactive', (_n, p) => {
    expect(resolveSettings(withProfile('7', p), 7).profileActive).toBe(false);
  });
  it('overrides only PROFILE_KEYS; other keys in values are ignored', () => {
    const raw = withProfile(
      '7',
      {
        enabled: true,
        values: { peakNits: 555, enabled: false, disabledSites: ['evil'], profiles: {}, bogus: 1 },
      },
      { enabled: true },
    );
    const { settings } = resolveSettings(raw, 7);
    expect(settings.peakNits).toBe(555);
    expect(settings.enabled).toBe(true);
    expect(settings.disabledSites).toEqual([]);
    expect(settings).not.toHaveProperty('bogus');
  });
  it('skips invalid profile values (the global one applies) and clamps out-of-range ones', () => {
    const raw = withProfile(
      '7',
      { enabled: true, values: { peakNits: 'x', paperWhite: 9999, preset: 'ultra', hdr: 1, saturation: 1.2 } },
      { peakNits: 600, preset: 'high', hdr: false },
    );
    expect(resolveSettings(raw, 7).settings).toMatchObject({
      peakNits: 600,
      paperWhite: RANGES.paperWhite.max,
      preset: 'high',
      hdr: false,
      saturation: 1.2,
    });
  });
  it('undefined values do not override', () => {
    const raw = withProfile('7', { enabled: true, values: { peakNits: undefined, hdr: false } });
    const { settings } = resolveSettings(raw, 7);
    expect(settings.peakNits).toBe(1000);
    expect(settings.hdr).toBe(false);
  });
  it('falsy-but-defined values override (0, false, "")', () => {
    const raw = withProfile('7', { enabled: true, values: { sharpness: 0, vsr: false } });
    const { settings } = resolveSettings(raw, 7);
    expect(settings.sharpness).toBe(0);
    expect(settings.vsr).toBe(false);
  });
  it('does not mutate the input', () => {
    const raw = withProfile('7', { enabled: true, values: { peakNits: 555 } });
    resolveSettings(raw, 7);
    expect(raw.peakNits).toBe(1000);
  });
  it('tolerates un-merged / invalid raw', () => {
    expect(resolveSettings(null, 1)).toEqual({ settings: OLD_DEFAULTS, profileActive: false });
    expect(resolveSettings({ profiles: 'x' }, 1).profileActive).toBe(false);
  });
});

const D = { id: 3, name: 'Dell' };

describe('currentProfile / isProfileActive', () => {
  it('null display -> null / false', () => {
    const s = withProfile('3', { name: 'x', enabled: true, values: {} });
    expect(currentProfile(s, null)).toBeNull();
    expect(isProfileActive(s, null)).toBe(false);
  });
  it('returns the profile object for the display', () => {
    const p = { name: 'x', enabled: false, values: {} };
    const s = withProfile('3', p);
    expect(currentProfile(s, D)).toEqual(p);
    expect(isProfileActive(s, D)).toBe(false);
  });
  it('non-object profile -> null', () => {
    expect(currentProfile(withProfile('3', 'junk'), D)).toBeNull();
  });
  it('active requires enabled and object values', () => {
    expect(isProfileActive(withProfile('3', { enabled: true, values: {} }), D)).toBe(true);
    expect(isProfileActive(withProfile('3', { enabled: true }), D)).toBe(false);
    expect(isProfileActive(withProfile('3', { enabled: true, values: null }), D)).toBe(false);
  });
  it('string display id works', () => {
    expect(isProfileActive(withProfile('3', { enabled: true, values: {} }), { id: '3', name: '' })).toBe(true);
  });
});

describe('getValue / setValue', () => {
  it('without a profile reads and writes global', () => {
    const s = mergeSettings(null);
    setValue(s, D, 'peakNits', 800);
    expect(s.peakNits).toBe(800);
    expect(getValue(s, D, 'peakNits')).toBe(800);
  });
  it('with an active profile writes into profile.values, not global', () => {
    const s = withProfile('3', { name: 'Dell', enabled: true, values: {} });
    setValue(s, D, 'peakNits', 800);
    expect(s.peakNits).toBe(1000);
    expect(s.profiles['3']?.values.peakNits).toBe(800);
    expect(getValue(s, D, 'peakNits')).toBe(800);
  });
  it('getValue falls back to global when the profile lacks the key', () => {
    const s = withProfile('3', { name: 'Dell', enabled: true, values: { hdr: false } });
    expect(getValue(s, D, 'hdr')).toBe(false);
    expect(getValue(s, D, 'vsr')).toBe(true);
  });
  it('getValue reads a profile value as the content script does: clamped, and a malformed one falls back to global', () => {
    const s = withProfile('3', { name: 'Dell', enabled: true, values: { peakNits: 99999, hdr: 'yes' as never } });
    expect(getValue(s, D, 'peakNits')).toBe(4000);
    expect(getValue(s, D, 'hdr')).toBe(true);
  });
  it("'enabled' is always global", () => {
    const s = withProfile('3', { name: 'Dell', enabled: true, values: { enabled: false } });
    setValue(s, D, 'enabled', false);
    expect(s.enabled).toBe(false);
    expect(s.profiles['3']?.values).toEqual({ enabled: false });
    s.enabled = true;
    expect(getValue(s, D, 'enabled')).toBe(true);
  });
  it('inactive profile is not written', () => {
    const s = withProfile('3', { name: 'Dell', enabled: false, values: {} });
    setValue(s, D, 'sharpness', 0.1);
    expect(s.sharpness).toBe(0.1);
    expect(s.profiles['3']?.values).toEqual({});
  });
});

describe('setProfileEnabled', () => {
  it('no display: no-op', () => {
    const s = mergeSettings(null);
    setProfileEnabled(s, null, true);
    expect(s.profiles).toEqual({});
  });
  it('enabling with no profile snapshots the current effective values of every PROFILE_KEY', () => {
    const s = mergeSettings({ peakNits: 777, hdr: false });
    setProfileEnabled(s, D, true);
    const p = s.profiles['3'];
    expect(p?.enabled).toBe(true);
    expect(p?.name).toBe('Dell');
    expect(Object.keys(p?.values ?? {}).sort()).toEqual([...PROFILE_KEYS].sort());
    expect(p?.values.peakNits).toBe(777);
    expect(p?.values.hdr).toBe(false);
    expect(s.peakNits).toBe(777);
  });
  it('name defaults to empty string', () => {
    const s = mergeSettings(null);
    setProfileEnabled(s, { id: 3, name: '' }, true);
    expect(s.profiles['3']?.name).toBe('');
  });
  it('disabling retains values', () => {
    const s = mergeSettings(null);
    setProfileEnabled(s, D, true);
    setValue(s, D, 'peakNits', 1234);
    setProfileEnabled(s, D, false);
    expect(s.profiles['3']?.enabled).toBe(false);
    expect(s.profiles['3']?.values.peakNits).toBe(1234);
  });
  it('re-enabling reuses retained values and refreshes the name', () => {
    const s = withProfile('3', { name: 'Old', enabled: false, values: { peakNits: 321 } });
    setProfileEnabled(s, D, true);
    expect(s.profiles['3']).toEqual({ name: 'Dell', enabled: true, values: { peakNits: 321 } });
  });
  it('re-enabling keeps the old name when the display has none', () => {
    const s = withProfile('3', { name: 'Old', enabled: false, values: {} });
    setProfileEnabled(s, { id: 3, name: '' }, true);
    expect(s.profiles['3']?.name).toBe('Old');
  });
  it('disabling with no profile is a no-op', () => {
    const s = mergeSettings(null);
    setProfileEnabled(s, D, false);
    expect(s.profiles).toEqual({});
  });
  it('enabling over a malformed profile (no values) snapshots fresh', () => {
    const s = withProfile('3', { enabled: false });
    setProfileEnabled(s, D, true);
    expect(s.profiles['3']?.values.paperWhite).toBe(203);
  });
});

describe('resetToDefaults', () => {
  it('global: restores defaults but keeps disabledSites and profiles', () => {
    const s = mergeSettings({
      peakNits: 5,
      enabled: false,
      disabledSites: ['a.com'],
      profiles: { '1': { name: 'x', enabled: false, values: {} } },
    });
    const r = resetToDefaults(s, null);
    expect(r.peakNits).toBe(1000);
    expect(r.enabled).toBe(true);
    expect(r.disabledSites).toEqual(['a.com']);
    expect(r.profiles).toEqual({ '1': { name: 'x', enabled: false, values: {} } });
  });
  it('active profile: resets only the profile values, leaves globals', () => {
    const s = withProfile(
      '3',
      { name: 'Dell', enabled: true, values: { peakNits: 5 } },
      { peakNits: 600, enabled: false },
    );
    const r = resetToDefaults(s, D);
    expect(r.peakNits).toBe(600);
    expect(r.enabled).toBe(false);
    const v = r.profiles['3']?.values ?? {};
    expect(Object.keys(v).sort()).toEqual([...PROFILE_KEYS].sort());
    expect(v.peakNits).toBe(1000);
  });
  it('inactive profile: global reset', () => {
    const s = withProfile('3', { name: 'Dell', enabled: false, values: { peakNits: 5 } }, { peakNits: 600 });
    expect(resetToDefaults(s, D).peakNits).toBe(1000);
  });
});

describe('setSiteDisabled', () => {
  it('adds, dedupes and removes hosts', () => {
    const s = mergeSettings({ disabledSites: ['a.com'] });
    setSiteDisabled(s, 'b.com', true);
    setSiteDisabled(s, 'b.com', true);
    expect(s.disabledSites).toEqual(['a.com', 'b.com']);
    setSiteDisabled(s, 'a.com', false);
    expect(s.disabledSites).toEqual(['b.com']);
    setSiteDisabled(s, 'zzz', false);
    expect(s.disabledSites).toEqual(['b.com']);
  });
  it('empty host is a no-op', () => {
    const s = mergeSettings(null);
    setSiteDisabled(s, '', true);
    expect(s.disabledSites).toEqual([]);
  });
});

describe('displayLabel', () => {
  it('adds detail to the name, with fallbacks', () => {
    expect(displayLabel({ id: 3, name: 'Generic PnP Monitor', detail: 'primary' })).toBe(
      'Generic PnP Monitor (primary)',
    );
    expect(displayLabel({ id: 3, name: 'Dell' })).toBe('Dell');
    expect(displayLabel({ id: 3, name: '', detail: 'primary' })).toBe('Display 3 (primary)');
  });
});

describe('listProfiles / deleteProfile', () => {
  it('lists profiles ordered by numeric id and deletes one', () => {
    const s = withProfile('10', { name: 'b', enabled: true, values: {} });
    s.profiles['2'] = { name: 'a', enabled: false, values: {} };
    expect(listProfiles(s).map((e) => e[0])).toEqual(['2', '10']);
    deleteProfile(s, '2');
    expect(listProfiles(s).map((e) => e[0])).toEqual(['10']);
  });
});

describe('mergeSettings, for anything that could be in storage', () => {
  // Arbitrary JSON, mostly under the real keys so that the values get past the key lookup.
  const keys = [...Object.keys(DEFAULTS), 'batteryEnabled'];
  const value = fc.oneof(fc.jsonValue(), fc.boolean(), fc.integer({ min: -10_000, max: 10_000 }));
  const stored: fc.Arbitrary<unknown> = fc.oneof(
    fc.jsonValue(),
    fc.dictionary(fc.constantFrom(...keys), value, { maxKeys: keys.length }),
  );

  it('returns every setting and no other, each of its own type and inside its range', () => {
    fc.assert(
      fc.property(stored, (raw) => {
        const s = mergeSettings(raw);
        expect(Object.keys(s).sort()).toEqual(Object.keys(DEFAULTS).sort());
        for (const [k, def] of Object.entries(DEFAULTS)) expect(typeof s[k as keyof Settings], k).toBe(typeof def);
        for (const [k, { min, max }] of Object.entries(RANGES)) {
          const v = s[k as keyof Settings] as number;
          expect(v >= min && v <= max, `${k} = ${v}`).toBe(true);
        }
        expect(PRESETS).toContain(s.preset);
        expect(POWER_SOURCES).toContain(s.powerSource);
        expect(s.disabledSites.every((h) => typeof h === 'string')).toBe(true);
        expect(Object.values(s.profiles).every((p) => typeof p.name === 'string')).toBe(true);
      }),
      { numRuns: 1000 },
    );
  });

  it('changes nothing the second time, and nothing on its way through storage', () => {
    fc.assert(
      fc.property(stored, (raw) => {
        const once = mergeSettings(raw);
        expect(mergeSettings(JSON.parse(JSON.stringify(once)))).toStrictEqual(once);
      }),
      { numRuns: 1000 },
    );
  });
});

describe('popup and content script, for any stored profile', () => {
  const keys = Object.keys(DEFAULTS).filter((k) => k !== 'disabledSites' && k !== 'profiles');
  const value = fc.oneof(
    fc.boolean(),
    fc.integer({ min: -10_000, max: 10_000 }),
    fc.constantFrom(...PRESETS),
    fc.jsonValue(),
  );
  const values = fc.dictionary(fc.constantFrom(...keys), value, { maxKeys: keys.length });
  const profile = fc.record({ name: fc.string(), enabled: fc.boolean(), values });

  it('read the same value of every setting', () => {
    fc.assert(
      fc.property(values, profile, fc.boolean(), (global, p, onThatDisplay) => {
        const s = mergeSettings({ ...global, profiles: { '1': p } });
        const display = { id: onThatDisplay ? '1' : '2', name: 'monitor' };
        const content = resolveSettings(s, display.id).settings;
        for (const k of keys as (keyof Settings)[]) expect(getValue(s, display, k), k).toBe(content[k]);
      }),
      { numRuns: 1000, examples: [[{}, { name: '', enabled: true, values: { batteryHdr: false } }, true]] },
    );
  });
});
