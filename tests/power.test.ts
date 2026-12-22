import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { applyPower, followBattery, hasBatteryApi, onBattery, powerOfAc, resolvePower } from '../src/shared/power';
import { DEFAULTS } from '../src/shared/settings';
import {
  applyCompanionState,
  currentPower,
  forgetRememberedDisplays,
  recomputeSettings,
  setBatteryPower,
  setDisplay,
  setStoredSettings,
  state,
  watchPower,
} from '../src/content/state';
import type { CompanionDisplay } from '../src/shared/companion';

const LG: CompanionDisplay = { id: 'a', name: 'LG OLED', primary: true, hdr: true, peakNits: 800, sdrWhiteNits: 150 };

describe('resolvePower & applyPower', () => {
  it('follows precedence (setting > app > battery-api > none) and maps AC flag', () => {
    expect(resolvePower('battery', 'plugged', 'plugged')).toEqual({ state: 'battery', source: 'setting' });
    expect(resolvePower('auto', 'battery', 'plugged')).toEqual({ state: 'battery', source: 'app' });
    expect(resolvePower('auto', 'unknown', 'battery')).toEqual({ state: 'battery', source: 'battery-api' });
    expect(resolvePower('auto', 'unknown', 'unknown')).toEqual({ state: 'unknown', source: 'none' });
    expect([powerOfAc(true), powerOfAc(false), powerOfAc(null)]).toEqual(['plugged', 'battery', 'unknown']);
  });

  it('treats unknown like battery, respects battery switches, and disables when both HDR & VSR are off', () => {
    const s = { ...DEFAULTS, preset: 'high' as const, batteryVsr: true };
    expect(applyPower(s, 'plugged')).toBe(s);
    expect(onBattery('plugged')).toBe(false);
    for (const p of ['battery', 'unknown'] as const) {
      expect(onBattery(p)).toBe(true);
      expect(applyPower(s, p)).toMatchObject({ preset: 'low', vsr: true, hdr: true, enabled: true });
    }
    expect(applyPower({ ...s, batteryVsr: false, batteryHdr: false }, 'battery').enabled).toBe(false);
    expect(applyPower({ ...s, hdr: false, vsr: false }, 'plugged').enabled).toBe(false);
    expect(applyPower(DEFAULTS, 'battery').vsr).toBe(false);
  });
});

describe('content power, Auto peak & Battery API', () => {
  beforeEach(() => {
    setDisplay(null);
    setStoredSettings({ powerSource: 'auto', peakAuto: true, peakNits: 1000, paperWhite: 203 });
    state.companion = null;
    state.rememberedDisplays = [];
    state.powerFromApp = 'unknown';
    state.powerFromBattery = 'unknown';
    recomputeSettings();
  });
  afterEach(() => vi.unstubAllGlobals());

  it('resolves peakAuto (live > remembered > stored), companion disconnect, and currentPower precedence', () => {
    state.rememberedDisplays = [LG];
    recomputeSettings();
    expect(state.settings.peakNits).toBe(800);
    applyCompanionState({ ac: false, displays: [{ ...LG, peakNits: 600 }] });
    expect(state.power).toBe('battery');
    expect(state.settings.peakNits).toBe(600);
    applyCompanionState(null);
    expect(state.power).toBe('unknown');
    expect(state.settings.peakNits).toBe(600);
    forgetRememberedDisplays();
    expect(state.settings.peakNits).toBe(1000);

    expect(currentPower()).toEqual({ state: 'unknown', source: 'none' });
    setBatteryPower('plugged');
    expect(currentPower()).toEqual({ state: 'plugged', source: 'battery-api' });
    applyCompanionState({ ac: false, displays: [] });
    expect(currentPower()).toEqual({ state: 'battery', source: 'app' });
    setStoredSettings({ powerSource: 'plugged' });
    expect(currentPower()).toEqual({ state: 'plugged', source: 'setting' });
  });

  it('followBattery & watchPower handle missing/rejected getBattery and chargingchange dedupe', async () => {
    vi.stubGlobal('navigator', {});
    expect(hasBatteryApi()).toBe(false);
    const cb = vi.fn();
    await followBattery(cb);
    expect(cb).not.toHaveBeenCalled();

    vi.stubGlobal('navigator', { getBattery: () => Promise.reject(new Error('denied')) });
    await followBattery(cb);
    expect(cb).not.toHaveBeenCalled();

    const bat = Object.assign(new EventTarget(), { charging: false });
    vi.stubGlobal('navigator', { getBattery: () => Promise.resolve(bat) });
    await watchPower(cb);
    expect(cb).toHaveBeenCalledTimes(1);
    bat.dispatchEvent(new Event('chargingchange'));
    expect(cb).toHaveBeenCalledTimes(1);
    bat.charging = true;
    bat.dispatchEvent(new Event('chargingchange'));
    expect(cb).toHaveBeenCalledTimes(2);
  });
});
