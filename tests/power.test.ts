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

describe('resolvePower', () => {
  it('a manual choice wins over everything', () => {
    expect(resolvePower('battery', 'plugged', 'plugged')).toEqual({ state: 'battery', source: 'setting' });
    expect(resolvePower('plugged', 'battery', 'battery')).toEqual({ state: 'plugged', source: 'setting' });
  });
  it('auto prefers the companion app over the Battery API', () => {
    expect(resolvePower('auto', 'battery', 'plugged')).toEqual({ state: 'battery', source: 'app' });
    expect(resolvePower('auto', 'plugged', 'battery')).toEqual({ state: 'plugged', source: 'app' });
  });
  it('auto falls back to the Battery API, then to unknown', () => {
    expect(resolvePower('auto', 'unknown', 'battery')).toEqual({ state: 'battery', source: 'battery-api' });
    expect(resolvePower('auto', 'unknown', 'unknown')).toEqual({ state: 'unknown', source: 'none' });
  });
  it("turns the companion's AC flag into a state", () => {
    expect(powerOfAc(true)).toBe('plugged');
    expect(powerOfAc(false)).toBe('battery');
    expect(powerOfAc(null)).toBe('unknown');
  });
});

describe('applyPower', () => {
  const s = { ...DEFAULTS, preset: 'high' as const, batteryVsr: true };
  it('changes nothing when plugged in', () => {
    expect(applyPower(s, 'plugged')).toBe(s);
    expect(onBattery('plugged')).toBe(false);
  });
  it('runs plain EASU on battery and when the state is unknown', () => {
    for (const p of ['battery', 'unknown'] as const) {
      expect(onBattery(p)).toBe(true);
      expect(applyPower(s, p)).toMatchObject({ preset: 'low', vsr: true, hdr: true, enabled: true });
    }
  });
  it('each battery switch turns its part off, and never turns on what is off', () => {
    expect(applyPower({ ...s, batteryVsr: false }, 'battery').vsr).toBe(false);
    expect(applyPower({ ...s, batteryHdr: false }, 'battery').hdr).toBe(false);
    expect(applyPower({ ...s, vsr: false, hdr: false, enabled: false }, 'battery')).toMatchObject({
      vsr: false,
      hdr: false,
      enabled: false,
    });
  });
  it('with HDR and the upscaler both off nothing runs, plugged in or on battery', () => {
    expect(applyPower({ ...s, batteryVsr: false, batteryHdr: false }, 'battery').enabled).toBe(false);
    expect(applyPower({ ...s, batteryVsr: false, batteryHdr: false }, 'plugged').enabled).toBe(true);
    expect(applyPower({ ...s, hdr: false, vsr: false }, 'plugged').enabled).toBe(false);
    expect(applyPower({ ...s, hdr: false }, 'plugged').enabled).toBe(true);
  });
  it('upscaling is off on battery with the default settings', () => {
    expect(applyPower(DEFAULTS, 'battery').vsr).toBe(false);
  });
});

describe("the content script's power and Auto state", () => {
  beforeEach(() => {
    setDisplay(null);
    setStoredSettings({ powerSource: 'auto', peakAuto: true, peakNits: 1000, paperWhite: 203 });
    state.companion = null;
    state.rememberedDisplays = [];
    state.powerFromApp = 'unknown';
    state.powerFromBattery = 'unknown';
    recomputeSettings();
  });

  describe('peak Auto', () => {
    it('takes the companion monitor numbers when peakAuto is on', () => {
      state.companion = { ac: true, displays: [LG] };
      recomputeSettings();
      expect(state.settings.peakNits).toBe(800);
      expect(state.settings.paperWhite).toBe(150);
    });
    it('keeps the stored numbers when off', () => {
      setStoredSettings({ peakAuto: false, peakNits: 1000, paperWhite: 203 });
      state.companion = { ac: true, displays: [LG] };
      recomputeSettings();
      expect(state.settings.peakNits).toBe(1000);
    });
    it('keeps the stored numbers when disconnected with nothing remembered, or when the monitor is not in HDR', () => {
      expect(state.settings.peakNits).toBe(1000);
      state.companion = { ac: true, displays: [{ ...LG, hdr: false }] };
      recomputeSettings();
      expect(state.settings.paperWhite).toBe(203);
    });
    it('uses the remembered displays until a live report arrives, then the live one', () => {
      state.rememberedDisplays = [LG];
      recomputeSettings();
      expect(state.settings.peakNits).toBe(800);
      state.companion = { ac: true, displays: [{ ...LG, peakNits: 600 }] };
      recomputeSettings();
      expect(state.settings.peakNits).toBe(600);
    });
  });

  describe('companion reports', () => {
    it('a live report sets power and becomes the remembered displays', () => {
      state.rememberedDisplays = [{ ...LG, peakNits: 600 }];
      applyCompanionState({ ac: false, displays: [LG] });
      expect(state.power).toBe('battery');
      expect(state.rememberedDisplays).toEqual([LG]);
      expect(state.settings.peakNits).toBe(800);
    });
    it('losing the app keeps the latest report for Auto but forgets the power state', () => {
      applyCompanionState({ ac: true, displays: [LG] });
      applyCompanionState(null);
      expect(state.power).toBe('unknown');
      expect(state.settings.peakNits).toBe(800);
    });
    it('forgetting the displays (Disconnect) puts Auto back on the stored values', () => {
      applyCompanionState({ ac: true, displays: [LG] });
      applyCompanionState(null);
      forgetRememberedDisplays();
      expect(state.settings.peakNits).toBe(1000);
      expect(state.settings.paperWhite).toBe(203);
    });
  });

  describe('the battery settings', () => {
    it('apply to the effective settings, and follow a plug or unplug', () => {
      setStoredSettings({ preset: 'high', batteryVsr: false, batteryHdr: false });
      expect(state.settings).toMatchObject({ preset: 'low', enabled: false });
      expect(setBatteryPower('plugged')).toBe(true);
      expect(state.settings).toMatchObject({ preset: 'high', enabled: true });
      expect(setBatteryPower('plugged')).toBe(false);
      expect(state.rawStore.preset).toBe('high');
    });
    it('watchPower calls back only when the effective state changed', async () => {
      const battery = new EventTarget() as EventTarget & { charging: boolean };
      battery.charging = false;
      vi.stubGlobal('navigator', { getBattery: () => Promise.resolve(battery) });
      const onChange = vi.fn();
      void watchPower(onChange);
      await vi.waitFor(() => expect(state.powerFromBattery).toBe('battery'));
      expect(onChange).toHaveBeenCalledTimes(1); // unknown -> battery
      battery.dispatchEvent(new Event('chargingchange'));
      expect(onChange).toHaveBeenCalledTimes(1);
      battery.charging = true;
      battery.dispatchEvent(new Event('chargingchange'));
      expect(onChange).toHaveBeenCalledTimes(2);
      vi.unstubAllGlobals();
    });
  });

  describe('currentPower (what the popup shows for the page)', () => {
    it('names the detector in the order the page uses', () => {
      expect(currentPower()).toEqual({ state: 'unknown', source: 'none' });
      state.powerFromBattery = 'plugged';
      recomputeSettings();
      expect(currentPower()).toEqual({ state: 'plugged', source: 'battery-api' });
      applyCompanionState({ ac: false, displays: [] });
      expect(currentPower()).toEqual({ state: 'battery', source: 'app' });
      setStoredSettings({ powerSource: 'plugged' });
      expect(currentPower()).toEqual({ state: 'plugged', source: 'setting' });
    });
  });
});

describe('the Battery API', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('is missing where navigator.getBattery is', async () => {
    vi.stubGlobal('navigator', {});
    expect(hasBatteryApi()).toBe(false);
    const onChange = vi.fn();
    await followBattery(onChange); // resolves right away: there will be no answer
    expect(onChange).not.toHaveBeenCalled();
  });

  it('reports the charging state once read and on every change', async () => {
    const battery = new EventTarget() as EventTarget & { charging: boolean };
    battery.charging = true;
    vi.stubGlobal('navigator', { getBattery: () => Promise.resolve(battery) });
    expect(hasBatteryApi()).toBe(true);
    const onChange = vi.fn();
    await followBattery(onChange);
    expect(onChange).toHaveBeenLastCalledWith('plugged'); // resolved once the first answer was handled
    battery.charging = false;
    battery.dispatchEvent(new Event('chargingchange'));
    expect(onChange).toHaveBeenLastCalledWith('battery');
  });

  it('stays quiet when reading the battery fails', async () => {
    vi.stubGlobal('navigator', { getBattery: () => Promise.reject(new Error('denied')) });
    const onChange = vi.fn();
    await followBattery(onChange); // resolves on a failure too
    expect(onChange).not.toHaveBeenCalled();
  });
});
