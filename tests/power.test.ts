import { describe, expect, it } from 'vitest';
import { effectivePower } from '../src/content/state';

describe('effectivePower', () => {
  it('a manual choice wins over everything', () => {
    expect(effectivePower('battery', 'plugged', 'plugged')).toBe('battery');
    expect(effectivePower('plugged', 'battery', 'battery')).toBe('plugged');
  });
  it('auto prefers the companion app over the Battery API', () => {
    expect(effectivePower('auto', 'battery', 'plugged')).toBe('battery');
    expect(effectivePower('auto', 'plugged', 'battery')).toBe('plugged');
  });
  it('auto falls back to the Battery API, then to unknown', () => {
    expect(effectivePower('auto', 'unknown', 'battery')).toBe('battery');
    expect(effectivePower('auto', 'unknown', 'unknown')).toBe('unknown');
  });
});

import { recomputeSettings, setDisplay, setStoredSettings, state } from '../src/content/state';

describe('peak Auto in recomputeSettings', () => {
  const lg = { id: 'a', name: 'LG OLED', primary: true, hdr: true, peakNits: 800, sdrWhiteNits: 172 };
  it('takes the companion monitor numbers when peakAuto is on', () => {
    setDisplay(null);
    setStoredSettings({ peakAuto: true, peakNits: 1000, paperWhite: 203 });
    state.companion = { ac: true, displays: [lg] };
    recomputeSettings();
    expect(state.settings.peakNits).toBe(800);
    expect(state.settings.paperWhite).toBe(172);
  });
  it('keeps the stored numbers when off, disconnected or not in HDR', () => {
    setStoredSettings({ peakAuto: false, peakNits: 1000, paperWhite: 203 });
    state.companion = { ac: true, displays: [lg] };
    recomputeSettings();
    expect(state.settings.peakNits).toBe(1000);
    setStoredSettings({ peakAuto: true, peakNits: 1000, paperWhite: 203 });
    state.companion = null;
    recomputeSettings();
    expect(state.settings.peakNits).toBe(1000);
    state.companion = { ac: true, displays: [{ ...lg, hdr: false }] };
    recomputeSettings();
    expect(state.settings.paperWhite).toBe(203);
    state.companion = null;
  });
});
