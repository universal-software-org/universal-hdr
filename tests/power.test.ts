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
  const lg = { id: 'a', name: 'LG OLED', primary: true, hdr: true, peakNits: 800, sdrWhiteNits: 150 };
  it('takes the companion monitor numbers when peakAuto is on', () => {
    setDisplay(null);
    setStoredSettings({ peakAuto: true, peakNits: 1000, paperWhite: 203 });
    state.companion = { ac: true, displays: [lg] };
    recomputeSettings();
    expect(state.settings.peakNits).toBe(800);
    expect(state.settings.paperWhite).toBe(150);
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

describe('peak Auto from the remembered report', () => {
  const lg = { id: 'a', name: 'LG OLED', primary: true, hdr: true, peakNits: 800, sdrWhiteNits: 150 };
  it('uses the last report until a live one arrives, then the live one', () => {
    setDisplay(null);
    setStoredSettings({ peakAuto: true, peakNits: 1000, paperWhite: 203 });
    state.companion = null;
    state.lastDisplays = [lg];
    recomputeSettings();
    expect(state.settings.peakNits).toBe(800);
    state.companion = { ac: true, displays: [{ ...lg, peakNits: 600 }] };
    recomputeSettings();
    expect(state.settings.peakNits).toBe(600);
    state.companion = null;
    state.lastDisplays = [];
  });
});

import { applyCompanionState, forgetLastDisplays } from '../src/content/state';

describe('companion state in the content script', () => {
  const lg = { id: 'a', name: 'LG OLED', primary: true, hdr: true, peakNits: 800, sdrWhiteNits: 150 };
  it('a live report sets power and becomes the remembered monitors', () => {
    setDisplay(null);
    setStoredSettings({ peakAuto: true, powerSource: 'auto' });
    state.lastDisplays = [{ ...lg, peakNits: 600 }];
    applyCompanionState({ ac: false, displays: [lg] });
    expect(state.power).toBe('battery');
    expect(state.lastDisplays).toEqual([lg]);
    expect(state.settings.peakNits).toBe(800);
  });
  it('losing the app keeps the latest report for Auto but forgets the power state', () => {
    applyCompanionState({ ac: true, displays: [lg] });
    applyCompanionState(null);
    expect(state.power).toBe('unknown');
    expect(state.settings.peakNits).toBe(800); // from the report that was just lost, not from an older snapshot
  });
  it('forgetting the monitors (Disconnect) puts Auto back on the stored values', () => {
    setStoredSettings({ peakAuto: true, peakNits: 1000, paperWhite: 203 });
    applyCompanionState({ ac: true, displays: [lg] });
    applyCompanionState(null);
    forgetLastDisplays();
    expect(state.settings.peakNits).toBe(1000);
    expect(state.settings.paperWhite).toBe(203);
  });
});

import { describePower } from '../src/content/state';

describe('describePower (what the popup shows for the page)', () => {
  it('names the source in the order the page uses', () => {
    setStoredSettings({ powerSource: 'auto' });
    state.powerApp = 'unknown';
    state.powerWeb = 'unknown';
    applyCompanionState(null);
    expect(describePower()).toEqual({ state: 'unknown', source: 'none' });
    state.powerWeb = 'plugged';
    recomputeSettings();
    expect(describePower()).toEqual({ state: 'plugged', source: 'browser' });
    applyCompanionState({ ac: false, displays: [] });
    expect(describePower()).toEqual({ state: 'battery', source: 'companion app' });
    setStoredSettings({ powerSource: 'plugged' });
    expect(describePower()).toEqual({ state: 'plugged', source: 'your setting' });
    state.powerWeb = 'unknown';
    applyCompanionState(null);
    setStoredSettings({ powerSource: 'auto' });
  });
});
