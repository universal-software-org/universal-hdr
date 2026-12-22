// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { h, render } from 'preact';
import { describe, expect, it, vi } from 'vitest';
import { PAPER_WHITE_RANGE, PEAK_RANGE } from '../src/shared/presets';
import { PopupView } from '../src/popup/view';
import type { PopupActions, PopupModel } from '../src/popup/view';

/** The page shell: the styles live here, the markup comes from view.tsx. */
// A path, not a URL: happy-dom replaces the global URL, which readFileSync does not take.
const html = readFileSync(path.join(import.meta.dirname, '../src/entrypoints/popup/index.html'), 'utf8');

function model(over: Partial<PopupModel> = {}): PopupModel {
  return {
    tab: 'Settings',
    title: 'Universal HDR + VSR',
    version: '1.0.0',
    platform: 'windows',
    companionOffered: true,
    companionStatus: 'off',
    companionConnected: false,
    companionDetail: '',
    powerSource: 'auto',
    powerNote: '',
    monitorName: 'unknown',
    profileId: '-',
    profileOn: false,
    profileOnDisabled: false,
    profiles: [],
    siteLabel: 'Disable on this site',
    siteOff: false,
    siteOffDisabled: true,
    checks: { enabled: true, hdr: true, vsr: true, batteryVsr: false, batteryHdr: true },
    sliders: {
      paperWhite: 203,
      peakNits: 1000,
      hdrStrength: 1,
      saturation: 1,
      blackFloor: 0,
      shadowGamma: 1,
      sharpness: 0.5,
      adaptive: 0.6,
    },
    peakAuto: false,
    peakPreset: '1000',
    peakNote: '',
    paperWhiteHint: '',
    paperWhiteWin: '',
    preset: 'auto',
    presetNote: '',
    onBattery: false,
    support: { hdr: null, vsr: null },
    status: [],
    power: [],
    saveMsg: '',
    ...over,
  };
}

function actions(): PopupActions {
  const f = () => vi.fn();
  return {
    tab: f(),
    check: f(),
    slide: f(),
    slideEnd: f(),
    peakPreset: f(),
    companion: f(),
    powerSource: f(),
    preset: f(),
    profileOn: f(),
    siteOff: f(),
    deleteProfile: f(),
    reset: f(),
  };
}

function draw(over: Partial<PopupModel> = {}, on: PopupActions = actions()): HTMLElement {
  const root = document.createElement('div');
  render(h(PopupView, { m: model(over), on }), root);
  return root;
}

/** Elements only the tests look for carry a `data-testid`; the others are controls, addressed by their id. */
const TEST_ONLY = new Set([
  'hdrSection',
  'vsrSection',
  'hdrBatteryNote',
  'vsrBatteryNote',
  'powerStatus',
  'profileCount',
  'aboutVersion',
  'aboutPublisher',
]);
const byId = (root: ParentNode, id: string): HTMLElement | null =>
  root.querySelector(TEST_ONLY.has(id) ? `[data-testid="${id}"]` : `#${id}`);
const testId = (el: Element | null | undefined): string | undefined => el?.getAttribute('data-testid') ?? undefined;
const options = (root: ParentNode, id: string): string[] =>
  Array.from(root.querySelectorAll(`select#${id} option`)).map((o) => o.getAttribute('value') ?? '');
/** `a` comes before `b` in the document. */
const before = (a: Element | null, b: Element | null): boolean =>
  !!a && !!b && !!(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);

describe('popup markup', () => {
  it("the sliders' ranges are the ones Auto clamps to", () => {
    const root = draw();
    const range = (id: string) => ({
      min: Number(byId(root, id)?.getAttribute('min')),
      max: Number(byId(root, id)?.getAttribute('max')),
    });
    expect(range('peakNits')).toEqual(PEAK_RANGE);
    expect(range('paperWhite')).toEqual(PAPER_WHITE_RANGE);
  });

  it('a build without the companion app shows none of its controls, and hides its Auto peak option', () => {
    const on = draw({ companionOffered: true });
    for (const id of ['companionBtn', 'companionStatus', 'companionDetail']) expect(byId(on, id), id).not.toBeNull();
    const off = draw({ companionOffered: false });
    for (const id of ['companionBtn', 'companionStatus', 'companionDetail']) expect(byId(off, id), id).toBeNull();
    expect((off.querySelector('#peakPreset option[value="auto"]') as HTMLOptionElement).hidden).toBe(true);
    expect((on.querySelector('#peakPreset option[value="auto"]') as HTMLOptionElement).hidden).toBe(false);
  });

  it('the detected power is part of the Status section, not the Power row', () => {
    const root = draw();
    const status = Array.from(root.querySelectorAll('h2')).find((e) => e.textContent === 'Status') ?? null;
    expect(before(status, byId(root, 'powerStatus'))).toBe(true);
  });

  it('Custom is shown for hand-set peak values but cannot be picked', () => {
    const root = draw();
    const custom = root.querySelector('#peakPreset option[value="custom"]') as HTMLOptionElement;
    expect(custom.hidden && custom.disabled).toBe(true);
    expect(options(root, 'peakPreset')[0]).toBe('auto');
    expect(options(root, 'peakPreset').slice(2)).toEqual(['400', '600', '800', '1000', '1500', '2000']);
    expect(root.querySelector('#peakPreset option[value="400"]')?.textContent).toBe('400 nits (SDR white 101)');
  });

  it('Upscaler offers the five presets, Low being plain EASU', () => {
    const root = draw();
    expect(options(root, 'preset')).toEqual(['auto', 'low', 'lite', 'medium', 'high', 'max']);
    expect(root.querySelector('#preset option[value="low"]')?.textContent).toMatch(/^Low \(EASU/);
  });

  it('every id is used exactly once', () => {
    const ids = Array.from(draw().querySelectorAll('[id]')).map((e) => e.id);
    expect(ids.filter((id, i) => ids.indexOf(id) !== i)).toEqual([]);
    for (const id of ['preset', 'peakPreset', 'powerSource']) expect(ids, id).toContain(id);
  });

  it('has a Settings tab and an About tab, with the About panel hidden at first', () => {
    const root = draw();
    for (const id of ['tabBtnSettings', 'tabBtnAbout', 'tabSettings', 'tabAbout', 'aboutVersion'])
      expect(byId(root, id), id).not.toBeNull();
    expect(byId(root, 'tabAbout')?.hidden).toBe(true);
    expect(byId(root, 'tabSettings')?.hidden).toBe(false);
    expect(byId(root, 'tabBtnSettings')?.getAttribute('aria-selected')).toBe('true');
    // the settings controls and the status panel live in the Settings tab
    for (const id of ['enabled', 'powerSource', 'companionBtn', 'hdr', 'vsr', 'status', 'reset'])
      expect(byId(root, 'tabSettings')?.contains(byId(root, id)), id).toBe(true);
    const about = draw({ tab: 'About' });
    expect(byId(about, 'tabAbout')?.hidden).toBe(false);
    expect(byId(about, 'tabSettings')?.hidden).toBe(true);
    expect(byId(about, 'aboutVersion')?.textContent).toBe('v1.0.0');
    // the publisher link; links open in a new tab without handing the page a window reference
    const links = [...about.querySelectorAll('a')].map((a) => [a.getAttribute('href'), a.getAttribute('rel')]);
    expect(links).toContainEqual(['https://github.com/universal-software-org/universal-hdr', 'noopener noreferrer']);
    expect(byId(about, 'aboutPublisher')?.textContent).toBe('Universal Software');
  });

  it('the power and companion-app settings sit in the general section at the top, before the HDR section', () => {
    const root = draw();
    for (const id of ['powerSource', 'companionBtn'])
      expect(before(byId(root, id), byId(root, 'hdrSection')), id).toBe(true);
  });

  it('the HDR and Super Resolution switches sit in a .switch row of their own section (they stay usable when the section dims)', () => {
    const root = draw({ checks: { ...model().checks, hdr: false, vsr: false } });
    for (const [sec, id] of [
      ['hdrSection', 'hdr'],
      ['vsrSection', 'vsr'],
    ] as const) {
      expect(testId(byId(root, id)?.closest('.row.switch')?.closest('section')), sec).toBe(sec);
      expect(byId(root, sec)?.classList.contains('off'), sec).toBe(true);
    }
    expect(byId(draw({ checks: { ...model().checks, enabled: false } }), 'hdrSection')?.className).toBe('disabled');
    expect(byId(draw(), 'hdrSection')?.hasAttribute('class')).toBe(false);
    // a dimmed part is inert (no focus, no clicks, hidden from assistive tech); the switches stay outside it, so they remain usable
    for (const [sec, id, control] of [
      ['hdrSection', 'hdr', 'peakPreset'],
      ['vsrSection', 'vsr', 'preset'],
    ] as const) {
      expect(testId(byId(root, control)?.closest('[inert]')?.closest('section')), sec).toBe(sec);
      expect(byId(root, id)?.closest('[inert]'), sec).toBeNull();
    }
    expect(byId(draw({ checks: { ...model().checks, enabled: false } }), 'hdrSection')?.hasAttribute('inert')).toBe(
      true,
    );
    expect(byId(draw(), 'peakPreset')?.closest('[inert]')).toBeNull();
  });

  it('the battery options sit in the section they belong to, and there is no separate Run on battery switch', () => {
    const root = draw();
    expect(testId(byId(root, 'batteryHdr')?.closest('section'))).toBe('hdrSection');
    for (const id of ['batteryVsr']) expect(testId(byId(root, id)?.closest('section')), id).toBe('vsrSection');
    expect(byId(root, 'batteryEnabled')).toBeNull();
  });

  it('says when HDR and Super Resolution are both off, so nothing runs (the sections stay usable)', () => {
    expect(byId(draw(), 'nothingRuns')).toBeNull();
    const both = { ...model().checks, batteryHdr: false, batteryVsr: false };
    expect(byId(draw({ checks: both }), 'nothingRuns')).toBeNull(); // plugged in: the battery switches do not apply
    const battery = draw({ checks: both, onBattery: true });
    expect(byId(battery, 'nothingRuns')?.textContent).toMatch(/both off on battery/);
    expect(byId(battery, 'hdrSection')?.hasAttribute('inert')).toBe(false);
    const mains = draw({ checks: { ...model().checks, hdr: false, vsr: false } });
    expect(byId(mains, 'nothingRuns')?.textContent).toMatch(/both off,/);
    expect(
      byId(draw({ checks: { ...model().checks, hdr: false, vsr: false, enabled: false } }), 'nothingRuns'),
    ).toBeNull();
  });

  it('on battery a section dims when its battery switch is off, and its switches stay usable', () => {
    const checks = { ...model().checks, batteryHdr: false, batteryVsr: false };
    const plugged = draw({ checks });
    expect(byId(plugged, 'hdrSection')?.hasAttribute('class')).toBe(false);
    expect(byId(plugged, 'hdrBatteryNote')).toBeNull();
    const battery = draw({ checks, onBattery: true });
    for (const [sec, id] of [
      ['hdrSection', 'batteryHdr'],
      ['vsrSection', 'batteryVsr'],
    ] as const) {
      expect(byId(battery, sec)?.className, sec).toBe('off');
      expect(byId(battery, id)?.closest('.switch'), id).not.toBeNull();
    }
    expect(byId(battery, 'hdrBatteryNote')?.textContent).toMatch(/Off while on battery/);
    expect(byId(battery, 'vsrBatteryNote')?.textContent).toMatch(/Off while on battery/);
    expect(byId(draw(), 'vsrBatteryNote')?.textContent).toMatch(/plain EASU/);
  });

  it('a part the browser cannot run fades its whole section, switches included, and says why', () => {
    const fine = draw();
    expect(byId(fine, 'hdrUnsupported')).toBeNull();
    expect(byId(fine, 'vsrUnsupported')).toBeNull();
    const firefox = draw({ support: { hdr: 'no HDR canvas', vsr: null } });
    const hdr = byId(firefox, 'hdrSection')!;
    expect(hdr.classList.contains('unsupported')).toBe(true);
    expect(hdr.hasAttribute('inert')).toBe(true);
    expect(byId(firefox, 'hdrUnsupported')?.textContent).toBe('no HDR canvas');
    expect(byId(firefox, 'vsrSection')?.hasAttribute('class')).toBe(false);
    expect(byId(firefox, 'vsrSection')?.hasAttribute('inert')).toBe(false);
    const none = draw({ support: { hdr: 'no WebGPU', vsr: 'no WebGPU' } });
    expect(byId(none, 'vsrSection')?.className).toBe('unsupported disabled');
    expect(byId(none, 'vsrUnsupported')?.textContent).toBe('no WebGPU');
    expect(html).toMatch(/section\.unsupported > :not\(#hdrUnsupported, #vsrUnsupported\)/);
  });

  it('shows the help text of the current platform only', () => {
    const text = (platform: PopupModel['platform']) => draw({ platform }).textContent ?? '';
    expect(text('windows')).toContain('Windows: SDR white');
    expect(text('windows')).not.toContain('macOS: SDR white');
    expect(text('mac')).toContain('macOS: SDR white');
    expect(byId(draw({ platform: 'mac' }), 'paperWhiteWin')).toBeNull();
  });

  it('reports what the user changes', () => {
    const on = actions();
    const root = draw({}, on);
    const fire = (id: string, type: string, set?: (el: HTMLInputElement) => void) => {
      const el = byId(root, id) as HTMLInputElement;
      set?.(el);
      el.dispatchEvent(new Event(type, { bubbles: true }));
    };
    fire('hdr', 'change', (el) => {
      el.checked = false;
    });
    expect(on.check).toHaveBeenCalledWith('hdr', false);
    fire('sharpness', 'input', (el) => {
      el.value = '0.25';
    });
    expect(on.slide).toHaveBeenCalledWith('sharpness', 0.25);
    fire('sharpness', 'change');
    expect(on.slideEnd).toHaveBeenCalled();
    fire('preset', 'change', (el) => {
      el.value = 'max';
    });
    expect(on.preset).toHaveBeenCalledWith('max');
    (byId(root, 'tabBtnAbout') as HTMLButtonElement).click();
    expect(on.tab).toHaveBeenCalledWith('About');
  });

  it('lists the saved profiles with a delete button each', () => {
    const on = actions();
    const root = draw({ profiles: [{ id: '7', label: 'Dell [7]' }] }, on);
    expect(byId(root, 'profileCount')?.textContent).toBe('1');
    (root.querySelector('#profileList button.del') as HTMLButtonElement).click();
    expect(on.deleteProfile).toHaveBeenCalledWith('7');
    expect(byId(draw(), 'profileList')?.textContent).toBe('No saved profiles.');
  });

  it('Auto locks the peak and SDR white sliders', () => {
    const root = draw({ peakAuto: true });
    expect((byId(root, 'peakNits') as HTMLInputElement).disabled).toBe(true);
    expect((byId(root, 'paperWhite') as HTMLInputElement).disabled).toBe(true);
    expect((byId(root, 'hdrStrength') as HTMLInputElement).disabled).toBe(false);
  });

  it('follows the OS theme: a light palette by default, a dark one under prefers-color-scheme, and no hard-coded colours outside them', () => {
    const vars = (css: string) => [...css.matchAll(/--([a-z]+):\s*#[0-9a-f]{6}/g)].map((m) => m[1]).sort();
    const light = /:root\s*\{([^}]*)\}/.exec(html)![1]!;
    const dark = /@media \(prefers-color-scheme: dark\)\s*\{\s*:root\s*\{([^}]*)\}/.exec(html)?.[1] ?? '';
    expect(light).toContain('color-scheme: light dark');
    expect(vars(dark)).toEqual(vars(light));
    const rest = html.slice(0, html.indexOf('<body>')).replace(/:root\s*\{[^}]*\}/g, '');
    expect(rest).not.toMatch(/#[0-9a-f]{3,8}\b/i);
  });

  it('the page shell mounts the app', () => {
    expect(html).toMatch(/<div id="app"><\/div>\s*<script type="module" src="\.\/main\.tsx"><\/script>/);
  });
});
