import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { PAPER_WHITE_RANGE, PEAK_RANGE } from '../src/shared/presets';

const html = readFileSync(new URL('../src/entrypoints/popup/index.html', import.meta.url), 'utf8');

/** The option values of <select id="..."> in the popup markup. */
function options(id: string): string[] {
  const m = new RegExp(`<select id="${id}">([\\s\\S]*?)</select>`).exec(html);
  if (!m) throw new Error(`select #${id} not found`);
  return [...m[1]!.matchAll(/<option value="([^"]*)"/g)].map((x) => x[1]!);
}

describe('popup markup', () => {
  it('the sliders\' ranges are the ones Auto clamps to', () => {
    const range = (id: string) => {
      const m = new RegExp(`<input type="range" id="${id}" min="([^"]+)" max="([^"]+)"`).exec(html);
      if (!m) throw new Error(`slider #${id} not found`);
      return { min: Number(m[1]), max: Number(m[2]) };
    };
    expect(range('peakNits')).toEqual(PEAK_RANGE);
    expect(range('paperWhite')).toEqual(PAPER_WHITE_RANGE);
  });

  it('every companion-app control is marked, so a build without the link can hide them all', () => {
    const row = /<div class="row" data-companion>[\s\S]*?<\/div>/.exec(html)?.[0] ?? '';
    for (const id of ['companionBtn', 'companionStatus']) expect(row, id).toContain(`id="${id}"`);
    expect(html).toMatch(/<p class="hint" id="companionDetail" data-companion>/);
    expect(html).toMatch(/<option value="auto" data-companion>/);
  });

  it('Output encoding offers auto / srgb / linear', () => {
    expect(options('encoding')).toEqual(['auto', 'srgb', 'linear']);
  });

  it('the detected power is part of the Status section, not the Power row', () => {
    const status = html.indexOf('<h2>Status</h2>');
    expect(html.indexOf('id="powerStatus"')).toBeGreaterThan(status);
  });

  it('Custom is shown for hand-set peak values but cannot be picked', () => {
    expect(html).toMatch(/<option value="custom" hidden disabled>/);
    expect(options('peakPreset')[0]).toBe('auto');
  });

  it('Upscaler offers the five presets, Low being plain EASU', () => {
    expect(options('preset')).toEqual(['auto', 'low', 'lite', 'medium', 'high', 'max']);
    expect(html).toMatch(/<option value="low">Low \(EASU/);
  });

  it('every select id used by the popup script exists exactly once', () => {
    for (const id of ['encoding', 'preset', 'peakPreset', 'powerSource']) {
      expect(html.match(new RegExp(`<select id="${id}"`, 'g'))?.length, id).toBe(1);
    }
  });

  it('has a Settings tab and an About tab, with the About panel hidden at first', () => {
    for (const id of ['tabBtnSettings', 'tabBtnAbout', 'tabSettings', 'tabAbout', 'aboutVersion']) {
      expect(html.match(new RegExp(`id="${id}"`, 'g'))?.length, id).toBe(1);
    }
    expect(html).toMatch(/id="tabAbout"[^>]*hidden/);
    expect(html).not.toMatch(/id="tabSettings"[^>]*hidden/);
    // the settings controls and the status panel live in the Settings tab, before the About panel
    const about = html.indexOf('id="tabAbout"');
    for (const id of ['enabled', 'powerSource', 'companionBtn', 'hdr', 'vsr', 'status', 'reset']) expect(html.indexOf(`id="${id}"`), id).toBeLessThan(about);
  });

  it('the power and companion-app settings sit in the general section at the top, before the HDR section', () => {
    const hdr = html.indexOf('id="hdrSection"');
    for (const id of ['powerSource', 'companionBtn']) expect(html.indexOf(`id="${id}"`), id).toBeLessThan(hdr);
  });

  it('the HDR and Super Resolution switches sit in a .switch row of their own section (they stay usable when the section dims)', () => {
    for (const [sec, id] of [['hdrSection', 'hdr'], ['vsrSection', 'vsr']]) {
      const start = html.indexOf(`id="${sec}"`);
      const row = html.slice(start).match(/<div class="row switch">[\s\S]*?<\/div>/)?.[0] ?? '';
      expect(row, sec).toContain(`id="${id}"`);
    }
    expect(html).toMatch(/section\.off > :not\(h2\):not\(\.switch\)/);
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
});
