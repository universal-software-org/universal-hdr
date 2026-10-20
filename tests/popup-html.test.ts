import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const html = readFileSync(new URL('../static/popup.html', import.meta.url), 'utf8');

/** The option values of <select id="..."> in the popup markup. */
function options(id: string): string[] {
  const m = new RegExp(`<select id="${id}">([\\s\\S]*?)</select>`).exec(html);
  if (!m) throw new Error(`select #${id} not found`);
  return [...m[1]!.matchAll(/<option value="([^"]*)"/g)].map((x) => x[1]!);
}

describe('popup markup', () => {
  it('Output encoding offers auto / srgb / linear', () => {
    expect(options('encoding')).toEqual(['auto', 'srgb', 'linear']);
  });

  it('Upscaler offers the five presets, Low being plain EASU', () => {
    expect(options('preset')).toEqual(['auto', 'low', 'lite', 'medium', 'high', 'max']);
    expect(html).toMatch(/<option value="low">Low \(EASU/);
  });

  it('every select id used by the popup script exists exactly once', () => {
    for (const id of ['encoding', 'preset', 'peakPreset']) {
      expect(html.match(new RegExp(`<select id="${id}"`, 'g'))?.length, id).toBe(1);
    }
  });
});
