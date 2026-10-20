import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';
import { transformSync } from 'esbuild';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const dist = path.join(root, 'dist');
const read = (p: string): string => fs.readFileSync(path.join(dist, p), 'utf8');

beforeAll(() => {
  execFileSync(process.execPath, [path.join(root, 'scripts/build-ext.mjs')], { cwd: root, stdio: 'pipe' });
}, 60_000);

describe('dist/', () => {
  it('contains the five extension files', () => {
    for (const f of ['manifest.json', 'popup.html', 'popup.js', 'content.js', 'background.js']) {
      expect(fs.existsSync(path.join(dist, f)), f).toBe(true);
    }
  });

  it('content.js embeds the exact WGSL (web prelude first, then shared shaders) and its fp16 variant', () => {
    const wgsl = fs.readFileSync(path.join(root, 'shared/prelude_web.wgsl'), 'utf8')
      + fs.readFileSync(path.join(root, 'shared/shaders.wgsl'), 'utf8');
    const content = read('content.js');
    // esbuild emits the strings as double-quoted JSON-escaped literals: decode them and compare exactly.
    const literal = (name: string) => {
      const m = new RegExp(`var ${name} = ("(?:[^"\\\\\\n]|\\\\.)*");`).exec(content);
      expect(m, `${name} string literal not found`).not.toBeNull();
      return JSON.parse((m as RegExpExecArray)[1] as string) as string;
    };
    expect(literal('virtual_wgsl_default')).toBe(wgsl);
    expect(wgsl.includes('// Web host prelude')).toBe(true);
    const f16 = literal('virtual_wgsl_f16_default');
    const section = (s: string) => s.slice(s.indexOf('// AI_BEGIN'), s.indexOf('// AI_END\n') + '// AI_END\n'.length);
    expect(f16.startsWith('enable f16;\n')).toBe(true);
    expect(section(f16)).toBe(fs.readFileSync(path.join(root, 'shared/shaders_ai_f16.wgsl'), 'utf8'));
    expect(f16.replace(section(f16), '').replace('enable f16;\n', '')).toBe(wgsl.replace(section(wgsl), ''));
  });

  it('content.js has no unresolved virtual module import (esbuild leaves only a path comment)', () => {
    expect(/(from|import|require)\s*\(?\s*["']virtual:wgsl/.test(read('content.js'))).toBe(false);
  });

  it.each(['content.js', 'popup.js', 'background.js'])('%s is syntactically valid, non-empty classic script', (f) => {
    const code = read(f);
    expect(code.length).toBeGreaterThan(0);
    expect(() => transformSync(code, { loader: 'js', target: 'chrome120' })).not.toThrow();
    expect(() => new Function(code)).not.toThrow();
    expect(code).not.toMatch(/^\s*(import|export)\s/m);
  });

  it('manifest.json parses and references only existing files', () => {
    const m = JSON.parse(read('manifest.json')) as {
      manifest_version: number;
      background?: { service_worker?: string; type?: string };
      content_scripts?: { js?: string[]; css?: string[]; matches?: string[]; run_at?: string; all_frames?: boolean }[];
      action?: { default_popup?: string; default_icon?: string | Record<string, string> };
      icons?: Record<string, string>;
    };
    expect(m.manifest_version).toBe(3);
    const refs: string[] = [];
    if (m.background?.service_worker) refs.push(m.background.service_worker);
    for (const cs of m.content_scripts ?? []) refs.push(...(cs.js ?? []), ...(cs.css ?? []));
    if (m.action?.default_popup) refs.push(m.action.default_popup);
    const icon = m.action?.default_icon;
    if (typeof icon === 'string') refs.push(icon);
    else if (icon) refs.push(...Object.values(icon));
    if (m.icons) refs.push(...Object.values(m.icons));
    expect(refs).toEqual(expect.arrayContaining(['background.js', 'content.js', 'popup.html']));
    for (const r of refs) expect(fs.existsSync(path.join(dist, r)), r).toBe(true);
    expect(m.background?.type).toBeUndefined(); // classic worker
    expect(m.content_scripts?.[0]?.js).toEqual(['content.js']);
    // Same injection as the old extension: every frame, at document_idle, on all URLs.
    expect(m.content_scripts?.[0]).toMatchObject({ matches: ['<all_urls>'], run_at: 'document_idle', all_frames: true });
  });

  it('popup.html loads popup.js', () => {
    expect(read('popup.html')).toContain('<script src="popup.js"></script>');
  });
});

describe('firefox manifest', () => {
  it('uses background.scripts, a gecko id, and drops Chrome-only keys', async () => {
    const { firefoxManifest } = await import(path.join(root, 'scripts/build-ext.mjs'));
    const m = firefoxManifest(JSON.parse(read('manifest.json')));
    expect(m.background).toEqual({ scripts: ['background.js'] });
    expect(m.browser_specific_settings.gecko.id).toBeTruthy();
    expect(m.minimum_chrome_version).toBeUndefined();
    expect(m.optional_permissions).toBeUndefined();
  });
});
