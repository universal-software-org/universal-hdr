import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';
import { transformSync } from 'esbuild';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const dist = path.join(root, '.output/chrome-mv3');
const read = (p: string): string => fs.readFileSync(path.join(dist, p), 'utf8');
const wxt = path.join(root, 'node_modules/wxt/bin/wxt.mjs');
const CONTENT = 'content-scripts/content.js';

beforeAll(() => {
  execFileSync(process.execPath, [wxt, 'build'], { cwd: root, stdio: 'pipe' });
  execFileSync(process.execPath, [wxt, 'build', '-b', 'firefox', '--mv3'], { cwd: root, stdio: 'pipe' });
}, 120_000);

describe('.output/chrome-mv3/', () => {
  it('contains the extension files', () => {
    for (const f of ['manifest.json', 'popup.html', CONTENT, 'background.js']) {
      expect(fs.existsSync(path.join(dist, f)), f).toBe(true);
    }
  });

  it('background.js embeds the exact WGSL (web prelude first, then the shared shaders and the generated AI passes), and content.js does not', () => {
    const wgsl =
      fs.readFileSync(path.join(root, 'shared/prelude_web.wgsl'), 'utf8') +
      fs.readFileSync(path.join(root, 'shared/shaders.wgsl'), 'utf8') +
      fs.readFileSync(path.join(root, 'shared/shaders_ai.wgsl'), 'utf8');
    // The plugin emits the string as a JSON literal and the build is not minified, so it is in background.js verbatim.
    expect(read('background.js').includes(JSON.stringify(wgsl)), 'exact WGSL string literal not found').toBe(true);
    // The content script runs in every frame of every page: the shaders and weights stay out of it (src/content/assets.ts).
    expect(read(CONTENT).includes('// Web host prelude')).toBe(false);
    expect(read(CONTENT).length).toBeLessThan(150_000);
    expect(wgsl.includes('// Web host prelude')).toBe(true);
  });

  it.each([CONTENT, 'background.js'])('%s has no unresolved virtual module import', (f) => {
    expect(/(from|import|require)\s*\(?\s*["']virtual:(wgsl|ai-weights)/.test(read(f))).toBe(false);
  });

  it.each([CONTENT, 'background.js'])('%s is syntactically valid, non-empty classic script', (f) => {
    const code = read(f);
    expect(code.length).toBeGreaterThan(0);
    expect(() => transformSync(code, { loader: 'js', target: 'chrome120' })).not.toThrow();
    // oxlint-disable-next-line typescript/no-implied-eval -- parses the bundle, never calls it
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
    expect(refs).toEqual(expect.arrayContaining(['background.js', CONTENT, 'popup.html']));
    for (const r of refs) expect(fs.existsSync(path.join(dist, r)), r).toBe(true);
    expect(m.background?.type).toBeUndefined(); // classic worker
    expect(m.content_scripts?.[0]?.js).toEqual([CONTENT]);
    // Same injection as the old extension: every frame, at document_idle, on all URLs.
    expect(m.content_scripts?.[0]).toMatchObject({
      matches: ['<all_urls>'],
      run_at: 'document_idle',
      all_frames: true,
    });
  });

  it('asks only for system.display as an optional permission (nativeMessaging is in the sideload build only)', () => {
    const m = JSON.parse(read('manifest.json'));
    expect(m.optional_permissions).toEqual(['system.display']);
    expect(m.key).toBeUndefined();
  });

  it('popup.html loads its module chunk, which exists', () => {
    const m = /<script type="module"[^>]* src="\/(chunks\/popup-[\w-]+\.js)"><\/script>/.exec(read('popup.html'));
    expect(m, 'popup script tag not found').not.toBeNull();
    expect(fs.existsSync(path.join(dist, (m as RegExpExecArray)[1] as string))).toBe(true);
  });
});

describe('firefox manifest', () => {
  it('uses background.scripts, a gecko id, and drops Chrome-only keys', () => {
    const m = JSON.parse(fs.readFileSync(path.join(root, '.output/firefox-mv3/manifest.json'), 'utf8'));
    expect(m.background).toEqual({ scripts: ['background.js'] });
    expect(m.browser_specific_settings.gecko.id).toBeTruthy();
    expect(m.browser_specific_settings.gecko_android.strict_min_version).toBe(
      m.browser_specific_settings.gecko.strict_min_version,
    );
    expect(m.minimum_chrome_version).toBeUndefined();
    expect(m.optional_permissions).toBeUndefined();
  });
});
