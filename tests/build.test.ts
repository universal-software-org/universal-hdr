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

describe('extension bundles (chrome-mv3 & firefox-mv3)', () => {
  it('embeds WGSL verbatim in background.js only, keeps content.js < 190KB with no unresolved virtual:* imports, and emits valid classic JS', () => {
    const wgsl =
      fs.readFileSync(path.join(root, 'shared/prelude_web.wgsl'), 'utf8') +
      fs.readFileSync(path.join(root, 'shared/shaders.wgsl'), 'utf8') +
      fs.readFileSync(path.join(root, 'shared/shaders_ai.wgsl'), 'utf8');
    expect(read('background.js').includes(JSON.stringify(wgsl))).toBe(true);
    expect(read(CONTENT).includes('// Web host prelude')).toBe(false);
    expect(read(CONTENT).length).toBeLessThan(190_000);

    for (const f of [CONTENT, 'background.js']) {
      const code = read(f);
      expect(/(from|import|require)\s*\(?\s*["']virtual:(wgsl|ai-weights)/.test(code)).toBe(false);
      expect(() => transformSync(code, { loader: 'js', target: 'chrome120' })).not.toThrow();
      // oxlint-disable-next-line typescript/no-implied-eval
      expect(() => new Function(code)).not.toThrow();
      expect(code).not.toMatch(/^\s*(import|export)\s/m);
    }
  });

  it('Chrome and Firefox manifests reference existing files, permissions, popup chunk, and gecko settings', () => {
    const m = JSON.parse(read('manifest.json'));
    expect(m.manifest_version).toBe(3);
    expect(m.background?.type).toBeUndefined();
    expect(m.content_scripts?.[0]).toMatchObject({
      js: [CONTENT],
      matches: ['<all_urls>'],
      run_at: 'document_idle',
      all_frames: true,
    });
    expect(m.optional_permissions).toEqual(['system.display', 'nativeMessaging']);
    expect(m.key).toBeUndefined();
    for (const f of ['manifest.json', 'popup.html', CONTENT, 'background.js'])
      expect(fs.existsSync(path.join(dist, f)), f).toBe(true);

    const chunk = /<script type="module"[^>]* src="\/(chunks\/popup-[\w-]+\.js)"><\/script>/.exec(
      read('popup.html'),
    )?.[1];
    expect(chunk && fs.existsSync(path.join(dist, chunk))).toBe(true);

    const ff = JSON.parse(fs.readFileSync(path.join(root, '.output/firefox-mv3/manifest.json'), 'utf8'));
    expect(ff.background).toEqual({ scripts: ['background.js'] });
    expect(ff.browser_specific_settings.gecko.id).toBeTruthy();
    expect(ff.browser_specific_settings.gecko_android.strict_min_version).toBe(
      ff.browser_specific_settings.gecko.strict_min_version,
    );
    expect(ff.minimum_chrome_version).toBeUndefined();
    expect(ff.optional_permissions).toEqual(['nativeMessaging']);
  });
});
