// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Builds the extension into dist/ (load that folder unpacked in chrome://extensions).
//   src/content/index.ts    -> dist/content.js     (iife; WGSL and the AI weights embedded via the virtual:wgsl / virtual:ai-weights modules)
//   src/popup/index.ts      -> dist/popup.js       (iife)
//   src/background/index.ts -> dist/background.js  (iife; classic service worker)
//   static files (manifest.json, popup.html, icons/)  -> dist/
// UHDR_SIDELOAD=1 adds static/sideload-key.pub as the manifest "key" so unpacked installs get a stable extension ID (a
// sideloaded copy then replaces the previous one and keeps its saved settings). Never ship that build to the Web Store.
// The WGSL is shared/prelude_web.wgsl followed by shared/shaders.wgsl (web prelude first).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const dist = path.join(root, 'dist');
const STATIC_FILES = ['manifest.json', 'popup.html'];
const STATIC_DIR = path.join(root, 'static'); // where STATIC_FILES live

const rd = (p) => fs.readFileSync(path.join(root, p), 'utf8');

export function readWgsl() {
  return rd('shared/prelude_web.wgsl') + rd('shared/shaders.wgsl');
}

/** { model id: base64 of its weight blob } for every network in shared/ai/models.json. */
export function readAiWeightsBase64() {
  const models = JSON.parse(fs.readFileSync(path.join(root, 'shared/ai/models.json'), 'utf8')).models;
  return Object.fromEntries(models.map((m) => [m.id, fs.readFileSync(path.join(root, 'shared/ai', m.file)).toString('base64')]));
}

// Resolves `import WGSL from 'virtual:wgsl'` to the shader source as a string constant, and
// `import W from 'virtual:ai-weights'` to { model id: weight blob as a base64 string } (shared/ai/models.json).
const wgslPlugin = {
  name: 'virtual-wgsl',
  setup(b) {
    b.onResolve({ filter: /^virtual:(wgsl|ai-weights)$/ }, (a) => ({ path: a.path, namespace: 'uhdr-virtual' }));
    b.onLoad({ filter: /.*/, namespace: 'uhdr-virtual' }, (a) => ({
      contents: `export default ${JSON.stringify(a.path === 'virtual:wgsl' ? readWgsl() : readAiWeightsBase64())};`,
      loader: 'js',
    }));
  },
};

export async function buildExtension() {
  fs.rmSync(dist, { recursive: true, force: true });
  fs.mkdirSync(dist, { recursive: true });

  const entries = {
    'content.js': 'src/content/index.ts',
    'popup.js': 'src/popup/index.ts',
    'background.js': 'src/background/index.ts',
  };
  for (const [out, entry] of Object.entries(entries)) {
    await build({
      absWorkingDir: root,
      entryPoints: [entry],
      outfile: path.join(dist, out),
      bundle: true,
      format: 'iife',
      target: 'chrome120',
      platform: 'browser',
      charset: 'utf8',
      plugins: [wgslPlugin],
      logLevel: 'warning',
    });
  }
  for (const f of STATIC_FILES) fs.copyFileSync(path.join(STATIC_DIR, f), path.join(dist, f));
  if (process.env.UHDR_SIDELOAD) {
    const mp = path.join(dist, 'manifest.json');
    const key = fs.readFileSync(path.join(STATIC_DIR, 'sideload-key.pub'), 'utf8').trim();
    fs.writeFileSync(mp, JSON.stringify({ ...JSON.parse(fs.readFileSync(mp, 'utf8')), key }, null, 2) + '\n');
  }
  fs.cpSync(path.join(STATIC_DIR, 'icons'), path.join(dist, 'icons'), { recursive: true });
  console.log(`built: ${[...Object.keys(entries), ...STATIC_FILES].join(', ')} -> dist/`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await buildExtension();
}
