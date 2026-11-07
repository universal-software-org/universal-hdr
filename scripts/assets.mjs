// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The build-time assets embedded in the background worker (wxt.config.ts) and in tools/ai-browser-check.
// The WGSL is shared/prelude_web.wgsl, shared/shaders.wgsl and the generated shared/shaders_ai.wgsl, in that order.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const rd = (p) => fs.readFileSync(path.join(root, p), 'utf8');

export function readWgsl() {
  return rd('shared/prelude_web.wgsl') + rd('shared/shaders.wgsl') + rd('shared/shaders_ai.wgsl');
}

/** { model id: base64 of its weight blob } for every network (and MicroSR kernel predictor) in shared/ai/models.json. */
export function readAiWeightsBase64() {
  const list = JSON.parse(fs.readFileSync(path.join(root, 'shared/ai/models.json'), 'utf8'));
  const models = [...list.models, ...(list.micro ?? [])];
  return Object.fromEntries(
    models.map((m) => [m.id, fs.readFileSync(path.join(root, 'shared/ai', m.file)).toString('base64')]),
  );
}

/**
 * Vite plugin: `import WGSL from 'virtual:wgsl'` is the shader source as a string constant and `import W from 'virtual:ai-weights'` is
 * readAiWeightsBase64(). Used by the build (wxt.config.ts) and the unit tests (vitest.config.ts).
 * @returns {import('vite').Plugin}
 */
export function virtualAssets() {
  return {
    name: 'uhdr-virtual',
    resolveId: (id) => (/^virtual:(wgsl|ai-weights)$/.test(id) ? `\0${id}` : undefined),
    load: (id) => {
      if (id === '\0virtual:wgsl') return `export default ${JSON.stringify(readWgsl())};`;
      if (id === '\0virtual:ai-weights') return `export default ${JSON.stringify(readAiWeightsBase64())};`;
      return undefined;
    },
  };
}
