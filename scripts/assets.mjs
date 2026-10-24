// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The build-time assets embedded in the content script (wxt.config.ts) and in tools/ai-browser-check.
// The WGSL is shared/prelude_web.wgsl followed by shared/shaders.wgsl (web prelude first).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const rd = (p) => fs.readFileSync(path.join(root, p), 'utf8');

export function readWgsl() {
  return rd('shared/prelude_web.wgsl') + rd('shared/shaders.wgsl');
}

/** { model id: base64 of its weight blob } for every network (and MicroSR kernel predictor) in shared/ai/models.json. */
export function readAiWeightsBase64() {
  const list = JSON.parse(fs.readFileSync(path.join(root, 'shared/ai/models.json'), 'utf8'));
  const models = [...list.models, ...(list.micro ?? [])];
  return Object.fromEntries(
    models.map((m) => [m.id, fs.readFileSync(path.join(root, 'shared/ai', m.file)).toString('base64')]),
  );
}
