// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Builds the web-extension shader from the shared sources.
//   shared/prelude_web.wgsl + shared/shaders.wgsl  ->  shaders.wgsl (flat copy) and the WGSL block in content.js
// Usage: node scripts/build.mjs [--check]   (--check exits 1 if the generated files are stale)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const rd = (p) => fs.readFileSync(path.join(root, p), 'utf8');
const check = process.argv.includes('--check');

const shared = rd('shared/shaders.wgsl');
const wgsl = rd('shared/prelude_web.wgsl') + shared;
if (/[`\\]|\$\{/.test(wgsl)) throw new Error('WGSL contains a backtick, backslash or ${ - cannot embed in a template literal');

const content = rd('content.js');
const open = '// <BUILD:WGSL>\n';
const close = '  // </BUILD:WGSL>';
const a = content.indexOf(open), b = content.indexOf(close);
if (a < 0 || b < a) throw new Error('BUILD:WGSL markers not found in content.js');
const next = content.slice(0, a + open.length) + '  const WGSL = `' + wgsl + '`;\n' + content.slice(b);

const targets = [['content.js', next], ['shaders.wgsl', wgsl]];
let stale = false;
for (const [file, text] of targets) {
  if (rd(file) === text) continue;
  stale = true;
  if (!check) fs.writeFileSync(path.join(root, file), text);
  console.log(check ? `stale: ${file}` : `wrote: ${file}`);
}
if (check && stale) process.exit(1);
if (!stale) console.log('up to date');
