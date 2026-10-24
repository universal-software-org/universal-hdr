// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Resizes store/icon-source.jpg (1024x1024 artwork on black corners) into public/icons/icon-{16,48,128}.png,
// making the corners outside the rounded square transparent. Needs ffmpeg on PATH.
//   node scripts/make-icons.mjs
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const src = path.join(root, 'store/icon-source.jpg');
const out = path.join(root, 'public/icons');
fs.mkdirSync(out, { recursive: true });

const R = 0.19; // corner radius as a fraction of the icon size
for (const s of [16, 48, 128]) {
  const r = R * s;
  const dx = `max(abs(X+0.5-${s / 2})-${s / 2 - r},0)`;
  const dy = `max(abs(Y+0.5-${s / 2})-${s / 2 - r},0)`;
  const vf = `scale=${s}:${s}:flags=lanczos,format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='255*clip(${r}-hypot(${dx},${dy})+0.5,0,1)'`;
  execFileSync('ffmpeg', [
    '-y',
    '-v',
    'error',
    '-i',
    src,
    '-vf',
    vf,
    '-frames:v',
    '1',
    path.join(out, `icon-${s}.png`),
  ]);
}
console.log('wrote icons 16/48/128 ->', out);
