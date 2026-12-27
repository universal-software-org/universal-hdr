// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Draws public/icons/icon-{16,32,48,128}.png: Split Aperture (SDR -> HDR) — a slate SDR half meeting a luminous amber-gold HDR half
// across a bright diagonal beam with a crisp white play triangle and a subtle light rim so it reads cleanly on light and dark toolbars.
// No external dependencies.
//   node scripts/make-icons.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { crc32, deflateSync } from 'node:zlib';

const out = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../public/icons');

const SIZES = {
  16: { pad: 0.5, radius: 3.5, rim: 0.9, beam: 0.9 },
  32: { pad: 1, radius: 7, rim: 1, beam: 1.25 },
  48: { pad: 1.5, radius: 10.5, rim: 1.25, beam: 1.75 },
  128: { pad: 4, radius: 28, rim: 2.5, beam: 4.5 },
};

const SDR_A = [30, 36, 51]; // #1e2433
const SDR_B = [17, 21, 32]; // #111520
const HDR_STOPS = [
  [0.0, [255, 247, 237]], // #fff7ed
  [0.28, [251, 191, 36]], // #fbbf24
  [0.7, [234, 88, 12]], // #ea580c
  [1.0, [154, 52, 18]], // #9a3412
];
const WHITE = [255, 255, 255];

const clamp01 = (t) => Math.max(0, Math.min(1, t));
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

function gradient(stops, t) {
  const u = clamp01(t);
  for (let i = 1; i < stops.length; i++) {
    const [t0, c0] = stops[i - 1];
    const [t1, c1] = stops[i];
    if (u <= t1) return mix(c0, c1, (u - t0) / (t1 - t0));
  }
  return stops.at(-1)[1];
}

/** Signed distance to the rounded square inset by `pad` (negative inside). */
function square(x, y, s, pad, r) {
  const half = s / 2 - pad;
  const dx = Math.abs(x - s / 2) - (half - r);
  const dy = Math.abs(y - s / 2) - (half - r);
  return Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0) - r;
}

/** Point-in-triangle test using signed edge cross products (vertices in 0..128 viewBox units). */
function inPlayTriangle(nx, ny) {
  const ax = 50;
  const ay = 42;
  const bx = 88;
  const by = 64;
  const cx = 50;
  const cy = 86;
  const d1 = (nx - bx) * (ay - by) - (ax - bx) * (ny - by);
  const d2 = (nx - cx) * (by - cy) - (bx - cx) * (ny - cy);
  const d3 = (nx - ax) * (cy - ay) - (cx - ax) * (ny - ay);
  return (d1 >= 0 && d2 >= 0 && d3 >= 0) || (d1 <= 0 && d2 <= 0 && d3 <= 0);
}

/** Distance from point (nx, ny) to the split line (82, 4) -> (38, 124) in 0..128 units; positive is the HDR (right) side. */
const LX1 = 82;
const LY1 = 4;
const LX2 = 38;
const LY2 = 124;
const LDX = LX2 - LX1;
const LDY = LY2 - LY1;
const LLEN = Math.hypot(LDX, LDY);

function sample(x, y, s, { pad, radius, rim, beam }) {
  const d = square(x, y, s, pad, radius);
  if (d > 0) return null;

  const nx = (x / s) * 128;
  const ny = (y / s) * 128;

  // Signed perpendicular distance to the diagonal split (positive = right/HDR side)
  const signedDist = ((nx - LX1) * LDY - (ny - LY1) * LDX) / LLEN;
  const isHdr = signedDist > 0;

  let c;
  if (isHdr) {
    // Linear gradient from (0.2, 0) to (1, 1) across the box
    const gx = (nx - 4) / 120;
    const gy = (ny - 4) / 120;
    const t = ((gx - 0.2) * 0.8 + gy * 1.0) / (0.8 * 0.8 + 1.0 * 1.0);
    c = gradient(HDR_STOPS, t);
  } else {
    const t = (nx + ny) / 256;
    c = mix(SDR_A, SDR_B, clamp01(t));
  }

  // Diagonal white light beam along the SDR/HDR boundary
  const beamUnits = (beam / s) * 128;
  if (Math.abs(signedDist) <= beamUnits / 2) {
    c = mix(c, WHITE, 0.92);
  }

  // Crisp white play triangle spanning the split
  if (inPlayTriangle(nx, ny)) {
    c = mix(c, WHITE, 0.96);
  }

  // Subtle light rim on the outer edge so the dark SDR side stays crisp on dark browser toolbars
  if (d > -rim) {
    c = mix(c, WHITE, 0.24);
  }

  return c;
}

const SUB = 8; // samples per pixel and axis

function render(s) {
  const raw = Buffer.alloc(s * (s * 4 + 1)); // each row starts with its filter byte (0: none)
  for (let py = 0; py < s; py++) {
    for (let px = 0; px < s; px++) {
      const sum = [0, 0, 0];
      let hit = 0;
      for (let j = 0; j < SUB; j++) {
        for (let i = 0; i < SUB; i++) {
          const c = sample(px + (i + 0.5) / SUB, py + (j + 0.5) / SUB, s, SIZES[s]);
          if (!c) continue;
          hit++;
          c.forEach((v, k) => (sum[k] += v));
        }
      }
      const at = py * (s * 4 + 1) + 1 + px * 4;
      if (hit) sum.forEach((v, k) => (raw[at + k] = Math.round(v / hit)));
      raw[at + 3] = Math.round((hit / SUB ** 2) * 255);
    }
  }
  return raw;
}

function chunk(type, data) {
  const body = Buffer.concat([Buffer.from(type), data]);
  const size = Buffer.alloc(4);
  size.writeUInt32BE(data.length);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([size, body, crc]);
}

function png(s) {
  const header = Buffer.alloc(13);
  header.writeUInt32BE(s, 0);
  header.writeUInt32BE(s, 4);
  header.set([8, 6, 0, 0, 0], 8); // 8-bit RGBA
  return Buffer.concat([
    Buffer.from('\x89PNG\r\n\x1a\n', 'latin1'),
    chunk('IHDR', header),
    chunk('IDAT', deflateSync(render(s), { level: 9 })),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

fs.mkdirSync(out, { recursive: true });
for (const s of Object.keys(SIZES).map(Number)) fs.writeFileSync(path.join(out, `icon-${s}.png`), png(s));
console.log('wrote icons', Object.keys(SIZES).join('/'), '->', out);
