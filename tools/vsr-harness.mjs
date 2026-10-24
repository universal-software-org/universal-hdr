// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Offline VSR harness: downscale frames 2x (box), upscale back with several methods, score against the original.
// EASU/RCAS are CPU ports of fs_easu/rcas in shaders.wgsl (gamma-space RGB, default sharpness 0.6).
// Usage: node tools/vsr-harness.mjs clip1.mp4 [clip2 ...]   (needs ffmpeg on PATH)
import { spawnSync } from 'node:child_process';
import path from 'node:path';

const K = Number(process.env.SCALE || 2); // integer upscale factor (2 ~ 1080p->4K, 3 ~ 720p->4K)
const W = Number(process.env.W || 576),
  H = Number(process.env.H || 324),
  NF = 4,
  SHARP = 0.6;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

function frames(file) {
  const r = spawnSync(
    'ffmpeg',
    ['-v', 'error', '-i', file, '-vf', `scale=${W}:${H}:flags=lanczos`, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
    { maxBuffer: 1 << 30 },
  );
  if (r.status !== 0) throw new Error(String(r.stderr));
  const n = Math.floor(r.stdout.length / (W * H * 3));
  const out = [];
  const nf = file.endsWith('.png') ? 1 : NF; // PNG = a single native-resolution frame (W/H env must match it)
  for (let k = 0; k < nf; k++) {
    const i = Math.floor(((k + 0.5) * n) / nf);
    const f = new Float32Array(W * H * 3);
    const o = i * W * H * 3;
    for (let j = 0; j < f.length; j++) f[j] = r.stdout[o + j] / 255;
    out.push(f);
  }
  return out;
}

function down2(src, w, h) {
  const dw = w / K,
    dh = h / K,
    d = new Float32Array(dw * dh * 3);
  for (let y = 0; y < dh; y++)
    for (let x = 0; x < dw; x++)
      for (let c = 0; c < 3; c++) {
        let a = 0;
        for (let j = 0; j < K; j++) for (let i = 0; i < K; i++) a += src[((K * y + j) * w + K * x + i) * 3 + c];
        d[(y * dw + x) * 3 + c] = a / (K * K);
      }
  return d;
}

const px = (s, w, h, x, y, c) => s[(clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1)) * 3 + c];

// Generic separable-kernel upscale by 2 (bilinear / Catmull-Rom / Lanczos3), pixel-center aligned.
const kBil = (t) => Math.max(0, 1 - Math.abs(t));
const kCat = (t) => {
  t = Math.abs(t);
  return t < 1 ? 1.5 * t ** 3 - 2.5 * t * t + 1 : t < 2 ? -0.5 * t ** 3 + 2.5 * t * t - 4 * t + 2 : 0;
};
const sinc = (t) => (t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t));
const kLan = (t) => (Math.abs(t) < 3 ? sinc(t) * sinc(t / 3) : 0);
function upKernel(s, w, h, kern, rad) {
  const W2 = w * K,
    H2 = h * K,
    o = new Float32Array(W2 * H2 * 3);
  for (let y = 0; y < H2; y++)
    for (let x = 0; x < W2; x++) {
      const sx = (x + 0.5) / K - 0.5,
        sy = (y + 0.5) / K - 0.5;
      const bx = Math.floor(sx),
        by = Math.floor(sy);
      const acc = [0, 0, 0];
      let ws = 0;
      for (let j = 1 - rad; j <= rad; j++)
        for (let i = 1 - rad; i <= rad; i++) {
          const wt = kern(sx - (bx + i)) * kern(sy - (by + j));
          ws += wt;
          for (let c = 0; c < 3; c++) acc[c] += wt * px(s, w, h, bx + i, by + j, c);
        }
      for (let c = 0; c < 3; c++) o[(y * W2 + x) * 3 + c] = clamp(acc[c] / ws, 0, 1);
    }
  return o;
}

const lum = (r, g, b) => b * 0.5 + (r * 0.5 + g);
function easuSet(w, la, lb, lc, ld, le) {
  const lenX = 1 / Math.max(Math.max(Math.abs(ld - lc), Math.abs(lc - lb)), 1e-7);
  const dirX = ld - lb;
  let lx = clamp(Math.abs(dirX) * lenX, 0, 1);
  lx *= lx;
  const lenY = 1 / Math.max(Math.max(Math.abs(le - lc), Math.abs(lc - la)), 1e-7);
  const dirY = le - la;
  let ly = clamp(Math.abs(dirY) * lenY, 0, 1);
  ly *= ly;
  return [dirX * w, dirY * w, (lx + ly) * w];
}
function upEasu(s, w, h) {
  const W2 = w * K,
    H2 = h * K,
    o = new Float32Array(W2 * H2 * 3);
  const L = new Float32Array(12),
    C = new Array(12);
  // b c e f g h i j k l n o
  const taps = [
    [0, -1],
    [1, -1],
    [-1, 0],
    [0, 0],
    [1, 0],
    [2, 0],
    [-1, 1],
    [0, 1],
    [1, 1],
    [2, 1],
    [0, 2],
    [1, 2],
  ];
  for (let y = 0; y < H2; y++)
    for (let x = 0; x < W2; x++) {
      const sx = (x + 0.5) / K - 0.5,
        sy = (y + 0.5) / K - 0.5;
      const bx = Math.floor(sx),
        by = Math.floor(sy),
        ppx = sx - bx,
        ppy = sy - by;
      for (let t = 0; t < 12; t++) {
        const r = px(s, w, h, bx + taps[t][0], by + taps[t][1], 0),
          g = px(s, w, h, bx + taps[t][0], by + taps[t][1], 1),
          b = px(s, w, h, bx + taps[t][0], by + taps[t][1], 2);
        C[t] = [r, g, b];
        L[t] = lum(r, g, b);
      }
      const [bL, cL, eL, fL, gL, hL, iL, jL, kL, lL, nL, oL] = L;
      const a = [0, 0, 0];
      for (const v of [
        easuSet((1 - ppx) * (1 - ppy), bL, eL, fL, gL, jL),
        easuSet(ppx * (1 - ppy), cL, fL, gL, hL, kL),
        easuSet((1 - ppx) * ppy, fL, iL, jL, kL, nL),
        easuSet(ppx * ppy, gL, jL, kL, lL, oL),
      ]) {
        a[0] += v[0];
        a[1] += v[1];
        a[2] += v[2];
      }
      let dx = a[0],
        dy = a[1],
        len = a[2];
      let dirR = dx * dx + dy * dy;
      const zro = dirR < 1 / 32768;
      dirR = zro ? 1 : 1 / Math.sqrt(Math.max(dirR, 1e-12));
      if (zro) dx = 1;
      dx *= dirR;
      dy *= dirR;
      len = len * 0.5;
      len *= len;
      const stretch = (dx * dx + dy * dy) / Math.max(Math.abs(dx), Math.abs(dy));
      const l2x = 1 + (stretch - 1) * len,
        l2y = 1 - 0.5 * len;
      const lob = 0.5 + (0.25 - 0.04 - 0.5) * len,
        clp = 1 / lob;
      const acc = [0, 0, 0];
      let aW = 0;
      for (let t = 0; t < 12; t++) {
        const ox = taps[t][0] - ppx,
          oy = taps[t][1] - ppy;
        const vx = (ox * dx + oy * dy) * l2x,
          vy = (ox * -dy + oy * dx) * l2y;
        const d2 = Math.min(vx * vx + vy * vy, clp);
        let wB = 0.4 * d2 - 1,
          wA = lob * d2 - 1;
        wB *= wB;
        wA *= wA;
        wB = 1.5625 * wB - 0.5625;
        const wt = wB * wA;
        for (let c = 0; c < 3; c++) acc[c] += C[t][c] * wt;
        aW += wt;
      }
      if (Math.abs(aW) < 1e-6) aW = 1;
      for (let c = 0; c < 3; c++) {
        const mn = Math.min(C[3][c], C[4][c], C[7][c], C[8][c]),
          mx = Math.max(C[3][c], C[4][c], C[7][c], C[8][c]);
        o[(y * W2 + x) * 3 + c] = clamp(acc[c] / aW, mn, mx);
      }
    }
  return o;
}

function rcasImg(s, w, h, sharp) {
  const amount = 2 ** (-(1 - sharp) * 2) * Math.min(1, sharp * 20);
  const o = new Float32Array(s.length);
  const get = (x, y) => [px(s, w, h, x, y, 0), px(s, w, h, x, y, 1), px(s, w, h, x, y, 2)];
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const b = get(x, y - 1),
        d = get(x - 1, y),
        e = get(x, y),
        f = get(x + 1, y),
        hh = get(x, y + 1);
      const Ls = [b, d, e, f, hh].map((p) => lum(p[0], p[1], p[2]));
      const mxL = Math.max(...Ls),
        mnL = Math.min(...Ls);
      let nz = clamp(
        Math.abs(0.25 * Ls[0] + 0.25 * Ls[1] + 0.25 * Ls[3] + 0.25 * Ls[4] - Ls[2]) / Math.max(mxL - mnL, 1e-5),
        0,
        1,
      );
      nz = -0.5 * nz + 1;
      let lobeV = -Infinity;
      for (let c = 0; c < 3; c++) {
        const mn4 = Math.min(b[c], d[c], f[c], hh[c]),
          mx4 = Math.max(b[c], d[c], f[c], hh[c]);
        const hitMin = Math.min(mn4, e[c]) / (4 * Math.max(mx4, 1e-5));
        const hitMax = (1 - Math.max(mx4, e[c])) / Math.min(4 * mn4 - 4, -1e-5);
        lobeV = Math.max(lobeV, -hitMin, hitMax);
      }
      const lobe = Math.max(-0.1875, Math.min(lobeV, 0)) * amount * nz;
      const rcp = 1 / (4 * lobe + 1);
      for (let c = 0; c < 3; c++)
        o[(y * w + x) * 3 + c] = clamp((lobe * (b[c] + d[c] + f[c] + hh[c]) + e[c]) * rcp, 0, 1);
    }
  return o;
}

function psnr(a, b) {
  let se = 0;
  for (let i = 0; i < a.length; i++) se += (a[i] - b[i]) ** 2;
  return 10 * Math.log10(1 / Math.max(se / a.length, 1e-12));
}
function ssim(a, b, w, h) {
  // luma, 8x8 non-overlapping blocks
  const Y = (s, i) => 0.2126 * s[i * 3] + 0.7152 * s[i * 3 + 1] + 0.0722 * s[i * 3 + 2];
  let tot = 0,
    n = 0;
  for (let by = 0; by + 8 <= h; by += 8)
    for (let bx = 0; bx + 8 <= w; bx += 8) {
      let ma = 0,
        mb = 0,
        saa = 0,
        sbb = 0,
        sab = 0;
      for (let j = 0; j < 8; j++)
        for (let i = 0; i < 8; i++) {
          const k = (by + j) * w + bx + i;
          const va = Y(a, k),
            vb = Y(b, k);
          ma += va;
          mb += vb;
          saa += va * va;
          sbb += vb * vb;
          sab += va * vb;
        }
      ma /= 64;
      mb /= 64;
      const va = saa / 64 - ma * ma,
        vb = sbb / 64 - mb * mb,
        cv = sab / 64 - ma * mb;
      tot += ((2 * ma * mb + 1e-4) * (2 * cv + 9e-4)) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4));
      n++;
    }
  return tot / n;
}

// Same deringing as fs_easu: clamp each output pixel to the range of its four nearest source texels.
function deringClamp(up, s, w, h) {
  const W2 = w * K,
    o = new Float32Array(up.length);
  for (let y = 0; y < h * K; y++)
    for (let x = 0; x < W2; x++) {
      const sx = (x + 0.5) / K - 0.5,
        sy = (y + 0.5) / K - 0.5,
        bx = Math.floor(sx),
        by = Math.floor(sy);
      for (let c = 0; c < 3; c++) {
        const v = [
          px(s, w, h, bx, by, c),
          px(s, w, h, bx + 1, by, c),
          px(s, w, h, bx, by + 1, c),
          px(s, w, h, bx + 1, by + 1, c),
        ];
        o[(y * W2 + x) * 3 + c] = clamp(up[(y * W2 + x) * 3 + c], Math.min(...v), Math.max(...v));
      }
    }
  return o;
}

const methods = {
  bilinear: (s, w, h) => upKernel(s, w, h, kBil, 1),
  bicubic: (s, w, h) => upKernel(s, w, h, kCat, 2),
  lanczos3: (s, w, h) => upKernel(s, w, h, kLan, 3),
  easu: (s, w, h) => upEasu(s, w, h),
  'easu+rcas': (s, w, h) => rcasImg(upEasu(s, w, h), w * K, h * K, SHARP),
  'lan3+clamp': (s, w, h) => deringClamp(upKernel(s, w, h, kLan, 3), s, w, h),
  'lan3+cl+rcas': (s, w, h) => rcasImg(deringClamp(upKernel(s, w, h, kLan, 3), s, w, h), w * K, h * K, SHARP),
};
const names = Object.keys(methods);
const tot = Object.fromEntries(names.map((n) => [n, { p: 0, s: 0 }]));
console.log('clip'.padEnd(28), names.map((n) => n.padStart(15)).join(''), '   (PSNR dB / SSIM)');
let nClips = 0;
for (const file of process.argv.slice(2)) {
  const res = Object.fromEntries(names.map((n) => [n, { p: 0, s: 0 }]));
  const fr = frames(file);
  for (const full of fr) {
    const lo = down2(full, W, H);
    for (const n of names) {
      const up = methods[n](lo, W / K, H / K);
      res[n].p += psnr(up, full) / fr.length;
      res[n].s += ssim(up, full, W, H) / fr.length;
    }
  }
  nClips++;
  for (const n of names) {
    tot[n].p += res[n].p;
    tot[n].s += res[n].s;
  }
  console.log(
    path.basename(file).slice(0, 27).padEnd(28),
    names.map((n) => `${res[n].p.toFixed(2)}/${res[n].s.toFixed(3)}`.padStart(15)).join(''),
  );
}
console.log(
  'MEAN'.padEnd(28),
  names.map((n) => `${(tot[n].p / nClips).toFixed(2)}/${(tot[n].s / nClips).toFixed(3)}`.padStart(15)).join(''),
);
