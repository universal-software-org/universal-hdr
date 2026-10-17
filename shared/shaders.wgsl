// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Universal HDR + VSR shaders.
// Pass 0 (fs_clean, optional): external video texture -> cleanTex at source resolution (temporal denoise, deblock, bilateral denoise).
// Pass A (fs_easu): external video texture (or cleanTex when clean-up is on) -> rgba16float intermediate (gamma space), FSR1 EASU, Lanczos3 or bilinear.
// Compute (cs_hist, cs_stats, optional): intermediate -> luma histogram -> smoothed scene stats used by the adaptive tone curve.
// Pass B (fs_final): intermediate -> de-band -> RCAS -> dither -> black floor -> linearize -> Oklab grade + inverse tone map -> canvas (scRGB linear).

struct Params {
  // u0, v0, u1, v1: normalized crop of the source video that is shown.
  srcRect: vec4<f32>,
  // x, y, w, h in canvas pixels: where the video is drawn (outside is black).
  dstRect: vec4<f32>,
  // paperWhite (nits), peakNits (nits), highlight strength (0..1), saturation.
  tone: vec4<f32>,
  // vsr (0/1), hdr (0/1), hdrAvailable (0/1), sharpness (0..1).
  flags: vec4<f32>,
  // x: 1 when the canvas is configured as 'srgb' (output must be sRGB-encoded, extended above 1.0),
  //    0 when it is 'srgb-linear' (output is linear scRGB). y: 1 = Lanczos3 upscaler instead of EASU.
  //    z: linear output scale for absolute-scRGB hosts (0 = none, see fs_final).
  //    w: non-web hosts only, see prelude_texture.wgsl src_decode: > 0 = source is linear fp16 scRGB with SDR white at this
  //    value (sdr_white_nits / 80), converted to gamma-encoded SDR on load; 0 = source already gamma-encoded. Web host: 0.
  misc: vec4<f32>,
  // x: black floor (0..0.06, gamma-space pedestal removal), y: shadow gamma (1 = off). zw unused.
  grade: vec4<f32>,
  // x: adaptive HDR strength (0..1), y: source clean-up strength (0..1, 0 = pass 0 not run),
  // z: 1 = reset temporal state (ignore prevTex), w: 1 = snap scene stats to the current frame.
  adapt: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var samp: sampler;
// binding(2) srcTex and the src_raw_dims / ext_load / ext_sample helpers come from the host prelude.
@group(0) @binding(3) var midTex: texture_2d<f32>;
// Scene stats written by cs_stats: [0] = (avg, p50, p95, p99.5) of gamma-space luma, [1].x = valid flag.
@group(0) @binding(4) var<storage, read> stats: array<vec4<f32>, 2>;
// Source-resolution cleaned frame (read by fs_easu) and the previous cleaned frame (read by fs_clean).
@group(0) @binding(5) var cleanTex: texture_2d<f32>;
@group(0) @binding(6) var prevTex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read_write> hist: array<atomic<u32>, 64>;
@group(0) @binding(8) var<storage, read_write> statsRW: array<vec4<f32>, 2>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  return vec4<f32>(p[vi], 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 0: source clean-up at video resolution (codec pixel grid).
// ---------------------------------------------------------------------------

fn luma709(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Range weight of a bilateral tap: 1 when equal luma, 0 at thr.
fn bil_w(c: vec3<f32>, l0: f32, spatial: f32, thr: f32) -> f32 {
  return spatial * clamp(1.0 - abs(luma709(c) - l0) / thr, 0.0, 1.0);
}

// HEVC-style weak deblock along one axis. m = coordinate mod 8; samples at -2..+2 along the axis.
// Only the two pixels touching an 8-pixel grid edge move (p0 at m == 7, q0 at m == 0).
// Returns the offset to add to s0.
fn deblock_axis(m: i32, sm2: vec3<f32>, sm1: vec3<f32>, sp1: vec3<f32>, sp2: vec3<f32>, s0: vec3<f32>, strength: f32) -> vec3<f32> {
  var p1 = sm1;
  var p0 = s0;
  var q0 = sp1;
  var q1 = sp2;
  var sgn = 1.0;
  if (m == 0) {
    p1 = sm2;
    p0 = sm1;
    q0 = s0;
    q1 = sp1;
    sgn = -1.0;
  } else if (m != 7) {
    return vec3<f32>(0.0);
  }
  let stp = q0 - p0;
  let ls = abs(luma709(stp));
  let gp = abs(luma709(p0 - p1));
  let gq = abs(luma709(q1 - q0));
  let flat_ok = ls < 6.0 / 255.0 && gp < 4.0 / 255.0 && gq < 4.0 / 255.0;
  if (!flat_ok) {
    return vec3<f32>(0.0);
  }
  let lim = 4.0 / 255.0;
  let delta = clamp((9.0 * stp - 3.0 * (q1 - p1)) / 16.0, vec3<f32>(-lim), vec3<f32>(lim));
  return sgn * delta * strength;
}

@fragment
fn fs_clean(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  // cleanTex is sized from videoWidth/videoHeight (prevTex has the same size). If the external
  // texture reports different dimensions (e.g. non-square pixels), map the output texel to the
  // source texel instead of assuming a 1:1 grid; when the sizes match this is exactly pos.xy.
  let op = vec2<i32>(pos.xy);
  let sdimc = src_raw_dims();
  let odim = textureDimensions(prevTex);
  let ip = vec2<i32>(floor(pos.xy * vec2<f32>(sdimc) / vec2<f32>(odim)));
  let mx = vec2<i32>(sdimc) - vec2<i32>(1);
  let cleanup = clamp(P.adapt.y, 0.0, 1.0);

  let c0 = ext_load(ip, mx);
  let cn = ext_load(ip + vec2<i32>(0, -1), mx);
  let cs = ext_load(ip + vec2<i32>(0, 1), mx);
  let cw = ext_load(ip + vec2<i32>(-1, 0), mx);
  let ce = ext_load(ip + vec2<i32>(1, 0), mx);
  let cnw = ext_load(ip + vec2<i32>(-1, -1), mx);
  let cne = ext_load(ip + vec2<i32>(1, -1), mx);
  let csw = ext_load(ip + vec2<i32>(-1, 1), mx);
  let cse = ext_load(ip + vec2<i32>(1, 1), mx);

  // Edge-preserving 3x3 bilateral: range threshold scales with the clean-up strength.
  let l0 = luma709(c0);
  let thr = max(8.0 / 255.0 * cleanup, 1e-5);
  let wn = bil_w(cn, l0, 1.0, thr);
  let ws = bil_w(cs, l0, 1.0, thr);
  let ww = bil_w(cw, l0, 1.0, thr);
  let we = bil_w(ce, l0, 1.0, thr);
  let wnw = bil_w(cnw, l0, 0.6, thr);
  let wne = bil_w(cne, l0, 0.6, thr);
  let wsw = bil_w(csw, l0, 0.6, thr);
  let wse = bil_w(cse, l0, 0.6, thr);
  let wsum = 1.0 + wn + ws + ww + we + wnw + wne + wsw + wse;
  var col = (c0 + cn * wn + cs * ws + cw * ww + ce * we + cnw * wnw + cne * wne + csw * wsw + cse * wse) / wsum;

  // Deblock on the 8-pixel source grid, vertical and horizontal edges.
  let ds = min(1.0, cleanup * 1.5);
  let cw2 = ext_load(ip + vec2<i32>(-2, 0), mx);
  let ce2 = ext_load(ip + vec2<i32>(2, 0), mx);
  let cn2 = ext_load(ip + vec2<i32>(0, -2), mx);
  let cs2 = ext_load(ip + vec2<i32>(0, 2), mx);
  col = col + deblock_axis(ip.x & 7, cw2, cw, ce, ce2, c0, ds);
  col = col + deblock_axis(ip.y & 7, cn2, cn, cs, cs2, c0, ds);
  col = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));

  // Temporal denoise: blend toward the previous cleaned frame where luma barely changed.
  if (P.adapt.z < 0.5) {
    let prev = textureLoad(prevTex, op, 0).rgb;
    let dl = abs(luma709(col) - luma709(prev));
    let w = cleanup * 0.6 * (1.0 - smoothstep(2.0 / 255.0, 8.0 / 255.0, dl));
    col = mix(col, prev, w);
  }
  return vec4<f32>(col, 1.0);
}

// ---------------------------------------------------------------------------
// FSR1 EASU (Edge Adaptive Spatial Upsampling) port.
// ---------------------------------------------------------------------------

// True when pass 0 produced cleanTex this frame (the uniform is zeroed when clean-up is off).
fn use_clean() -> bool {
  return P.adapt.y > 0.001;
}

fn src_dims() -> vec2<f32> {
  if (use_clean()) {
    return vec2<f32>(textureDimensions(cleanTex));
  }
  return vec2<f32>(src_raw_dims());
}

fn src_load(fp: vec2<i32>, o: vec2<i32>, mx: vec2<i32>) -> vec3<f32> {
  if (use_clean()) {
    return textureLoad(cleanTex, clamp(fp + o, vec2<i32>(0), mx), 0).rgb;
  }
  return ext_load(fp + o, mx);
}

fn easu_luma(c: vec3<f32>) -> f32 {
  return c.b * 0.5 + (c.r * 0.5 + c.g);
}

// Accumulates direction (xy) and length (z) for one bilinear quadrant.
// la..le: lumas of the 5-tap cross (la above, lb left, lc center, ld right, le below).
fn easu_set(pp: vec2<f32>, w: f32, la: f32, lb: f32, lc: f32, ld: f32, le: f32) -> vec3<f32> {
  let dc = ld - lc;
  let cb = lc - lb;
  var lenX = max(abs(dc), abs(cb));
  lenX = 1.0 / max(lenX, 1e-7);
  let dirX = ld - lb;
  var lx = clamp(abs(dirX) * lenX, 0.0, 1.0);
  lx = lx * lx;

  let ec = le - lc;
  let ca = lc - la;
  var lenY = max(abs(ec), abs(ca));
  lenY = 1.0 / max(lenY, 1e-7);
  let dirY = le - la;
  var ly = clamp(abs(dirY) * lenY, 0.0, 1.0);
  ly = ly * ly;

  return vec3<f32>(dirX * w, dirY * w, (lx + ly) * w);
}

// One tap of the anisotropic Lanczos-2 approximation. Returns (color * weight, weight).
fn easu_tap(off: vec2<f32>, dir: vec2<f32>, len2: vec2<f32>, lob: f32, clp: f32, c: vec3<f32>) -> vec4<f32> {
  var vx = off.x * dir.x + off.y * dir.y;
  var vy = off.x * (-dir.y) + off.y * dir.x;
  vx = vx * len2.x;
  vy = vy * len2.y;
  var d2 = vx * vx + vy * vy;
  d2 = min(d2, clp);
  var wB = 2.0 / 5.0 * d2 - 1.0;
  var wA = lob * d2 - 1.0;
  wB = wB * wB;
  wA = wA * wA;
  wB = 25.0 / 16.0 * wB - (25.0 / 16.0 - 1.0);
  let w = wB * wA;
  return vec4<f32>(c * w, w);
}

fn lanczos3_w(t: f32) -> f32 {
  let a = abs(t);
  if (a < 1e-5) {
    return 1.0;
  }
  if (a >= 3.0) {
    return 0.0;
  }
  let pa = 3.1415926500260 * a;
  return 3.0 * sin(pa) * sin(pa / 3.0) / (pa * pa);
}

@fragment
fn fs_easu(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let sdim = src_dims();
  let rectSize = P.srcRect.zw - P.srcRect.xy;
  let dstSize = P.dstRect.zw;
  // pos.xy is the pixel center in the intermediate texture (which is dstSize pixels).
  let uv = P.srcRect.xy + (pos.xy / dstSize) * rectSize;
  let upscale = (dstSize.x > rectSize.x * sdim.x * 1.001) || (dstSize.y > rectSize.y * sdim.y * 1.001);

  if (!(P.flags.x > 0.5 && upscale)) {
    if (use_clean()) {
      return vec4<f32>(textureSampleBaseClampToEdge(cleanTex, samp, uv).rgb, 1.0);
    }
    return vec4<f32>(ext_sample(uv), 1.0);
  }

  // Source position in texel-center space.
  let sp = uv * sdim - vec2<f32>(0.5);
  let base = floor(sp);
  let pp = sp - base;
  let fp = vec2<i32>(base);
  let mx = vec2<i32>(sdim) - vec2<i32>(1);

  // Lanczos3 option (misc.y): 6x6 taps, clamped to the four nearest texels (same deringing as EASU).
  if (P.misc.y > 0.5) {
    var lacc = vec3<f32>(0.0);
    var lws = 0.0;
    var lmn = vec3<f32>(1e9);
    var lmx = vec3<f32>(-1e9);
    for (var jj = -2; jj <= 3; jj = jj + 1) {
      let wy = lanczos3_w(f32(jj) - pp.y);
      for (var ii = -2; ii <= 3; ii = ii + 1) {
        let wt = lanczos3_w(f32(ii) - pp.x) * wy;
        let c = src_load(fp, vec2<i32>(ii, jj), mx);
        lacc += c * wt;
        lws += wt;
        if (ii >= 0 && ii <= 1 && jj >= 0 && jj <= 1) {
          lmn = min(lmn, c);
          lmx = max(lmx, c);
        }
      }
    }
    return vec4<f32>(clamp(lacc / lws, lmn, lmx), 1.0);
  }

  //    b c
  //  e f g h
  //  i j k l
  //    n o
  let b = src_load(fp, vec2<i32>(0, -1), mx);
  let c = src_load(fp, vec2<i32>(1, -1), mx);
  let e = src_load(fp, vec2<i32>(-1, 0), mx);
  let f = src_load(fp, vec2<i32>(0, 0), mx);
  let g = src_load(fp, vec2<i32>(1, 0), mx);
  let h = src_load(fp, vec2<i32>(2, 0), mx);
  let i = src_load(fp, vec2<i32>(-1, 1), mx);
  let j = src_load(fp, vec2<i32>(0, 1), mx);
  let k = src_load(fp, vec2<i32>(1, 1), mx);
  let l = src_load(fp, vec2<i32>(2, 1), mx);
  let n = src_load(fp, vec2<i32>(0, 2), mx);
  let o = src_load(fp, vec2<i32>(1, 2), mx);

  let bL = easu_luma(b);
  let cL = easu_luma(c);
  let eL = easu_luma(e);
  let fL = easu_luma(f);
  let gL = easu_luma(g);
  let hL = easu_luma(h);
  let iL = easu_luma(i);
  let jL = easu_luma(j);
  let kL = easu_luma(k);
  let lL = easu_luma(l);
  let nL = easu_luma(n);
  let oL = easu_luma(o);

  // Direction and length analysis, bilinearly weighted over the four center texels.
  var acc = vec3<f32>(0.0);
  acc += easu_set(pp, (1.0 - pp.x) * (1.0 - pp.y), bL, eL, fL, gL, jL);
  acc += easu_set(pp, pp.x * (1.0 - pp.y), cL, fL, gL, hL, kL);
  acc += easu_set(pp, (1.0 - pp.x) * pp.y, fL, iL, jL, kL, nL);
  acc += easu_set(pp, pp.x * pp.y, gL, jL, kL, lL, oL);

  var dir = acc.xy;
  var len = acc.z;
  var dirR = dot(dir, dir);
  let zro = dirR < (1.0 / 32768.0);
  dirR = inverseSqrt(max(dirR, 1e-12));
  dirR = select(dirR, 1.0, zro);
  dir.x = select(dir.x, 1.0, zro);
  dir = dir * dirR;
  len = len * 0.5;
  len = len * len;
  let stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
  let len2 = vec2<f32>(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
  let lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
  let clp = 1.0 / lob;

  var aC = vec3<f32>(0.0);
  var aW = 0.0;
  var t: vec4<f32>;
  t = easu_tap(vec2<f32>(0.0, -1.0) - pp, dir, len2, lob, clp, b); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(1.0, -1.0) - pp, dir, len2, lob, clp, c); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(-1.0, 1.0) - pp, dir, len2, lob, clp, i); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(0.0, 1.0) - pp, dir, len2, lob, clp, j); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(0.0, 0.0) - pp, dir, len2, lob, clp, f); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(-1.0, 0.0) - pp, dir, len2, lob, clp, e); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(1.0, 1.0) - pp, dir, len2, lob, clp, k); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(2.0, 1.0) - pp, dir, len2, lob, clp, l); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(2.0, 0.0) - pp, dir, len2, lob, clp, h); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(1.0, 0.0) - pp, dir, len2, lob, clp, g); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(1.0, 2.0) - pp, dir, len2, lob, clp, o); aC += t.xyz; aW += t.w;
  t = easu_tap(vec2<f32>(0.0, 2.0) - pp, dir, len2, lob, clp, n); aC += t.xyz; aW += t.w;

  var pix = aC / select(aW, 1.0, abs(aW) < 1e-6);
  // Deringing: clamp to the range of the four nearest texels.
  let min4 = min(min(f, g), min(j, k));
  let max4 = max(max(f, g), max(j, k));
  pix = clamp(pix, min4, max4);
  return vec4<f32>(pix, 1.0);
}

// ---------------------------------------------------------------------------
// Final pass helpers.
// ---------------------------------------------------------------------------

fn mid_load(ip: vec2<i32>, o: vec2<i32>, mx: vec2<i32>) -> vec3<f32> {
  return textureLoad(midTex, clamp(ip + o, vec2<i32>(0), mx), 0).rgb;
}

// Content is decoded with a pure 2.2 power, not the piecewise sRGB curve: Windows' piecewise SDR curve is flatter in the
// shadows (washed-out blacks), while a 2.2 display (what SDR content is mastered and viewed on) is not.
// shadowGamma then scales the exponent (display gamma = 2.2 * shadowGamma).
fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
  return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

// Extended sRGB OETF: the power segment continues past 1.0 so HDR values survive encoding.
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
  let v = max(c, vec3<f32>(0.0));
  let lo = v * 12.92;
  let hi = 1.0550000000207 * pow(v, vec3<f32>(1.0 / 2.4000000000434)) - vec3<f32>(0.055);
  return select(hi, lo, v <= vec3<f32>(0.0031308000401));
}

// FSR1 RCAS (Robust Contrast Adaptive Sharpening) with limiter and noise detection.
//    b
//  d e f
//    h
fn rcas(b: vec3<f32>, d: vec3<f32>, e: vec3<f32>, f: vec3<f32>, h: vec3<f32>, amount: f32) -> vec3<f32> {
  let bL = easu_luma(b);
  let dL = easu_luma(d);
  let eL = easu_luma(e);
  let fL = easu_luma(f);
  let hL = easu_luma(h);

  // Noise detection.
  let mxL = max(max(max(bL, dL), eL), max(fL, hL));
  let mnL = min(min(min(bL, dL), eL), min(fL, hL));
  var nz = 0.25 * bL + 0.25 * dL + 0.25 * fL + 0.25 * hL - eL;
  nz = clamp(abs(nz) / max(mxL - mnL, 1e-5), 0.0, 1.0);
  nz = -0.5 * nz + 1.0;

  // Min and max of the ring.
  let mn4 = min(min(b, d), min(f, h));
  let mx4 = max(max(b, d), max(f, h));

  // Limiters (FSR 1.0.2 form: the center tap is included so it can never overshoot).
  let hitMin = min(mn4, e) / (4.0 * max(mx4, vec3<f32>(1e-5)));
  let hitMax = (vec3<f32>(1.0) - max(mx4, e)) / min(4.0 * mn4 - vec3<f32>(4.0), vec3<f32>(-1e-5));
  let lobeV = max(-hitMin, hitMax);
  var lobe = max(-0.1875, min(max(max(lobeV.r, lobeV.g), lobeV.b), 0.0)) * amount;
  lobe = lobe * nz;

  let rcpL = 1.0 / (4.0 * lobe + 1.0);
  return (lobe * (b + d + f + h) + e) * rcpL;
}

// Cheap hash noise for dithering.
fn hash12(p: vec2<f32>) -> f32 {
  var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
  p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
  return fract((p3.x + p3.y) * p3.z);
}

fn cbrt3(x: vec3<f32>) -> vec3<f32> {
  return pow(max(x, vec3<f32>(0.0)), vec3<f32>(1.0 / 3.0));
}

fn linear_to_oklab(c: vec3<f32>) -> vec3<f32> {
  let r = c.r;
  let g = c.g;
  let b = c.b;
  let lms = vec3<f32>(
    0.4122214708442 * r + 0.5363325363 * g + 0.0514459929 * b,
    0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
    0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
  );
  let q = cbrt3(lms);
  return vec3<f32>(
    0.2104542553995 * q.x + 0.7936177850 * q.y - 0.0040720468 * q.z,
    1.9779984951912 * q.x - 2.4285922050 * q.y + 0.4505937099 * q.z,
    0.0259040371 * q.x + 0.7827717662 * q.y - 0.8086757660 * q.z
  );
}

fn oklab_to_linear(lab: vec3<f32>) -> vec3<f32> {
  let l_ = lab.x + 0.3963377774642 * lab.y + 0.2158037573 * lab.z;
  let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
  let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
  let l = l_ * l_ * l_;
  let m = m_ * m_ * m_;
  let s = s_ * s_ * s_;
  return vec3<f32>(
    4.0767416621156 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046652 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
  );
}

// Chroma-preserving grade + inverse tone map in Oklab. Chromium maps canvas 1.0 to the OS
// SDR white level, so paper white stays at 1.0 and the headroom is peak / paperWhite.
// Luminance is reshaped (shadow gamma, then a C1 Hermite highlight expansion above the knee),
// and the resulting ratio scales Oklab L and chroma so hue and saturation survive.
// spec (0..1) marks a local bright peak (pixel brighter than its neighbours); it only matters when adaptive HDR is on.
fn grade_and_tonemap(lin: vec3<f32>, hdrActive: bool, spec: f32) -> vec3<f32> {
  let sat = P.tone.w;
  let strength = P.tone.z;
  let y = dot(lin, vec3<f32>(0.2126, 0.7152, 0.0722));
  let ys = pow(max(y, 0.0), P.grade.y);
  // Scene adaptation weight: 0 when adaptive HDR is off or the stats are not valid yet (exact legacy curve).
  let ad = P.adapt.x * stats[1].x;
  var knee = 0.55;
  if (hdrActive && ad > 0.0) {
    knee = mix(0.55, clamp(stats[0].y + 0.15, 0.45, 0.7), ad);
  }
  var yo = ys;
  if (hdrActive) {
    let maxHeadroom = max(P.tone.y / max(P.tone.x, 80.0), 1.0);
    var p1 = mix(1.0, maxHeadroom, strength);
    if (ad > 0.0) {
      // Bright / high-APL scenes expand less; dark scenes with small bright highlights expand more.
      let avg = stats[0].x;
      let p95 = stats[0].z;
      let p995 = stats[0].w;
      let bright = smoothstep(0.35, 0.75, avg);
      let peaky = smoothstep(0.7, 0.95, p995) * (1.0 - smoothstep(0.5, 0.85, p95));
      let gain = clamp(1.0 - 0.45 * bright + 0.4 * peaky * (1.0 - bright), 0.4, 1.4);
      let p1s = mix(1.0, maxHeadroom, clamp(strength * gain, 0.0, 1.0));
      p1 = mix(p1, p1s, ad);
      // Local specular boost: up to +15% headroom on pixels that stand out from their neighbours.
      p1 = min(p1 * (1.0 + 0.15 * spec * ad), maxHeadroom);
    }
    let tt = clamp((ys - knee) / (1.0 - knee), 0.0, 1.0);
    let t2 = tt * tt;
    let t3 = t2 * tt;
    let m0 = 1.0 - knee;
    let m1 = p1 - knee;
    let hermite = (2.0 * t3 - 3.0 * t2 + 1.0) * knee
      + (t3 - 2.0 * t2 + tt) * m0
      + (-2.0 * t3 + 3.0 * t2) * p1
      + (t3 - t2) * m1;
    yo = select(ys, hermite, ys > knee);
  }
  let ratio = yo / max(y, 1e-5);
  let k = pow(max(ratio, 1e-5), 1.0 / 3.0);
  var chroma = sat;
  if (hdrActive) {
    chroma = chroma + 0.18 * smoothstep(0.4, 1.0, y) * strength;
  }
  var lab = linear_to_oklab(lin);
  lab = vec3<f32>(lab.x * k, lab.y * k * chroma, lab.z * k * chroma);
  return max(oklab_to_linear(lab), vec3<f32>(0.0));
}

@fragment
fn fs_final(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let local = pos.xy - P.dstRect.xy;
  if (local.x < 0.0 || local.y < 0.0 || local.x >= P.dstRect.z || local.y >= P.dstRect.w) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  let ip = vec2<i32>(floor(local));
  let mx = vec2<i32>(textureDimensions(midTex)) - vec2<i32>(1);
  let e0 = mid_load(ip, vec2<i32>(0, 0), mx);
  let b = mid_load(ip, vec2<i32>(0, -1), mx);
  let d = mid_load(ip, vec2<i32>(-1, 0), mx);
  let f = mid_load(ip, vec2<i32>(1, 0), mx);
  let h = mid_load(ip, vec2<i32>(0, 1), mx);

  // Bilateral de-band: neighbours are weighted by luma similarity to the center and drop to zero
  // at ~2.5/255 (8-bit codes), so 1-2 code band steps are smoothed while real edges stay intact.
  // easu_luma spans 0..2, hence the 0.5 to normalize the difference to 0..1.
  let eL = easu_luma(e0);
  // The highlight expansion is steepest near white, so codec block steps there are amplified many times over: widen
  // the threshold (up to ~4x) on bright pixels while HDR is active. Real edges are far above even the widened threshold.
  var thrCodes = 2.5;
  if (P.flags.y > 0.5 && P.flags.z > 0.5) {
    thrCodes = thrCodes * (1.0 + 5.0 * smoothstep(1.3, 1.8, eL) * clamp(P.tone.z + 0.25, 0.0, 1.0));
  }
  let invThr = 0.5 * 255.0 / thrCodes;
  let wb = clamp(1.0 - abs(easu_luma(b) - eL) * invThr, 0.0, 1.0);
  let wd = clamp(1.0 - abs(easu_luma(d) - eL) * invThr, 0.0, 1.0);
  let wf = clamp(1.0 - abs(easu_luma(f) - eL) * invThr, 0.0, 1.0);
  let wh = clamp(1.0 - abs(easu_luma(h) - eL) * invThr, 0.0, 1.0);
  var e = (e0 + b * wb + d * wd + f * wf + h * wh) / (1.0 + wb + wd + wf + wh);
  // Codec mosquito noise on flat bright areas forms blobs several pixels wide, which the 5-tap kernel cannot average
  // out. On bright pixels, also gather a wider ring (radius 2, 4 and 6) with the same luma-similarity weights.
  let hiW = clamp((thrCodes - 2.5) / 12.5, 0.0, 1.0);
  if (thrCodes > 2.6) {
    var wide = vec3<f32>(0.0);
    var wws = 0.0;
    var offs = array<vec2<i32>, 20>(
      vec2<i32>(2, 0), vec2<i32>(-2, 0), vec2<i32>(0, 2), vec2<i32>(0, -2),
      vec2<i32>(2, 2), vec2<i32>(-2, 2), vec2<i32>(2, -2), vec2<i32>(-2, -2),
      vec2<i32>(4, 0), vec2<i32>(-4, 0), vec2<i32>(0, 4), vec2<i32>(0, -4),
      vec2<i32>(4, 4), vec2<i32>(-4, 4), vec2<i32>(4, -4), vec2<i32>(-4, -4),
      vec2<i32>(6, 0), vec2<i32>(-6, 0), vec2<i32>(0, 6), vec2<i32>(0, -6)
    );
    for (var oi = 0; oi < 20; oi = oi + 1) {
      let c = mid_load(ip, offs[oi], mx);
      let w = clamp(1.0 - abs(easu_luma(c) - eL) * invThr, 0.0, 1.0);
      wide += c * w;
      wws += w;
    }
    let ew = (e * 3.0 + wide) / (3.0 + wws);
    e = mix(e, ew, min(1.0, hiW * 1.5));
  }
  var col = e;

  let sharp = P.flags.w;
  if (P.flags.x > 0.5 && sharp > 0.001) {
    let amount = exp2(-(1.0 - sharp) * 2.0) * min(1.0, sharp * 20.0);
    // RCAS works on the raw neighbours and would re-sharpen the noise just smoothed away: back it off on flat bright areas.
    let rg = max(max(easu_luma(b), easu_luma(d)), max(max(easu_luma(f), easu_luma(h)), eL))
      - min(min(easu_luma(b), easu_luma(d)), min(min(easu_luma(f), easu_luma(h)), eL));
    let flat = 1.0 - smoothstep(0.03, 0.12, rg);
    col = rcas(b, d, e, f, h, amount * (1.0 - 0.9 * hiW * flat));
  }

  // Triangular-PDF dither, +-1 LSB of 8-bit, in gamma space.
  let n1 = hash12(pos.xy);
  let n2 = hash12(pos.xy + vec2<f32>(17.0, 59.0));
  col = clamp(col + vec3<f32>((n1 + n2 - 1.0) / 255.0), vec3<f32>(0.0), vec3<f32>(1.0));

  // Black floor: remove the video pedestal.
  let bf = P.grade.x;
  col = max((col - vec3<f32>(bf)) / (1.0 - bf), vec3<f32>(0.0));

  let lin = srgb_to_linear(col);
  let hdrActive = P.flags.y > 0.5 && P.flags.z > 0.5;
  // Local peak measure from the already-loaded neighbours (eL: pixel luma, nl: mean of b/d/f/h; both 0..2 scale).
  var spec = 0.0;
  if (hdrActive && P.adapt.x > 0.0) {
    let nl = 0.25 * (easu_luma(b) + easu_luma(d) + easu_luma(f) + easu_luma(h));
    spec = clamp((eL - nl - 0.08) * 3.0, 0.0, 1.0) * smoothstep(1.1, 1.7, eL);
  }
  var outc = grade_and_tonemap(lin, hdrActive, spec);
  if (!hdrActive) {
    outc = min(outc, vec3<f32>(1.0));
  }
  if (P.misc.x > 0.5) {
    return vec4<f32>(linear_to_srgb(outc), 1.0);
  }
  // misc.z: linear output scale for hosts whose float surface is absolute (scRGB: 1.0 = 80 nits, so paper
  // white = paperWhite / 80). 0 (web: the browser maps 1.0 to the SDR white level) means no scaling.
  let outScale = select(1.0, P.misc.z, P.misc.z > 0.0);
  return vec4<f32>(outc * outScale, 1.0);
}

// ---------------------------------------------------------------------------
// Scene analysis (compute): luma histogram of a 64x36 grid of the intermediate, then smoothed stats.
// ---------------------------------------------------------------------------

var<workgroup> lhist: array<atomic<u32>, 64>;

@compute @workgroup_size(64)
fn cs_hist(@builtin(local_invocation_id) lid: vec3<u32>) {
  atomicStore(&lhist[lid.x], 0u);
  workgroupBarrier();
  let idim = textureDimensions(midTex);
  let dims = vec2<f32>(idim);
  let mx = vec2<i32>(idim) - vec2<i32>(1);
  for (var gy = 0u; gy < 36u; gy = gy + 1u) {
    let uv = (vec2<f32>(f32(lid.x), f32(gy)) + vec2<f32>(0.5)) / vec2<f32>(64.0, 36.0);
    let ip = clamp(vec2<i32>(uv * dims), vec2<i32>(0), mx);
    let c = textureLoad(midTex, ip, 0).rgb;
    let yl = clamp(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    let bin = min(u32(yl * 64.0), 63u);
    atomicAdd(&lhist[bin], 1u);
  }
  workgroupBarrier();
  atomicAdd(&hist[lid.x], atomicLoad(&lhist[lid.x]));
}

@compute @workgroup_size(1)
fn cs_stats() {
  var counts: array<f32, 64>;
  var total = 0.0;
  for (var i = 0u; i < 64u; i = i + 1u) {
    let n = f32(atomicLoad(&hist[i]));
    counts[i] = n;
    total = total + n;
    atomicStore(&hist[i], 0u);
  }
  if (total < 1.0) {
    return;
  }
  let t50 = 0.5 * total;
  let t95 = 0.95 * total;
  let t995 = 0.995 * total;
  var avg = 0.0;
  var p50 = -1.0;
  var p95 = -1.0;
  var p995 = -1.0;
  var cum = 0.0;
  for (var i = 0u; i < 64u; i = i + 1u) {
    let n = counts[i];
    let nxt = cum + n;
    avg = avg + n * ((f32(i) + 0.5) / 64.0);
    if (n > 0.0) {
      if (p50 < 0.0 && nxt >= t50) {
        p50 = (f32(i) + (t50 - cum) / n) / 64.0;
      }
      if (p95 < 0.0 && nxt >= t95) {
        p95 = (f32(i) + (t95 - cum) / n) / 64.0;
      }
      if (p995 < 0.0 && nxt >= t995) {
        p995 = (f32(i) + (t995 - cum) / n) / 64.0;
      }
    }
    cum = nxt;
  }
  avg = avg / total;
  let cur = vec4<f32>(avg, max(p50, 0.0), max(p95, 0.0), max(p995, 0.0));
  let prev = statsRW[0];
  let valid = statsRW[1].x;
  var outv = mix(prev, cur, 0.08);
  // Snap on the first run, after a reset, and on scene cuts.
  if (valid < 0.5 || P.adapt.w > 0.5 || abs(avg - prev.x) > 0.25) {
    outv = cur;
  }
  statsRW[0] = outv;
  statsRW[1] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
}
