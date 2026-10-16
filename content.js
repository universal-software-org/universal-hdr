(() => {
  'use strict';

  if (window.__uhdrLoaded) return;
  window.__uhdrLoaded = true;

  // ---------------------------------------------------------------------------
  // WGSL (identical to shaders.wgsl)
  // ---------------------------------------------------------------------------
  const WGSL = `// Universal HDR + VSR shaders.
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
  //    0 when it is 'srgb-linear' (output is linear scRGB). y: 1 = Lanczos3 upscaler instead of EASU. zw unused.
  misc: vec4<f32>,
  // x: black floor (0..0.06, gamma-space pedestal removal), y: shadow gamma (1 = off). zw unused.
  grade: vec4<f32>,
  // x: adaptive HDR strength (0..1), y: source clean-up strength (0..1, 0 = pass 0 not run),
  // z: 1 = reset temporal state (ignore prevTex), w: 1 = snap scene stats to the current frame.
  adapt: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var srcTex: texture_external;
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
  let sdimc = textureDimensions(srcTex);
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

fn ext_load(p: vec2<i32>, mx: vec2<i32>) -> vec3<f32> {
  return textureLoad(srcTex, clamp(p, vec2<i32>(0), mx)).rgb;
}

// True when pass 0 produced cleanTex this frame (the uniform is zeroed when clean-up is off).
fn use_clean() -> bool {
  return P.adapt.y > 0.001;
}

fn src_dims() -> vec2<f32> {
  if (use_clean()) {
    return vec2<f32>(textureDimensions(cleanTex));
  }
  return vec2<f32>(textureDimensions(srcTex));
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
  let pa = 3.14159265 * a;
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
    return vec4<f32>(textureSampleBaseClampToEdge(srcTex, samp, uv).rgb, 1.0);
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

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(hi, lo, c <= vec3<f32>(0.04045));
}

// Extended sRGB OETF: the power segment continues past 1.0 so HDR values survive encoding.
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
  let v = max(c, vec3<f32>(0.0));
  let lo = v * 12.92;
  let hi = 1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
  return select(hi, lo, v <= vec3<f32>(0.0031308));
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
    0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
    0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
    0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
  );
  let q = cbrt3(lms);
  return vec3<f32>(
    0.2104542553 * q.x + 0.7936177850 * q.y - 0.0040720468 * q.z,
    1.9779984951 * q.x - 2.4285922050 * q.y + 0.4505937099 * q.z,
    0.0259040371 * q.x + 0.7827717662 * q.y - 0.8086757660 * q.z
  );
}

fn oklab_to_linear(lab: vec3<f32>) -> vec3<f32> {
  let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
  let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
  let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
  let l = l_ * l_ * l_;
  let m = m_ * m_ * m_;
  let s = s_ * s_ * s_;
  return vec3<f32>(
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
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
  let invThr = 0.5 * 255.0 / 2.5;
  let wb = clamp(1.0 - abs(easu_luma(b) - eL) * invThr, 0.0, 1.0);
  let wd = clamp(1.0 - abs(easu_luma(d) - eL) * invThr, 0.0, 1.0);
  let wf = clamp(1.0 - abs(easu_luma(f) - eL) * invThr, 0.0, 1.0);
  let wh = clamp(1.0 - abs(easu_luma(h) - eL) * invThr, 0.0, 1.0);
  let e = (e0 + b * wb + d * wd + f * wf + h * wh) / (1.0 + wb + wd + wf + wh);
  var col = e;

  let sharp = P.flags.w;
  if (P.flags.x > 0.5 && sharp > 0.001) {
    let amount = exp2(-(1.0 - sharp) * 2.0) * min(1.0, sharp * 20.0);
    col = rcas(b, d, e, f, h, amount);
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
    spec = clamp((eL - nl) * 3.0, 0.0, 1.0) * smoothstep(1.1, 1.7, eL);
  }
  var outc = grade_and_tonemap(lin, hdrActive, spec);
  if (!hdrActive) {
    outc = min(outc, vec3<f32>(1.0));
  }
  if (P.misc.x > 0.5) {
    return vec4<f32>(linear_to_srgb(outc), 1.0);
  }
  return vec4<f32>(outc, 1.0);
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
`;

  // ---------------------------------------------------------------------------
  // Settings (chrome.storage.local: sync's 120 writes/minute quota cannot keep up
  // with live slider dragging, so the popup writes to local storage instead)
  // ---------------------------------------------------------------------------
  const SETTINGS_KEY = 'uhdr';
  const DEFAULTS = Object.freeze({
    enabled: true,
    hdr: true,
    vsr: true,
    paperWhite: 203,
    peakNits: 1000,
    hdrStrength: 0.75,
    saturation: 1.12,
    blackFloor: 0.006,
    shadowGamma: 1.08,
    sharpness: 0.6,
    adaptive: 0.6, // content-adaptive tone curve (0 = fixed curve)
    cleanup: 0.4, // source deblock/denoise (0 = off, pass 0 skipped)
    // Output transfer for the canvas: 'auto' follows the configured colorSpace
    // (linear for 'srgb-linear', sRGB curve for the 'srgb' fallback); 'srgb'/'linear' force it.
    encoding: 'auto',
    upscaler: 'easu', // 'easu' (fast) or 'lanczos' (sharper on fine texture, more GPU)
    disabledSites: [],
    // Per-monitor overrides: { [displayId]: { name, enabled, values: {...} } }
    profiles: {},
  });

  const PROFILE_KEYS = [
    'paperWhite', 'peakNits', 'hdrStrength', 'saturation', 'blackFloor',
    'shadowGamma', 'sharpness', 'adaptive', 'cleanup', 'hdr', 'vsr', 'encoding', 'upscaler',
  ];

  const MIN_W = 256;
  const MIN_H = 144;
  const MAX_DIM = 7680;
  const SCAN_INTERVAL_MS = 2000;
  const UNIFORM_FLOATS = 28;
  const PLACE_CHECK_MS = 500;
  const CONTROLS_STRIP_PX = 48;
  const MAX_GPU_ERROR_LOGS = 10;

  let settings = { ...DEFAULTS, disabledSites: [], profiles: {} }; // effective (global + monitor profile)
  let rawStore = { ...DEFAULTS, disabledSites: [], profiles: {} };  // as stored
  let displayId = null;
  let displayName = '';
  let profileActive = false;

  function mergeSettings(raw) {
    const s = { ...DEFAULTS, ...(raw && typeof raw === 'object' ? raw : {}) };
    if (!Array.isArray(s.disabledSites)) s.disabledSites = [];
    if (!s.profiles || typeof s.profiles !== 'object' || Array.isArray(s.profiles)) s.profiles = {};
    return s;
  }

  function resolveSettings(raw, id) {
    const out = { ...raw };
    profileActive = false;
    const p = id !== null && id !== undefined ? raw.profiles[String(id)] : null;
    if (p && typeof p === 'object' && p.enabled && p.values && typeof p.values === 'object') {
      for (const k of PROFILE_KEYS) {
        if (p.values[k] !== undefined) out[k] = p.values[k];
      }
      profileActive = true;
    }
    return out;
  }

  function setDisplay(d) {
    if (d && d.id !== undefined && d.id !== null) {
      displayId = String(d.id);
      displayName = typeof d.name === 'string' ? d.name : '';
    } else {
      displayId = null;
      displayName = '';
    }
    settings = resolveSettings(rawStore, displayId);
  }

  function topHostname() {
    try {
      const ao = location.ancestorOrigins;
      if (ao && ao.length) return new URL(ao[ao.length - 1]).hostname;
    } catch (_) { /* ignore */ }
    return location.hostname;
  }

  function siteDisabled() {
    const list = settings.disabledSites;
    if (!list.length) return false;
    return list.includes(location.hostname) || list.includes(topHostname());
  }

  function isActive() {
    return !!settings.enabled && !siteDisabled();
  }

  // ---------------------------------------------------------------------------
  // Shared state
  // ---------------------------------------------------------------------------
  const overlays = new Set();
  const overlayByVideo = new WeakMap();
  const failedVideos = new WeakMap(); // video -> reason (permanent until 'emptied')
  const watching = new WeakSet();
  const failureLog = [];
  const hdrQuery = typeof matchMedia === 'function' ? matchMedia('(dynamic-range: high)') : null;

  function logFailure(video, reason) {
    const src = (video && (video.currentSrc || video.src)) || '(no src)';
    const key = src + '|' + reason;
    if (failureLog.some((f) => f.key === key)) return;
    failureLog.push({ key, src: src.slice(0, 160), reason });
    if (failureLog.length > 20) failureLog.shift();
  }

  // ---------------------------------------------------------------------------
  // GPU singleton (one per frame)
  // ---------------------------------------------------------------------------
  let gpuPromise = null;
  let gpuState = null; // resolved singleton
  let gpuError = null;
  let adapterInfoCache = null;

  async function createGPU() {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter available');
    let info = null;
    try {
      info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
    } catch (_) { /* ignore */ }
    adapterInfoCache = info
      ? {
          vendor: info.vendor || '',
          architecture: info.architecture || '',
          device: info.device || '',
          description: info.description || '',
        }
      : { vendor: '', architecture: '', device: '', description: '' };

    const device = await adapter.requestDevice();
    let errorLogs = 0;
    device.addEventListener('uncapturederror', (ev) => {
      if (errorLogs >= MAX_GPU_ERROR_LOGS) return;
      errorLogs += 1;
      console.warn('[Universal HDR] WebGPU error:', ev.error && ev.error.message);
    });

    const module = device.createShaderModule({ label: 'uhdr', code: WGSL });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((m) => m.type === 'error');
    if (errors.length) {
      throw new Error('WGSL compile error: ' + errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; '));
    }

    const FRAGMENT = GPUShaderStage.FRAGMENT;
    const layoutEasu = device.createBindGroupLayout({
      label: 'uhdr-easu-layout',
      entries: [
        { binding: 0, visibility: FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: FRAGMENT, externalTexture: {} },
        { binding: 5, visibility: FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      ],
    });
    const layoutClean = device.createBindGroupLayout({
      label: 'uhdr-clean-layout',
      entries: [
        { binding: 0, visibility: FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 2, visibility: FRAGMENT, externalTexture: {} },
        { binding: 6, visibility: FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      ],
    });
    const COMPUTE = GPUShaderStage.COMPUTE;
    const layoutCompute = device.createBindGroupLayout({
      label: 'uhdr-compute-layout',
      entries: [
        { binding: 0, visibility: COMPUTE, buffer: { type: 'uniform' } },
        { binding: 3, visibility: COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 7, visibility: COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const layoutFinal = device.createBindGroupLayout({
      label: 'uhdr-final-layout',
      entries: [
        { binding: 0, visibility: FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 3, visibility: FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 4, visibility: FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });

    const sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    const [easuPipeline, finalPipeline, cleanPipeline, histPipeline, statsPipeline] = await Promise.all([
      device.createRenderPipelineAsync({
        label: 'uhdr-easu',
        layout: device.createPipelineLayout({ bindGroupLayouts: [layoutEasu] }),
        vertex: { module, entryPoint: 'vs_main' },
        fragment: { module, entryPoint: 'fs_easu', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list' },
      }),
      device.createRenderPipelineAsync({
        label: 'uhdr-final',
        layout: device.createPipelineLayout({ bindGroupLayouts: [layoutFinal] }),
        vertex: { module, entryPoint: 'vs_main' },
        fragment: { module, entryPoint: 'fs_final', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list' },
      }),
      device.createRenderPipelineAsync({
        label: 'uhdr-clean',
        layout: device.createPipelineLayout({ bindGroupLayouts: [layoutClean] }),
        vertex: { module, entryPoint: 'vs_main' },
        fragment: { module, entryPoint: 'fs_clean', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list' },
      }),
      device.createComputePipelineAsync({
        label: 'uhdr-hist',
        layout: device.createPipelineLayout({ bindGroupLayouts: [layoutCompute] }),
        compute: { module, entryPoint: 'cs_hist' },
      }),
      device.createComputePipelineAsync({
        label: 'uhdr-stats',
        layout: device.createPipelineLayout({ bindGroupLayouts: [layoutCompute] }),
        compute: { module, entryPoint: 'cs_stats' },
      }),
    ]);

    const g = {
      adapter, device, layoutEasu, layoutFinal, layoutClean, layoutCompute, sampler,
      easuPipeline, finalPipeline, cleanPipeline, histPipeline, statsPipeline,
    };

    device.lost.then((lostInfo) => {
      if (gpuState === g) {
        gpuState = null;
        gpuPromise = null;
        console.warn('[Universal HDR] GPU device lost:', lostInfo && lostInfo.message);
        for (const ov of Array.from(overlays)) ov.onDeviceLost();
      }
    });

    return g;
  }

  function getGPU() {
    if (gpuState) return Promise.resolve(gpuState);
    if (!gpuPromise) {
      gpuPromise = createGPU().then(
        (g) => {
          gpuState = g;
          gpuError = null;
          return g;
        },
        (err) => {
          gpuPromise = null;
          gpuError = String((err && err.message) || err);
          throw err;
        },
      );
    }
    return gpuPromise;
  }

  // ---------------------------------------------------------------------------
  // object-fit / object-position
  // ---------------------------------------------------------------------------
  function parsePositionToken(tok) {
    if (typeof tok === 'string') {
      if (tok.endsWith('%')) {
        const v = parseFloat(tok);
        if (Number.isFinite(v)) return { pct: v / 100 };
      } else if (tok.endsWith('px')) {
        const v = parseFloat(tok);
        if (Number.isFinite(v)) return { px: v };
      } else if (tok === 'left' || tok === 'top') {
        return { pct: 0 };
      } else if (tok === 'right' || tok === 'bottom') {
        return { pct: 1 };
      }
    }
    return { pct: 0.5 };
  }

  function parseObjectPosition(str) {
    if (!str || str.includes('calc')) return [{ pct: 0.5 }, { pct: 0.5 }];
    const parts = str.trim().split(/\s+/);
    return [parsePositionToken(parts[0]), parsePositionToken(parts[1] !== undefined ? parts[1] : parts[0])];
  }

  function positionOffset(spec, free, k) {
    return spec.px !== undefined ? spec.px * k : free * spec.pct;
  }

  // ---------------------------------------------------------------------------
  // Overlay
  // ---------------------------------------------------------------------------
  class Overlay {
    constructor(video) {
      this.video = video;
      this.canvas = document.createElement('canvas');
      this.canvas.setAttribute('data-uhdr', '1');
      this.ctx = null;
      this.gpu = null;
      this.uniformBuffer = null;
      this.uniforms = new Float32Array(UNIFORM_FLOATS);
      this.midTexture = null;
      this.midView = null;
      this.midW = 0;
      this.midH = 0;
      this.bindGroupFinal = null;
      this.bindGroupCompute = null;
      this.histBuffer = null;
      this.statsBuffer = null;
      this.dummyTex = null; // 1x1 stand-in for cleanTex when clean-up is off
      this.dummyView = null;
      this.cleanTex = [null, null]; // ping-pong source-resolution textures
      this.cleanView = [null, null];
      this.cleanW = 0;
      this.cleanH = 0;
      this.cleanIdx = 0; // index written this frame; the other holds the previous frame
      this.resetPrev = true; // ignore prevTex on the next clean pass
      this.resetStats = true; // snap scene stats on the next analysis
      this.cleanRanLast = false;
      this.statsRanLast = false;

      this.destroyed = false;
      this.starting = true;
      this.suspended = false; // native video fullscreen
      this.visible = true;
      this.lostCount = 0;
      this.hdrAvailable = false;
      this.toneModeOk = false;
      this.encodeSrgb = false;

      this.rvfcId = 0;
      this.frames = 0;
      this.fps = 0;
      this.fpsStamp = performance.now();

      this.savedOpacity = '';
      this.savedPriority = '';
      this.videoHidden = false;

      this.lastVW = 0;
      this.lastVH = 0;
      this.cssW = 0; // video content-box size in CSS pixels
      this.cssH = 0;
      this.styleKey = '';
      this.placeStamp = 0;
      this.hover = false; // pointer over a video with native controls
      this.clipBottom = 0; // CSS px of canvas clipped to reveal native controls
      this.layout = { x: 0, y: 0, w: 0, h: 0, u0: 0, v0: 0, u1: 1, v1: 1 };

      this.resizeObserver = null;
      this.intersectionObserver = null;
      this.styleObserver = null;

      this.onFrame = this.onFrame.bind(this);
      this.onSeekedLike = this.onSeekedLike.bind(this);
      this.onFullscreen = this.onFullscreen.bind(this);
      this.onEncrypted = this.onEncrypted.bind(this);
      this.onHdrChange = this.onHdrChange.bind(this);
      this.onPointer = this.onPointer.bind(this);
      this.onPlayState = this.onPlayState.bind(this);
    }

    // --- lifecycle ---------------------------------------------------------

    async start() {
      const video = this.video;
      try {
        if (typeof video.requestVideoFrameCallback !== 'function') {
          this.destroy('requestVideoFrameCallback unsupported', true);
          return;
        }
        if (video.mediaKeys) {
          this.destroy('DRM-protected (EME)', true);
          return;
        }
        if (!video.parentNode) {
          this.destroy('video has no parent', false);
          return;
        }

        this.ctx = this.canvas.getContext('webgpu');
        if (!this.ctx) {
          this.destroy('webgpu canvas context unavailable', true);
          return;
        }

        this.applyCanvasStyle();
        video.after(this.canvas);
        const dpr = window.devicePixelRatio || 1;
        this.canvas.width = Math.max(1, Math.min(MAX_DIM, Math.round(this.cssW * dpr)));
        this.canvas.height = Math.max(1, Math.min(MAX_DIM, Math.round(this.cssH * dpr)));

        await this.initGPU();
        if (this.destroyed) return;

        this.attachObservers();
        this.starting = false;
        this.updateControlsMode();
        this.updateLayout();
        this.writeUniforms();
        this.rvfcId = video.requestVideoFrameCallback(this.onFrame);
        this.renderOnce();
      } catch (err) {
        if (this.destroyed) return;
        const msg = String((err && err.message) || err);
        console.warn('[Universal HDR] overlay start failed:', msg);
        this.destroy('init error: ' + msg, true);
      }
    }

    async initGPU() {
      const g = await getGPU();
      if (this.destroyed) return;
      this.gpu = g;
      const device = g.device;

      try {
        this.ctx.unconfigure();
      } catch (_) { /* ignore */ }

      // 'srgb-linear' (scRGB) is preferred, but some Chromium builds (e.g. Brave) don't ship it
      // as a canvas PredefinedColorSpace yet. Fall back to 'srgb' and sRGB-encode in the shader;
      // the extended transfer curve still carries values above 1.0 into HDR headroom.
      const baseConfig = {
        device,
        format: 'rgba16float',
        toneMapping: { mode: 'extended' },
        alphaMode: 'opaque',
      };
      try {
        this.ctx.configure({ ...baseConfig, colorSpace: 'srgb-linear' });
        this.encodeSrgb = false;
      } catch (err) {
        if (!(err instanceof TypeError)) throw err;
        this.ctx.configure({ ...baseConfig, colorSpace: 'srgb' });
        this.encodeSrgb = true;
      }

      let toneOk = true;
      if (typeof this.ctx.getConfiguration === 'function') {
        const conf = this.ctx.getConfiguration();
        toneOk = !!(conf && conf.toneMapping && conf.toneMapping.mode === 'extended');
      }
      this.toneModeOk = toneOk;
      this.refreshHdrAvailable();

      this.uniformBuffer = device.createBuffer({
        label: 'uhdr-uniforms',
        size: UNIFORM_FLOATS * 4,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.histBuffer = device.createBuffer({
        label: 'uhdr-hist',
        size: 64 * 4,
        usage: GPUBufferUsage.STORAGE,
      });
      this.statsBuffer = device.createBuffer({
        label: 'uhdr-stats',
        size: 32,
        usage: GPUBufferUsage.STORAGE,
      });
      this.dummyTex = device.createTexture({
        label: 'uhdr-dummy',
        size: [1, 1],
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING,
      });
      this.dummyView = this.dummyTex.createView();
      this.releaseClean();
      this.midTexture = null;
      this.midView = null;
      this.bindGroupFinal = null;
      this.bindGroupCompute = null;
      this.midW = 0;
      this.midH = 0;
      this.resetPrev = true;
      this.resetStats = true;
      this.cleanRanLast = false;
      this.statsRanLast = false;
    }

    releaseClean() {
      for (let i = 0; i < 2; i++) {
        try { if (this.cleanTex[i]) this.cleanTex[i].destroy(); } catch (_) { /* ignore */ }
        this.cleanTex[i] = null;
        this.cleanView[i] = null;
      }
      this.cleanW = 0;
      this.cleanH = 0;
      this.cleanIdx = 0;
    }

    ensureClean(w, h) {
      if (this.cleanTex[0] && this.cleanW === w && this.cleanH === h) return;
      this.releaseClean();
      for (let i = 0; i < 2; i++) {
        this.cleanTex[i] = this.gpu.device.createTexture({
          label: 'uhdr-clean' + i,
          size: [w, h],
          format: 'rgba16float',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.cleanView[i] = this.cleanTex[i].createView();
      }
      this.cleanW = w;
      this.cleanH = h;
      this.resetPrev = true; // fresh textures hold no previous frame
    }

    refreshHdrAvailable() {
      const displayHdr = hdrQuery ? hdrQuery.matches : true;
      this.hdrAvailable = this.toneModeOk && displayHdr;
    }

    onHdrChange() {
      this.refreshHdrAvailable();
      this.applySettings();
    }

    // The canvas covers the video's content box (where the video actually paints),
    // in the same containing block: absolute for in-flow/absolute videos, fixed for fixed ones.
    applyCanvasStyle() {
      const video = this.video;
      const cs = getComputedStyle(video);
      const pl = parseFloat(cs.paddingLeft) || 0;
      const pr = parseFloat(cs.paddingRight) || 0;
      const pt = parseFloat(cs.paddingTop) || 0;
      const pb = parseFloat(cs.paddingBottom) || 0;
      const insetX = video.clientLeft + pl;
      const insetY = video.clientTop + pt;
      this.cssW = Math.max(0, video.clientWidth - pl - pr);
      this.cssH = Math.max(0, video.clientHeight - pt - pb);

      let origin = cs.transformOrigin;
      if (cs.transform !== 'none' && (insetX || insetY)) {
        const parts = origin.trim().split(/\s+/).map(parseFloat);
        if (parts.length >= 2 && parts.every(Number.isFinite)) {
          parts[0] -= insetX;
          parts[1] -= insetY;
          origin = parts.map((n) => n + 'px').join(' ');
        }
      }

      const props = [
        ['position', cs.position === 'fixed' ? 'fixed' : 'absolute'],
        ['pointer-events', 'none'],
        ['margin', '0'],
        ['border', '0'],
        ['padding', '0'],
        ['max-width', 'none'],
        ['max-height', 'none'],
        ['min-width', '0'],
        ['min-height', '0'],
        ['box-sizing', 'content-box'],
        ['left', video.offsetLeft + insetX + 'px'],
        ['top', video.offsetTop + insetY + 'px'],
        ['right', 'auto'],
        ['bottom', 'auto'],
        ['width', this.cssW + 'px'],
        ['height', this.cssH + 'px'],
        ['z-index', cs.zIndex],
        ['transform', cs.transform],
        ['transform-origin', origin],
        ['border-radius', cs.borderRadius],
        ['display', cs.display === 'none' ? 'none' : 'block'],
        ['visibility', cs.visibility === 'hidden' ? 'hidden' : 'visible'],
        ['clip-path', this.clipBottom > 0 ? `inset(0px 0px ${this.clipBottom}px 0px)` : 'none'],
      ];
      const s = this.canvas.style;
      // Skip redundant writes (this runs periodically); re-apply if the site wiped our style.
      const key = props.map((p) => p[1]).join('|');
      if (key === this.styleKey && s.getPropertyValue('position')) return;
      this.styleKey = key;
      for (const [name, value] of props) s.setProperty(name, value, 'important');
    }

    ensurePlaced() {
      if (this.destroyed || this.starting) return;
      if (!this.canvas.isConnected || this.canvas.previousSibling !== this.video) {
        if (this.video.parentNode) this.video.after(this.canvas);
      }
      this.applyCanvasStyle();
    }

    hideVideo() {
      const st = this.video.style;
      if (!this.videoHidden) {
        this.savedOpacity = st.getPropertyValue('opacity');
        this.savedPriority = st.getPropertyPriority('opacity');
        this.videoHidden = true;
      }
      st.setProperty('opacity', '0', 'important');
    }

    restoreVideo() {
      if (!this.videoHidden) return;
      const st = this.video.style;
      if (this.savedOpacity) st.setProperty('opacity', this.savedOpacity, this.savedPriority);
      else st.removeProperty('opacity');
      this.videoHidden = false;
    }

    attachObservers() {
      const video = this.video;

      this.resizeObserver = new ResizeObserver((entries) => {
        if (this.destroyed) return;
        const entry = entries[entries.length - 1];
        let w;
        let h;
        if (entry.devicePixelContentBoxSize && entry.devicePixelContentBoxSize.length) {
          w = entry.devicePixelContentBoxSize[0].inlineSize;
          h = entry.devicePixelContentBoxSize[0].blockSize;
        } else {
          const dpr = window.devicePixelRatio || 1;
          w = entry.contentRect.width * dpr;
          h = entry.contentRect.height * dpr;
        }
        w = Math.max(1, Math.min(MAX_DIM, Math.round(w)));
        h = Math.max(1, Math.min(MAX_DIM, Math.round(h)));
        if (this.canvas.width !== w) this.canvas.width = w;
        if (this.canvas.height !== h) this.canvas.height = h;
        this.applyCanvasStyle();
        this.updateLayout();
        this.writeUniforms();
        this.renderOnce();
      });
      try {
        this.resizeObserver.observe(video, { box: 'device-pixel-content-box' });
      } catch (_) {
        this.resizeObserver.observe(video);
      }

      this.intersectionObserver = new IntersectionObserver((entries) => {
        const last = entries[entries.length - 1];
        const was = this.visible;
        this.visible = last.isIntersecting;
        if (this.visible && !was) this.renderOnce();
      });
      this.intersectionObserver.observe(video);

      this.styleObserver = new MutationObserver(() => {
        if (this.destroyed || this.suspended || !this.videoHidden) return;
        const st = video.style;
        const cur = st.getPropertyValue('opacity');
        const prio = st.getPropertyPriority('opacity');
        if (cur !== '0' || prio !== 'important') {
          // The site changed the inline opacity: remember its value for restore, then re-hide.
          // Our own re-hide produces '0 !important', so the next callback is a no-op (no loop).
          this.savedOpacity = cur;
          this.savedPriority = prio;
          st.setProperty('opacity', '0', 'important');
        }
      });
      this.styleObserver.observe(video, { attributes: true, attributeFilter: ['style'] });

      video.addEventListener('seeked', this.onSeekedLike);
      video.addEventListener('pause', this.onSeekedLike);
      video.addEventListener('loadeddata', this.onSeekedLike);
      video.addEventListener('emptied', this.onSeekedLike);
      video.addEventListener('encrypted', this.onEncrypted);
      video.addEventListener('pointerenter', this.onPointer);
      video.addEventListener('pointerleave', this.onPointer);
      video.addEventListener('play', this.onPlayState);
      video.addEventListener('pause', this.onPlayState);
      document.addEventListener('fullscreenchange', this.onFullscreen);
      if (hdrQuery) hdrQuery.addEventListener('change', this.onHdrChange);
    }

    detachObservers() {
      const video = this.video;
      if (this.resizeObserver) this.resizeObserver.disconnect();
      if (this.intersectionObserver) this.intersectionObserver.disconnect();
      if (this.styleObserver) this.styleObserver.disconnect();
      this.resizeObserver = null;
      this.intersectionObserver = null;
      this.styleObserver = null;
      video.removeEventListener('seeked', this.onSeekedLike);
      video.removeEventListener('pause', this.onSeekedLike);
      video.removeEventListener('loadeddata', this.onSeekedLike);
      video.removeEventListener('emptied', this.onSeekedLike);
      video.removeEventListener('encrypted', this.onEncrypted);
      video.removeEventListener('pointerenter', this.onPointer);
      video.removeEventListener('pointerleave', this.onPointer);
      video.removeEventListener('play', this.onPlayState);
      video.removeEventListener('pause', this.onPlayState);
      document.removeEventListener('fullscreenchange', this.onFullscreen);
      if (hdrQuery) hdrQuery.removeEventListener('change', this.onHdrChange);
    }

    onSeekedLike() {
      this.resetPrev = true;
      this.resetStats = true;
      this.renderOnce();
    }

    onEncrypted() {
      this.destroy('DRM-protected (EME)', true);
    }

    onPointer(ev) {
      this.hover = ev.type === 'pointerenter';
      this.updateControlsMode();
    }

    onPlayState() {
      this.updateControlsMode();
    }

    // Native <video controls> are painted by the video itself, so opacity 0 would make them
    // invisible. While hovered or paused, show the video and clip the canvas off the bottom strip.
    updateControlsMode() {
      if (this.destroyed || this.starting || this.suspended) return;
      const video = this.video;
      const show = video.controls && (this.hover || video.paused);
      const clip = show ? Math.min(CONTROLS_STRIP_PX, Math.floor(this.cssH)) : 0;
      if (show) this.restoreVideo();
      else this.hideVideo();
      if (clip !== this.clipBottom) {
        this.clipBottom = clip;
        this.applyCanvasStyle();
      }
    }

    onFullscreen() {
      if (this.destroyed || this.starting) return;
      const fsEl = document.fullscreenElement || document.webkitFullscreenElement || null;
      if (fsEl === this.video) {
        this.suspended = true;
        this.restoreVideo();
      } else if (this.suspended) {
        this.suspended = false;
        this.updateControlsMode();
        this.applyCanvasStyle();
        this.updateLayout();
        this.writeUniforms();
        this.renderOnce();
      }
    }

    onDeviceLost() {
      if (this.destroyed) return;
      this.lostCount += 1;
      if (this.lostCount > 1) {
        this.destroy('GPU device lost', true);
        return;
      }
      this.gpu = null;
      this.uniformBuffer = null;
      this.midTexture = null;
      this.midView = null;
      this.bindGroupFinal = null;
      this.bindGroupCompute = null;
      this.histBuffer = null;
      this.statsBuffer = null;
      this.dummyTex = null;
      this.dummyView = null;
      this.cleanTex = [null, null];
      this.cleanView = [null, null];
      this.cleanW = 0;
      this.cleanH = 0;
      this.midW = 0;
      this.midH = 0;
      this.resetPrev = true;
      this.resetStats = true;
      this.initGPU().then(
        () => {
          if (this.destroyed) return;
          this.writeUniforms();
          this.renderOnce();
        },
        (err) => {
          this.destroy('GPU re-init failed: ' + String((err && err.message) || err), true);
        },
      );
    }

    destroy(reason, permanent) {
      if (this.destroyed) return;
      this.destroyed = true;
      const video = this.video;
      try {
        if (this.rvfcId && typeof video.cancelVideoFrameCallback === 'function') video.cancelVideoFrameCallback(this.rvfcId);
      } catch (_) { /* ignore */ }
      this.rvfcId = 0;
      this.detachObservers();
      this.restoreVideo();
      try {
        if (this.ctx) this.ctx.unconfigure();
      } catch (_) { /* ignore */ }
      try {
        if (this.midTexture) this.midTexture.destroy();
      } catch (_) { /* ignore */ }
      try {
        if (this.uniformBuffer) this.uniformBuffer.destroy();
        if (this.histBuffer) this.histBuffer.destroy();
        if (this.statsBuffer) this.statsBuffer.destroy();
        if (this.dummyTex) this.dummyTex.destroy();
      } catch (_) { /* ignore */ }
      this.releaseClean();
      this.histBuffer = null;
      this.statsBuffer = null;
      this.dummyTex = null;
      this.dummyView = null;
      this.bindGroupCompute = null;
      this.midTexture = null;
      this.midView = null;
      this.uniformBuffer = null;
      this.bindGroupFinal = null;
      this.gpu = null;
      this.ctx = null;
      if (this.canvas.parentNode) this.canvas.remove();
      overlays.delete(this);
      overlayByVideo.delete(video);
      if (permanent) {
        failedVideos.set(video, reason);
        logFailure(video, reason);
        video.addEventListener('emptied', () => failedVideos.delete(video), { once: true });
      }
    }

    // --- layout ------------------------------------------------------------

    updateLayout() {
      const video = this.video;
      const bw = this.canvas.width;
      const bh = this.canvas.height;
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const L = this.layout;
      if (!vw || !vh || !bw || !bh) {
        L.x = 0; L.y = 0; L.w = 0; L.h = 0; L.u0 = 0; L.v0 = 0; L.u1 = 1; L.v1 = 1;
        return;
      }
      const cs = getComputedStyle(video);
      const fit = cs.objectFit || 'fill';
      const [px, py] = parseObjectPosition(cs.objectPosition);
      const cssW = Math.max(1, this.cssW);
      const cssH = Math.max(1, this.cssH);
      const kx = bw / cssW;
      const ky = bh / cssH;

      let dw;
      let dh;
      const sContain = Math.min(bw / vw, bh / vh);
      const sCover = Math.max(bw / vw, bh / vh);
      switch (fit) {
        case 'contain':
          dw = vw * sContain; dh = vh * sContain;
          break;
        case 'cover':
          dw = vw * sCover; dh = vh * sCover;
          break;
        case 'none':
          dw = vw * kx; dh = vh * ky;
          break;
        case 'scale-down': {
          const s = Math.min(sContain, kx);
          dw = vw * s; dh = vh * s;
          break;
        }
        default: // fill
          dw = bw; dh = bh;
      }

      const ox = positionOffset(px, bw - dw, kx);
      const oy = positionOffset(py, bh - dh, ky);

      const x0 = Math.round(Math.max(ox, 0));
      const y0 = Math.round(Math.max(oy, 0));
      const x1 = Math.round(Math.min(ox + dw, bw));
      const y1 = Math.round(Math.min(oy + dh, bh));
      if (x1 <= x0 || y1 <= y0 || dw <= 0 || dh <= 0) {
        L.x = 0; L.y = 0; L.w = 0; L.h = 0; L.u0 = 0; L.v0 = 0; L.u1 = 1; L.v1 = 1;
        return;
      }
      L.x = x0;
      L.y = y0;
      L.w = x1 - x0;
      L.h = y1 - y0;
      L.u0 = Math.min(1, Math.max(0, (x0 - ox) / dw));
      L.v0 = Math.min(1, Math.max(0, (y0 - oy) / dh));
      L.u1 = Math.min(1, Math.max(0, (x1 - ox) / dw));
      L.v1 = Math.min(1, Math.max(0, (y1 - oy) / dh));
    }

    // Uniform buffer layout (Float32Array, 28 floats = 112 bytes, seven vec4<f32>):
    //   [ 0.. 3] srcRect : u0, v0, u1, v1
    //   [ 4.. 7] dstRect : x, y, w, h   (canvas pixels)
    //   [ 8..11] tone    : paperWhite, peakNits, hdrStrength, saturation
    //   [12..15] flags   : vsr, hdr, hdrAvailable, sharpness
    //   [16..19] misc    : encodeSrgb, lanczos, 0, 0
    //   [20..23] grade   : blackFloor, shadowGamma, 0, 0
    //   [24..27] adapt   : adaptive, cleanup (0 when off), resetPrev, resetStats
    writeUniforms() {
      if (!this.uniformBuffer || !this.gpu) return;
      const u = this.uniforms;
      const L = this.layout;
      u[0] = L.u0; u[1] = L.v0; u[2] = L.u1; u[3] = L.v1;
      u[4] = L.x; u[5] = L.y; u[6] = L.w; u[7] = L.h;
      u[8] = settings.paperWhite;
      u[9] = settings.peakNits;
      u[10] = settings.hdrStrength;
      u[11] = settings.saturation;
      u[12] = settings.vsr ? 1 : 0;
      // Native HDR sources (PQ/HLG) are already HDR: skip the inverse tone map (and the adaptive curve that rides on it).
      u[13] = settings.hdr && !this.sourceHdr ? 1 : 0;
      u[14] = this.hdrAvailable ? 1 : 0;
      u[15] = settings.sharpness;
      u[16] = this.useSrgbEncoding() ? 1 : 0;
      u[17] = settings.upscaler === 'lanczos' ? 1 : 0;
      // Clamped: the shader divides by (1 - blackFloor) and needs shadowGamma > 0 for pow().
      const bf = Number(settings.blackFloor);
      const sg = Number(settings.shadowGamma);
      u[20] = Number.isFinite(bf) ? Math.min(0.2, Math.max(0, bf)) : DEFAULTS.blackFloor;
      u[21] = Number.isFinite(sg) ? Math.min(2, Math.max(0.5, sg)) : DEFAULTS.shadowGamma;
      const ad = Number(settings.adaptive);
      const cl = Number(settings.cleanup);
      u[24] = Number.isFinite(ad) ? Math.min(1, Math.max(0, ad)) : DEFAULTS.adaptive;
      let c = Number.isFinite(cl) ? Math.min(1, Math.max(0, cl)) : DEFAULTS.cleanup;
      if (c <= 0.001) c = 0; // matches the shader's use_clean() threshold: pass 0 is skipped iff 0
      u[25] = c;
      u[26] = this.resetPrev ? 1 : 0;
      u[27] = this.resetStats ? 1 : 0;
      this.gpu.device.queue.writeBuffer(this.uniformBuffer, 0, u);
    }

    useSrgbEncoding() {
      if (settings.encoding === 'srgb') return true;
      if (settings.encoding === 'linear') return false;
      return this.encodeSrgb;
    }

    applySettings() {
      if (this.destroyed || this.starting) return;
      this.writeUniforms();
      this.renderOnce();
    }

    ensureMid(w, h) {
      if (this.midTexture && this.midW === w && this.midH === h) return;
      const g = this.gpu;
      if (this.midTexture) {
        try { this.midTexture.destroy(); } catch (_) { /* ignore */ }
      }
      this.midTexture = g.device.createTexture({
        label: 'uhdr-mid',
        size: [w, h],
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.midView = this.midTexture.createView();
      this.midW = w;
      this.midH = h;
      this.bindGroupFinal = g.device.createBindGroup({
        label: 'uhdr-final-bg',
        layout: g.layoutFinal,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 3, resource: this.midView },
          { binding: 4, resource: { buffer: this.statsBuffer } },
        ],
      });
      this.bindGroupCompute = g.device.createBindGroup({
        label: 'uhdr-compute-bg',
        layout: g.layoutCompute,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 3, resource: this.midView },
          { binding: 7, resource: { buffer: this.histBuffer } },
          { binding: 8, resource: { buffer: this.statsBuffer } },
        ],
      });
    }

    // --- rendering ---------------------------------------------------------

    onFrame() {
      if (this.destroyed) return;
      const video = this.video;
      this.rvfcId = video.requestVideoFrameCallback(this.onFrame);
      this.frames += 1;
      const now = performance.now();
      if (now - this.fpsStamp >= 1000) {
        this.fps = Math.round((this.frames * 1000) / (now - this.fpsStamp));
        this.frames = 0;
        this.fpsStamp = now;
      }
      if (now - this.placeStamp >= PLACE_CHECK_MS) {
        // Catches position-only moves that ResizeObserver does not report.
        this.placeStamp = now;
        this.ensurePlaced();
      }
      this.render();
    }

    renderOnce() {
      if (this.destroyed || this.starting) return;
      this.render();
    }

    render() {
      try {
        this.draw();
      } catch (err) {
        const msg = String((err && err.message) || err);
        console.warn('[Universal HDR] render failed:', msg);
        this.destroy('render error: ' + msg, true);
      }
    }

    draw() {
      if (this.destroyed || this.starting) return;
      if (this.suspended || !this.visible) {
        // Frames are skipped: prevTex and the scene stats go stale, so reset both on resume.
        this.cleanRanLast = false;
        this.statsRanLast = false;
        return;
      }
      const video = this.video;
      const g = this.gpu;
      if (!g || !this.ctx || !this.uniformBuffer) return;

      if (video.mediaKeys) {
        this.destroy('DRM-protected (EME)', true);
        return;
      }
      if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;

      const device = g.device;
      const L = this.layout;

      // Recompute layout when the video's intrinsic size changes.
      if (this.lastVW !== video.videoWidth || this.lastVH !== video.videoHeight) {
        this.lastVW = video.videoWidth;
        this.lastVH = video.videoHeight;
        this.updateLayout();
        this.writeUniforms();
      }

      this.detectSourceHdr(video);

      let canvasView;
      try {
        canvasView = this.ctx.getCurrentTexture().createView();
      } catch (err) {
        this.destroy('canvas error: ' + String((err && err.message) || err), true);
        return;
      }

      const encoder = device.createCommandEncoder({ label: 'uhdr-frame' });

      if (L.w <= 0 || L.h <= 0) {
        const clear = encoder.beginRenderPass({
          colorAttachments: [{ view: canvasView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        });
        clear.end();
        device.queue.submit([encoder.finish()]);
        return;
      }

      let external;
      try {
        external = device.importExternalTexture({ source: video });
      } catch (err) {
        const name = err && err.name;
        if (name === 'SecurityError') this.destroy('cross-origin video (no CORS)', true);
        else this.destroy('importExternalTexture failed: ' + String((err && err.message) || err), true);
        return;
      }

      this.ensureMid(L.w, L.h);

      // Optional stages follow the uniforms actually uploaded (single source of truth for the shader).
      const u = this.uniforms;
      const cleanActive = u[25] > 0;
      const adaptActive = u[24] > 0 && u[13] > 0.5 && u[14] > 0.5;
      const cur = this.cleanIdx;
      if (cleanActive) {
        this.ensureClean(video.videoWidth, video.videoHeight);
        if (!this.cleanRanLast) this.resetPrev = true; // prev is stale after being skipped
      } else if (this.cleanTex[0]) {
        this.releaseClean();
      }
      if (adaptActive && !this.statsRanLast) this.resetStats = true;
      // Re-upload only when the reset flags changed.
      if (u[26] !== (this.resetPrev ? 1 : 0) || u[27] !== (this.resetStats ? 1 : 0)) this.writeUniforms();
      const curIdx = cleanActive ? this.cleanIdx : cur;
      const prevIdx = 1 - curIdx;

      // The external texture is only valid within this task: fresh bind group every frame.
      const bindGroupEasu = device.createBindGroup({
        label: 'uhdr-easu-bg',
        layout: g.layoutEasu,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: g.sampler },
          { binding: 2, resource: external },
          { binding: 5, resource: cleanActive ? this.cleanView[curIdx] : this.dummyView },
        ],
      });

      if (cleanActive) {
        const bindGroupClean = device.createBindGroup({
          label: 'uhdr-clean-bg',
          layout: g.layoutClean,
          entries: [
            { binding: 0, resource: { buffer: this.uniformBuffer } },
            { binding: 2, resource: external },
            { binding: 6, resource: this.cleanView[prevIdx] },
          ],
        });
        const pass0 = encoder.beginRenderPass({
          colorAttachments: [{ view: this.cleanView[curIdx], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        });
        pass0.setPipeline(g.cleanPipeline);
        pass0.setBindGroup(0, bindGroupClean);
        pass0.draw(3);
        pass0.end();
      }

      const passA = encoder.beginRenderPass({
        colorAttachments: [{ view: this.midView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      passA.setPipeline(g.easuPipeline);
      passA.setBindGroup(0, bindGroupEasu);
      passA.draw(3);
      passA.end();

      if (adaptActive) {
        const cp = encoder.beginComputePass({ label: 'uhdr-analyze' });
        cp.setBindGroup(0, this.bindGroupCompute);
        cp.setPipeline(g.histPipeline);
        cp.dispatchWorkgroups(1);
        cp.setPipeline(g.statsPipeline);
        cp.dispatchWorkgroups(1);
        cp.end();
      }

      const passB = encoder.beginRenderPass({
        colorAttachments: [{ view: canvasView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      passB.setPipeline(g.finalPipeline);
      passB.setBindGroup(0, this.bindGroupFinal);
      passB.draw(3);
      passB.end();

      device.queue.submit([encoder.finish()]);

      if (cleanActive) {
        this.cleanIdx = prevIdx; // this frame's output becomes next frame's prev
        this.resetPrev = false;
      }
      if (adaptActive) this.resetStats = false;
      this.cleanRanLast = cleanActive;
      this.statsRanLast = adaptActive;
    }

    // Detects a native HDR source (PQ / HLG transfer) via the decoded frame's color space.
    // Re-checked on size change and every ~2s of frames (cheap; VideoFrame wraps the decoded frame).
    detectSourceHdr(video) {
      this.hdrProbeCount = (this.hdrProbeCount || 0) + 1;
      if (this.hdrProbeCount % 120 !== 1 && this.hdrProbeSrc === video.currentSrc) return;
      this.hdrProbeSrc = video.currentSrc;
      if (typeof VideoFrame !== 'function') return;
      let frame;
      try {
        frame = new VideoFrame(video);
        const t = frame.colorSpace && frame.colorSpace.transfer;
        const hdr = t === 'pq' || t === 'hlg';
        this.sourceTransfer = t || null;
        if (hdr !== !!this.sourceHdr) {
          this.sourceHdr = hdr;
          this.writeUniforms();
        }
      } catch (_) {
        // Unsupported source (e.g. tainted): keep the previous answer.
      } finally {
        if (frame) frame.close();
      }
    }

    status() {
      let state = 'running';
      if (this.suspended) state = 'suspended (video fullscreen)';
      else if (!this.visible) state = 'offscreen';
      else if (this.video.paused) state = 'paused';
      return {
        w: this.canvas.width,
        h: this.canvas.height,
        srcW: this.video.videoWidth,
        srcH: this.video.videoHeight,
        fps: this.video.paused ? 0 : this.fps,
        state,
        hdrAvailable: this.hdrAvailable,
        toneMapping: this.toneModeOk,
        sourceHdr: !!this.sourceHdr,
        sourceTransfer: this.sourceTransfer || null,
        colorSpace: this.encodeSrgb ? 'srgb (fallback)' : 'srgb-linear',
        encoding: this.useSrgbEncoding() ? 'sRGB curve' : 'linear',
        upscaler: settings.upscaler === 'lanczos' ? 'Lanczos3' : 'EASU',
        adaptive: this.uniforms[24],
        cleanup: this.uniforms[25],
      };
    }
  }

  // ---------------------------------------------------------------------------
  // Video detection
  // ---------------------------------------------------------------------------
  function eligible(video) {
    if (!video.isConnected) return false;
    if (video.readyState < 1) return false;
    const w = video.clientWidth;
    const h = video.clientHeight;
    return w >= MIN_W && h >= MIN_H;
  }

  function consider(video) {
    if (!isActive()) return;
    if (!(video instanceof HTMLVideoElement)) return;
    if (overlayByVideo.has(video) || failedVideos.has(video)) return;
    if (!eligible(video)) {
      if (!watching.has(video)) {
        watching.add(video);
        const recheck = () => {
          video.removeEventListener('loadedmetadata', recheck);
          video.removeEventListener('resize', recheck);
          video.removeEventListener('playing', recheck);
          watching.delete(video);
          consider(video);
        };
        video.addEventListener('loadedmetadata', recheck, { once: true });
        video.addEventListener('resize', recheck, { once: true });
        video.addEventListener('playing', recheck, { once: true });
      }
      return;
    }
    const ov = new Overlay(video);
    overlayByVideo.set(video, ov);
    overlays.add(ov);
    ov.start();
  }

  function collectVideos(root, out, depth) {
    if (depth > 8) return;
    root.querySelectorAll('video').forEach((v) => out.push(v));
    const all = root.querySelectorAll('*');
    for (let i = 0; i < all.length; i++) {
      const sr = all[i].shadowRoot;
      if (sr) collectVideos(sr, out, depth + 1);
    }
  }

  function scan() {
    for (const ov of Array.from(overlays)) {
      if (!ov.video.isConnected) ov.destroy('video removed', false);
      else ov.ensurePlaced();
    }
    if (!isActive()) return;
    const found = [];
    collectVideos(document, found, 0);
    for (const v of found) consider(v);
  }

  function destroyAll(reason) {
    for (const ov of Array.from(overlays)) ov.destroy(reason, false);
  }

  function onMutations(records) {
    let removed = false;
    for (const m of records) {
      if (m.removedNodes.length) removed = true;
      for (const n of m.addedNodes) {
        if (n.nodeType !== 1) continue;
        if (n.localName === 'video') consider(n);
        else if (n.querySelectorAll) n.querySelectorAll('video').forEach(consider);
      }
    }
    if (removed) {
      for (const ov of Array.from(overlays)) {
        if (!ov.video.isConnected) ov.destroy('video removed', false);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Settings sync
  // ---------------------------------------------------------------------------
  function applyAllSettings() {
    if (!isActive()) {
      destroyAll('disabled');
      return;
    }
    for (const ov of Array.from(overlays)) ov.applySettings();
    scan();
  }

  function loadSettings() {
    return new Promise((resolve) => {
      try {
        chrome.storage.local.get(SETTINGS_KEY, (res) => {
          resolve(mergeSettings(res && res[SETTINGS_KEY]));
        });
      } catch (_) {
        resolve(mergeSettings(null));
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Status hook (read by the popup through chrome.scripting.executeScript)
  // ---------------------------------------------------------------------------
  globalThis.__uhdrStatus = () => {
    const list = Array.from(overlays)
      .filter((o) => !o.destroyed && !o.starting)
      .map((o) => o.status());
    return {
      frame: location.href,
      supported: !!navigator.gpu,
      secureContext: window.isSecureContext,
      enabled: !!settings.enabled,
      display: displayId === null ? null : { id: displayId, name: displayName },
      profileActive,
      siteDisabled: siteDisabled(),
      gpu: adapterInfoCache,
      gpuError,
      hdrAvailable: list.length ? list.some((o) => o.hdrAvailable) : (hdrQuery ? hdrQuery.matches : false),
      displayHdr: hdrQuery ? hdrQuery.matches : false,
      overlays: list,
      failures: failureLog.map((f) => ({ src: f.src, reason: f.reason })),
    };
  };

  // ---------------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------------
  async function boot() {
    rawStore = await loadSettings();
    settings = resolveSettings(rawStore, displayId);

    try {
      chrome.storage.onChanged.addListener((changes, area) => {
        if (area !== 'local' || !changes[SETTINGS_KEY]) return;
        rawStore = mergeSettings(changes[SETTINGS_KEY].newValue);
        settings = resolveSettings(rawStore, displayId);
        applyAllSettings();
      });
    } catch (_) { /* extension context invalidated */ }

    // Per-monitor profiles: the background worker tells us which display we are on.
    // Everything falls back to the global profile if it is missing or unreachable.
    try {
      chrome.runtime.onMessage.addListener((msg) => {
        if (!msg || msg.type !== 'uhdr-display') return;
        const nextId = msg.display && msg.display.id !== undefined && msg.display.id !== null
          ? String(msg.display.id) : null;
        if (nextId === displayId) return;
        setDisplay(msg.display);
        applyAllSettings();
      });
    } catch (_) { /* extension context invalidated */ }
    try {
      chrome.runtime.sendMessage({ type: 'uhdr-get-display' }, (res) => {
        void chrome.runtime.lastError; // no background / no receiver
        if (!res || !res.display) return;
        const nextId = res.display.id !== undefined && res.display.id !== null
          ? String(res.display.id) : null;
        if (nextId === displayId) return;
        setDisplay(res.display);
        applyAllSettings();
      });
    } catch (_) { /* extension context invalidated */ }

    if (!navigator.gpu) {
      gpuError = window.isSecureContext ? 'WebGPU not available' : 'WebGPU requires a secure context (HTTPS)';
      return;
    }

    new MutationObserver(onMutations).observe(document.documentElement, { childList: true, subtree: true });
    setInterval(scan, SCAN_INTERVAL_MS);
    scan();
  }

  boot();
})();
