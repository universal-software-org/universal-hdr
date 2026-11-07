// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Universal HDR + VSR shaders.
// Pass 0 (fs_clean, optional): external video texture -> cleanTex at source resolution (temporal denoise, deblock, bilateral denoise).
// Pass A (fs_easu): external video texture (or cleanTex when clean-up is on) -> rgba16float intermediate (gamma space), FSR1 EASU, Lanczos3 or bilinear.
// Compute (cs_hist, cs_stats, optional): intermediate -> share of flat, near-white, not strongly coloured cells -> smoothed scene stats used by Adaptive HDR.
// Optional AI upscaler (fs_ai_* + fs_easu_ai): a small CNN (see shared/ai/models.json) on luma at source resolution -> 2x luma, which fs_easu_ai
// resamples to the destination and swaps in for the luma of the EASU result (chroma is kept).
// Pass B (fs_final): intermediate -> de-band -> RCAS -> dither -> black floor -> tone_tail (linearize, Oklab grade + inverse tone map) -> canvas (scRGB linear).
// tone_tail comes from the host prelude: the desktop host runs grade_and_tonemap directly, the web host uses a 3D LUT of tone_color.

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
  //    0 when it is 'srgb-linear' (output is linear scRGB). y: unused.
  //    z: linear output scale for absolute-scRGB hosts (0 = none, see fs_final).
  //    w: non-web hosts only, see prelude_texture.wgsl src_decode: > 0 = source is linear fp16 scRGB with SDR white at this
  //    value (sdr_white_nits / 80), converted to gamma-encoded SDR on load; 0 = source already gamma-encoded. Web host: 0.
  misc: vec4<f32>,
  // x: black floor (0..0.06, gamma-space pedestal removal), y: shadow gamma (1 = off),
  // z: seconds since the previous scene analysis (0 = unknown: cs_stats assumes 60 fps), w unused.
  grade: vec4<f32>,
  // x: adaptive HDR strength (0..1), y: source clean-up strength (0..1, 0 = pass 0 not run),
  // z: 1 = reset temporal state (ignore prevTex), w: 1 = snap scene stats to the current frame.
  adapt: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var samp: sampler;
// binding(2) srcTex and the src_raw_dims / ext_load / ext_sample helpers come from the host prelude.
@group(0) @binding(3) var midTex: texture_2d<f32>;
// Scene stats written by cs_stats: [1].x = valid flag, [1].y = smoothed share of the picture that is flat, near-white and not strongly coloured
// (UI-style white: pages, slides, subtitle boxes); [0] is unused.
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

// Pass 0: source clean-up at video resolution (codec pixel grid).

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

// Edge-preserving 3x3 bilateral: range threshold scales with the clean-up strength.
fn clean_bilateral(c0: vec3<f32>, cn: vec3<f32>, cs: vec3<f32>, cw: vec3<f32>, ce: vec3<f32>,
                   cnw: vec3<f32>, cne: vec3<f32>, csw: vec3<f32>, cse: vec3<f32>, cleanup: f32) -> vec3<f32> {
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
  return (c0 + cn * wn + cs * ws + cw * ww + ce * we + cnw * wnw + cne * wne + csw * wsw + cse * wse) / wsum;
}

// Deblock on the 8-pixel source grid, vertical and horizontal edges.
fn clean_deblock(col_in: vec3<f32>, ip: vec2<i32>, mx: vec2<i32>, c0: vec3<f32>, cn: vec3<f32>, cs: vec3<f32>,
                 cw: vec3<f32>, ce: vec3<f32>, cleanup: f32) -> vec3<f32> {
  let ds = min(1.0, cleanup * 1.5);
  let cw2 = ext_load(ip + vec2<i32>(-2, 0), mx);
  let ce2 = ext_load(ip + vec2<i32>(2, 0), mx);
  let cn2 = ext_load(ip + vec2<i32>(0, -2), mx);
  let cs2 = ext_load(ip + vec2<i32>(0, 2), mx);
  var col = col_in;
  col = col + deblock_axis(ip.x & 7, cw2, cw, ce, ce2, c0, ds);
  col = col + deblock_axis(ip.y & 7, cn2, cn, cs, cs2, c0, ds);
  return clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Temporal denoise: blend toward the previous cleaned frame where luma barely changed.
fn clean_temporal(col: vec3<f32>, op: vec2<i32>, cleanup: f32) -> vec3<f32> {
  let prev = textureLoad(prevTex, op, 0).rgb;
  let dl = abs(luma709(col) - luma709(prev));
  let w = cleanup * 0.6 * (1.0 - smoothstep(2.0 / 255.0, 8.0 / 255.0, dl));
  return mix(col, prev, w);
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

  var col = clean_bilateral(c0, cn, cs, cw, ce, cnw, cne, csw, cse, cleanup);
  col = clean_deblock(col, ip, mx, c0, cn, cs, cw, ce, cleanup);
  if (P.adapt.z < 0.5) {
    col = clean_temporal(col, op, cleanup);
  }
  return vec4<f32>(col, 1.0);
}

// FSR1 EASU (Edge Adaptive Spatial Upsampling) port (AMD FidelityFX FSR 1, MIT, see shared/LICENSE-FSR1).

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

// Where an output pixel reads the source, for the upscalers that take a 4x4 (or 3x4) neighbourhood of it.
struct SrcFetch {
  uv: vec2<f32>,
  // Fraction within the texel, and the texel's integer position and the last valid one, for src_load.
  pp: vec2<f32>,
  fp: vec2<i32>,
  mx: vec2<i32>,
  // The output is larger than the source, so the upscaler runs; otherwise the source passes through.
  upscaled: bool,
}

fn src_fetch(pos: vec4<f32>) -> SrcFetch {
  let sdim = src_dims();
  let rectSize = P.srcRect.zw - P.srcRect.xy;
  let dstSize = P.dstRect.zw;
  // pos.xy is the pixel center in the intermediate texture (which is dstSize pixels).
  let uv = P.srcRect.xy + (pos.xy / dstSize) * rectSize;
  let upscale = (dstSize.x > rectSize.x * sdim.x * 1.001) || (dstSize.y > rectSize.y * sdim.y * 1.001);
  // Source position in texel-center space.
  let sp = uv * sdim - vec2<f32>(0.5);
  let base = floor(sp);
  return SrcFetch(uv, sp - base, vec2<i32>(base), vec2<i32>(sdim) - vec2<i32>(1), P.flags.x > 0.5 && upscale);
}

// The source unscaled: the cleaned frame when clean-up ran, else the video.
fn src_passthrough(uv: vec2<f32>) -> vec4<f32> {
  if (use_clean()) {
    return vec4<f32>(textureSampleBaseClampToEdge(cleanTex, samp, uv).rgb, 1.0);
  }
  return vec4<f32>(ext_sample(uv), 1.0);
}

fn easu_core(pos: vec4<f32>) -> vec4<f32> {
  let sf = src_fetch(pos);
  if (!sf.upscaled) {
    return src_passthrough(sf.uv);
  }
  let pp = sf.pp;
  let fp = sf.fp;
  let mx = sf.mx;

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

@fragment
fn fs_easu(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  return easu_core(pos);
}


// Doubled luma at integer 2x coordinates (depth-to-space of aiOut), clamped to the image.
fn ai_y2(p: vec2<i32>, mx2: vec2<i32>) -> f32 {
  let q = clamp(p, vec2<i32>(0), mx2);
  let t = textureLoad(aiOut, q >> vec2<u32>(1u), 0);
  return clamp(t[(q.y & 1) * 2 + (q.x & 1)], 0.0, 1.0);
}

// fs_easu followed by the AI luma swap: result = base + (Y_ai - luma(base)), i.e. the AI luma with the base's chroma.
@fragment
fn fs_easu_ai(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let base = easu_core(pos).rgb;
  let sdim = src_dims();
  let rectSize = P.srcRect.zw - P.srcRect.xy;
  let uv = P.srcRect.xy + (pos.xy / P.dstRect.zw) * rectSize;
  let s2 = uv * sdim * 2.0 - vec2<f32>(0.5);
  let b2 = floor(s2);
  let fr = s2 - b2;
  let ib = vec2<i32>(b2);
  let mx2 = vec2<i32>(sdim) * 2 - vec2<i32>(1);
  let y2 = mix(
    mix(ai_y2(ib, mx2), ai_y2(ib + vec2<i32>(1, 0), mx2), fr.x),
    mix(ai_y2(ib + vec2<i32>(0, 1), mx2), ai_y2(ib + vec2<i32>(1, 1), mx2), fr.x),
    fr.y);
  let outc = clamp(base + vec3<f32>(y2 - luma709(base)), vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(outc, 1.0);
}

// Final pass helpers.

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

// FSR1 RCAS (Robust Contrast Adaptive Sharpening) with limiter and noise detection (AMD FidelityFX FSR 1, MIT, see shared/LICENSE-FSR1).
//    b
//  d e f
//    h
fn rcas(b: vec3<f32>, d: vec3<f32>, e: vec3<f32>, f: vec3<f32>, h: vec3<f32>, amount: f32) -> vec3<f32> {
  let bL = easu_luma(b);
  let dL = easu_luma(d);
  let eL = easu_luma(e);
  let fL = easu_luma(f);
  let hL = easu_luma(h);

  let mxL = max(max(max(bL, dL), eL), max(fL, hL));
  let mnL = min(min(min(bL, dL), eL), min(fL, hL));
  var nz = 0.25 * bL + 0.25 * dL + 0.25 * fL + 0.25 * hL - eL;
  nz = clamp(abs(nz) / max(mxL - mnL, 1e-5), 0.0, 1.0);
  nz = -0.5 * nz + 1.0;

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

// Oklab -> linear sRGB with out-of-gamut colours pulled in along chroma (hue and lightness kept) instead of clamping each channel,
// which would shift the hue. Uniformly scaling L and chroma together never leaves the gamut, so only the saturation / highlight
// chroma boost can get here; the bisection runs only for those pixels.
fn gamut_fit(lab: vec3<f32>) -> vec3<f32> {
  let rgb = oklab_to_linear(lab);
  if (min(rgb.r, min(rgb.g, rgb.b)) >= 0.0) {
    return rgb;
  }
  var lo = 0.0;
  var hi = 1.0;
  for (var i = 0; i < 8; i = i + 1) {
    let mid = 0.5 * (lo + hi);
    let c = oklab_to_linear(vec3<f32>(lab.x, lab.y * mid, lab.z * mid));
    if (min(c.r, min(c.g, c.b)) >= 0.0) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return max(oklab_to_linear(vec3<f32>(lab.x, lab.y * lo, lab.z * lo)), vec3<f32>(0.0));
}

// Chroma-preserving grade + inverse tone map in Oklab. Chromium maps canvas 1.0 to the OS
// SDR white level, so paper white stays at 1.0 and the headroom is peak / paperWhite.
// Luminance is reshaped (shadow gamma, then one fixed highlight expansion) and the resulting ratio scales
// Oklab L and chroma so hue and saturation survive.
// The expansion was fitted to the luma response of a reference SDR-to-HDR filter at 800 nits (paper white 170 and 216):
//   gain = 1 + strength * (a1 * y^2.8 + (headroom - 1 - a1) * y^12), a1 = min(2.3, headroom - 1)
// The first term does not grow with the headroom; the second is a short final rise that reaches the peak at SDR white.
// Adaptive HDR (0 = off, no scene analysis) eases the whole expansion by up to 50% when a large share of the picture is flat,
// near-white and not strongly coloured (white or cream pages, slides, UI), so those do not all jump to peak brightness. Natural bright scenes are not eased. It never
// expands more than the fixed curve.
// Luma gain of the grade + inverse tone map for a pixel of linear luma y (shadow gamma, then the highlight expansion).
fn tone_ratio(y: f32, hdrActive: bool) -> f32 {
  let strength = P.tone.z;
  let ys = pow(max(y, 0.0), P.grade.y);
  var yo = ys;
  if (hdrActive) {
    let maxHeadroom = max(P.tone.y / max(P.tone.x, 80.0), 1.0);
    // Scene adaptation weight: 0 when adaptive HDR is off or the stats are not valid yet.
    let ad = P.adapt.x * stats[1].x;
    let easing = 1.0 - 0.5 * ad * smoothstep(0.15, 0.5, stats[1].y);
    let a1 = min(2.3, maxHeadroom - 1.0);
    let yc = max(ys, 1e-6);
    yo = ys * (1.0 + strength * easing * (a1 * pow(yc, 2.8000000000235) + (maxHeadroom - 1.0 - a1) * pow(yc, 12.0000000000403)));
  }
  return yo / max(y, 1e-5);
}

// Oklab chroma factor: the saturation setting, plus a highlight chroma boost while HDR is active.
fn tone_chroma(y: f32, hdrActive: bool) -> f32 {
  var chroma = P.tone.w;
  if (hdrActive) {
    chroma = chroma + 0.18 * smoothstep(0.4, 1.0, y) * P.tone.z;
  }
  return chroma;
}

fn grade_and_tonemap(lin: vec3<f32>, hdrActive: bool) -> vec3<f32> {
  let y = dot(lin, vec3<f32>(0.2126, 0.7152, 0.0722));
  let ratio = tone_ratio(y, hdrActive);
  let k = pow(max(ratio, 1e-5), 1.0 / 3.0);
  let chroma = tone_chroma(y, hdrActive);
  var lab = linear_to_oklab(lin);
  lab = vec3<f32>(lab.x * k, lab.y * k * chroma, lab.z * k * chroma);
  return gamut_fit(lab);
}

// The chroma-adjusted, gamut-fitted colour before the luma gain: grade_and_tonemap(lin) = max(tone_ratio, 1e-5) * tone_color(lin).
// Scaling Oklab by k scales linear RGB by k^3 = ratio and leaves the sign test (and so the chroma bisection) of gamut_fit unchanged.
// tone_color depends only on the colour, the saturation, the strength and the HDR flag (not on the scene adaptation, headroom or shadow gamma),
// so the web host tabulates it in a 3D LUT that is rebuilt only when those change (prelude_web.wgsl).
fn tone_color(lin: vec3<f32>, hdrActive: bool) -> vec3<f32> {
  let y = dot(lin, vec3<f32>(0.2126, 0.7152, 0.0722));
  let chroma = tone_chroma(y, hdrActive);
  let lab = linear_to_oklab(lin);
  return gamut_fit(vec3<f32>(lab.x, lab.y * chroma, lab.z * chroma));
}

// De-band tuning: the luma-similarity threshold in 8-bit codes, how far bright pixels widen it, and the span over which the
// wide ring and the sharpen back-off fade in.
const DEBAND_BASE_CODES = 2.5;
const DEBAND_HI_SPAN = 12.5;

// The de-band threshold in 8-bit codes for a pixel of luma `eL`. The highlight expansion is steepest near white, so codec
// block steps there are amplified many times over: widen the threshold (up to ~4x) on bright pixels while HDR is active.
// Real edges are far above even the widened threshold.
fn deband_threshold_codes(eL: f32) -> f32 {
  var thrCodes = DEBAND_BASE_CODES;
  if (P.flags.y > 0.5 && P.flags.z > 0.5) {
    thrCodes = thrCodes * (1.0 + 5.0 * smoothstep(1.3, 1.8, eL) * clamp(P.tone.z + 0.25, 0.0, 1.0));
  }
  return thrCodes;
}

// Codec mosquito noise on flat bright areas forms blobs several pixels wide, which the 5-tap kernel cannot average
// out. On bright pixels, also gather a wider ring (radius 2, 4 and 6) with the same luma-similarity weights, and blend
// it in by `hiW`.
fn deband_wide(ip: vec2<i32>, mx: vec2<i32>, e: vec3<f32>, eL: f32, invThr: f32, hiW: f32) -> vec3<f32> {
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
  return mix(e, ew, min(1.0, hiW * 1.5));
}

// How strongly to dither a pixel (1 = full). The highlight expansion that follows is steepest near white and would amplify the
// noise there, so it fades out on bright pixels while HDR is active.
fn dither_amplitude(col: vec3<f32>) -> f32 {
  if (P.flags.y > 0.5 && P.flags.z > 0.5) {
    return 1.0 - 0.8 * smoothstep(0.55, 0.9, luma709(col));
  }
  return 1.0;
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
  let thrCodes = deband_threshold_codes(eL);
  let invThr = 0.5 * 255.0 / thrCodes;
  let wb = clamp(1.0 - abs(easu_luma(b) - eL) * invThr, 0.0, 1.0);
  let wd = clamp(1.0 - abs(easu_luma(d) - eL) * invThr, 0.0, 1.0);
  let wf = clamp(1.0 - abs(easu_luma(f) - eL) * invThr, 0.0, 1.0);
  let wh = clamp(1.0 - abs(easu_luma(h) - eL) * invThr, 0.0, 1.0);
  var e = (e0 + b * wb + d * wd + f * wf + h * wh) / (1.0 + wb + wd + wf + wh);
  let hiW = clamp((thrCodes - DEBAND_BASE_CODES) / DEBAND_HI_SPAN, 0.0, 1.0);
  if (thrCodes > DEBAND_BASE_CODES + 0.1) {
    e = deband_wide(ip, mx, e, eL, invThr, hiW);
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
  let ditherAmp = dither_amplitude(col);
  col = clamp(col + vec3<f32>(ditherAmp * (n1 + n2 - 1.0) / 255.0), vec3<f32>(0.0), vec3<f32>(1.0));

  // Black floor: remove the video pedestal.
  let bf = P.grade.x;
  col = max((col - vec3<f32>(bf)) / (1.0 - bf), vec3<f32>(0.0));

  let hdrActive = P.flags.y > 0.5 && P.flags.z > 0.5;
  var outc = tone_tail(col, hdrActive);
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

// Scene analysis (compute): share of a 64x36 grid of the intermediate that is flat, near-white and not strongly coloured (UI-style white)
// (pages, slides, subtitle boxes), then smoothed. Natural bright areas (sky, clouds, a white car) are textured or tinted
// and mostly fail the tests, so Adaptive HDR leaves them on the plain curve.

var<workgroup> lcount: atomic<u32>;

@compute @workgroup_size(64)
fn cs_hist(@builtin(local_invocation_id) lid: vec3<u32>) {
  if (lid.x == 0u) {
    atomicStore(&lcount, 0u);
  }
  workgroupBarrier();
  let idim = textureDimensions(midTex);
  let dims = vec2<f32>(idim);
  let mx = vec2<i32>(idim) - vec2<i32>(1);
  var found = 0u;
  for (var gy = 0u; gy < 36u; gy = gy + 1u) {
    // 4 taps per grid cell (quarter-cell offsets). The cell counts when all 4 are bright (luma >= 0.93), within 0.02 of each
    // other in luma (flat) and the mean colour is not strongly coloured (channel spread <= 0.3: white, cream and paper pass, saturated colours do not).
    var ymin = 1.0;
    var ymax = 0.0;
    var mean = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
      let o = vec2<f32>(select(-0.25, 0.25, (k & 1u) != 0u), select(-0.25, 0.25, (k & 2u) != 0u));
      let uv = (vec2<f32>(f32(lid.x), f32(gy)) + vec2<f32>(0.5) + o) / vec2<f32>(64.0, 36.0);
      let ip = clamp(vec2<i32>(uv * dims), vec2<i32>(0), mx);
      let c = textureLoad(midTex, ip, 0).rgb;
      let yl = clamp(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
      ymin = min(ymin, yl);
      ymax = max(ymax, yl);
      mean = mean + 0.25 * c;
    }
    let spread = max(mean.r, max(mean.g, mean.b)) - min(mean.r, min(mean.g, mean.b));
    if (ymin >= 0.93 && ymax - ymin <= 0.02 && spread <= 0.3) {
      found = found + 1u;
    }
  }
  atomicAdd(&lcount, found);
  workgroupBarrier();
  if (lid.x == 0u) {
    atomicAdd(&hist[0], atomicLoad(&lcount));
  }
}

@compute @workgroup_size(1)
fn cs_stats() {
  let share = f32(atomicExchange(&hist[0], 0u)) / 2304.0;
  let prev = statsRW[1].y;
  let valid = statsRW[1].x;
  // Time-based smoothing (tau 0.2 s, equals the old 0.08 per frame at 60 fps) so the response does not depend on the frame rate.
  var alpha = 0.08;
  if (P.grade.z > 0.0) {
    alpha = 1.0 - exp(-clamp(P.grade.z, 0.0, 0.25) / 0.2);
  }
  var out = mix(prev, share, alpha);
  // Snap on the first run, after a reset, and on scene cuts.
  if (valid < 0.5 || P.adapt.w > 0.5 || abs(share - prev) > 0.25) {
    out = share;
  }
  statsRW[1] = vec4<f32>(1.0, out, 0.0, 0.0);
}
