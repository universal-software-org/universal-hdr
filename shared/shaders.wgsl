// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Universal HDR + VSR shaders.
// Pass A (fs_easu): external video texture -> rgba16float intermediate (gamma space), FSR1 EASU, Lanczos3 or bilinear.
// Compute (cs_hist, cs_stats, optional): intermediate -> share of flat, near-white, not strongly coloured cells -> smoothed scene stats used by Adaptive HDR.
// Lite (MicroSR) with shader-f16, instead of pass A and B: fs_ycc_prepass, the luma network (micro.ts) -> destination-size luma, and fs_final_micro.
// Optional AI upscaler, instead of pass A and B: fs_ycc_prepass (source -> YCbCr at source size), a small CNN on the luma (fs_ai_*, see
// shared/ai/models.json) -> 2x luma, and fs_final_ai, which puts the source's chroma back and does pass B's work straight from those two.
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
  // x: adaptive HDR strength (0..1), y and z unused (they were the source clean-up strength and its reset flag),
  // w: 1 = snap scene stats to the current frame.
  adapt: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var samp: sampler;
// binding(2) srcTex and the src_raw_dims / ext_load / ext_sample helpers come from the host prelude.
@group(0) @binding(3) var midTex: texture_2d<f32>;
// AI upscaler only: the source as BT.709 YCbCr (fs_ycc_prepass, rgb10a2unorm, source size). The network reads the luma (.r) and fs_final_ai the
// chroma (.gb), so the video texture is read once per source pixel.
@group(0) @binding(5) var prepassTex: texture_2d<f32>;
// Zero chroma as stored in prepassTex: exactly representable in 10 bits, so grey stays grey.
const YCC_NEUTRAL: f32 = 512.0 / 1023.0;
// Scene stats written by cs_stats: [1].x = valid flag, [1].y = smoothed share of the picture that is flat, near-white and not strongly coloured
// (UI-style white: pages, slides, subtitle boxes); [0] is unused.
@group(0) @binding(4) var<storage, read> stats: array<vec4<f32>, 2>;
@group(0) @binding(7) var<storage, read_write> hist: array<atomic<u32>, 64>;
@group(0) @binding(8) var<storage, read_write> statsRW: array<vec4<f32>, 2>;

// uv covers the render target, 0..1 from its top left, whatever its size. Only fs_ycc_prepass reads it.
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  // NDC y points up, texture v down.
  return VsOut(vec4<f32>(p[vi], 0.0, 1.0), p[vi] * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5));
}

fn luma709(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// FSR1 EASU (Edge Adaptive Spatial Upsampling) port (AMD FidelityFX FSR 1, MIT, see shared/LICENSE-FSR1).

fn src_dims() -> vec2<f32> {
  return vec2<f32>(src_raw_dims());
}

fn src_load(fp: vec2<i32>, o: vec2<i32>, mx: vec2<i32>) -> vec3<f32> {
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

// The source unscaled.
fn src_passthrough(uv: vec2<f32>) -> vec4<f32> {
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

// The source at its own size as BT.709 YCbCr (chroma offset by YCC_NEUTRAL): one filtered read of the video texture per source pixel.
// By uv, not pos / src_dims(): the decoded frame can for a moment differ in size from the target (videoWidth changing first in a
// rendition switch), and the whole of it must still cover the whole target.
@fragment
fn fs_ycc_prepass(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  let c = ext_sample(uv);
  let y = luma709(c);
  let cb = (c.b - y) / 1.8556 + YCC_NEUTRAL;
  let cr = (c.r - y) / 1.5748 + YCC_NEUTRAL;
  return vec4<f32>(y, cb, cr, 1.0);
}

// Set by fs_final_ai_r16: aiOut is then the doubled luma itself (r16float, twice the source size, clamped by the network) and the
// texture unit filters it; otherwise it holds the four samples of each source pixel in one texel.
var<private> aiOutIsLuma: bool = false;

// The doubled luma, bilinearly, at `local` (destination pixels). Positions outside the picture repeat its edge.
fn ai_y2_sample(local: vec2<f32>) -> f32 {
  let sdim = textureDimensions(prepassTex);
  let rectSize = P.srcRect.zw - P.srcRect.xy;
  let p = clamp(local, vec2<f32>(0.5), P.dstRect.zw - vec2<f32>(0.5));
  let uv = P.srcRect.xy + (p / P.dstRect.zw) * rectSize;
  if (aiOutIsLuma) {
    // Half a texel of the 2x picture in from its edges.
    let inset = vec2<f32>(0.25) / vec2<f32>(sdim);
    return textureSampleLevel(aiOut, samp, clamp(uv, inset, vec2<f32>(1.0) - inset), 0.0).r;
  }
  let s2 = uv * vec2<f32>(sdim) * 2.0 - vec2<f32>(0.5);
  let b2 = floor(s2);
  let fr = s2 - b2;
  let ib = vec2<i32>(b2);
  let mx2 = vec2<i32>(sdim) * 2 - vec2<i32>(1);
  return mix(
    mix(ai_y2(ib, mx2), ai_y2(ib + vec2<i32>(1, 0), mx2), fr.x),
    mix(ai_y2(ib + vec2<i32>(0, 1), mx2), ai_y2(ib + vec2<i32>(1, 1), mx2), fr.x),
    fr.y);
}

// The AI luma at `local` with the chroma offset `ch` (RGB minus luma).
fn ai_rgb(local: vec2<f32>, ch: vec3<f32>) -> vec3<f32> {
  return clamp(vec3<f32>(ai_y2_sample(local)) + ch, vec3<f32>(0.0), vec3<f32>(1.0));
}

// The source's chroma (RGB minus luma) at `local`, bilinearly from the prepass.
fn chroma_at(local: vec2<f32>) -> vec3<f32> {
  let uv = P.srcRect.xy + (local / P.dstRect.zw) * (P.srcRect.zw - P.srcRect.xy);
  let cbcr = textureSampleLevel(prepassTex, samp, uv, 0.0).gb - vec2<f32>(YCC_NEUTRAL);
  return vec3<f32>(1.5748 * cbcr.y, (-0.2126 * 1.5748 * cbcr.y - 0.0722 * 1.8556 * cbcr.x) / 0.7152, 1.8556 * cbcr.x);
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

// Bilateral de-band: neighbours are weighted by luma similarity to the center and drop to zero
// at ~2.5/255 (8-bit codes), so 1-2 code band steps are smoothed while real edges stay intact.
// easu_luma spans 0..2, hence the 0.5 in invThr to normalize the difference to 0..1.
fn deband_cross(e0: vec3<f32>, b: vec3<f32>, d: vec3<f32>, f: vec3<f32>, h: vec3<f32>, eL: f32, invThr: f32) -> vec3<f32> {
  let wb = clamp(1.0 - abs(easu_luma(b) - eL) * invThr, 0.0, 1.0);
  let wd = clamp(1.0 - abs(easu_luma(d) - eL) * invThr, 0.0, 1.0);
  let wf = clamp(1.0 - abs(easu_luma(f) - eL) * invThr, 0.0, 1.0);
  let wh = clamp(1.0 - abs(easu_luma(h) - eL) * invThr, 0.0, 1.0);
  return (e0 + b * wb + d * wd + f * wf + h * wh) / (1.0 + wb + wd + wf + wh);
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

// The stochastic wide ring: 4 symmetric taps at a per-pixel hashed angle and radius (2..6), as two offsets to add and subtract.
// Symmetric opposing pairs keep linear ramps unbiased while covering the full ring.
fn deband_ring(pos: vec2<f32>) -> mat2x2<f32> {
  let ang = hash12(pos + vec2<f32>(31.0, 73.0)) * 6.2831853;
  let r1 = 2.0 + 4.0 * hash12(pos + vec2<f32>(97.0, 13.0));
  let r2 = 2.0 + 4.0 * hash12(pos + vec2<f32>(41.0, 89.0));
  let ca = cos(ang);
  let sa = sin(ang);
  return mat2x2<f32>(round(vec2<f32>(ca, sa) * r1), round(vec2<f32>(-sa, ca) * r2));
}

fn deband_blend(c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>, e: vec3<f32>, eL: f32, invThr: f32, hiW: f32) -> vec3<f32> {
  let w0 = clamp(1.0 - abs(easu_luma(c0) - eL) * invThr, 0.0, 1.0);
  let w1 = clamp(1.0 - abs(easu_luma(c1) - eL) * invThr, 0.0, 1.0);
  let w2 = clamp(1.0 - abs(easu_luma(c2) - eL) * invThr, 0.0, 1.0);
  let w3 = clamp(1.0 - abs(easu_luma(c3) - eL) * invThr, 0.0, 1.0);
  let ew = (e + c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / (1.0 + w0 + w1 + w2 + w3);
  return mix(e, ew, min(1.0, hiW * 1.5));
}

// Direct-path wide de-band: the ring in source texels, instead of 20 fixed texture_external loads (each of which runs NV12->RGB).
fn deband_wide_direct(fp: vec2<i32>, mx: vec2<i32>, pos: vec2<f32>, e: vec3<f32>, eL: f32, invThr: f32, hiW: f32) -> vec3<f32> {
  let ring = deband_ring(pos);
  let d1 = vec2<i32>(ring[0]);
  let d2 = vec2<i32>(ring[1]);
  return deband_blend(ext_load(fp + d1, mx), ext_load(fp - d1, mx), ext_load(fp + d2, mx), ext_load(fp - d2, mx), e, eL, invThr, hiW);
}

// The same ring for the AI final pass, in destination pixels, of the AI luma with the center's chroma.
fn deband_wide_ai(local: vec2<f32>, pos: vec2<f32>, ch: vec3<f32>, e: vec3<f32>, eL: f32, invThr: f32, hiW: f32) -> vec3<f32> {
  let ring = deband_ring(pos);
  return deband_blend(ai_rgb(local + ring[0], ch), ai_rgb(local - ring[0], ch), ai_rgb(local + ring[1], ch), ai_rgb(local - ring[1], ch), e, eL, invThr, hiW);
}

// aiOut holds the upscaled luma of the picture itself here, one texel per destination pixel (micro.ts): texel `ip` with the chroma offset `ch`.
fn micro_rgb(ip: vec2<i32>, mx: vec2<i32>, ch: vec3<f32>) -> vec3<f32> {
  return clamp(vec3<f32>(textureLoad(aiOut, clamp(ip, vec2<i32>(0), mx), 0).r) + ch, vec3<f32>(0.0), vec3<f32>(1.0));
}

// The same ring for MicroSR's final pass.
fn deband_wide_micro(ip: vec2<i32>, mx: vec2<i32>, pos: vec2<f32>, ch: vec3<f32>, e: vec3<f32>, eL: f32, invThr: f32, hiW: f32) -> vec3<f32> {
  let ring = deband_ring(pos);
  let d1 = vec2<i32>(ring[0]);
  let d2 = vec2<i32>(ring[1]);
  return deband_blend(micro_rgb(ip + d1, mx, ch), micro_rgb(ip - d1, mx, ch), micro_rgb(ip + d2, mx, ch), micro_rgb(ip - d2, mx, ch), e, eL, invThr, hiW);
}

// RCAS of a final pass, when upscaling and the sharpness setting ask for it.
fn sharpen(b: vec3<f32>, d: vec3<f32>, e: vec3<f32>, f: vec3<f32>, h: vec3<f32>, eL: f32, hiW: f32) -> vec3<f32> {
  let sharp = P.flags.w;
  if (P.flags.x > 0.5 && sharp > 0.001) {
    let amount = exp2(-(1.0 - sharp) * 2.0) * min(1.0, sharp * 20.0);
    // RCAS works on the raw neighbours and would re-sharpen the noise just smoothed away: back it off on flat bright areas.
    let rg = max(max(easu_luma(b), easu_luma(d)), max(max(easu_luma(f), easu_luma(h)), eL))
      - min(min(easu_luma(b), easu_luma(d)), min(min(easu_luma(f), easu_luma(h)), eL));
    let flat = 1.0 - smoothstep(0.03, 0.12, rg);
    return rcas(b, d, e, f, h, amount * (1.0 - 0.9 * hiW * flat));
  }
  return e;
}

// How strongly to dither a pixel (1 = full). The highlight expansion that follows is steepest near white and would amplify the
// noise there, so it fades out on bright pixels while HDR is active.
fn dither_amplitude(col: vec3<f32>) -> f32 {
  if (P.flags.y > 0.5 && P.flags.z > 0.5) {
    return 1.0 - 0.8 * smoothstep(0.55, 0.9, luma709(col));
  }
  return 1.0;
}

// Shared tail of fs_final and fs_final_direct: dither, black floor, tone map and canvas encoding.
fn final_finish(col_in: vec3<f32>, pos: vec2<f32>) -> vec4<f32> {
  // Triangular-PDF dither, +-1 LSB of 8-bit, in gamma space.
  let n1 = hash12(pos);
  let n2 = hash12(pos + vec2<f32>(17.0, 59.0));
  let ditherAmp = dither_amplitude(col_in);
  var col = clamp(col_in + vec3<f32>(ditherAmp * (n1 + n2 - 1.0) / 255.0), vec3<f32>(0.0), vec3<f32>(1.0));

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

  let eL = easu_luma(e0);
  let thrCodes = deband_threshold_codes(eL);
  let invThr = 0.5 * 255.0 / thrCodes;
  var e = deband_cross(e0, b, d, f, h, eL, invThr);
  let hiW = clamp((thrCodes - DEBAND_BASE_CODES) / DEBAND_HI_SPAN, 0.0, 1.0);
  if (thrCodes > DEBAND_BASE_CODES + 0.1) {
    e = deband_wide(ip, mx, e, eL, invThr, hiW);
  }

  return final_finish(sharpen(b, d, e, f, h, eL, hiW), pos.xy);
}

// The AI upscaler's final pass: the doubled luma resampled to the destination with the source's chroma, then fs_final's de-band (the wide ring
// as in fs_final_direct), RCAS and tail.
fn final_ai(pos: vec4<f32>) -> vec4<f32> {
  let local = pos.xy - P.dstRect.xy;
  if (local.x < 0.0 || local.y < 0.0 || local.x >= P.dstRect.z || local.y >= P.dstRect.w) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  let ch = chroma_at(local);

  let e0 = ai_rgb(local, ch);
  let b = ai_rgb(local + vec2<f32>(0.0, -1.0), ch);
  let d = ai_rgb(local + vec2<f32>(-1.0, 0.0), ch);
  let f = ai_rgb(local + vec2<f32>(1.0, 0.0), ch);
  let h = ai_rgb(local + vec2<f32>(0.0, 1.0), ch);

  let eL = easu_luma(e0);
  let thrCodes = deband_threshold_codes(eL);
  let invThr = 0.5 * 255.0 / thrCodes;
  var e = deband_cross(e0, b, d, f, h, eL, invThr);
  let hiW = clamp((thrCodes - DEBAND_BASE_CODES) / DEBAND_HI_SPAN, 0.0, 1.0);
  if (thrCodes > DEBAND_BASE_CODES + 0.1) {
    e = deband_wide_ai(local, pos.xy, ch, e, eL, invThr, hiW);
  }

  return final_finish(sharpen(b, d, e, f, h, eL, hiW), pos.xy);
}

@fragment
fn fs_final_ai(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  return final_ai(pos);
}

// final_ai from the r16float 2x luma that the compute network writes where the device can (`texture-formats-tier1`).
@fragment
fn fs_final_ai_r16(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  aiOutIsLuma = true;
  return final_ai(pos);
}

// MicroSR's final pass (f16 path, micro.ts): the upscaled luma, loaded 1:1, with the source's chroma, then as final_ai.
@fragment
fn fs_final_micro(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let local = pos.xy - P.dstRect.xy;
  if (local.x < 0.0 || local.y < 0.0 || local.x >= P.dstRect.z || local.y >= P.dstRect.w) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  let ip = vec2<i32>(floor(local));
  let mx = vec2<i32>(textureDimensions(aiOut)) - vec2<i32>(1);
  let ch = chroma_at(local);
  let e0 = micro_rgb(ip, mx, ch);
  let b = micro_rgb(ip + vec2<i32>(0, -1), mx, ch);
  let d = micro_rgb(ip + vec2<i32>(-1, 0), mx, ch);
  let f = micro_rgb(ip + vec2<i32>(1, 0), mx, ch);
  let h = micro_rgb(ip + vec2<i32>(0, 1), mx, ch);

  let eL = easu_luma(e0);
  let thrCodes = deband_threshold_codes(eL);
  let invThr = 0.5 * 255.0 / thrCodes;
  var e = deband_cross(e0, b, d, f, h, eL, invThr);
  let hiW = clamp((thrCodes - DEBAND_BASE_CODES) / DEBAND_HI_SPAN, 0.0, 1.0);
  if (thrCodes > DEBAND_BASE_CODES + 0.1) {
    e = deband_wide_micro(ip, mx, pos.xy, ch, e, eL, invThr, hiW);
  }

  return final_finish(sharpen(b, d, e, f, h, eL, hiW), pos.xy);
}

// Single-pass final shader for HDR without upscaling: reads srcTex directly and avoids the intermediate rgba16float pass.
@fragment
fn fs_final_direct(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let local = pos.xy - P.dstRect.xy;
  if (local.x < 0.0 || local.y < 0.0 || local.x >= P.dstRect.z || local.y >= P.dstRect.w) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  let rectSize = P.srcRect.zw - P.srcRect.xy;
  let uv = P.srcRect.xy + (local / P.dstRect.zw) * rectSize;
  let sdim = src_dims();
  let fp = vec2<i32>(floor(uv * sdim));
  let mx = vec2<i32>(sdim) - vec2<i32>(1);

  let e0 = ext_sample(uv);
  let b = ext_load(fp + vec2<i32>(0, -1), mx);
  let d = ext_load(fp + vec2<i32>(-1, 0), mx);
  let f = ext_load(fp + vec2<i32>(1, 0), mx);
  let h = ext_load(fp + vec2<i32>(0, 1), mx);

  let eL = easu_luma(e0);
  let thrCodes = deband_threshold_codes(eL);
  let invThr = 0.5 * 255.0 / thrCodes;
  var e = deband_cross(e0, b, d, f, h, eL, invThr);
  let hiW = clamp((thrCodes - DEBAND_BASE_CODES) / DEBAND_HI_SPAN, 0.0, 1.0);
  if (thrCodes > DEBAND_BASE_CODES + 0.1) {
    e = deband_wide_direct(fp, mx, pos.xy, e, eL, invThr, hiW);
  }

  return final_finish(e, pos.xy);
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

// Tiny 128x72 thumbnail of the cropped source for direct-path Adaptive HDR scene analysis (keeps texture_external in
// fragment stage only, avoiding D3D12 compute+fragment external-texture hazards on some Chromium/Brave builds).
@fragment
fn fs_thumb(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let rectSize = P.srcRect.zw - P.srcRect.xy;
  let uv = P.srcRect.xy + (pos.xy / vec2<f32>(128.0, 72.0)) * rectSize;
  return vec4<f32>(ext_sample(uv), 1.0);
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
