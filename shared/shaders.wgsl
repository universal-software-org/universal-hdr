// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Universal HDR + VSR shaders.
// Pass 0 (fs_clean, optional): external video texture -> cleanTex at source resolution (temporal denoise, deblock, bilateral denoise).
// Pass A (fs_easu): external video texture (or cleanTex when clean-up is on) -> rgba16float intermediate (gamma space), FSR1 EASU, Lanczos3 or bilinear.
// Compute (cs_hist, cs_stats, optional): intermediate -> share of flat, near-white, not strongly coloured cells -> smoothed scene stats used by Adaptive HDR.
// Optional AI upscaler (fs_ai_* + fs_easu_ai): a small CNN (see shared/ai/models.json) on luma at source resolution -> 2x luma, which fs_easu_ai
// resamples to the destination and swaps in for the luma of the EASU/Lanczos result (chroma is kept).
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
  //    0 when it is 'srgb-linear' (output is linear scRGB). y: 1 = Lanczos3 upscaler instead of EASU.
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
// FSR1 EASU (Edge Adaptive Spatial Upsampling) port (AMD FidelityFX FSR 1, MIT, see shared/LICENSE-FSR1).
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

fn easu_core(pos: vec4<f32>) -> vec4<f32> {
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

@fragment
fn fs_easu(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  return easu_core(pos);
}

// AI_BEGIN (generated by scripts/gen-ai-wgsl.py; edit the generator, not this section)
// ---------------------------------------------------------------------------
// AI upscaler: small luma doublers (3x3 convs at source resolution), one set of passes per network shape in shared/ai/models.json.
//   L0 1->C | L1..Lmid C->C + ReLU | L(mid+1) C->C | L(mid+2) (L(mid+1) + L0) C->4 | depth-to-space(2) [+ bicubic(luma)] | clamp.
//   'All-ReLU' shapes (suffix a): ReLU after L0 and after every hidden layer, no long skip (same layers and cost).
// C = 8, 12 or 16 channels = 2, 3 or 4 rgba16float textures (MRT). Entry points are fs_ai_<shape>_l<k>, k = 0 .. mid + 2.
// Weights: shared/ai/*.bin (see shared/ai/README.md). AI_MAX_VEC4S in src/content/aimath.ts must
// match the array size; a smaller blob is padded.
// ---------------------------------------------------------------------------

@group(0) @binding(9) var<uniform> aiw: array<vec4<f32>, 3085>;
// Feature-map groups of the previous layer (11 .. 14) and of L0 for the skip connection (15 .. 18).
@group(0) @binding(11) var aiIn0: texture_2d<f32>;
@group(0) @binding(12) var aiIn1: texture_2d<f32>;
@group(0) @binding(13) var aiIn2: texture_2d<f32>;
@group(0) @binding(14) var aiIn3: texture_2d<f32>;
@group(0) @binding(15) var aiSkip0: texture_2d<f32>;
@group(0) @binding(16) var aiSkip1: texture_2d<f32>;
@group(0) @binding(17) var aiSkip2: texture_2d<f32>;
@group(0) @binding(18) var aiSkip3: texture_2d<f32>;
// Last layer output (4 depth-to-space components per source pixel), read by fs_easu_ai.
@group(0) @binding(19) var aiOut: texture_2d<f32>;

struct AiOut2 {
  @location(0) c0: vec4<f32>,
  @location(1) c1: vec4<f32>,
};

struct AiOut3 {
  @location(0) c0: vec4<f32>,
  @location(1) c1: vec4<f32>,
  @location(2) c2: vec4<f32>,
};

struct AiOut4 {
  @location(0) c0: vec4<f32>,
  @location(1) c1: vec4<f32>,
  @location(2) c2: vec4<f32>,
  @location(3) c3: vec4<f32>,
};

fn ai_mat(o: u32) -> mat4x4<f32> {
  return mat4x4<f32>(aiw[o], aiw[o + 1u], aiw[o + 2u], aiw[o + 3u]);
}

// Bicubic (a = -0.75, edges clamped) 2x of the source luma: the 4 depth-to-space samples of the source pixel at `fp`, read from the
// 5x5 source neighbourhood. Residual networks add their correction to this.
fn ai_bicubic(fp: vec2<i32>) -> vec4<f32> {
  let sm = vec2<i32>(src_dims()) - vec2<i32>(1);
  let r0 = array<f32, 5>(luma709(src_load(fp, vec2<i32>(-2, -2), sm)), luma709(src_load(fp, vec2<i32>(-1, -2), sm)), luma709(src_load(fp, vec2<i32>(0, -2), sm)), luma709(src_load(fp, vec2<i32>(1, -2), sm)), luma709(src_load(fp, vec2<i32>(2, -2), sm)));
  let r1 = array<f32, 5>(luma709(src_load(fp, vec2<i32>(-2, -1), sm)), luma709(src_load(fp, vec2<i32>(-1, -1), sm)), luma709(src_load(fp, vec2<i32>(0, -1), sm)), luma709(src_load(fp, vec2<i32>(1, -1), sm)), luma709(src_load(fp, vec2<i32>(2, -1), sm)));
  let r2 = array<f32, 5>(luma709(src_load(fp, vec2<i32>(-2, 0), sm)), luma709(src_load(fp, vec2<i32>(-1, 0), sm)), luma709(src_load(fp, vec2<i32>(0, 0), sm)), luma709(src_load(fp, vec2<i32>(1, 0), sm)), luma709(src_load(fp, vec2<i32>(2, 0), sm)));
  let r3 = array<f32, 5>(luma709(src_load(fp, vec2<i32>(-2, 1), sm)), luma709(src_load(fp, vec2<i32>(-1, 1), sm)), luma709(src_load(fp, vec2<i32>(0, 1), sm)), luma709(src_load(fp, vec2<i32>(1, 1), sm)), luma709(src_load(fp, vec2<i32>(2, 1), sm)));
  let r4 = array<f32, 5>(luma709(src_load(fp, vec2<i32>(-2, 2), sm)), luma709(src_load(fp, vec2<i32>(-1, 2), sm)), luma709(src_load(fp, vec2<i32>(0, 2), sm)), luma709(src_load(fp, vec2<i32>(1, 2), sm)), luma709(src_load(fp, vec2<i32>(2, 2), sm)));
  let h0_0 = -0.035156250 * r0[0] + 0.261718750 * r0[1] + 0.878906250 * r0[2] + -0.105468750 * r0[3];
  let h1_0 = -0.105468750 * r0[1] + 0.878906250 * r0[2] + 0.261718750 * r0[3] + -0.035156250 * r0[4];
  let h0_1 = -0.035156250 * r1[0] + 0.261718750 * r1[1] + 0.878906250 * r1[2] + -0.105468750 * r1[3];
  let h1_1 = -0.105468750 * r1[1] + 0.878906250 * r1[2] + 0.261718750 * r1[3] + -0.035156250 * r1[4];
  let h0_2 = -0.035156250 * r2[0] + 0.261718750 * r2[1] + 0.878906250 * r2[2] + -0.105468750 * r2[3];
  let h1_2 = -0.105468750 * r2[1] + 0.878906250 * r2[2] + 0.261718750 * r2[3] + -0.035156250 * r2[4];
  let h0_3 = -0.035156250 * r3[0] + 0.261718750 * r3[1] + 0.878906250 * r3[2] + -0.105468750 * r3[3];
  let h1_3 = -0.105468750 * r3[1] + 0.878906250 * r3[2] + 0.261718750 * r3[3] + -0.035156250 * r3[4];
  let h0_4 = -0.035156250 * r4[0] + 0.261718750 * r4[1] + 0.878906250 * r4[2] + -0.105468750 * r4[3];
  let h1_4 = -0.105468750 * r4[1] + 0.878906250 * r4[2] + 0.261718750 * r4[3] + -0.035156250 * r4[4];
  return vec4<f32>(-0.035156250 * h0_0 + 0.261718750 * h0_1 + 0.878906250 * h0_2 + -0.105468750 * h0_3,
    -0.035156250 * h1_0 + 0.261718750 * h1_1 + 0.878906250 * h1_2 + -0.105468750 * h1_3,
    -0.105468750 * h0_1 + 0.878906250 * h0_2 + 0.261718750 * h0_3 + -0.035156250 * h0_4,
    -0.105468750 * h1_1 + 0.878906250 * h1_2 + 0.261718750 * h1_3 + -0.035156250 * h1_4);
}

// ---- 8 channels ----
fn ai_l0_8(pos: vec4<f32>, relu: bool) -> AiOut2 {
  let mx = vec2<i32>(src_dims()) - vec2<i32>(1);
  let fp = vec2<i32>(pos.xy);
  var a0 = aiw[18u];
  var a1 = aiw[19u];
  {
    let y = luma709(src_load(fp, vec2<i32>(-1, -1), mx));
    a0 = a0 + aiw[0u] * y;
    a1 = a1 + aiw[9u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(0, -1), mx));
    a0 = a0 + aiw[1u] * y;
    a1 = a1 + aiw[10u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(1, -1), mx));
    a0 = a0 + aiw[2u] * y;
    a1 = a1 + aiw[11u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(-1, 0), mx));
    a0 = a0 + aiw[3u] * y;
    a1 = a1 + aiw[12u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(0, 0), mx));
    a0 = a0 + aiw[4u] * y;
    a1 = a1 + aiw[13u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(1, 0), mx));
    a0 = a0 + aiw[5u] * y;
    a1 = a1 + aiw[14u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(-1, 1), mx));
    a0 = a0 + aiw[6u] * y;
    a1 = a1 + aiw[15u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(0, 1), mx));
    a0 = a0 + aiw[7u] * y;
    a1 = a1 + aiw[16u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(1, 1), mx));
    a0 = a0 + aiw[8u] * y;
    a1 = a1 + aiw[17u] * y;
  }
  if (relu) {
    a0 = max(a0, vec4<f32>(0.0));
    a1 = max(a1, vec4<f32>(0.0));
  }
  return AiOut2(a0, a1);
}

// One 8->8 3x3 conv layer whose weights start at `base` (vec4 index).
fn ai_hidden_8(pos: vec4<f32>, base: u32, relu: bool) -> AiOut2 {
  let fp = vec2<i32>(pos.xy);
  let mx = vec2<i32>(textureDimensions(aiIn0)) - vec2<i32>(1);
  var a0 = aiw[base + 144u];
  var a1 = aiw[base + 145u];
  {
    let p = clamp(fp + vec2<i32>(-1, -1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    a0 = a0 + ai_mat(base + 0u) * i0;
    a0 = a0 + ai_mat(base + 36u) * i1;
    a1 = a1 + ai_mat(base + 72u) * i0;
    a1 = a1 + ai_mat(base + 108u) * i1;
  }
  {
    let p = clamp(fp + vec2<i32>(0, -1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    a0 = a0 + ai_mat(base + 4u) * i0;
    a0 = a0 + ai_mat(base + 40u) * i1;
    a1 = a1 + ai_mat(base + 76u) * i0;
    a1 = a1 + ai_mat(base + 112u) * i1;
  }
  {
    let p = clamp(fp + vec2<i32>(1, -1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    a0 = a0 + ai_mat(base + 8u) * i0;
    a0 = a0 + ai_mat(base + 44u) * i1;
    a1 = a1 + ai_mat(base + 80u) * i0;
    a1 = a1 + ai_mat(base + 116u) * i1;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 0), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    a0 = a0 + ai_mat(base + 12u) * i0;
    a0 = a0 + ai_mat(base + 48u) * i1;
    a1 = a1 + ai_mat(base + 84u) * i0;
    a1 = a1 + ai_mat(base + 120u) * i1;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 0), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    a0 = a0 + ai_mat(base + 16u) * i0;
    a0 = a0 + ai_mat(base + 52u) * i1;
    a1 = a1 + ai_mat(base + 88u) * i0;
    a1 = a1 + ai_mat(base + 124u) * i1;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 0), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    a0 = a0 + ai_mat(base + 20u) * i0;
    a0 = a0 + ai_mat(base + 56u) * i1;
    a1 = a1 + ai_mat(base + 92u) * i0;
    a1 = a1 + ai_mat(base + 128u) * i1;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    a0 = a0 + ai_mat(base + 24u) * i0;
    a0 = a0 + ai_mat(base + 60u) * i1;
    a1 = a1 + ai_mat(base + 96u) * i0;
    a1 = a1 + ai_mat(base + 132u) * i1;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    a0 = a0 + ai_mat(base + 28u) * i0;
    a0 = a0 + ai_mat(base + 64u) * i1;
    a1 = a1 + ai_mat(base + 100u) * i0;
    a1 = a1 + ai_mat(base + 136u) * i1;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    a0 = a0 + ai_mat(base + 32u) * i0;
    a0 = a0 + ai_mat(base + 68u) * i1;
    a1 = a1 + ai_mat(base + 104u) * i0;
    a1 = a1 + ai_mat(base + 140u) * i1;
  }
  if (relu) {
    a0 = max(a0, vec4<f32>(0.0));
    a1 = max(a1, vec4<f32>(0.0));
  }
  return AiOut2(a0, a1);
}

// Last layer: input is L(mid+1) + L0 (long skip); the 4 outputs are the 2x2 depth-to-space samples of the doubled luma (plus the
// bicubic base when `residual`).
fn ai_last_8(pos: vec4<f32>, base: u32, residual: bool, skip: bool) -> vec4<f32> {
  let fp = vec2<i32>(pos.xy);
  let mx = vec2<i32>(textureDimensions(aiIn0)) - vec2<i32>(1);
  var a = aiw[base + 72u];
  {
    let p = clamp(fp + vec2<i32>(-1, -1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
    }
    a = a + ai_mat(base + 0u) * s0;
    a = a + ai_mat(base + 36u) * s1;
  }
  {
    let p = clamp(fp + vec2<i32>(0, -1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
    }
    a = a + ai_mat(base + 4u) * s0;
    a = a + ai_mat(base + 40u) * s1;
  }
  {
    let p = clamp(fp + vec2<i32>(1, -1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
    }
    a = a + ai_mat(base + 8u) * s0;
    a = a + ai_mat(base + 44u) * s1;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 0), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
    }
    a = a + ai_mat(base + 12u) * s0;
    a = a + ai_mat(base + 48u) * s1;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 0), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
    }
    a = a + ai_mat(base + 16u) * s0;
    a = a + ai_mat(base + 52u) * s1;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 0), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
    }
    a = a + ai_mat(base + 20u) * s0;
    a = a + ai_mat(base + 56u) * s1;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
    }
    a = a + ai_mat(base + 24u) * s0;
    a = a + ai_mat(base + 60u) * s1;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
    }
    a = a + ai_mat(base + 28u) * s0;
    a = a + ai_mat(base + 64u) * s1;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
    }
    a = a + ai_mat(base + 32u) * s0;
    a = a + ai_mat(base + 68u) * s1;
  }
  if (residual) {
    a = a + ai_bicubic(fp);
  }
  return a;
}

// ---- 12 channels ----
fn ai_l0_12(pos: vec4<f32>, relu: bool) -> AiOut3 {
  let mx = vec2<i32>(src_dims()) - vec2<i32>(1);
  let fp = vec2<i32>(pos.xy);
  var a0 = aiw[27u];
  var a1 = aiw[28u];
  var a2 = aiw[29u];
  {
    let y = luma709(src_load(fp, vec2<i32>(-1, -1), mx));
    a0 = a0 + aiw[0u] * y;
    a1 = a1 + aiw[9u] * y;
    a2 = a2 + aiw[18u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(0, -1), mx));
    a0 = a0 + aiw[1u] * y;
    a1 = a1 + aiw[10u] * y;
    a2 = a2 + aiw[19u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(1, -1), mx));
    a0 = a0 + aiw[2u] * y;
    a1 = a1 + aiw[11u] * y;
    a2 = a2 + aiw[20u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(-1, 0), mx));
    a0 = a0 + aiw[3u] * y;
    a1 = a1 + aiw[12u] * y;
    a2 = a2 + aiw[21u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(0, 0), mx));
    a0 = a0 + aiw[4u] * y;
    a1 = a1 + aiw[13u] * y;
    a2 = a2 + aiw[22u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(1, 0), mx));
    a0 = a0 + aiw[5u] * y;
    a1 = a1 + aiw[14u] * y;
    a2 = a2 + aiw[23u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(-1, 1), mx));
    a0 = a0 + aiw[6u] * y;
    a1 = a1 + aiw[15u] * y;
    a2 = a2 + aiw[24u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(0, 1), mx));
    a0 = a0 + aiw[7u] * y;
    a1 = a1 + aiw[16u] * y;
    a2 = a2 + aiw[25u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(1, 1), mx));
    a0 = a0 + aiw[8u] * y;
    a1 = a1 + aiw[17u] * y;
    a2 = a2 + aiw[26u] * y;
  }
  if (relu) {
    a0 = max(a0, vec4<f32>(0.0));
    a1 = max(a1, vec4<f32>(0.0));
    a2 = max(a2, vec4<f32>(0.0));
  }
  return AiOut3(a0, a1, a2);
}

// One 12->12 3x3 conv layer whose weights start at `base` (vec4 index).
fn ai_hidden_12(pos: vec4<f32>, base: u32, relu: bool) -> AiOut3 {
  let fp = vec2<i32>(pos.xy);
  let mx = vec2<i32>(textureDimensions(aiIn0)) - vec2<i32>(1);
  var a0 = aiw[base + 324u];
  var a1 = aiw[base + 325u];
  var a2 = aiw[base + 326u];
  {
    let p = clamp(fp + vec2<i32>(-1, -1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    a0 = a0 + ai_mat(base + 0u) * i0;
    a0 = a0 + ai_mat(base + 36u) * i1;
    a0 = a0 + ai_mat(base + 72u) * i2;
    a1 = a1 + ai_mat(base + 108u) * i0;
    a1 = a1 + ai_mat(base + 144u) * i1;
    a1 = a1 + ai_mat(base + 180u) * i2;
    a2 = a2 + ai_mat(base + 216u) * i0;
    a2 = a2 + ai_mat(base + 252u) * i1;
    a2 = a2 + ai_mat(base + 288u) * i2;
  }
  {
    let p = clamp(fp + vec2<i32>(0, -1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    a0 = a0 + ai_mat(base + 4u) * i0;
    a0 = a0 + ai_mat(base + 40u) * i1;
    a0 = a0 + ai_mat(base + 76u) * i2;
    a1 = a1 + ai_mat(base + 112u) * i0;
    a1 = a1 + ai_mat(base + 148u) * i1;
    a1 = a1 + ai_mat(base + 184u) * i2;
    a2 = a2 + ai_mat(base + 220u) * i0;
    a2 = a2 + ai_mat(base + 256u) * i1;
    a2 = a2 + ai_mat(base + 292u) * i2;
  }
  {
    let p = clamp(fp + vec2<i32>(1, -1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    a0 = a0 + ai_mat(base + 8u) * i0;
    a0 = a0 + ai_mat(base + 44u) * i1;
    a0 = a0 + ai_mat(base + 80u) * i2;
    a1 = a1 + ai_mat(base + 116u) * i0;
    a1 = a1 + ai_mat(base + 152u) * i1;
    a1 = a1 + ai_mat(base + 188u) * i2;
    a2 = a2 + ai_mat(base + 224u) * i0;
    a2 = a2 + ai_mat(base + 260u) * i1;
    a2 = a2 + ai_mat(base + 296u) * i2;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 0), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    a0 = a0 + ai_mat(base + 12u) * i0;
    a0 = a0 + ai_mat(base + 48u) * i1;
    a0 = a0 + ai_mat(base + 84u) * i2;
    a1 = a1 + ai_mat(base + 120u) * i0;
    a1 = a1 + ai_mat(base + 156u) * i1;
    a1 = a1 + ai_mat(base + 192u) * i2;
    a2 = a2 + ai_mat(base + 228u) * i0;
    a2 = a2 + ai_mat(base + 264u) * i1;
    a2 = a2 + ai_mat(base + 300u) * i2;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 0), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    a0 = a0 + ai_mat(base + 16u) * i0;
    a0 = a0 + ai_mat(base + 52u) * i1;
    a0 = a0 + ai_mat(base + 88u) * i2;
    a1 = a1 + ai_mat(base + 124u) * i0;
    a1 = a1 + ai_mat(base + 160u) * i1;
    a1 = a1 + ai_mat(base + 196u) * i2;
    a2 = a2 + ai_mat(base + 232u) * i0;
    a2 = a2 + ai_mat(base + 268u) * i1;
    a2 = a2 + ai_mat(base + 304u) * i2;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 0), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    a0 = a0 + ai_mat(base + 20u) * i0;
    a0 = a0 + ai_mat(base + 56u) * i1;
    a0 = a0 + ai_mat(base + 92u) * i2;
    a1 = a1 + ai_mat(base + 128u) * i0;
    a1 = a1 + ai_mat(base + 164u) * i1;
    a1 = a1 + ai_mat(base + 200u) * i2;
    a2 = a2 + ai_mat(base + 236u) * i0;
    a2 = a2 + ai_mat(base + 272u) * i1;
    a2 = a2 + ai_mat(base + 308u) * i2;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    a0 = a0 + ai_mat(base + 24u) * i0;
    a0 = a0 + ai_mat(base + 60u) * i1;
    a0 = a0 + ai_mat(base + 96u) * i2;
    a1 = a1 + ai_mat(base + 132u) * i0;
    a1 = a1 + ai_mat(base + 168u) * i1;
    a1 = a1 + ai_mat(base + 204u) * i2;
    a2 = a2 + ai_mat(base + 240u) * i0;
    a2 = a2 + ai_mat(base + 276u) * i1;
    a2 = a2 + ai_mat(base + 312u) * i2;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    a0 = a0 + ai_mat(base + 28u) * i0;
    a0 = a0 + ai_mat(base + 64u) * i1;
    a0 = a0 + ai_mat(base + 100u) * i2;
    a1 = a1 + ai_mat(base + 136u) * i0;
    a1 = a1 + ai_mat(base + 172u) * i1;
    a1 = a1 + ai_mat(base + 208u) * i2;
    a2 = a2 + ai_mat(base + 244u) * i0;
    a2 = a2 + ai_mat(base + 280u) * i1;
    a2 = a2 + ai_mat(base + 316u) * i2;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    a0 = a0 + ai_mat(base + 32u) * i0;
    a0 = a0 + ai_mat(base + 68u) * i1;
    a0 = a0 + ai_mat(base + 104u) * i2;
    a1 = a1 + ai_mat(base + 140u) * i0;
    a1 = a1 + ai_mat(base + 176u) * i1;
    a1 = a1 + ai_mat(base + 212u) * i2;
    a2 = a2 + ai_mat(base + 248u) * i0;
    a2 = a2 + ai_mat(base + 284u) * i1;
    a2 = a2 + ai_mat(base + 320u) * i2;
  }
  if (relu) {
    a0 = max(a0, vec4<f32>(0.0));
    a1 = max(a1, vec4<f32>(0.0));
    a2 = max(a2, vec4<f32>(0.0));
  }
  return AiOut3(a0, a1, a2);
}

// Last layer: input is L(mid+1) + L0 (long skip); the 4 outputs are the 2x2 depth-to-space samples of the doubled luma (plus the
// bicubic base when `residual`).
fn ai_last_12(pos: vec4<f32>, base: u32, residual: bool, skip: bool) -> vec4<f32> {
  let fp = vec2<i32>(pos.xy);
  let mx = vec2<i32>(textureDimensions(aiIn0)) - vec2<i32>(1);
  var a = aiw[base + 108u];
  {
    let p = clamp(fp + vec2<i32>(-1, -1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
    }
    a = a + ai_mat(base + 0u) * s0;
    a = a + ai_mat(base + 36u) * s1;
    a = a + ai_mat(base + 72u) * s2;
  }
  {
    let p = clamp(fp + vec2<i32>(0, -1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
    }
    a = a + ai_mat(base + 4u) * s0;
    a = a + ai_mat(base + 40u) * s1;
    a = a + ai_mat(base + 76u) * s2;
  }
  {
    let p = clamp(fp + vec2<i32>(1, -1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
    }
    a = a + ai_mat(base + 8u) * s0;
    a = a + ai_mat(base + 44u) * s1;
    a = a + ai_mat(base + 80u) * s2;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 0), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
    }
    a = a + ai_mat(base + 12u) * s0;
    a = a + ai_mat(base + 48u) * s1;
    a = a + ai_mat(base + 84u) * s2;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 0), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
    }
    a = a + ai_mat(base + 16u) * s0;
    a = a + ai_mat(base + 52u) * s1;
    a = a + ai_mat(base + 88u) * s2;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 0), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
    }
    a = a + ai_mat(base + 20u) * s0;
    a = a + ai_mat(base + 56u) * s1;
    a = a + ai_mat(base + 92u) * s2;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
    }
    a = a + ai_mat(base + 24u) * s0;
    a = a + ai_mat(base + 60u) * s1;
    a = a + ai_mat(base + 96u) * s2;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
    }
    a = a + ai_mat(base + 28u) * s0;
    a = a + ai_mat(base + 64u) * s1;
    a = a + ai_mat(base + 100u) * s2;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
    }
    a = a + ai_mat(base + 32u) * s0;
    a = a + ai_mat(base + 68u) * s1;
    a = a + ai_mat(base + 104u) * s2;
  }
  if (residual) {
    a = a + ai_bicubic(fp);
  }
  return a;
}

// ---- 16 channels ----
fn ai_l0_16(pos: vec4<f32>, relu: bool) -> AiOut4 {
  let mx = vec2<i32>(src_dims()) - vec2<i32>(1);
  let fp = vec2<i32>(pos.xy);
  var a0 = aiw[36u];
  var a1 = aiw[37u];
  var a2 = aiw[38u];
  var a3 = aiw[39u];
  {
    let y = luma709(src_load(fp, vec2<i32>(-1, -1), mx));
    a0 = a0 + aiw[0u] * y;
    a1 = a1 + aiw[9u] * y;
    a2 = a2 + aiw[18u] * y;
    a3 = a3 + aiw[27u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(0, -1), mx));
    a0 = a0 + aiw[1u] * y;
    a1 = a1 + aiw[10u] * y;
    a2 = a2 + aiw[19u] * y;
    a3 = a3 + aiw[28u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(1, -1), mx));
    a0 = a0 + aiw[2u] * y;
    a1 = a1 + aiw[11u] * y;
    a2 = a2 + aiw[20u] * y;
    a3 = a3 + aiw[29u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(-1, 0), mx));
    a0 = a0 + aiw[3u] * y;
    a1 = a1 + aiw[12u] * y;
    a2 = a2 + aiw[21u] * y;
    a3 = a3 + aiw[30u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(0, 0), mx));
    a0 = a0 + aiw[4u] * y;
    a1 = a1 + aiw[13u] * y;
    a2 = a2 + aiw[22u] * y;
    a3 = a3 + aiw[31u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(1, 0), mx));
    a0 = a0 + aiw[5u] * y;
    a1 = a1 + aiw[14u] * y;
    a2 = a2 + aiw[23u] * y;
    a3 = a3 + aiw[32u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(-1, 1), mx));
    a0 = a0 + aiw[6u] * y;
    a1 = a1 + aiw[15u] * y;
    a2 = a2 + aiw[24u] * y;
    a3 = a3 + aiw[33u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(0, 1), mx));
    a0 = a0 + aiw[7u] * y;
    a1 = a1 + aiw[16u] * y;
    a2 = a2 + aiw[25u] * y;
    a3 = a3 + aiw[34u] * y;
  }
  {
    let y = luma709(src_load(fp, vec2<i32>(1, 1), mx));
    a0 = a0 + aiw[8u] * y;
    a1 = a1 + aiw[17u] * y;
    a2 = a2 + aiw[26u] * y;
    a3 = a3 + aiw[35u] * y;
  }
  if (relu) {
    a0 = max(a0, vec4<f32>(0.0));
    a1 = max(a1, vec4<f32>(0.0));
    a2 = max(a2, vec4<f32>(0.0));
    a3 = max(a3, vec4<f32>(0.0));
  }
  return AiOut4(a0, a1, a2, a3);
}

// One 16->16 3x3 conv layer whose weights start at `base` (vec4 index).
fn ai_hidden_16(pos: vec4<f32>, base: u32, relu: bool) -> AiOut4 {
  let fp = vec2<i32>(pos.xy);
  let mx = vec2<i32>(textureDimensions(aiIn0)) - vec2<i32>(1);
  var a0 = aiw[base + 576u];
  var a1 = aiw[base + 577u];
  var a2 = aiw[base + 578u];
  var a3 = aiw[base + 579u];
  {
    let p = clamp(fp + vec2<i32>(-1, -1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    let i3 = textureLoad(aiIn3, p, 0);
    a0 = a0 + ai_mat(base + 0u) * i0;
    a0 = a0 + ai_mat(base + 36u) * i1;
    a0 = a0 + ai_mat(base + 72u) * i2;
    a0 = a0 + ai_mat(base + 108u) * i3;
    a1 = a1 + ai_mat(base + 144u) * i0;
    a1 = a1 + ai_mat(base + 180u) * i1;
    a1 = a1 + ai_mat(base + 216u) * i2;
    a1 = a1 + ai_mat(base + 252u) * i3;
    a2 = a2 + ai_mat(base + 288u) * i0;
    a2 = a2 + ai_mat(base + 324u) * i1;
    a2 = a2 + ai_mat(base + 360u) * i2;
    a2 = a2 + ai_mat(base + 396u) * i3;
    a3 = a3 + ai_mat(base + 432u) * i0;
    a3 = a3 + ai_mat(base + 468u) * i1;
    a3 = a3 + ai_mat(base + 504u) * i2;
    a3 = a3 + ai_mat(base + 540u) * i3;
  }
  {
    let p = clamp(fp + vec2<i32>(0, -1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    let i3 = textureLoad(aiIn3, p, 0);
    a0 = a0 + ai_mat(base + 4u) * i0;
    a0 = a0 + ai_mat(base + 40u) * i1;
    a0 = a0 + ai_mat(base + 76u) * i2;
    a0 = a0 + ai_mat(base + 112u) * i3;
    a1 = a1 + ai_mat(base + 148u) * i0;
    a1 = a1 + ai_mat(base + 184u) * i1;
    a1 = a1 + ai_mat(base + 220u) * i2;
    a1 = a1 + ai_mat(base + 256u) * i3;
    a2 = a2 + ai_mat(base + 292u) * i0;
    a2 = a2 + ai_mat(base + 328u) * i1;
    a2 = a2 + ai_mat(base + 364u) * i2;
    a2 = a2 + ai_mat(base + 400u) * i3;
    a3 = a3 + ai_mat(base + 436u) * i0;
    a3 = a3 + ai_mat(base + 472u) * i1;
    a3 = a3 + ai_mat(base + 508u) * i2;
    a3 = a3 + ai_mat(base + 544u) * i3;
  }
  {
    let p = clamp(fp + vec2<i32>(1, -1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    let i3 = textureLoad(aiIn3, p, 0);
    a0 = a0 + ai_mat(base + 8u) * i0;
    a0 = a0 + ai_mat(base + 44u) * i1;
    a0 = a0 + ai_mat(base + 80u) * i2;
    a0 = a0 + ai_mat(base + 116u) * i3;
    a1 = a1 + ai_mat(base + 152u) * i0;
    a1 = a1 + ai_mat(base + 188u) * i1;
    a1 = a1 + ai_mat(base + 224u) * i2;
    a1 = a1 + ai_mat(base + 260u) * i3;
    a2 = a2 + ai_mat(base + 296u) * i0;
    a2 = a2 + ai_mat(base + 332u) * i1;
    a2 = a2 + ai_mat(base + 368u) * i2;
    a2 = a2 + ai_mat(base + 404u) * i3;
    a3 = a3 + ai_mat(base + 440u) * i0;
    a3 = a3 + ai_mat(base + 476u) * i1;
    a3 = a3 + ai_mat(base + 512u) * i2;
    a3 = a3 + ai_mat(base + 548u) * i3;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 0), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    let i3 = textureLoad(aiIn3, p, 0);
    a0 = a0 + ai_mat(base + 12u) * i0;
    a0 = a0 + ai_mat(base + 48u) * i1;
    a0 = a0 + ai_mat(base + 84u) * i2;
    a0 = a0 + ai_mat(base + 120u) * i3;
    a1 = a1 + ai_mat(base + 156u) * i0;
    a1 = a1 + ai_mat(base + 192u) * i1;
    a1 = a1 + ai_mat(base + 228u) * i2;
    a1 = a1 + ai_mat(base + 264u) * i3;
    a2 = a2 + ai_mat(base + 300u) * i0;
    a2 = a2 + ai_mat(base + 336u) * i1;
    a2 = a2 + ai_mat(base + 372u) * i2;
    a2 = a2 + ai_mat(base + 408u) * i3;
    a3 = a3 + ai_mat(base + 444u) * i0;
    a3 = a3 + ai_mat(base + 480u) * i1;
    a3 = a3 + ai_mat(base + 516u) * i2;
    a3 = a3 + ai_mat(base + 552u) * i3;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 0), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    let i3 = textureLoad(aiIn3, p, 0);
    a0 = a0 + ai_mat(base + 16u) * i0;
    a0 = a0 + ai_mat(base + 52u) * i1;
    a0 = a0 + ai_mat(base + 88u) * i2;
    a0 = a0 + ai_mat(base + 124u) * i3;
    a1 = a1 + ai_mat(base + 160u) * i0;
    a1 = a1 + ai_mat(base + 196u) * i1;
    a1 = a1 + ai_mat(base + 232u) * i2;
    a1 = a1 + ai_mat(base + 268u) * i3;
    a2 = a2 + ai_mat(base + 304u) * i0;
    a2 = a2 + ai_mat(base + 340u) * i1;
    a2 = a2 + ai_mat(base + 376u) * i2;
    a2 = a2 + ai_mat(base + 412u) * i3;
    a3 = a3 + ai_mat(base + 448u) * i0;
    a3 = a3 + ai_mat(base + 484u) * i1;
    a3 = a3 + ai_mat(base + 520u) * i2;
    a3 = a3 + ai_mat(base + 556u) * i3;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 0), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    let i3 = textureLoad(aiIn3, p, 0);
    a0 = a0 + ai_mat(base + 20u) * i0;
    a0 = a0 + ai_mat(base + 56u) * i1;
    a0 = a0 + ai_mat(base + 92u) * i2;
    a0 = a0 + ai_mat(base + 128u) * i3;
    a1 = a1 + ai_mat(base + 164u) * i0;
    a1 = a1 + ai_mat(base + 200u) * i1;
    a1 = a1 + ai_mat(base + 236u) * i2;
    a1 = a1 + ai_mat(base + 272u) * i3;
    a2 = a2 + ai_mat(base + 308u) * i0;
    a2 = a2 + ai_mat(base + 344u) * i1;
    a2 = a2 + ai_mat(base + 380u) * i2;
    a2 = a2 + ai_mat(base + 416u) * i3;
    a3 = a3 + ai_mat(base + 452u) * i0;
    a3 = a3 + ai_mat(base + 488u) * i1;
    a3 = a3 + ai_mat(base + 524u) * i2;
    a3 = a3 + ai_mat(base + 560u) * i3;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    let i3 = textureLoad(aiIn3, p, 0);
    a0 = a0 + ai_mat(base + 24u) * i0;
    a0 = a0 + ai_mat(base + 60u) * i1;
    a0 = a0 + ai_mat(base + 96u) * i2;
    a0 = a0 + ai_mat(base + 132u) * i3;
    a1 = a1 + ai_mat(base + 168u) * i0;
    a1 = a1 + ai_mat(base + 204u) * i1;
    a1 = a1 + ai_mat(base + 240u) * i2;
    a1 = a1 + ai_mat(base + 276u) * i3;
    a2 = a2 + ai_mat(base + 312u) * i0;
    a2 = a2 + ai_mat(base + 348u) * i1;
    a2 = a2 + ai_mat(base + 384u) * i2;
    a2 = a2 + ai_mat(base + 420u) * i3;
    a3 = a3 + ai_mat(base + 456u) * i0;
    a3 = a3 + ai_mat(base + 492u) * i1;
    a3 = a3 + ai_mat(base + 528u) * i2;
    a3 = a3 + ai_mat(base + 564u) * i3;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    let i3 = textureLoad(aiIn3, p, 0);
    a0 = a0 + ai_mat(base + 28u) * i0;
    a0 = a0 + ai_mat(base + 64u) * i1;
    a0 = a0 + ai_mat(base + 100u) * i2;
    a0 = a0 + ai_mat(base + 136u) * i3;
    a1 = a1 + ai_mat(base + 172u) * i0;
    a1 = a1 + ai_mat(base + 208u) * i1;
    a1 = a1 + ai_mat(base + 244u) * i2;
    a1 = a1 + ai_mat(base + 280u) * i3;
    a2 = a2 + ai_mat(base + 316u) * i0;
    a2 = a2 + ai_mat(base + 352u) * i1;
    a2 = a2 + ai_mat(base + 388u) * i2;
    a2 = a2 + ai_mat(base + 424u) * i3;
    a3 = a3 + ai_mat(base + 460u) * i0;
    a3 = a3 + ai_mat(base + 496u) * i1;
    a3 = a3 + ai_mat(base + 532u) * i2;
    a3 = a3 + ai_mat(base + 568u) * i3;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 1), vec2<i32>(0), mx);
    let i0 = textureLoad(aiIn0, p, 0);
    let i1 = textureLoad(aiIn1, p, 0);
    let i2 = textureLoad(aiIn2, p, 0);
    let i3 = textureLoad(aiIn3, p, 0);
    a0 = a0 + ai_mat(base + 32u) * i0;
    a0 = a0 + ai_mat(base + 68u) * i1;
    a0 = a0 + ai_mat(base + 104u) * i2;
    a0 = a0 + ai_mat(base + 140u) * i3;
    a1 = a1 + ai_mat(base + 176u) * i0;
    a1 = a1 + ai_mat(base + 212u) * i1;
    a1 = a1 + ai_mat(base + 248u) * i2;
    a1 = a1 + ai_mat(base + 284u) * i3;
    a2 = a2 + ai_mat(base + 320u) * i0;
    a2 = a2 + ai_mat(base + 356u) * i1;
    a2 = a2 + ai_mat(base + 392u) * i2;
    a2 = a2 + ai_mat(base + 428u) * i3;
    a3 = a3 + ai_mat(base + 464u) * i0;
    a3 = a3 + ai_mat(base + 500u) * i1;
    a3 = a3 + ai_mat(base + 536u) * i2;
    a3 = a3 + ai_mat(base + 572u) * i3;
  }
  if (relu) {
    a0 = max(a0, vec4<f32>(0.0));
    a1 = max(a1, vec4<f32>(0.0));
    a2 = max(a2, vec4<f32>(0.0));
    a3 = max(a3, vec4<f32>(0.0));
  }
  return AiOut4(a0, a1, a2, a3);
}

// Last layer: input is L(mid+1) + L0 (long skip); the 4 outputs are the 2x2 depth-to-space samples of the doubled luma (plus the
// bicubic base when `residual`).
fn ai_last_16(pos: vec4<f32>, base: u32, residual: bool, skip: bool) -> vec4<f32> {
  let fp = vec2<i32>(pos.xy);
  let mx = vec2<i32>(textureDimensions(aiIn0)) - vec2<i32>(1);
  var a = aiw[base + 144u];
  {
    let p = clamp(fp + vec2<i32>(-1, -1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    var s3 = textureLoad(aiIn3, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
      s3 = s3 + textureLoad(aiSkip3, p, 0);
    }
    a = a + ai_mat(base + 0u) * s0;
    a = a + ai_mat(base + 36u) * s1;
    a = a + ai_mat(base + 72u) * s2;
    a = a + ai_mat(base + 108u) * s3;
  }
  {
    let p = clamp(fp + vec2<i32>(0, -1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    var s3 = textureLoad(aiIn3, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
      s3 = s3 + textureLoad(aiSkip3, p, 0);
    }
    a = a + ai_mat(base + 4u) * s0;
    a = a + ai_mat(base + 40u) * s1;
    a = a + ai_mat(base + 76u) * s2;
    a = a + ai_mat(base + 112u) * s3;
  }
  {
    let p = clamp(fp + vec2<i32>(1, -1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    var s3 = textureLoad(aiIn3, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
      s3 = s3 + textureLoad(aiSkip3, p, 0);
    }
    a = a + ai_mat(base + 8u) * s0;
    a = a + ai_mat(base + 44u) * s1;
    a = a + ai_mat(base + 80u) * s2;
    a = a + ai_mat(base + 116u) * s3;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 0), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    var s3 = textureLoad(aiIn3, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
      s3 = s3 + textureLoad(aiSkip3, p, 0);
    }
    a = a + ai_mat(base + 12u) * s0;
    a = a + ai_mat(base + 48u) * s1;
    a = a + ai_mat(base + 84u) * s2;
    a = a + ai_mat(base + 120u) * s3;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 0), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    var s3 = textureLoad(aiIn3, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
      s3 = s3 + textureLoad(aiSkip3, p, 0);
    }
    a = a + ai_mat(base + 16u) * s0;
    a = a + ai_mat(base + 52u) * s1;
    a = a + ai_mat(base + 88u) * s2;
    a = a + ai_mat(base + 124u) * s3;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 0), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    var s3 = textureLoad(aiIn3, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
      s3 = s3 + textureLoad(aiSkip3, p, 0);
    }
    a = a + ai_mat(base + 20u) * s0;
    a = a + ai_mat(base + 56u) * s1;
    a = a + ai_mat(base + 92u) * s2;
    a = a + ai_mat(base + 128u) * s3;
  }
  {
    let p = clamp(fp + vec2<i32>(-1, 1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    var s3 = textureLoad(aiIn3, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
      s3 = s3 + textureLoad(aiSkip3, p, 0);
    }
    a = a + ai_mat(base + 24u) * s0;
    a = a + ai_mat(base + 60u) * s1;
    a = a + ai_mat(base + 96u) * s2;
    a = a + ai_mat(base + 132u) * s3;
  }
  {
    let p = clamp(fp + vec2<i32>(0, 1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    var s3 = textureLoad(aiIn3, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
      s3 = s3 + textureLoad(aiSkip3, p, 0);
    }
    a = a + ai_mat(base + 28u) * s0;
    a = a + ai_mat(base + 64u) * s1;
    a = a + ai_mat(base + 100u) * s2;
    a = a + ai_mat(base + 136u) * s3;
  }
  {
    let p = clamp(fp + vec2<i32>(1, 1), vec2<i32>(0), mx);
    var s0 = textureLoad(aiIn0, p, 0);
    var s1 = textureLoad(aiIn1, p, 0);
    var s2 = textureLoad(aiIn2, p, 0);
    var s3 = textureLoad(aiIn3, p, 0);
    if (skip) {
      s0 = s0 + textureLoad(aiSkip0, p, 0);
      s1 = s1 + textureLoad(aiSkip1, p, 0);
      s2 = s2 + textureLoad(aiSkip2, p, 0);
      s3 = s3 + textureLoad(aiSkip3, p, 0);
    }
    a = a + ai_mat(base + 32u) * s0;
    a = a + ai_mat(base + 68u) * s1;
    a = a + ai_mat(base + 104u) * s2;
    a = a + ai_mat(base + 140u) * s3;
  }
  if (residual) {
    a = a + ai_bicubic(fp);
  }
  return a;
}

// ---- shape c8m1ra: 8 channels, 1 ReLU layers, residual, all-ReLU, no skip; 385 vec4 of weights ----
@fragment
fn fs_ai_c8m1ra_l0(@builtin(position) pos: vec4<f32>) -> AiOut2 { return ai_l0_8(pos, true); }
@fragment
fn fs_ai_c8m1ra_l1(@builtin(position) pos: vec4<f32>) -> AiOut2 { return ai_hidden_8(pos, 20u, true); }
@fragment
fn fs_ai_c8m1ra_l2(@builtin(position) pos: vec4<f32>) -> AiOut2 { return ai_hidden_8(pos, 166u, true); }
@fragment
fn fs_ai_c8m1ra_l3(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> { return ai_last_8(pos, 312u, true, false); }

// ---- shape c12m2ra: 12 channels, 2 ReLU layers, residual, all-ReLU, no skip; 1120 vec4 of weights ----
@fragment
fn fs_ai_c12m2ra_l0(@builtin(position) pos: vec4<f32>) -> AiOut3 { return ai_l0_12(pos, true); }
@fragment
fn fs_ai_c12m2ra_l1(@builtin(position) pos: vec4<f32>) -> AiOut3 { return ai_hidden_12(pos, 30u, true); }
@fragment
fn fs_ai_c12m2ra_l2(@builtin(position) pos: vec4<f32>) -> AiOut3 { return ai_hidden_12(pos, 357u, true); }
@fragment
fn fs_ai_c12m2ra_l3(@builtin(position) pos: vec4<f32>) -> AiOut3 { return ai_hidden_12(pos, 684u, true); }
@fragment
fn fs_ai_c12m2ra_l4(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> { return ai_last_12(pos, 1011u, true, false); }

// ---- shape c16m4ra: 16 channels, 4 ReLU layers, residual, all-ReLU, no skip; 3085 vec4 of weights ----
@fragment
fn fs_ai_c16m4ra_l0(@builtin(position) pos: vec4<f32>) -> AiOut4 { return ai_l0_16(pos, true); }
@fragment
fn fs_ai_c16m4ra_l1(@builtin(position) pos: vec4<f32>) -> AiOut4 { return ai_hidden_16(pos, 40u, true); }
@fragment
fn fs_ai_c16m4ra_l2(@builtin(position) pos: vec4<f32>) -> AiOut4 { return ai_hidden_16(pos, 620u, true); }
@fragment
fn fs_ai_c16m4ra_l3(@builtin(position) pos: vec4<f32>) -> AiOut4 { return ai_hidden_16(pos, 1200u, true); }
@fragment
fn fs_ai_c16m4ra_l4(@builtin(position) pos: vec4<f32>) -> AiOut4 { return ai_hidden_16(pos, 1780u, true); }
@fragment
fn fs_ai_c16m4ra_l5(@builtin(position) pos: vec4<f32>) -> AiOut4 { return ai_hidden_16(pos, 2360u, true); }
@fragment
fn fs_ai_c16m4ra_l6(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> { return ai_last_16(pos, 2940u, true, false); }

// ---- MicroSR-1Pass: a kernel-predicting network in the upscale pass itself (entry point fs_easu_micro_<hid>) ----
// 4x4 taps around EASU's base texel (row-major from base - 1): luma minus the mean of the 4 nearest, plus (phase - 0.5) = 18 inputs; hid -> hid ReLU;
// 16 outputs correct the bicubic (a = -0.75) kernel of the phase, re-centred to sum 1. The kernel is applied to the RGB taps, then clamped to the 4 nearest texels' range. No textures between layers.
fn micro_cub(x: f32) -> f32 {
  let d = abs(x);
  if (d <= 1.0) {
    return 1.2500000000050 * d * d * d - 2.2500000000050 * d * d + 1.0;
  }
  return -0.7500000000547 * d * d * d + 3.7500000000647 * d * d - 6.0 * d + 3.0;
}

fn micro_core_12(pos: vec4<f32>) -> vec4<f32> {
  let sdim = src_dims();
  let rectSize = P.srcRect.zw - P.srcRect.xy;
  let dstSize = P.dstRect.zw;
  let uv = P.srcRect.xy + (pos.xy / dstSize) * rectSize;
  let upscale = (dstSize.x > rectSize.x * sdim.x * 1.001) || (dstSize.y > rectSize.y * sdim.y * 1.001);
  if (!(P.flags.x > 0.5 && upscale)) {
    if (use_clean()) {
      return vec4<f32>(textureSampleBaseClampToEdge(cleanTex, samp, uv).rgb, 1.0);
    }
    return vec4<f32>(ext_sample(uv), 1.0);
  }
  let sp = uv * sdim - vec2<f32>(0.5);
  let base = floor(sp);
  let pp = sp - base;
  let fp = vec2<i32>(base);
  let mx = vec2<i32>(sdim) - vec2<i32>(1);
  let c0 = src_load(fp, vec2<i32>(-1, -1), mx);
  let c1 = src_load(fp, vec2<i32>(0, -1), mx);
  let c2 = src_load(fp, vec2<i32>(1, -1), mx);
  let c3 = src_load(fp, vec2<i32>(2, -1), mx);
  let c4 = src_load(fp, vec2<i32>(-1, 0), mx);
  let c5 = src_load(fp, vec2<i32>(0, 0), mx);
  let c6 = src_load(fp, vec2<i32>(1, 0), mx);
  let c7 = src_load(fp, vec2<i32>(2, 0), mx);
  let c8 = src_load(fp, vec2<i32>(-1, 1), mx);
  let c9 = src_load(fp, vec2<i32>(0, 1), mx);
  let c10 = src_load(fp, vec2<i32>(1, 1), mx);
  let c11 = src_load(fp, vec2<i32>(2, 1), mx);
  let c12 = src_load(fp, vec2<i32>(-1, 2), mx);
  let c13 = src_load(fp, vec2<i32>(0, 2), mx);
  let c14 = src_load(fp, vec2<i32>(1, 2), mx);
  let c15 = src_load(fp, vec2<i32>(2, 2), mx);
  let t0 = luma709(c0);
  let t1 = luma709(c1);
  let t2 = luma709(c2);
  let t3 = luma709(c3);
  let t4 = luma709(c4);
  let t5 = luma709(c5);
  let t6 = luma709(c6);
  let t7 = luma709(c7);
  let t8 = luma709(c8);
  let t9 = luma709(c9);
  let t10 = luma709(c10);
  let t11 = luma709(c11);
  let t12 = luma709(c12);
  let t13 = luma709(c13);
  let t14 = luma709(c14);
  let t15 = luma709(c15);
  let m = (t5 + t6 + t9 + t10) * 0.25;
  let x0 = vec4<f32>(t0 - m, t1 - m, t2 - m, t3 - m);
  let x1 = vec4<f32>(t4 - m, t5 - m, t6 - m, t7 - m);
  let x2 = vec4<f32>(t8 - m, t9 - m, t10 - m, t11 - m);
  let x3 = vec4<f32>(t12 - m, t13 - m, t14 - m, t15 - m);
  let x4 = vec4<f32>(pp.x - 0.5, pp.y - 0.5, 0.0, 0.0);
  let h0 = max(ai_mat(0u) * x0 + ai_mat(4u) * x1 + ai_mat(8u) * x2 + ai_mat(12u) * x3 + ai_mat(16u) * x4 + aiw[60u], vec4<f32>(0.0));
  let h1 = max(ai_mat(20u) * x0 + ai_mat(24u) * x1 + ai_mat(28u) * x2 + ai_mat(32u) * x3 + ai_mat(36u) * x4 + aiw[61u], vec4<f32>(0.0));
  let h2 = max(ai_mat(40u) * x0 + ai_mat(44u) * x1 + ai_mat(48u) * x2 + ai_mat(52u) * x3 + ai_mat(56u) * x4 + aiw[62u], vec4<f32>(0.0));
  let q0 = max(ai_mat(63u) * h0 + ai_mat(67u) * h1 + ai_mat(71u) * h2 + aiw[99u], vec4<f32>(0.0));
  let q1 = max(ai_mat(75u) * h0 + ai_mat(79u) * h1 + ai_mat(83u) * h2 + aiw[100u], vec4<f32>(0.0));
  let q2 = max(ai_mat(87u) * h0 + ai_mat(91u) * h1 + ai_mat(95u) * h2 + aiw[101u], vec4<f32>(0.0));
  let k0 = ai_mat(102u) * q0 + ai_mat(106u) * q1 + ai_mat(110u) * q2 + aiw[150u];
  let k1 = ai_mat(114u) * q0 + ai_mat(118u) * q1 + ai_mat(122u) * q2 + aiw[151u];
  let k2 = ai_mat(126u) * q0 + ai_mat(130u) * q1 + ai_mat(134u) * q2 + aiw[152u];
  let k3 = ai_mat(138u) * q0 + ai_mat(142u) * q1 + ai_mat(146u) * q2 + aiw[153u];
  let wx = vec4<f32>(micro_cub(-1.0 - pp.x), micro_cub(-pp.x), micro_cub(1.0 - pp.x), micro_cub(2.0 - pp.x));
  let wy = vec4<f32>(micro_cub(-1.0 - pp.y), micro_cub(-pp.y), micro_cub(1.0 - pp.y), micro_cub(2.0 - pp.y));
  let r0 = wy[0] * wx + k0;
  let r1 = wy[1] * wx + k1;
  let r2 = wy[2] * wx + k2;
  let r3 = wy[3] * wx + k3;
  let corr = ((r0.x + r0.y + r0.z + r0.w) + (r1.x + r1.y + r1.z + r1.w) + (r2.x + r2.y + r2.z + r2.w) + (r3.x + r3.y + r3.z + r3.w) - 1.0) * 0.0625;
  let lo = min(min(c5, c6), min(c9, c10));
  let hi = max(max(c5, c6), max(c9, c10));
  return vec4<f32>(clamp((r0[0] - corr) * c0 + (r0[1] - corr) * c1 + (r0[2] - corr) * c2 + (r0[3] - corr) * c3 + (r1[0] - corr) * c4 + (r1[1] - corr) * c5 + (r1[2] - corr) * c6 + (r1[3] - corr) * c7 + (r2[0] - corr) * c8 + (r2[1] - corr) * c9 + (r2[2] - corr) * c10 + (r2[3] - corr) * c11 + (r3[0] - corr) * c12 + (r3[1] - corr) * c13 + (r3[2] - corr) * c14 + (r3[3] - corr) * c15, lo, hi), 1.0);
}

@fragment
fn fs_easu_micro_12(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> { return micro_core_12(pos); }

// AI_END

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
  // The highlight expansion that follows is steepest near white and would amplify the noise there, so fade it out on bright pixels while HDR is active.
  var ditherAmp = 1.0;
  if (P.flags.y > 0.5 && P.flags.z > 0.5) {
    ditherAmp = 1.0 - 0.8 * smoothstep(0.55, 0.9, luma709(col));
  }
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

// ---------------------------------------------------------------------------
// Scene analysis (compute): share of a 64x36 grid of the intermediate that is flat, near-white and not strongly coloured (UI-style white)
// (pages, slides, subtitle boxes), then smoothed. Natural bright areas (sky, clouds, a white car) are textured or tinted
// and mostly fail the tests, so Adaptive HDR leaves them on the plain curve.
// ---------------------------------------------------------------------------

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
