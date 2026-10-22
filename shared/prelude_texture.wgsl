// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Desktop host prelude: the source frame arrives as a regular 2D texture (e.g. from window capture).
@group(0) @binding(2) var srcTex: texture_2d<f32>;

fn src_raw_dims() -> vec2<u32> {
  return textureDimensions(srcTex);
}

// misc.w > 0: the capture is an fp16 scRGB texture (LINEAR, 1.0 = 80 nits) and misc.w is the SDR white level in scRGB
// units (sdr_white_nits / 80). The rest of the pipeline expects gamma-encoded SDR input, so convert: normalise so SDR
// white = 1.0, clamp (brighter values are HDR content and are clipped) and sRGB-encode.
// misc.w == 0: the source is already gamma-encoded (8-bit capture).
// Untested on hardware: written against the documented scRGB semantics only.
fn src_decode(c: vec3<f32>) -> vec3<f32> {
  if (P.misc.w > 0.0) {
    return linear_to_srgb(clamp(c / P.misc.w, vec3<f32>(0.0), vec3<f32>(1.0)));
  }
  return c;
}

fn ext_load(p: vec2<i32>, mx: vec2<i32>) -> vec3<f32> {
  return src_decode(textureLoad(srcTex, clamp(p, vec2<i32>(0), mx), 0).rgb);
}

fn ext_sample(uv: vec2<f32>) -> vec3<f32> {
  // Clamp to the texel centers like textureSampleBaseClampToEdge does for external textures.
  let d = vec2<f32>(textureDimensions(srcTex));
  let h = vec2<f32>(0.5) / d;
  return src_decode(textureSampleLevel(srcTex, samp, clamp(uv, h, vec2<f32>(1.0) - h), 0.0).rgb);
}


// Gamma-encoded colour (after the black floor) -> linear tone-mapped colour. This host evaluates the grade directly.
fn tone_tail(col: vec3<f32>, hdrActive: bool) -> vec3<f32> {
  return grade_and_tonemap(srgb_to_linear(col), hdrActive);
}
