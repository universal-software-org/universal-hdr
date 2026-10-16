// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Desktop host prelude: the source frame arrives as a regular 2D texture (e.g. from window capture).
@group(0) @binding(2) var srcTex: texture_2d<f32>;

fn src_raw_dims() -> vec2<u32> {
  return textureDimensions(srcTex);
}

fn ext_load(p: vec2<i32>, mx: vec2<i32>) -> vec3<f32> {
  return textureLoad(srcTex, clamp(p, vec2<i32>(0), mx), 0).rgb;
}

fn ext_sample(uv: vec2<f32>) -> vec3<f32> {
  // Clamp to the texel centers like textureSampleBaseClampToEdge does for external textures.
  let d = vec2<f32>(textureDimensions(srcTex));
  let h = vec2<f32>(0.5) / d;
  return textureSampleLevel(srcTex, samp, clamp(uv, h, vec2<f32>(1.0) - h), 0.0).rgb;
}

