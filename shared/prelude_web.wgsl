// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Web host prelude: the source video arrives as a WebGPU external texture.
@group(0) @binding(2) var srcTex: texture_external;

fn src_raw_dims() -> vec2<u32> {
  return textureDimensions(srcTex);
}

fn ext_load(p: vec2<i32>, mx: vec2<i32>) -> vec3<f32> {
  return textureLoad(srcTex, clamp(p, vec2<i32>(0), mx)).rgb;
}

fn ext_sample(uv: vec2<f32>) -> vec3<f32> {
  return textureSampleBaseClampToEdge(srcTex, samp, uv).rgb;
}

