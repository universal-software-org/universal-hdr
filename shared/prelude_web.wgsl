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


// Tone map LUT. tone_color (shaders.wgsl) tabulated over the gamma-encoded colour after the black floor, 65^3 nodes indexed by col, rgba16float.
// It is rebuilt by cs_tone_lut only when the saturation, strength or HDR flag change; the luma gain, which also depends on the per-frame scene
// adaptation, is computed per pixel from the exact luma (an interpolated luma would be amplified ~12x by the steep highlight rise).
@group(0) @binding(10) var toneLut: texture_3d<f32>;
@group(0) @binding(11) var toneLutOut: texture_storage_3d<rgba16float, write>;

// Gamma-encoded colour (after the black floor) -> linear tone-mapped colour.
fn tone_tail(col: vec3<f32>, hdrActive: bool) -> vec3<f32> {
  let n = f32(textureDimensions(toneLut).x);
  let uvw = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)) * ((n - 1.0) / n) + vec3<f32>(0.5 / n);
  let f = textureSampleLevel(toneLut, samp, uvw, 0.0).rgb;
  return max(tone_ratio(luma709(srgb_to_linear(col)), hdrActive), 1e-5) * f;
}

@compute @workgroup_size(4, 4, 4)
fn cs_tone_lut(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = textureDimensions(toneLutOut).x;
  if (id.x >= n || id.y >= n || id.z >= n) {
    return;
  }
  let col = vec3<f32>(id) / f32(n - 1u);
  let hdrActive = P.flags.y > 0.5 && P.flags.z > 0.5;
  textureStore(toneLutOut, vec3<i32>(id), vec4<f32>(tone_color(srgb_to_linear(col), hdrActive), 1.0));
}
