// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Provided by the esbuild plugin in scripts/build-ext.mjs (shared/prelude_web.wgsl + shared/shaders.wgsl).
declare module 'virtual:wgsl' {
  const WGSL: string;
  export default WGSL;
}

// The fp16 variant of the module (empty in a build without it); needs the `shader-f16` device feature.
declare module 'virtual:wgsl-f16' {
  const WGSL_F16: string;
  export default WGSL_F16;
}

// The AI upscaler weight blobs (shared/ai/models.json), base64 encoded, by model id.
declare module 'virtual:ai-weights' {
  const WEIGHTS: Record<string, string>;
  export default WEIGHTS;
}
