// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Provided by the esbuild plugin in scripts/build-ext.mjs (shared/prelude_web.wgsl + shared/shaders.wgsl).
declare module 'virtual:wgsl' {
  const WGSL: string;
  export default WGSL;
}

// The AI upscaler weight blob (shared/ai/artcnn_c4f16.bin), base64 encoded.
declare module 'virtual:ai-weights' {
  const WEIGHTS_B64: string;
  export default WEIGHTS_B64;
}
