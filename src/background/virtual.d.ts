// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Provided by the Vite plugin in scripts/assets.mjs (shared/prelude_web.wgsl + shared/shaders.wgsl + shared/shaders_ai.wgsl); bundled into the background worker,
// which hands them to the content script on request (src/content/assets.ts).
declare module 'virtual:wgsl' {
  const WGSL: string;
  export default WGSL;
}

// The AI upscaler weight blobs (shared/ai/models.json), base64 encoded, by model id.
declare module 'virtual:ai-weights' {
  const WEIGHTS: Record<string, string>;
  export default WEIGHTS;
}
