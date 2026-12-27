// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Builds the extension into .output/<browser>-mv3/ (load .output/chrome-mv3 unpacked in chrome://extensions).
// Entrypoints are in src/entrypoints/; the WGSL and the AI weights are embedded in the background worker via the
// virtual:wgsl / virtual:ai-weights modules (scripts/assets.mjs), which sends them to the content script on request.
// UHDR_SIDELOAD=1 adds static/sideload-key.pub as the manifest "key" so unpacked installs get a stable extension ID (a
// sideloaded copy then replaces the previous one and keeps its saved settings). Never ship that build to the Web Store.
// `-b firefox --mv3` drops the Chrome-only keys and adds the gecko id (Firefox 141+, WebGPU required); WXT turns the
// service worker into background.scripts.
import fs from 'node:fs';
import { defineConfig } from 'wxt';
import { virtualAssets } from './scripts/assets.mjs';

export default defineConfig({
  srcDir: 'src',
  publicDir: 'public',
  imports: false,
  webExt: { disabled: true }, // WXT cannot start Windows Chrome from WSL: load .output/chrome-mv3 once, `npm run dev` then reloads it
  // not minified, like the old esbuild output: easier store review and readable stack traces
  vite: () => ({ build: { target: 'chrome120', minify: false }, plugins: [virtualAssets()] }),
  hooks: {
    'build:manifestGenerated': (_wxt, manifest) => {
      // WXT copies popup/index.html <title> into action.default_title after manifest(), so re-apply the sideload label here.
      if (process.env.UHDR_SIDELOAD && manifest.action) manifest.action.default_title = manifest.name;
    },
  },
  manifest: ({ browser }) => {
    const firefox = browser === 'firefox';
    const sideload = !!process.env.UHDR_SIDELOAD;
    const name = sideload ? 'Universal HDR + VSR (Sideload)' : 'Universal HDR + VSR';
    return {
      name,
      description:
        'SDR-to-HDR inverse tone mapping and AI/FSR super resolution for any HTML5 video, powered by WebGPU.',
      ...(firefox
        ? {
            browser_specific_settings: {
              // nothing leaves the computer (PRIVACY.md); AMO requires the declaration for new extensions
              gecko: {
                id: 'universal-hdr@local',
                strict_min_version: '141.0',
                data_collection_permissions: { required: ['none'] },
              },
              // Firefox for Android: without this entry AMO does not list the add-on for it
              gecko_android: { strict_min_version: '141.0' },
            },
            optional_permissions: ['nativeMessaging'],
          }
        : { minimum_chrome_version: '120', optional_permissions: ['system.display', 'nativeMessaging'] }),
      permissions: ['storage', 'scripting'],
      host_permissions: ['<all_urls>'],
      icons: { 16: 'icons/icon-16.png', 32: 'icons/icon-32.png', 48: 'icons/icon-48.png', 128: 'icons/icon-128.png' },
      action: {
        default_title: name,
        default_icon: { 16: 'icons/icon-16.png', 32: 'icons/icon-32.png', 48: 'icons/icon-48.png' },
      },
      ...(sideload ? { key: fs.readFileSync('static/sideload-key.pub', 'utf8').trim() } : {}),
    };
  },
});
