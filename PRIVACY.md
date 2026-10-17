# Privacy Policy — Universal HDR + VSR

_Last updated: 2026-10-16_

Universal HDR + VSR does not collect, store off-device, transmit, sell or share any personal data or browsing data.

- **Video processing is local.** Video frames are processed on your GPU by the page's WebGPU context. Frames, page content and URLs never leave your device.
- **No network requests.** The extension makes no requests of its own and has no analytics, telemetry, ads or remote code. All shaders and the AI upscaler weights are bundled in the package.
- **Settings.** Your settings (enabled state, presets, sliders, per-site choices) are saved with `chrome.storage.local` in your browser and are never sent anywhere.
- **Display information.** The optional `system.display` permission is used only to read your monitor's properties (for example its HDR capability and size) to choose a tone-mapping profile. This stays on your device.

Contact: open an issue at https://github.com/ke-d/universal-hdr/issues
