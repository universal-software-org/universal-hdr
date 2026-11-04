# Privacy Policy — Universal HDR + VSR

_Last updated: 2026-10-25_

Universal HDR + VSR does not collect, store off-device, transmit, sell or share any personal data or browsing data.

- **Video processing is local.** Video frames are processed on your GPU by the page's WebGPU context. Frames, page content and URLs never leave your device.
- **No network requests.** The extension makes no requests of its own and has no analytics, telemetry, ads or remote code. All shaders and the AI upscaler weights are bundled in the package.
- **Settings.** Your settings (enabled state, presets, sliders, per-site choices) are saved in your browser's local extension storage (`storage.local`) and are never sent anywhere.
- **Power state.** The page's `navigator.getBattery()` is read to tell whether the device is on battery, so Auto can pick a lighter upscaler. The charging state is used locally only and is never stored or sent anywhere. You can also set it by hand in the popup.
- **Companion app (optional; not in the store versions yet).** In builds that include it, if you press Connect in the popup, the browser asks for the optional `nativeMessaging` permission and the extension talks to the companion app installed on your computer. The app tells it whether the device is plugged in and each monitor's peak brightness and SDR white level. The monitors it reports (each one's Windows device ID and name, whether it is the primary monitor and in HDR mode, its peak brightness and SDR white level) are kept in `chrome.storage.local` so the Display peak Auto setting can start from them next time; Disconnect deletes them. This stays on your device; nothing is sent over the network, and you can remove the permission at any time.
- **Display information (not in the Firefox version).** The optional `system.display` permission is used only to read your monitor's properties (for example its HDR capability and size) to choose a tone-mapping profile. This stays on your device.

Contact: open an issue at https://github.com/universal-software-org/universal-hdr/issues
