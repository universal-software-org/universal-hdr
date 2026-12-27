# Universal HDR + VSR

Chrome and Firefox MV3 extension: WebGPU SDR-to-HDR inverse tone mapping and FSR1-style super resolution for any HTML5 video
(needs an HDR-enabled display). Written in TypeScript.

<a href="https://chromewebstore.google.com/detail/universal-hdr-+-vsr/epnnbgjjelbmioigmbheeciacbgihoho"><img src="https://developer.chrome.com/static/docs/webstore/branding/image/iNEddTyWiMfLSwFD6qGq.png" alt="Available in the Chrome Web Store" height="58"></a>
<a href="https://addons.mozilla.org/en-US/firefox/addon/universal-hdr-vsr/"><img src="https://blog.mozilla.org/addons/files/2020/04/get-the-addon-fx-apr-2020.svg" alt="Get the add-on for Firefox" height="58"></a>

## Features

| Feature                                                                      | Chrome / Edge (Windows) | Chrome (macOS) | Chrome (Linux, ChromeOS) | Firefox 141+                                                                           |
| ---------------------------------------------------------------------------- | ----------------------- | -------------- | ------------------------ | -------------------------------------------------------------------------------------- |
| SDR → HDR (inverse tone mapping)                                             | ✅                      | ✅             | ⚠️ unverified            | ❌ no HDR canvas ([bug 1834395](https://bugzilla.mozilla.org/show_bug.cgi?id=1834395)) |
| Adaptive HDR (scene analysis)                                                | ✅                      | ✅             | ⚠️                       | ❌                                                                                     |
| SDR tone controls (saturation, black floor, shadow gamma)                    | ✅                      | ✅             | ⚠️                       | ✅                                                                                     |
| Super Resolution: EASU + RCAS (Low)                                          | ✅                      | ✅             | ⚠️                       | ✅                                                                                     |
| [AI upscaler](#ai-upscaler) (Lite / Medium / High / Max)                     | ✅                      | ✅             | ⚠️                       | ✅                                                                                     |
| Auto preset (picks a tier by scale and power)                                | ✅                      | ✅             | ⚠️                       | ✅                                                                                     |
| Per-monitor profiles (`system.display`)                                      | ✅                      | ✅             | ⚠️                       | ❌                                                                                     |
| [Companion app](docs/companion.md) (real peak / SDR white, plugged-in state) | 🚧 not ready yet        | 🚧             | 🚧                       | 🚧 power only                                                                          |
| Toolbar badge (HDR state + tier)                                             | ✅                      | ✅             | ⚠️                       | ✅ always amber                                                                        |
| Open tabs keep working after an update                                       | ✅ re-injected          | ✅             | ⚠️                       | ✅ Firefox injects itself                                                              |
| DRM-protected or cross-origin (no CORS) video                                | ❌                      | ❌             | ❌                       | ❌                                                                                     |

✅ supported · ⚠️ unverified or best effort · 🚧 not released yet · ❌ not available

## Getting started

1. **Turn on HDR in your OS.** Windows: Settings -> System -> Display -> Use HDR. macOS: built-in XDR displays are always HDR-capable; on external displays enable "High Dynamic Range" in System Settings -> Displays.
2. **Install the extension** from the [Chrome Web Store](https://chromewebstore.google.com/detail/universal-hdr-+-vsr/epnnbgjjelbmioigmbheeciacbgihoho) or [Firefox Add-ons](https://addons.mozilla.org/en-US/firefox/addon/universal-hdr-vsr/). To build it yourself instead, see [Develop](#develop).
3. **Pin it.** Click the puzzle-piece icon in Chrome's toolbar and pin Universal HDR + VSR so its popup is one click away.
4. **Play any video** (YouTube, a streaming site, a local file in a tab). The picture is processed automatically; no reload needed.
5. **Open the popup and check the Status tab.** It shows whether HDR and the upscaler are active and why, if not. Chrome must be using the GPU (WebGPU) and the window must be on an HDR display.
   The toolbar badge says the same at a glance: green = HDR output, amber = SDR display, grey = off or the source is already HDR, red = failed; its text is the running upscaler (`LOW`, `LITE`, `MED`, `HIGH`, `MAX`, `OFF`), `HDR` when the source is already HDR, or `ERR` when a video could not be processed.
6. **Match your display.** Pick the Display peak preset closest to your monitor, then set SDR white equal to your OS's SDR white level (Windows: 80 + the "SDR content brightness" slider x 4 nits; the popup's HDR & OS setup help explains macOS). Raise or lower HDR strength to taste.
7. **Washed out or too dark?** Under Advanced, adjust Black floor, Saturation or Shadow gamma. Use "Disable on this site" for pages where you don't want it, and "Reset to defaults" to start over.

## Comparison

A PNG cannot carry HDR brightness, so the right tile shows what the grade does instead: the per-pixel luma gain (output / input) as a heat map over a dimmed
copy of the frame, using the extension defaults (peak 1000 nits, paper white 203, HDR strength 1.0, Adaptive HDR on). Dark and mid tones stay as they are
(dim); highlights rise towards the display peak.

![Sintel](docs/images/hdr-sintel.png)
![Big Buck Bunny](docs/images/hdr-bbb.png)
![Tears of Steel](docs/images/hdr-tears-of-steel.png)

On an HDR display in Chrome, the same frames are in [`docs/hdr/`](docs/hdr/) as real HDR: AVIF stills (`*-sdr.avif` with the extension off, `*-hdr.avif` graded)
and an HDR10 clip, [`hdr-comparison.mp4`](docs/hdr/hdr-comparison.mp4), that alternates the two.

Frames: _Sintel_, _Big Buck Bunny_ and _Tears of Steel_ are (c) Blender Foundation, [CC-BY 3.0](https://creativecommons.org/licenses/by/3.0/); the figures are derived from them.

## AI upscaler

The Upscaler preset in the popup: **Auto** (default) picks a level per video by upscale factor, video size and power; **Low** is plain EASU (FSR 1, no AI);
**Lite**, **Medium**, **High** and **Max** are small neural networks of increasing quality and GPU cost. They help most on text, screen recordings and news-like
footage, and run only when the picture is scaled up by more than 1.3x. On battery Auto uses Lite or plain EASU. The networks (TVSR-Lite, -Medium, -High
and -Max) were trained only on openly licensed works ([`shared/ai/TRAINING_DATA.md`](shared/ai/TRAINING_DATA.md)); models, measured gains and how Auto decides are in
[`docs/development.md`](docs/development.md#ai-upscaler).

## Firefox (upscaler only)

What works on Firefox is in [Features](#features): no HDR output (8-bit sRGB), the upscalers and the SDR adjustments do. To try it: `npm run build:firefox` writes `.output/firefox-mv3/`. In Firefox 141+ open `about:debugging#/runtime/this-firefox`, choose **Load Temporary Add-on**, pick `.output/firefox-mv3/manifest.json`, and grant the extension access to all sites (about:addons, Permissions). WebGPU is required (Windows/macOS; on Linux set `dom.webgpu.enabled`). Temporary add-ons are removed on restart.

## Develop

    npm install
    npm run build       # .output/chrome-mv3/, then chrome://extensions -> Developer mode -> Load unpacked
    npm run check       # format, typecheck, lint, unit tests with coverage, build and e2e tests

Layout, the shader workflow, the upscaler internals, the measurement tools and publishing are in [`docs/development.md`](docs/development.md).

## License

Universal HDR is licensed under the [Mozilla Public License 2.0](LICENSE). That covers the extension source, the shaders in
`shared/` and the AI upscaler weights in `shared/ai/` (`c1f8.bin`, `c2f12.bin`, `c4f16.bin`, `micro12.bin`). Third-party components keep their own
licenses, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (AMD FidelityFX FSR 1, Preact, WXT and others).

## Trademarks

"Universal HDR" and the project logo and icons (`store/`, `public/icons/`) are trademarks of the project author. The MPL 2.0 does not
grant any right to use these names or marks (section 2.3); forks must use a different name and icon.
