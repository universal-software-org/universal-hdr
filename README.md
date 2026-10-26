# Universal HDR + VSR

Chrome MV3 extension: WebGPU SDR-to-HDR inverse tone mapping and FSR1-style super resolution for any HTML5 video
(needs an HDR-enabled display). Written in TypeScript.

## Features

| Feature                                                                      | Chrome / Edge (Windows) | Chrome (macOS) | Chrome (Linux, ChromeOS) | Firefox 141+                                                                           |
| ---------------------------------------------------------------------------- | ----------------------- | -------------- | ------------------------ | -------------------------------------------------------------------------------------- |
| SDR → HDR (inverse tone mapping)                                             | ✅                      | ✅             | ⚠️ unverified            | ❌ no HDR canvas ([bug 1834395](https://bugzilla.mozilla.org/show_bug.cgi?id=1834395)) |
| Adaptive HDR (scene analysis)                                                | ✅                      | ✅             | ⚠️                       | ❌                                                                                     |
| SDR tone controls (saturation, black floor, shadow gamma)                    | ✅                      | ✅             | ⚠️                       | ✅                                                                                     |
| Super Resolution: EASU + RCAS (Low)                                          | ✅                      | ✅             | ⚠️                       | ✅                                                                                     |
| [AI upscaler](#ai-upscaler) (Lite / Medium / High / Max)                     | ✅                      | ✅             | ⚠️                       | ✅                                                                                     |
| Source clean-up (temporal denoise)                                           | ✅                      | ✅             | ⚠️                       | ✅                                                                                     |
| Auto preset (picks a tier by scale and power)                                | ✅                      | ✅             | ⚠️                       | ✅                                                                                     |
| Per-monitor profiles (`system.display`)                                      | ✅                      | ✅             | ⚠️                       | ❌                                                                                     |
| [Companion app](docs/companion.md) (real peak / SDR white, plugged-in state) | ✅                      | ⚠️ best effort | ⚠️ best effort           | ❌                                                                                     |
| Toolbar badge (HDR state + tier)                                             | ✅                      | ✅             | ⚠️                       | ✅ always amber                                                                        |
| Open tabs keep working after an update                                       | ✅ re-injected          | ✅             | ⚠️                       | ✅ Firefox injects itself                                                              |
| DRM-protected or cross-origin (no CORS) video                                | ❌                      | ❌             | ❌                       | ❌                                                                                     |

✅ supported · ⚠️ unverified or best effort · ❌ not available

## Getting started

1. **Turn on HDR in your OS.** Windows: Settings -> System -> Display -> Use HDR. macOS: built-in XDR displays are always HDR-capable; on external displays enable "High Dynamic Range" in System Settings -> Displays.
2. **Install the extension.** Until it is in the Chrome Web Store, build it (see Develop below) and load `.output/chrome-mv3/` with `chrome://extensions` -> Developer mode -> Load unpacked.
3. **Pin it.** Click the puzzle-piece icon in Chrome's toolbar and pin Universal HDR + VSR so its popup is one click away.
4. **Play any video** (YouTube, a streaming site, a local file in a tab). The picture is processed automatically; no reload needed.
5. **Open the popup and check Status.** It shows whether HDR and the upscaler are active and why, if not. Chrome must be using the GPU (WebGPU) and the window must be on an HDR display.
   The toolbar badge says the same at a glance: green = HDR output, amber = SDR display, grey = off or the source is already HDR, red = failed; its text is the running upscaler (`LOW`, `LITE`, `MED`, `HIGH`, `MAX`, `OFF`).
6. **Match your display.** Pick the Display peak preset closest to your monitor (or Auto, if the companion app is connected: it reads your monitor's real peak and SDR white level), then set SDR white equal to your OS's SDR white level (Windows: 80 + the "SDR content brightness" slider x 4 nits; the popup's HDR help explains macOS). Raise or lower HDR strength to taste.
7. **Washed out or too dark?** Under Advanced, adjust Black floor, Saturation or Output encoding. Use "Disable on this site" for pages where you don't want it, and "Reset to defaults" to start over.

## Develop

    npm install
    npm run check       # format, tsc --noEmit (strict), lint, vitest with coverage floors, the build, and the e2e tests
    npm run test:unit   # the unit tests without the build test (fast; writes nothing)
    npm run test:e2e    # just the e2e tests (builds first; needs `npx playwright install chromium` once)
    npm run build       # just build .output/chrome-mv3/ (WXT)
    npm run dev         # rebuild on save and reload the loaded extension

Load the extension: `chrome://extensions` -> Developer mode -> Load unpacked -> select the `.output/chrome-mv3/` folder.
After `npm run build`, reload it there; with `npm run dev` running it reloads itself (load the folder once; WXT does not start a browser from WSL).
The build is [WXT](https://wxt.dev/) (`wxt.config.ts` holds the manifest).

Layout:

- `src/content/` content script (GPU setup, `Overlay` and the GPU objects it owns (`resources.ts`), object-fit layout (`fit.ts`), video scanner, bootstrap, `__uhdrStatus` hook)
- `src/popup/` the popup in Preact: `view.tsx` (markup, drawn from a `PopupModel`), `app.tsx` (state, storage, browser APIs), `status.ts` (the Status panel as data)
- `src/background/` service worker (display / monitor-profile resolution; all listeners at top level)
- `src/entrypoints/` the WXT entrypoints (background, content script, popup page) that start the code above
- `src/shared/` settings (single `DEFAULTS`), shared types
- `public/icons/` toolbar and store icons, copied unchanged into the build
- `static/sideload-key.pub` the manifest key of the sideload build
- `shared/` WGSL shader sources (see `shared/README.md`)
- `tests/` vitest suites; the GPU code runs against a fake device (`tests/fakegpu.ts`) that records what is created, freed and drawn
- `e2e/` Playwright: the built extension in Chromium on software WebGPU (SwiftShader), with the real WGSL; the drawn pixels are read
  back through the opt-in probe (`localStorage['uhdr-probe']`, `src/content/probe.ts`) because a headless browser does not composite
  the canvas

## Comparison

Same frames as the [tiny-video-sr comparison](https://github.com/ke-d/tiny-video-sr#comparison). A PNG cannot carry HDR brightness, so the right tile shows what the grade does instead: the per-pixel luma gain
(output / input) as a heat map over a dimmed copy of the frame, using the extension defaults (peak 1000 nits, paper white 203, HDR strength 1.0, Adaptive HDR on). Dark and mid tones stay as they are
(dim); highlights rise towards the display peak. The grade is the offline port in `sdr-hdr-pairs/hdrgrade.py`, not the shader itself. Regenerate with `tools/make_hdr_figures.py`.

![Sintel](docs/images/hdr-sintel.png)
![Big Buck Bunny](docs/images/hdr-bbb.png)
![Tears of Steel](docs/images/hdr-tears-of-steel.png)

### HDR stills and clip

The same frames as real HDR, for an HDR display in Chrome (a screen without HDR shows them as ordinary pictures): 10-bit PQ / BT.2020 AVIF stills in `docs/hdr/` (`*-sdr.avif` is the frame with the extension off, SDR white at 203 nits; `*-hdr.avif` is the graded frame, peak 1000 nits)
and an HDR10 clip, [`docs/hdr/hdr-comparison.mp4`](docs/hdr/hdr-comparison.mp4), that alternates SDR and HDR for each frame. Regenerate with `tools/make_hdr_media.py`. How GitHub's own page displays them (HDR or tone-mapped) is not verified.

Frames: _Sintel_, _Big Buck Bunny_ and _Tears of Steel_ are (c) Blender Foundation, [CC-BY 3.0](https://creativecommons.org/licenses/by/3.0/); the figures are derived from them.

## Firefox (upscaler only)

What works on Firefox is in [Features](#features): no HDR output (8-bit sRGB), the upscalers and the SDR adjustments do. To try it: `npm run build:firefox` writes `.output/firefox-mv3/`. In Firefox 141+ open `about:debugging#/runtime/this-firefox`, choose **Load Temporary Add-on**, pick `.output/firefox-mv3/manifest.json`, and grant the extension access to all sites (about:addons, Permissions). WebGPU is required (Windows/macOS; on Linux set `dom.webgpu.enabled`). Temporary add-ons are removed on restart; `npm run package:firefox` zips it for AMO unlisted signing.

## Shader editing workflow

Edit `shared/shaders.wgsl` (or `shared/prelude_web.wgsl`), then `npm run build` and reload the extension.
The WGSL is embedded into `content-scripts/content.js` by the Vite plugin in `wxt.config.ts`; shader compile errors surface in the page
console as `WGSL compile error: ...` and in the popup status as a WebGPU error. If you change the uniform layout,
update `src/content/uniforms.ts` (named indices in `U`, golden vectors in `tests/uniforms.test.ts`).

## Updating the extension

When the extension is installed, updated or reloaded, the background worker injects the content script into the tabs that are already open (`onInstalled`
in `src/background/index.ts`), so pages do not need a reload. The new copy takes over from the old one (`src/content/index.ts`: it writes its id on `<html>`
and fires an event; older copies remove their overlays and stop), and an orphaned copy also stops by itself when it notices its extension is gone. Copies
from before this existed cannot be taken over, so already-open pages that still run one of those need one reload after the first update to this version.

## AI upscaler

Side-by-side crops of the upscalers (bicubic, EASU and the networks) on the same Blender frames are in the [tiny-video-sr comparison](https://github.com/ke-d/tiny-video-sr#comparison).

The popup's "Upscaler" dropdown is a preset: **Auto** (default), **Low**, **Lite**, **Medium**, **High**, **Max**. Low is plain EASU (no AI). Lite is a tiny one-pass network that replaces EASU itself
(`fs_easu_micro_12`). Medium, High and Max run a small neural net on the luma channel before the normal upscale (`src/content/ai.ts`, passes `fs_ai_*` / `fs_easu_ai` in `shared/shaders.wgsl`).
The AI presets only run when the picture is scaled up by more than 1.3x and fall back to EASU while their pipelines build. Preset -> model is `presets` and `micro` in `shared/ai/models.json`:

| Preset | Model       | Cost vs Max                      | Passes            | Expected gain over Low at 1.4x | at 2x         | at 3x         |
| ------ | ----------- | -------------------------------- | ----------------- | ------------------------------ | ------------- | ------------- |
| Low    | none (EASU) | about 0                          | 1                 | 0                              | 0             | 0             |
| Lite   | MicroSR-12  | 9% at 1.4x, 18% at 2x, 41% at 3x | 1 (replaces EASU) | +0.45 / +1.07                  | +0.24 / +0.65 | +0.21 / +0.58 |
| Medium | R-C1F8      | 12%                              | 4                 | +0.59 / +1.25                  | +0.23 / +0.62 | +0.24 / +0.66 |
| High   | R-C2F12     | 36%                              | 5                 | +0.80 / +1.65                  | +0.41 / +0.99 | +0.42 / +1.09 |
| Max    | ArtCNN DS   | 100%                             | 7                 | +0.94 / +1.87                  | +0.40 / +0.75 | +0.58 / +1.50 |

Gain is luma PSNR in dB against the original after a real x264 encode, mean over the content types, shown as _compressed video (CRF 28; text pages CRF 23) / clean video (CRF 14)_,
from an offline upscale-factor test on 14 held-out clips plus text pages (differences under about 0.2 dB per content type are noise). Lite's cost is per output pixel, so it grows with the
square of the scale; the other networks run on the source and do not. The gain is much larger on text, screen recordings and news-like footage (Lite / Medium / High / Max at 1.4x, compressed:
+1.02 / +1.37 / +1.84 / +2.17 dB) and about zero on compressed live action, sports and nature. PSNR flatters sharpening: it does not say how the picture looks with RCAS on top.

**Auto** (`resolvePreset` in `src/content/aimath.ts`) decides per video and never picks Max. It is plain EASU when the picture is barely scaled (1.3x or less); otherwise it picks the tier
with the best dB gained per extra GPU work that the power state allows (`pickTier` in `src/content/autotable.ts`). The table there holds each tier's gain at 1.4x, 2x and 3x; the cost
is computed from the model's shape in `models.json`. On battery, or when the power state cannot be read, the choice is Low or Lite, and plugged in Low to High, each with its own
minimum efficiency (`LAMBDA`). On battery the upscaler is plain EASU (Low), and upscaling is off there by default (see [`docs/power.md`](docs/power.md#knowing-whether-the-machine-is-on-battery)). In practice big or fast sources and large upscales drop to Low or Lite, small and slow ones get Medium or High. A running tier is kept a little past
its limit while the scale stays the same, and a resize or fullscreen change starts fresh. `node scripts/auto-map.mjs` prints what Auto picks for each source size, frame rate, scale and power state.
The Overlay's Upscaler line in the popup status shows what Auto chose and why. The efficiencies are judgement calls informed by the power measurements in `docs/power.md`. There is no automatic
downgrade for a GPU that cannot keep up yet. GPU power measurements per preset and per stage are in [`docs/power.md`](docs/power.md); the optional companion app is described in [`docs/companion.md`](docs/companion.md).
Models are named by architecture, `C<ReLU layers>F<channels>` (an `R-` prefix means the net predicts a correction added to a bicubic upscale of the luma); the layer layout is in `shared/ai/README.md`. ArtCNN is MIT, see `shared/ai/LICENSE-ArtCNN`. The weights
are embedded by `wxt.config.ts`. Models of one shape (channels, ReLU layers, residual) share their shader passes and pipelines;
switching between them only rewrites the weights buffer. The shader section is generated from `models.json`: edit
`scripts/gen-ai-wgsl.py` and run it, `--check` verifies it is current. The EASU and RCAS passes are ports of AMD FidelityFX FSR 1 (MIT, `shared/LICENSE-FSR1`). To add a model, put its blob in `shared/ai/`, add it to
`models.json`, run `python3 scripts/gen-ai-wgsl.py` and
`python3 scripts/ai_ref.py --write-golden`, then add its row (gains per scale) to `AUTO_TIERS` in `src/content/autotable.ts` so Auto can use it (see `shared/ai/README.md`).

- `python3 scripts/ai_ref.py --write-golden` regenerates `shared/ai/golden.json`, the golden values used by the tests (numpy reference, per model).
- `node tools/ai-browser-check/run.mjs` runs the extension code in a real Chrome (WSL + Windows Chrome) and checks it against
  those values; it also prints ms/frame.
- `node tools/power-test.mjs` measures GPU power per preset: play one clip, set each preset when asked, and it samples `nvidia-smi` and prints mean watts, the
  delta over VSR off and the core clock (`--seconds`, `--warmup`, `--labels`, `--csv`). It starts no browser.
- `node tools/power-auto/run.mjs` does the same hands-free (WSL + Windows Chrome): it builds the extension, starts one Chrome with a throwaway profile, plays a looping
  1080p clip (`--clip` for your own) and switches the preset through the extension's storage for each label.

## Publishing

    npm run package     # build + .output/universal-hdr-<version>-chrome.zip (manifest at the zip root), ready for the Chrome Web Store dashboard

Bump `version` in `package.json` before each upload (WXT copies it into the manifest).
Listing text, permission justifications and privacy answers are in `store/listing.md`; the privacy policy is `PRIVACY.md`.
Icons are resized from `store/icon-source.jpg` by `node scripts/make-icons.mjs` (needs ffmpeg) into `public/icons/`.

## License

Universal HDR is licensed under the [Mozilla Public License 2.0](LICENSE). That covers the extension source, the shaders in
`shared/` and the AI upscaler weights `shared/ai/c1f8.bin`, `shared/ai/c2f12.bin` and `shared/ai/micro12.bin`. Third-party components keep their own
licenses, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (ArtCNN, AMD FidelityFX FSR 1).

## Trademarks

"Universal HDR" and the project logo and icons (`store/`, `public/icons/`) are trademarks of the project author. The MPL 2.0 does not
grant any right to use these names or marks (section 2.3); forks must use a different name and icon.
