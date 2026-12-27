# Development

## Develop

    npm install
    npm run check       # format, tsc --noEmit (strict), lint, vitest with coverage floors, the build, and the e2e tests
    npm run test:unit   # the unit tests without the build test (fast; writes nothing)
    npm run test:e2e    # just the e2e tests (builds first; needs `npx playwright install chromium` once)
    npm run build          # just build .output/chrome-mv3/ (WXT)
    npm run build:sideload # sideload build with stable key and "(Sideload)" name for side-by-side installs
    npm run dev            # rebuild on save and reload the loaded extension

Load the extension: `chrome://extensions` -> Developer mode -> Load unpacked -> select the `.output/chrome-mv3/` folder.
After `npm run build`, reload it there; with `npm run dev` running it reloads itself (load the folder once; WXT does not start a browser from WSL).
The build is [WXT](https://wxt.dev/) (`wxt.config.ts` holds the manifest).

Layout:

- `src/content/` content script (GPU setup, `Overlay` and the GPU objects it owns (`resources.ts`), object-fit layout (`fit.ts`), video scanner, bootstrap, `__uhdrStatus` hook)
- `src/popup/` the popup in Preact: `view.tsx` (markup, drawn from a `PopupModel`), `ui.css` (styles and colour tokens), `app.tsx` (state, storage, browser APIs), `status.ts` (the Status panel as data)
- `src/background/` service worker (display / monitor-profile resolution, the shader and weight assets; all listeners at top level)
- `src/entrypoints/` the WXT entrypoints (background, content script, popup page) that start the code above
- `src/shared/` settings (single `DEFAULTS`), shared types
- `public/icons/` toolbar and store icons, copied unchanged into the build
- `static/sideload-key.pub` the manifest key of the sideload build
- `shared/` WGSL shader sources (see `shared/README.md`)
- `tests/` vitest suites; the GPU code runs against a fake device (`tests/fakegpu.ts`) that records what is created, freed and drawn
- `e2e/` Playwright: the built extension in Chromium on software WebGPU (SwiftShader), with the real WGSL; the drawn pixels are read
  back through the opt-in probe (`localStorage['uhdr-probe']`, `src/content/probe.ts`) because a headless browser does not composite
  the canvas

## Shader editing workflow

Edit `shared/shaders.wgsl` (or `shared/prelude_web.wgsl`), then `npm run build` and reload the extension.
The WGSL and the AI weights are embedded into `background.js` by the Vite plugin in `scripts/assets.mjs` (virtual modules `virtual:wgsl` /
`virtual:ai-weights`), which sends them to each frame's content script the first time it sets up the GPU. Shader compile errors surface in the page
console as `WGSL compile error: ...` and in the popup status as a WebGPU error. If you change the uniform layout,
update `src/content/uniforms.ts` (named indices in `U`, ABI test in `tests/shared.test.ts`).

## Updating the extension

When the extension is installed, updated or reloaded, the background worker injects the content script into the tabs that are already open (`onInstalled`
in `src/background/index.ts`), so pages do not need a reload. The new copy takes over from the old one (`src/content/index.ts`: it writes its id on `<html>`
and fires an event; older copies remove their overlays and stop), and an orphaned copy also stops by itself when it notices its extension is gone. Copies
from before this existed cannot be taken over, so already-open pages that still run one of those need one reload after the first update to this version.

## AI upscaler

The popup's "Upscaler" dropdown is a preset: **Auto** (default), **Low**, **Lite**, **Medium**, **High**, **Max**. When upscaling (VSR) is off, HDR runs on a single-pass direct path (`fs_final_direct`, with a 10 Hz 128×72 `fs_thumb` + `cs_hist` pass for Adaptive HDR) with no full-size intermediate `rgba16float` texture and the canvas backing store capped to native video resolution (see [`power.md`](power.md#single-pass-direct-hdr-and-irreducible-floor-intel-arc-b390)). When VSR is on, Low is plain EASU (no AI). Lite is a tiny network that predicts an upscaling kernel per output pixel. With `shader-f16` it runs on the same `fs_ycc_prepass` copy as the larger models: `fs_micro_luma_12` (generated at run time by `src/content/micro.ts`, weights baked in as f16 literals) writes the upscaled luma into a destination-size `r16float` texture and `fs_final_micro` adds the bilinear chroma, with no `rgba16float` intermediate. Without it, or if the driver refuses the f16 module, `fs_easu_micro_12` takes the place of EASU on the RGB taps. Medium, High and Max run a small neural net on the luma channel instead of EASU (`src/content/ai.ts`): `fs_ycc_prepass` stores the source as YCbCr in a source-size `rgb10a2unorm` texture, the `fs_ai_*` passes (`shared/shaders_ai.wgsl`) double its luma, and `fs_final_ai` adds the bilinearly upscaled chroma and does the final pass straight to the canvas, with no destination-size intermediate. Where the GPU has `shader-f16`, the network runs as compute shaders instead of the `fs_ai_*` passes: `src/content/aicompute.ts` generates them per model at run time, with the weights baked in as f16 literals and SIMD32 where the device can ask for it. A device that cannot build them falls back to the fragment passes; with `uhdr-timing` set, the console says which path each model got. The compute passes only run on the 32x8 tiles that need it: a tile whose source luma (with that of the tiles around it, which covers the network's receptive field) is bit for bit that of the previous frame is skipped, a flat one gets the bicubic base alone, and each layer is dispatched over the whole grid of tiles, where a workgroup returns at once if its tile is not flagged for that layer. With `texture-formats-tier1` they write the doubled luma as a 2x `r16float` texture, which `fs_final_ai_r16` samples with hardware filtering.
The AI presets only run when the picture is scaled up by more than 1.3x and fall back to EASU while their pipelines build. Preset -> model is `presets` and `micro` in `shared/ai/models.json`; the architectures are described in [`shared/ai/README.md`](../shared/ai/README.md):

| Preset | Model                     | Cost vs Max                      | Passes            | Expected gain over Low at 1.4x | at 2x         | at 3x         |
| ------ | ------------------------- | -------------------------------- | ----------------- | ------------------------------ | ------------- | ------------- |
| Low    | none (EASU)               | about 0                          | 1                 | 0                              | 0             | 0             |
| Lite   | TVSR-Lite (MicroSR-1Pass) | 9% at 1.4x, 18% at 2x, 41% at 3x | 1 (replaces EASU) | +0.69 / +1.48                  | +0.45 / +0.97 | +0.31 / +0.69 |
| Medium | TVSR-Medium (R-C1F8)      | 12%                              | 4                 | +0.91 / +2.01                  | +0.59 / +1.25 | +0.41 / +0.93 |
| High   | TVSR-High (R-C2F12)       | 36%                              | 5                 | +1.15 / +2.33                  | +0.74 / +1.44 | +0.53 / +1.11 |
| Max    | TVSR-Max (R-C4F16)        | 100%                             | 7                 | +1.29 / +2.57                  | +0.79 / +1.51 | +0.63 / +1.31 |

Gain is luma PSNR in dB after a real x264 encode, mean over content types of 19 openly licensed held-out clips plus text pages (the Wikimedia Commons clips under "Benchmark only" in
[`shared/ai/TRAINING_DATA.md`](../shared/ai/TRAINING_DATA.md)), as _compressed (CRF 28; text CRF 23) / clean (CRF 14)_; under about 0.2 dB
is noise. It is much larger on text and screen recordings and 0 to 0.4 dB on compressed animation, anime and live action. Lite's cost grows with the square of the scale; the networks run on the source.

**Auto** (`resolvePreset` in `src/content/aimath.ts`, `pickTier` in `src/content/autotable.ts`) runs plain EASU at 1.3x or less and otherwise picks the tier with the best dB per extra
GPU work: up to High plugged in, never Max. On battery, with unknown power or on an integrated GPU (it shares a laptop's heat budget) it goes up to Lite and asks five times as much gain per
watt: Lite for most videos up to 1080p30, plain EASU at 3x and for 60 fps at 2x or more (see [`power.md`](power.md#knowing-whether-the-machine-is-on-battery)). The popup's Upscaler line says what Auto chose and why; `node scripts/auto-map.mjs` prints its picks. It does not
yet step down for a GPU that cannot keep up.

To add a model, follow "Adding a model" in `shared/ai/README.md` (naming and layer layout are there too); the EASU and RCAS passes are ports of AMD FidelityFX FSR 1.

- `node tools/ai-browser-check/run.mjs` runs the extension code in a real Chrome (WSL + Windows Chrome), checks it against `shared/ai/golden.json` and prints ms/frame.
- Power per preset: `tools/power-auto/run.mjs` and `tools/power-test.mjs`, see [`power.md`](power.md).

## Figures and HDR media

`tools/make_hdr_figures.py` regenerates the README figures in `docs/images/`, and `tools/make_hdr_media.py` the HDR stills and clip in `docs/hdr/`
(10-bit PQ / BT.2020 AVIF: `*-sdr.avif` is the frame with the extension off, SDR white at 203 nits; `*-hdr.avif` is the graded frame, peak 1000 nits;
`hdr-comparison.mp4` is an HDR10 clip that alternates SDR and HDR for each frame). Both use an offline port of the shader's grade, not the shader itself.

## Publishing

    npm run package           # build + .output/universal-hdr-<version>-chrome.zip (manifest at the zip root), ready for the Chrome Web Store dashboard
    npm run package:firefox   # the same for Firefox

Bump `version` in `package.json` before each upload (WXT copies it into the manifest).
Listing text, permission justifications and privacy answers are in `store/listing.md`, the store images in `store/screenshots/`; the privacy policy is `PRIVACY.md`.
Icons are resized from `store/icon-source.jpg` by `node scripts/make-icons.mjs` (needs ffmpeg) into `public/icons/`.
