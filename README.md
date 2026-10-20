# Universal HDR + VSR

Chrome MV3 extension: WebGPU SDR-to-HDR inverse tone mapping and FSR1-style super resolution for any HTML5 video
(needs an HDR-enabled display; tested on Windows and macOS; Linux/ChromeOS are unverified). Written in TypeScript.

## Getting started

1. **Turn on HDR in your OS.** Windows: Settings -> System -> Display -> Use HDR. macOS: built-in XDR displays are always HDR-capable; on external displays enable "High Dynamic Range" in System Settings -> Displays.
2. **Install the extension.** Until it is in the Chrome Web Store, build it (see Develop below) and load `dist/` with `chrome://extensions` -> Developer mode -> Load unpacked.
3. **Pin it.** Click the puzzle-piece icon in Chrome's toolbar and pin Universal HDR + VSR so its popup is one click away.
4. **Play any video** (YouTube, a streaming site, a local file in a tab). The picture is processed automatically; no reload needed.
5. **Open the popup and check Status.** It shows whether HDR and the upscaler are active and why, if not. Chrome must be using the GPU (WebGPU) and the window must be on an HDR display.
6. **Match your display.** Pick the Display peak preset closest to your monitor, then set SDR white equal to your OS's SDR white level (Windows: 80 + the "SDR content brightness" slider x 4 nits; the popup's HDR help explains macOS). Raise or lower HDR strength to taste.
7. **Washed out or too dark?** Under Advanced, adjust Black floor, Saturation or Output encoding. Use "Disable on this site" for pages where you don't want it, and "Reset to defaults" to start over.

## Develop

    npm install
    npm run check       # tsc --noEmit (src + tests, strict), vitest, and the extension build
    npm run build       # just build dist/

Load the extension: `chrome://extensions` -> Developer mode -> Load unpacked -> select the `dist/` folder.
Reload the extension there after every rebuild.

Layout:

- `src/content/` content script (GPU setup, `Overlay`, video scanner, bootstrap, `__uhdrStatus` hook)
- `src/popup/` popup UI wiring and status rendering
- `src/background/` service worker (display / monitor-profile resolution; all listeners at top level)
- `src/shared/` settings (single `DEFAULTS`), shared types
- `static/` `manifest.json` and `popup.html`, copied unchanged into `dist/`
- `shared/` WGSL shader sources (see `shared/README.md`)
- `tests/` vitest suites; the WebGPU/DOM `Overlay` class cannot be unit-tested and is verified only by running the extension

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

Frames: *Sintel*, *Big Buck Bunny* and *Tears of Steel* are (c) Blender Foundation, [CC-BY 3.0](https://creativecommons.org/licenses/by/3.0/); the figures are derived from them.

## Firefox (upscaler only)

**HDR is not supported on Firefox**: it has no float canvas or extended tone mapping ([bug 1834395](https://bugzilla.mozilla.org/show_bug.cgi?id=1834395)), so the overlay falls back to 8-bit sRGB output. Only the upscaler (FSR/AI) and the SDR tone and cleanup adjustments apply. Use Chrome or Edge for HDR.

To try it: `npm run build:firefox` writes `dist-firefox/`. In Firefox 141+ open `about:debugging#/runtime/this-firefox`, choose **Load Temporary Add-on**, pick `dist-firefox/manifest.json`, and grant the extension access to all sites (about:addons, Permissions). WebGPU is required (Windows/macOS; on Linux set `dom.webgpu.enabled`). Temporary add-ons are removed on restart; `npm run package:firefox` zips it for AMO unlisted signing.

## Shader editing workflow

Edit `shared/shaders.wgsl` (or `shared/prelude_web.wgsl`), then `npm run build` and reload the extension.
The WGSL is embedded into `dist/content.js` by `scripts/build-ext.mjs`; shader compile errors surface in the page
console as `WGSL compile error: ...` and in the popup status as a WebGPU error. If you change the uniform layout,
update `src/content/uniforms.ts` (named indices in `U`, golden vectors in `tests/uniforms.test.ts`).

## Updating the extension

When the extension is installed, updated or reloaded, the background worker injects the content script into the tabs that are already open (`onInstalled`
in `src/background/index.ts`), so pages do not need a reload. The new copy takes over from the old one (`src/content/index.ts`: it writes its id on `<html>`
and fires an event; older copies remove their overlays and stop), and an orphaned copy also stops by itself when it notices its extension is gone. Copies
from before this existed cannot be taken over, so already-open pages that still run one of those need one reload after the first update to this version.

## AI upscaler

Side-by-side crops of the upscalers (bicubic, EASU and the three networks) on the same Blender frames are in the [tiny-video-sr comparison](https://github.com/ke-d/tiny-video-sr#comparison).

The popup's "Upscaler" dropdown is a preset: **Auto** (default), **Low**, **Medium**, **High**, **Max**. Low is plain EASU (no AI). Medium, High and Max run a small neural net on the luma
channel before the normal upscale (`src/content/ai.ts`, passes `fs_ai_*` / `fs_easu_ai` in `shared/shaders.wgsl`); they only run when the picture is scaled up by more than 1.3x
and fall back to EASU while their pipelines build. Preset -> model is `presets` in `shared/ai/models.json`:

| Preset | Model | Cost vs Max | Passes | Expected gain over Low at 1.4x | at 2x | at 3x |
|---|---|---|---|---|---|---|
| Low | none (EASU) | about 0 | 1 | 0 | 0 | 0 |
| Medium | R-C1F8 | 12% | 4 | +0.50 / +1.08 | +0.15 / +0.45 | +0.21 / +0.57 |
| High | R-C2F12 | 36% | 5 | +0.69 / +1.47 | +0.28 / +0.74 | +0.39 / +0.97 |
| Max | ArtCNN DS | 100% | 7 | +0.82 / +1.67 | +0.27 / +0.52 | +0.54 / +1.34 |

Gain is luma PSNR in dB against the original after a real x264 encode, mean over nine content types, shown as *compressed video (CRF 28; text pages CRF 23) / clean video (CRF 14)*,
from an offline upscale-factor test (one clip per source, so differences under about 0.2 dB per content type are noise). It is much larger on text, screen recordings and
news-like footage (Medium / High / Max at 1.4x, compressed: +1.37 / +1.83 / +2.16 dB) and about zero on compressed live action, sports and nature. PSNR flatters sharpening: it does not say how
the picture looks with RCAS on top. At 2x on clean footage Max trails the older neutral ArtCNN (+0.52 vs +1.01).

**Auto** (`resolvePreset` in `src/content/aimath.ts`) decides per video and never picks Max: Low (EASU) when barely scaled (1.3x or less); on battery Medium below 2x and Low from 2x up
(the scale test found the light net adds about nothing there); Medium when the power state cannot be read (`navigator.getBattery`); when plugged in, by source pixel rate alone: High
under 30 MP/s (up to 720p30), Medium above that (a little hysteresis on the pixel rate only, none on the scale; the gains are largest at small upscales, so there is no minimum above 1.3x).
The Overlay's Upscaler line in the popup status shows what Auto chose and why. The thresholds are constants at the top of `aimath.ts` (judgement calls informed by the power measurements in `docs/power.md`). There is no automatic
downgrade for a GPU that cannot keep up yet. GPU power measurements per preset and per stage are in [`docs/power.md`](docs/power.md).
Models are named by architecture, `C<ReLU layers>F<channels>` (an `R-` prefix means the net predicts a correction added to a bicubic upscale of the luma); the layer layout is in `shared/ai/README.md`. ArtCNN is MIT, see `shared/ai/LICENSE-ArtCNN`. The weights
are embedded by `scripts/build-ext.mjs`. Models of one shape (channels, ReLU layers, residual) share their shader passes and pipelines;
switching between them only rewrites the weights buffer. The shader section is generated from `models.json`: edit
`scripts/gen-ai-wgsl.py` and run it, `--check` verifies it is current. The EASU and RCAS passes are ports of AMD FidelityFX FSR 1 (MIT, `shared/LICENSE-FSR1`). To add a model, put its blob in `shared/ai/`, add it to
`models.json`, run `python3 scripts/gen-ai-wgsl.py` and
`python3 scripts/ai_ref.py --write-golden`.

- `python3 scripts/ai_ref.py --write-golden` regenerates `shared/ai/golden.json`, the golden values used by the tests (numpy reference, per model).
- `node tools/ai-browser-check/run.mjs` runs the extension code in a real Chrome (WSL + Windows Chrome) and checks it against
  those values; it also prints ms/frame.
- `node tools/power-test.mjs` measures GPU power per preset: play one clip, set each preset when asked, and it samples `nvidia-smi` and prints mean watts, the
  delta over VSR off and the core clock (`--seconds`, `--warmup`, `--labels`, `--csv`). It starts no browser.
- `node tools/power-auto/run.mjs` does the same hands-free (WSL + Windows Chrome): it builds the extension, starts one Chrome with a throwaway profile, plays a looping
  1080p clip (`--clip` for your own) and switches the preset through the extension's storage for each label.

## Publishing

    npm run package     # build + universal-hdr-<version>.zip (manifest at the zip root), ready for the Chrome Web Store dashboard

Bump `version` in both `static/manifest.json` and `package.json` before each upload (the package script refuses a mismatch).
Listing text, permission justifications and privacy answers are in `store/listing.md`; the privacy policy is `PRIVACY.md`.
Icons are resized from `store/icon-source.jpg` by `node scripts/make-icons.mjs` (needs ffmpeg) into `static/icons/`.

## License

Universal HDR is licensed under the [Mozilla Public License 2.0](LICENSE). That covers the extension source, the shaders in
`shared/` and the AI upscaler weights `shared/ai/c1f8.bin` and `shared/ai/c2f12.bin`. Third-party components keep their own
licenses, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (ArtCNN, AMD FidelityFX FSR 1).

## Trademarks

"Universal HDR" and the project logo and icons (`store/`, `static/icons/`) are trademarks of the project author. The MPL 2.0 does not
grant any right to use these names or marks (section 2.3); forks must use a different name and icon.
