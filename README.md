# Universal HDR + VSR

Chrome MV3 extension: WebGPU SDR-to-HDR inverse tone mapping and FSR1-style super resolution for any HTML5 video
(needs an HDR-enabled display; tested on Windows and macOS; Linux/ChromeOS are unverified). Written in TypeScript.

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

## Shader editing workflow

Edit `shared/shaders.wgsl` (or `shared/prelude_web.wgsl`), then `npm run build` and reload the extension.
The WGSL is embedded into `dist/content.js` by `scripts/build-ext.mjs`; shader compile errors surface in the page
console as `WGSL compile error: ...` and in the popup status as a WebGPU error. If you change the uniform layout,
update `src/content/uniforms.ts` (named indices in `U`, golden vectors in `tests/uniforms.test.ts`).

## AI upscaler (experimental)

Choosing "AI" as the Upscaler (popup) runs ArtCNN C4F16, a small neural net, on the luma channel before the normal upscale
(`src/content/ai.ts`, passes `fs_ai_*` / `fs_easu_ai` in `shared/shaders.wgsl`). It only runs when the picture is scaled up by more
than 1.3x and falls back to EASU while its pipelines build. The weights (`shared/ai/artcnn_c4f16.bin`, MIT, see
`shared/ai/LICENSE-ArtCNN`) are embedded by `scripts/build-ext.mjs`; regenerate them with `scripts/convert-artcnn.py`.


- `python3 scripts/artcnn_ref.py --golden` prints the golden values used by the tests (numpy reference).
- `node tools/ai-browser-check/run.mjs` runs the extension code in a real Chrome (WSL + Windows Chrome) and checks it against
  those values; it also prints ms/frame.

## Publishing

    npm run package     # build + universal-hdr-<version>.zip (manifest at the zip root), ready for the Chrome Web Store dashboard

Bump `version` in both `static/manifest.json` and `package.json` before each upload (the package script refuses a mismatch).
Listing text, permission justifications and privacy answers are in `store/listing.md`; the privacy policy is `PRIVACY.md`.
Icons are resized from `store/icon-source.jpg` by `node scripts/make-icons.mjs` (needs ffmpeg) into `static/icons/`.
